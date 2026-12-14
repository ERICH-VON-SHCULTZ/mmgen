"""mmgen addition (docs/MFD_REPORT.md §25.6): the fairness control for §25.2 = a baseline (C = MQL4GRec `mql`, later D) trained with
its EXACT command (sbatch/baselines/run_baseline.sh -> finetune_ext.py, or baseline_smoke.py with --smoke_steps) plus the round-25
weight averaging. Nothing of the baseline's model, data, loss, optimiser or schedule changes; this file only adds callbacks and
replaces HF's EarlyStoppingCallback (so the run continues past the loss rule's stop), then runs the entry unchanged as __main__.

  --cema_decay D      EMA decay (0.999 = §25.2's winner). fp32 shadow of all parameters, updated after every optimizer step with
                      decay min(D, (1 + t) / (10 + t)) -- the same formula as finetune_r25.py.
  --cema_snap N       save the EMA weights every N epochs (default 4) to <output_dir>/ema_snaps/ep<EEE>/seed<S>/ (a run dir:
                      model + tokenizer, loadable by eval_split.py). Validation HR@10 of the MERGED list (C's metric) is computed
                      afterwards by separate evaluation jobs (sbatch/r25/cema_eval.sbatch), because one C validation pass is
                      ~20-37 min of trie beam search (2 lists + merge): per-epoch evaluation in the training job would multiply its
                      length several times. The HR rule (best (HR@10, NDCG@10), patience 10 epochs) is then applied to the
                      snapshot sequence in epoch order (sbatch/tools/r25_cema.py), i.e. an online HR rule with cadence N.
  --cema_extra X      train until both loss rules (raw, EMA) have stopped and X more epochs (default 40), within the baseline's
                      own schedule (--epochs): the HR rule picked 9-21 epochs after the loss rule's best on our model (§25.2).
Rules evaluated online (patience = the baseline's --patient, 10):
  loss      raw weights, validation loss (HF's eval_loss) -- the baseline's own rule; its checkpoint is a reproduction of the baseline
  emaloss   EMA weights, validation loss (own loop with HF's semantics; == HF evaluate() on the raw weights, checked in the smoke run)
  avg5      plain average of the raw weights of the last 5 epochs ending where the loss rule stops
Each rule's checkpoint -> <run root>/<run>__<rule>/seed<S>/; summary <output_dir>/cema.json; per-epoch rows cema.jsonl.
Smoke (--smoke_steps N): <output_dir>/smoke_cema.json; checks: live TrainingArguments == the baseline's seed-42 training_args.bin
(--cema_ref_args; all fields but paths / run names), EarlyStopping replaced, own loss loop == HF evaluate(), EMA finite and != raw,
snapshot save -> reload (eval_split's loader) gives the same parameters, and a 14-epoch rule simulation with scripted losses.
  --cema_ref_allow k=v+k=v   (§25.7, chain under F's recipe) TrainingArguments fields that MAY differ from --cema_ref_args, each only
                      to the stated value (e.g. learning_rate=0.002+num_train_epochs=400); every other field must still match.
"""
import collections
import copy
import json
import os
import runpy
import sys
import time

import torch


def pop(name, default=None):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    v = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    return v


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


DECAY = float(pop("--cema_decay", 0.999))
SNAP = int(pop("--cema_snap", 4))
EXTRA = int(pop("--cema_extra", 40))
REF_ARGS = pop("--cema_ref_args")
REF_ALLOW = dict(kv.split("=", 1) for kv in pop("--cema_ref_allow", "").split("+") if kv)
SMOKE = int(arg("--smoke_steps", 0))
DRY = "--dump_file" in sys.argv
PATIENCE = int(arg("--patient"))
EPOCHS = int(arg("--epochs"))
OUT = arg("--output_dir")
LOCAL0 = int(os.environ.get("LOCAL_RANK", 0)) == 0
CBS = []
PATH_FIELDS = {"output_dir", "logging_dir", "run_name"}


class Rules:
    """loss / emaloss / avg5 bookkeeping + EMA (see module doc)."""

    def __init__(self, trainer, root=None, run=None, seed=None, out=None):
        self.tr = trainer
        self.out = out or OUT
        o = os.path.abspath(OUT)
        self.root = root or os.path.dirname(os.path.dirname(o))
        self.run = run or os.path.basename(os.path.dirname(o))
        self.seed = seed or os.path.basename(o)
        self.ema = None
        self.rules = {n: dict(best=None, best_epoch=None, stop=None) for n in ("loss", "emaloss")}
        self.last5 = collections.deque(maxlen=5)
        self.avg5 = None
        self.snaps = []
        self.log = []
        self.loss_check = None

    @torch.no_grad()
    def ema_update(self, model, step):
        ps = [p.detach().float() for p in model.parameters()]
        if self.ema is None:
            self.ema = [p.clone() for p in ps]
            return
        d = min(DECAY, (1 + step) / (10 + step))
        torch._foreach_mul_(self.ema, d)
        torch._foreach_add_(self.ema, ps, alpha=1 - d)

    def ema_copy(self, model):
        c = copy.deepcopy(model)
        with torch.no_grad():
            for p, s in zip(c.parameters(), self.ema):
                p.copy_(s.to(p.dtype))
        c.eval()
        return c

    @torch.no_grad()
    def val_loss(self, model):                                # HF evaluation_loop semantics: sample-weighted mean of batch losses
        from transformers.trainer_pt_utils import find_batch_size
        was = model.training
        model.eval()
        tot, n = 0.0, 0
        for inputs in self.tr.get_eval_dataloader():
            bs = find_batch_size(inputs)
            loss, _, _ = self.tr.prediction_step(model, inputs, prediction_loss_only=True)
            tot += float(loss.mean()) * bs
            n += bs
        model.train(was)
        return tot / n

    def save(self, model, d, meta):
        os.makedirs(d, exist_ok=True)
        model.save_pretrained(d)
        self.tr.tokenizer.save_pretrained(d)
        json.dump(dict(meta, source=os.path.abspath(OUT), saved=time.strftime("%F %T")), open(os.path.join(d, "cema_ckpt.json"), "w"), indent=1)

    def rule_dir(self, name):
        return os.path.join(self.root, f"{self.run}__{name}", self.seed)

    def step(self, model, epoch, hf_loss, ema_loss=None, save=True):
        """One end-of-epoch pass; returns True when training should stop. ema_loss given = simulation."""
        row = {"epoch": epoch, "step": self.tr.state.global_step, "loss": hf_loss}
        em = self.ema_copy(model)
        row["emaloss"] = self.val_loss(em) if ema_loss is None else ema_loss
        if self.loss_check is None and ema_loss is None:
            own = self.val_loss(model)
            self.loss_check = {"hf": hf_loss, "own": own, "abs_diff": abs(hf_loss - own)}
            row["loss_check"] = self.loss_check
        self.last5.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        for name, r in self.rules.items():
            if r["stop"] is not None:
                continue
            v = row[name]
            if r["best"] is None or v < r["best"]:
                r["best"], r["best_epoch"] = v, epoch
                if save:
                    self.save(model if name == "loss" else em, self.rule_dir(name), {"rule": name, "epoch": epoch, "value": v})
            elif epoch - r["best_epoch"] >= PATIENCE:
                r["stop"] = epoch
                if name == "loss":
                    self.avg5 = {"epochs": [epoch - len(self.last5) + 1, epoch]}
                    if save:
                        sd = {k: sum(x[k].float() for x in self.last5) / len(self.last5) for k in self.last5[0]}
                        avg = copy.deepcopy(model)
                        avg.load_state_dict({k: v.to(avg.state_dict()[k].dtype) for k, v in sd.items()})
                        self.save(avg, self.rule_dir("avg5"), {"rule": "avg5", "epochs": self.avg5["epochs"]})
        if epoch % SNAP == 0:
            self.snaps.append(epoch)
            if save:
                self.save(em, os.path.join(self.out, "ema_snaps", f"ep{epoch:03d}", self.seed), {"rule": "snapshot", "epoch": epoch})
        stops = [r["stop"] for r in self.rules.values()]
        done = all(s is not None for s in stops) and epoch >= max(stops) + EXTRA
        row["stopped"] = {n: r["stop"] for n, r in self.rules.items()}
        self.log.append(row)
        if save:
            with open(os.path.join(self.out, "cema.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
            self.summary()
        print("[finetune_cema]", json.dumps(row), flush=True)
        del em
        torch.cuda.empty_cache()
        return done

    def summary(self):
        json.dump({"decay": DECAY, "snap_every": SNAP, "extra": EXTRA, "patience": PATIENCE, "loss_check": self.loss_check,
                   "rules": self.rules, "avg5": self.avg5, "snapshots": self.snaps, "epochs_logged": len(self.log),
                   "run": self.run, "root": self.root, "seed": self.seed},
                  open(os.path.join(self.out, "cema.json"), "w"), indent=1)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import transformers
    import transformers.trainer
    from transformers import TrainerCallback

    import finetune_contrastive as fc

    class NoStop(TrainerCallback):                           # replaces HF's EarlyStoppingCallback; Rules decides the stop
        pass
    fc.EarlyStoppingCallback = lambda **k: NoStop()

    class CEMACallback(TrainerCallback):
        def __init__(self, trainer):
            self.tr = trainer
            self.rules = Rules(trainer)
            self.in_check = False

        def on_step_end(self, args, st, control, model=None, **kw):
            self.rules.ema_update(model, st.global_step)
            if SMOKE and st.global_step == SMOKE:
                self.smoke(args, st, model)

        def on_evaluate(self, args, st, control, model=None, metrics=None, **kw):
            if self.in_check or not LOCAL0:
                return
            if self.rules.step(model, int(round(st.epoch)), metrics["eval_loss"]):
                control.should_training_stop = True

        def smoke(self, args, st, model):
            tr, R = self.tr, self.rules
            res = {"steps": st.global_step, "decay": DECAY, "snap": SNAP, "extra": EXTRA,
                   "callbacks": [type(c).__name__ for c in tr.callback_handler.callbacks]}
            # (a) live TrainingArguments == the baseline's own (seed-42 training_args.bin), except paths / run names
            diff = None
            if REF_ARGS:
                ref = torch.load(REF_ARGS, weights_only=False).to_dict()
                live = args.to_dict()
                diff = {k: [ref.get(k), live.get(k)] for k in set(ref) | set(live)
                        if k not in PATH_FIELDS and str(ref.get(k)) != str(live.get(k))}
                res["args_allowed_diff"] = {k: v for k, v in diff.items() if k in REF_ALLOW and float(v[1]) == float(REF_ALLOW[k])}
                res["args_allow"] = REF_ALLOW
                diff = {k: v for k, v in diff.items() if k not in res["args_allowed_diff"]}
            res["args_diff_vs_ref"] = diff
            # (b) own loss loop == HF evaluate() on the raw weights
            self.in_check = True
            hf = tr.evaluate()["eval_loss"]
            self.in_check = False
            own = R.val_loss(model)
            # (c) EMA finite and different from the raw weights
            ema_ok = all(torch.isfinite(s).all() for s in R.ema)
            ema_diff = max(float((s - p.detach().float()).abs().max()) for s, p in zip(R.ema, model.parameters()))
            # (d) snapshot save -> reload with eval_split / test_ddp_save's loader -> same parameters
            from transformers import T5ForConditionalGeneration
            d = os.path.join(OUT, "smoke_snap", "seed")
            em = R.ema_copy(model)
            R.save(em, d, {"rule": "smoke"})
            rl = T5ForConditionalGeneration.from_pretrained(d)
            sd_e, sd_r = em.state_dict(), rl.state_dict()
            reload_same = all(torch.equal(sd_e[k].cpu(), sd_r[k].cpu()) for k in sd_r if k in sd_e) and set(sd_r) <= set(sd_e)
            # (e) rule machinery over 14 simulated epochs (scripted raw / EMA losses): loss best 2 -> stop 12, avg5 [8, 12];
            # emaloss best 3 -> stop 13; snapshots at multiples of SNAP; stop decision = max(stops) + EXTRA (not reached here)
            sim = Rules(tr, root=os.path.join(OUT, "smoke_rules"), run="sim", seed="seed", out=os.path.join(OUT, "smoke_rules"))
            os.makedirs(sim.out, exist_ok=True)
            sim.ema = [s.clone() for s in R.ema]
            done = False
            for e in range(1, 15):
                raw = 1.0 if e == 1 else 0.9 if e == 2 else 0.95
                eml = 1.0 if e <= 2 else 0.8 if e == 3 else 0.85
                done = sim.step(model, e, raw, ema_loss=eml)
            j = json.load(open(os.path.join(sim.out, "cema.json")))
            dirs = {n: os.path.exists(os.path.join(sim.out, f"sim__{n}", "seed", "model.safetensors")) for n in ("loss", "emaloss", "avg5")}
            snaps_ok = j["snapshots"] == [e for e in range(1, 15) if e % SNAP == 0] and all(
                os.path.exists(os.path.join(sim.out, "ema_snaps", f"ep{e:03d}", "seed", "model.safetensors")) for e in j["snapshots"])
            sim_ok = (j["rules"]["loss"]["best_epoch"] == 2 and j["rules"]["loss"]["stop"] == 12 and j["avg5"]["epochs"] == [8, 12]
                      and j["rules"]["emaloss"]["best_epoch"] == 3 and j["rules"]["emaloss"]["stop"] == 13 and all(dirs.values())
                      and snaps_ok and done is (13 + EXTRA <= 14))
            model.train()
            res.update({"loss_hf": hf, "loss_own": own, "loss_abs_diff": abs(hf - own), "ema_finite": bool(ema_ok), "ema_max_abs_diff": ema_diff,
                        "reload_same_params": bool(reload_same), "sim": {"summary": j, "dirs": dirs, "snaps_ok": snaps_ok, "ok": sim_ok}})
            res["ok"] = (diff == {} if REF_ARGS else False) and set(res.get("args_allowed_diff", {})) == set(REF_ALLOW) and "NoStop" in res["callbacks"] and "EarlyStoppingCallback" not in res["callbacks"] \
                and res["loss_abs_diff"] < 1e-5 and ema_ok and ema_diff > 0 and reload_same and sim_ok
            json.dump(res, open(os.path.join(OUT, "smoke_cema.json"), "w"), indent=1, default=str)
            print("[finetune_cema] smoke", json.dumps(res, default=str), flush=True)

    _init = transformers.trainer.Trainer.__init__

    def _init_hook(self, *a, **k):
        _init(self, *a, **k)
        if not DRY:
            cb = CEMACallback(self)
            self.add_callback(cb)
            CBS.append(cb)
    transformers.trainer.Trainer.__init__ = _init_hook

    runpy.run_path(os.path.join(here, "baseline_smoke.py" if SMOKE else "finetune_ext.py"), run_name="__main__")
    if LOCAL0 and CBS:
        stats = arg("--stats_file")
        if stats and os.path.exists(stats):
            s = json.load(open(stats))
            s["cema"] = json.load(open(os.path.join(OUT, "cema.json")))
            json.dump(s, open(stats, "w"), indent=1)
