"""mmgen addition (docs/MFD_REPORT.md §25): M's training (P1a at lr 2e-3 = finetune_r24.py with P1a's command and
--learning_rate 2e-3) with round-25 options. Everything else (model, data, loss, schedule, early stopping on validation loss,
best-loss checkpoint baked into <output_dir>) is finetune_r24.py's, which this file runs unchanged as __main__.

  --r25_adam_beta2 B      AdamW beta2 (T2d; HF default 0.999). Set through a TrainingArguments wrapper, so dry runs do not show
                          it: the smoke run records the optimizer's actual betas.
  --r25_select N          T1 + T4: checkpoint selection by validation HR@10 next to validation loss, and weight averages.
                          Every epoch: validation loss of the raw weights (HF's own eval_loss) and of each EMA (same loss,
                          own loop = HF's sample-weighted mean of batch losses; checked against HF's on the raw weights).
                          Every N epochs (N = 2 by default in run_r25_train.sh): validation HR@10 / NDCG@10 of the raw and EMA
                          weights at the main setting (K_f 50, plain, full view) through P1a-opt (r23_p1aopt.P1aOpt; same
                          target ranks as the deployment path, checked in the gate on the smoke run).
                          Rules (each = what that rule would have selected if it had been the only one, patience 10 epochs):
                            loss, hr, ema<d>loss, ema<d>hr        best epoch within the rule's own stopping point
                          plus avg5 = the plain average of the raw weights of the last 5 epochs up to where the loss rule stops
                          (= the last 5 saved checkpoints of a run that stops by the current rule).
                          HF's EarlyStoppingCallback is replaced: training continues until EVERY rule has stopped, so all
                          checkpoints exist. Each rule's best weights are baked (as finetune_geo.bake_and_save) and saved to
                          <run root>/<run>__<rule>/seed<S>/ (a run dir of its own: tokenizer + model), the curves to
                          <output_dir>/r25_select.jsonl, the summary to <output_dir>/r25_select.json.
                          The top-level <output_dir> model stays HF's (best validation loss over the whole, longer run); it is
                          NOT the loss rule's checkpoint when the loss improves after the loss rule stopped.
  --r25_ema D[:D...]      EMA decays (with --r25_select), e.g. 0.999:0.9999. Shadow weights in fp32, updated after every
                          optimizer step with decay min(D, (1 + t) / (10 + t)) (t = optimizer step; the usual warm-up so
                          the average is not dominated by the random initialisation).
  --r25_smoke_users U     smoke run (--smoke_steps): the selection pass runs once on the first U validation users (default 512),
                          checks P1a-opt ranks == the deployment path's (r21_eval.run_deploy, plain) and save -> reload ranks,
                          and the own validation-loss loop == HF's evaluate() on the raw weights.
In smoke runs (--smoke_steps N) <output_dir>/smoke_r25.json records the training arguments that dry runs cannot show (adam
betas of the optimizer, warm-up steps, total steps, accumulation, epochs, lr after N steps) and the selection checks.
"""
import argparse
import collections
import copy
import json
import math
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


BETA2 = pop("--r25_adam_beta2")
BETA2 = None if BETA2 is None else float(BETA2)
SELECT = int(pop("--r25_select", 0))
EMA = [float(x) for x in pop("--r25_ema", "").split(":") if x]
SMOKE_USERS = int(pop("--r25_smoke_users", 512))
TIE = 1e-4                                                   # smoke rank checks: score tolerance for near-ties
SMOKE = int(sys.argv[sys.argv.index("--smoke_steps") + 1]) if "--smoke_steps" in sys.argv else 0
DRY = "--dump_file" in sys.argv
PATIENCE = int(sys.argv[sys.argv.index("--patient") + 1])
assert not EMA or SELECT, "--r25_ema needs --r25_select"
OUT = sys.argv[sys.argv.index("--output_dir") + 1]
LOCAL0 = int(os.environ.get("LOCAL_RANK", 0)) == 0
TRAINERS = []


def arg(name):
    return sys.argv[sys.argv.index(name) + 1]


def eval_args():
    """The evaluation arguments of r22_run.sbatch's eval (r21_eval.py) from the training command."""
    from utils import parse_dataset_args, parse_global_args, parse_test_args
    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = parse_dataset_args(p); p = parse_test_args(p)
    a, _ = p.parse_known_args(["--data_path", arg("--data_path"), "--dataset", arg("--dataset"), "--index_file", arg("--index_file"),
                               "--image_index_file", arg("--image_index_file"), "--max_his_len", arg("--max_his_len"),
                               "--test_batch_size", "256", "--tasks", "seqrec_mv", "--prompt_num", arg("--prompt_num")])
    return a


def baked_copy(m, inplace=False):
    """finetune_geo.bake_and_save without the save: a plain tied copy in the control's class (ItemMFDT5 for P1a)."""
    c = m if inplace else copy.deepcopy(m)
    c.eval()
    c.bake()
    c.__class__ = type(c).__mro__[2]
    c.config.use_cache = False
    return c


class Selector:
    """T1 / T4 bookkeeping (see module doc)."""

    def __init__(self, trainer, out=None, run=None):
        self.tr = trainer
        self.out = out or OUT                                 # where the curves / summary go
        self.kinds = ["raw"] + [f"ema{str(d)[2:]}" for d in EMA]              # ema999, ema9999
        self.ema = {}
        self.rules = {}
        for k in self.kinds:
            pre = "" if k == "raw" else k
            self.rules[pre + "loss"] = dict(kind=k, metric="loss", best=None, best_epoch=None, stop=None, every=1)
            self.rules[pre + "hr"] = dict(kind=k, metric="hr", best=None, best_epoch=None, stop=None, every=SELECT)
        self.last5 = collections.deque(maxlen=5)
        self.avg5 = None
        self.ctx = None
        self.log = []
        if out is None:
            self.root, self.run = os.path.dirname(os.path.dirname(os.path.abspath(OUT))), os.path.basename(os.path.dirname(os.path.abspath(OUT)))
            self.seed = os.path.basename(os.path.abspath(OUT))
        else:                                                 # smoke simulation: checkpoints under <out>/<run>__<rule>/seed
            self.root, self.run, self.seed = out, run, "seed"
        self.loss_check = None

    # ---- EMA
    def ema_init(self, model):
        ps = [p for p in model.parameters()]
        self.ema = {d: [p.detach().float().clone() for p in ps] for d in EMA}

    @torch.no_grad()
    def ema_update(self, model, step):
        if not self.ema:
            self.ema_init(model)
        ps = [p.detach().float() for p in model.parameters()]
        for d, sh in self.ema.items():
            dd = min(d, (1 + step) / (10 + step))
            torch._foreach_mul_(sh, dd)
            torch._foreach_add_(sh, ps, alpha=1 - dd)

    def weights(self, model, kind):
        """A copy of the training model (geo class, unbaked) holding the raw or EMA weights, eval mode."""
        c = copy.deepcopy(model)
        if kind != "raw":
            d = EMA[self.kinds.index(kind) - 1]
            with torch.no_grad():
                for p, s in zip(c.parameters(), self.ema[d]):
                    p.copy_(s.to(p.dtype))
        c.eval()
        return c

    # ---- validation loss: HF's evaluation_loop semantics (prediction_loss_only, mean over samples of the batch loss)
    @torch.no_grad()
    def val_loss(self, model):
        tot, n = 0.0, 0
        for inputs in self.tr.get_eval_dataloader():
            from transformers.trainer_pt_utils import find_batch_size
            bs = find_batch_size(inputs)
            loss, _, _ = self.tr.prediction_step(model, inputs, prediction_loss_only=True)
            tot += float(loss.mean()) * bs
            n += bs
        return tot / n

    # ---- validation HR@10 / NDCG@10 at the main setting through P1a-opt
    def context(self):
        if self.ctx is None:
            from mfd_data import Catalog, view_maps
            from mfd_eval import load_split
            from mfd_model import BRANCH_TOKENS
            tok = self.tr.tokenizer
            a = eval_args()
            cat = Catalog(a, tok, "cuda")
            T, I = tok.convert_tokens_to_ids(list(BRANCH_TOKENS))
            ds, coll = load_split(a, "valid", tok)
            self.ctx = dict(args=a, cat=cat, T=T, I=I, ds=ds, coll=coll, vmap=view_maps(ds.indices))
        return self.ctx

    @torch.no_grad()
    def opt_ranks(self, baked, limit=0, tie=None):
        # tie=tol: also return the target's rank interval [lo, hi] when candidates within tol of its score may be reordered
        from mfd_mv_infer import BIG, view_batches
        from r23_p1aopt import P1aOpt
        c = self.context()
        popt = P1aOpt(baked, c["cat"], c["T"], c["I"])
        R, LO, HI = [], [], []
        for vb, tgt in view_batches(c["ds"], c["coll"], c["vmap"], 256, limit):
            tgt = tgt.cuda()
            user, item, score = popt.infer(vb["full"]["input_ids"].cuda(), vb["full"]["attention_mask"].cuda(), 50)
            B = len(tgt)                                         # rank of the target = r21_eval.run_deploy
            hit = item == tgt[user]
            ts = torch.full((B,), float("-inf"), device="cuda"); ts[user[hit]] = score[hit]
            better = (score > ts[user]) | ((score == ts[user]) & (item < tgt[user]))
            r = torch.bincount(user[better], minlength=B)
            fin = torch.isfinite(ts)
            R.append(torch.where(fin, r, torch.full_like(r, BIG)).cpu())
            if tie is not None:
                lo = torch.bincount(user[score > ts[user] + tie], minlength=B)
                hi = torch.bincount(user[(score >= ts[user] - tie) & ~hit], minlength=B)
                LO.append(torch.where(fin, lo, torch.full_like(lo, BIG)).cpu()); HI.append(torch.where(fin, hi, torch.full_like(hi, BIG)).cpu())
        if tie is not None:
            return torch.cat(R), torch.cat(LO), torch.cat(HI)
        return torch.cat(R)

    def save(self, rule, model_kind_copy, epoch, value):
        d = os.path.join(self.root, f"{self.run}__{rule}", self.seed)
        os.makedirs(d, exist_ok=True)
        model_kind_copy.save_pretrained(d)
        self.tr.tokenizer.save_pretrained(d)
        json.dump({"run": self.run, "rule": rule, "epoch": epoch, "value": value, "source": os.path.abspath(OUT),
                   "saved": time.strftime("%F %T")}, open(os.path.join(d, "r25_ckpt.json"), "w"), indent=1)

    # ---- one selection pass (end of an epoch)
    def step(self, model, epoch, hf_loss, force_hr=False, limit=0, save=True, sim_loss=False):
        from mfd_mv_infer import metrics
        t0 = time.time()
        row = {"epoch": epoch, "step": self.tr.state.global_step}
        hr_due = force_hr or epoch % SELECT == 0
        copies = {}
        for k in self.kinds:
            w = self.weights(model, k)
            row[f"{k}_loss"] = hf_loss if (k == "raw" or sim_loss) and hf_loss is not None else self.val_loss(w)
            # sim_loss: smoke simulation only; re-measured EMA losses of unchanged weights differ by ~1e-8 (GPU reductions),
            # which the strict < counts as an improvement, so the scripted loss is given to every kind
            if k == "raw" and self.loss_check is None and hf_loss is not None:       # own loop == HF's eval_loss (once)
                self.loss_check = {"hf": hf_loss, "own": self.val_loss(w)}
                self.loss_check["abs_diff"] = abs(self.loss_check["hf"] - self.loss_check["own"])
                row["loss_check"] = self.loss_check
            b = baked_copy(w, inplace=True)
            copies[k] = b
            if hr_due:
                m = metrics(self.opt_ranks(b, limit))
                row[f"{k}_hr10"], row[f"{k}_ndcg10"] = m["hr10"], m["ndcg10"]
        # raw weights of this epoch for avg5 (CPU, baked layout)
        self.last5.append({n: p.detach().cpu().clone() for n, p in copies["raw"].state_dict().items()})
        for name, r in self.rules.items():
            if r["stop"] is not None:
                continue
            k = r["kind"]
            if r["metric"] == "loss":
                v = row[f"{k}_loss"]
                better = r["best"] is None or v < r["best"]
            else:
                if not hr_due:
                    continue
                v = (row[f"{k}_hr10"], row[f"{k}_ndcg10"])
                better = r["best"] is None or v > tuple(r["best"])
            if better:
                r["best"], r["best_epoch"] = v, epoch
                if save:
                    self.save(name, copies[k], epoch, v)
            elif epoch - r["best_epoch"] >= PATIENCE:
                r["stop"] = epoch
                if name == "loss" and save:                      # avg5 at the loss rule's stopping point
                    sd = {n: sum(x[n].float() for x in self.last5) / len(self.last5) for n in self.last5[0]}
                    avg = copy.deepcopy(copies["raw"])
                    avg.load_state_dict({n: v.to(avg.state_dict()[n].dtype) for n, v in sd.items()})
                    self.avg5 = {"epochs": [epoch - len(self.last5) + 1, epoch]}
                    self.save("avg5", avg, epoch, self.avg5["epochs"])
        row["seconds"] = time.time() - t0
        row["stopped"] = {n: r["stop"] for n, r in self.rules.items()}
        self.log.append(row)
        if save:
            with open(os.path.join(self.out, "r25_select.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
            self.summary()
        print("[finetune_r25] select", json.dumps(row), flush=True)
        del copies
        torch.cuda.empty_cache()
        return all(r["stop"] is not None for r in self.rules.values())

    def summary(self):
        ck = {n: {"run": f"{self.run}__{n}", "kind": r["kind"], "metric": r["metric"], "epoch": r["best_epoch"], "value": r["best"],
                  "stopped_at": r["stop"]} for n, r in self.rules.items()}
        if self.avg5:
            ck["avg5"] = {"run": f"{self.run}__avg5", "kind": "avg5", "metric": None, "epochs": self.avg5["epochs"]}
        json.dump({"select_every": SELECT, "patience": PATIENCE, "ema": EMA, "ema_warmup": "min(d, (1 + t) / (10 + t))",
                   "loss_check": self.loss_check, "checkpoints": ck, "epochs_logged": len(self.log)},
                  open(os.path.join(self.out, "r25_select.json"), "w"), indent=1)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import transformers
    import transformers.trainer
    from transformers import TrainerCallback

    import finetune_contrastive as fc
    # finetune_contrastive builds transformers.TrainingArguments(...). This wrapper is the innermost one (installed before
    # finetune_r24 / finetune_mfd / finetune_ext add theirs), so its values are final:
    #  - prediction_loss_only = False, as M actually trained (training_args.bin of mfd/<D>/r24_lr2e3/seed42; finetune_mfd's
    #    setdefault(True) does not reach the r24 path's runs). It changes only what evaluation keeps in memory, not eval_loss.
    #    Without this, importing finetune_contrastive here first would let finetune_mfd's True through (§25.0 gate finding).
    #  - adam_beta2 (T2d) when given.
    _TA = transformers.TrainingArguments

    def _ta(*a, **k):
        k["prediction_loss_only"] = False
        if BETA2 is not None:
            k["adam_beta2"] = BETA2
        return _TA(*a, **k)
    transformers.TrainingArguments = _ta

    class NoStop(TrainerCallback):                           # replaces HF's EarlyStoppingCallback under --r25_select
        pass
    if SELECT:
        fc.EarlyStoppingCallback = lambda **k: NoStop()

    class R25Callback(TrainerCallback):
        def __init__(self, trainer):
            self.tr = trainer
            self.sel = Selector(trainer) if SELECT else None
            self.in_check = False

        def on_step_end(self, args, st, control, model=None, **kw):
            if self.sel is not None and EMA:
                self.sel.ema_update(model, st.global_step)
            if SMOKE and st.global_step == SMOKE:
                self.smoke(args, st, model)

        def on_evaluate(self, args, st, control, model=None, metrics=None, **kw):
            if self.sel is None or self.in_check or not LOCAL0:
                return
            was = model.training
            stop = self.sel.step(model, int(round(st.epoch)), metrics["eval_loss"])
            model.train(was)
            if stop:
                control.should_training_stop = True

        def smoke(self, args, st, model):
            tr = self.tr
            opt = tr.optimizer
            opt = getattr(opt, "optimizer", opt)
            res = {"steps": st.global_step, "adam_betas": [list(g["betas"]) for g in opt.param_groups][:1],
                   "adam_beta2_arg": args.adam_beta2, "warmup_ratio": args.warmup_ratio,
                   "warmup_steps": args.get_warmup_steps(st.max_steps), "max_steps": st.max_steps,
                   "num_train_epochs": args.num_train_epochs, "gradient_accumulation_steps": args.gradient_accumulation_steps,
                   "per_device_train_batch_size": args.per_device_train_batch_size, "learning_rate": args.learning_rate,
                   "lr_now": tr.lr_scheduler.get_last_lr()[0], "lr_scheduler_type": str(args.lr_scheduler_type),
                   "max_grad_norm": args.max_grad_norm, "prediction_loss_only": args.prediction_loss_only, "r25_select": SELECT, "r25_ema": EMA,
                   "early_stopping": [type(c).__name__ for c in tr.callback_handler.callbacks]}
            ok = BETA2 is None or abs(res["adam_betas"][0][1] - BETA2) < 1e-12
            if SELECT:
                was = model.training
                from mfd_mv_infer import metrics, BIG
                from r21_eval import run_deploy
                sel = self.sel
                # (a) own validation-loss loop == HF evaluate() on the raw weights
                self.in_check = True
                hf = tr.evaluate()["eval_loss"]
                self.in_check = False
                own = sel.val_loss(sel.weights(model, "raw"))
                # (b) one selection pass on U users (EMA + P1a-opt + bookkeeping), nothing saved
                sel.step(model, SELECT, None, force_hr=True, limit=SMOKE_USERS, save=False)
                # (c) P1a-opt ranks == the deployment path's (r21_eval.run_deploy, plain cfg) on the same users
                c = sel.context()
                b = baked_copy(sel.weights(model, "raw"))
                r_opt, t_lo, t_hi = sel.opt_ranks(b, SMOKE_USERS, tie=TIE)
                in_tie = lambda r: float(((r >= t_lo) & (r <= t_hi)).float().mean())     # rank inside the near-tie interval
                plain = dict(variant="plain", K=50, w_t=0.5, w_i=0.5, a=(1, 0, 0), b=(1, 0, 0))
                r_dep, _ = run_deploy(b, c["cat"], c["ds"], c["coll"], c["vmap"], plain, c["T"], c["I"], 64, SMOKE_USERS)
                # (d) save -> reload (mfd_eval.load_mfd_model, as r21_eval) -> same ranks
                from mfd_eval import load_mfd_model
                d = os.path.join(OUT, "smoke_reload")
                b.save_pretrained(d); tr.tokenizer.save_pretrained(d)
                rl = load_mfd_model(d).cuda().eval(); rl.config.use_cache = False
                r_rl = sel.opt_ranks(rl, SMOKE_USERS)
                # (e) EMA weights differ from the raw ones after N steps and are finite
                ema_ok = all(all(torch.isfinite(s).all() for s in sh) for sh in sel.ema.values()) if EMA else True
                ema_diff = {str(dd): max(float((s - p.detach().float()).abs().max()) for s, p in zip(sh, model.parameters()))
                            for dd, sh in sel.ema.items()}
                # (f) the whole rule machinery over 12 simulated epochs (same weights each time; HF loss given as 1.0, 0.9, then
                # 0.95: the loss rule's best is epoch 2 and it stops at 12; HR / EMA rules are constant, best at their first pass):
                # improvements, saves, patience stops, avg5 at the loss rule's stop, summary; then one saved rule dir reloaded
                simd = os.path.join(OUT, "smoke_rules")
                sim = Selector(tr, out=simd, run="sim")
                os.makedirs(simd, exist_ok=True)
                sim.ema = sel.ema
                stop_all = False
                for e in range(1, 13):
                    stop_all = sim.step(model, e, 1.0 if e == 1 else 0.9 if e == 2 else 0.95, limit=SMOKE_USERS, sim_loss=True)
                sj = json.load(open(os.path.join(simd, "r25_select.json")))["checkpoints"]
                dirs = {n: os.path.exists(os.path.join(simd, f"sim__{n}", "seed", "model.safetensors")) for n in sj}
                rl2 = load_mfd_model(os.path.join(simd, "sim__hr", "seed")).cuda().eval(); rl2.config.use_cache = False
                # HR rules: the same weights are scored at every pass, but in a near-untrained model (noinit) near-tie ordering on the
                # GPU moves HR / NDCG between passes (Arts noinit gate 26692700: EMA-0.9999 HR@10 0.0078 at pass 2, 0.0059 at pass 4),
                # so the rule bookkeeping is checked against a replay of the rule on the values the simulation LOGGED (best = first
                # strict maximum of (HR@10, NDCG@10), stop = first pass with pass - best >= PATIENCE); loss rules stay fixed (2 / 12)
                rows = [json.loads(l) for l in open(os.path.join(simd, "r25_select.jsonl"))]
                hr_rule_ok, exp_all_stop = {}, True
                for k in sim.kinds:
                    best = be = stop = None
                    for row in rows:
                        if f"{k}_hr10" not in row:
                            continue
                        v = (row[f"{k}_hr10"], row[f"{k}_ndcg10"])
                        if best is None or v > best:
                            best, be = v, row["epoch"]
                        elif stop is None and row["epoch"] - be >= PATIENCE:
                            stop = row["epoch"]
                    nm = "hr" if k == "raw" else f"{k}hr"
                    hr_rule_ok[nm] = sj[nm]["epoch"] == be and sj[nm]["stopped_at"] == stop
                    exp_all_stop = exp_all_stop and stop is not None
                loss_rules_ok = all(sj["loss" if k == "raw" else f"{k}loss"]["epoch"] == 2
                                    and sj["loss" if k == "raw" else f"{k}loss"]["stopped_at"] == 12 for k in sim.kinds)
                sim_ok = stop_all == exp_all_stop and all(dirs.values()) and len(dirs) == 2 * len(sel.kinds) + 1 and loss_rules_ok \
                    and all(hr_rule_ok.values()) and sj["avg5"]["epochs"] == [8, 12] \
                    and in_tie(sim.opt_ranks(rl2, SMOKE_USERS)) >= 0.99
                res["select_sim"] = {"stopped_all": stop_all, "expected_all_stopped": exp_all_stop, "hr_rule_replay_ok": hr_rule_ok, "saved": dirs, "checkpoints": sj, "ok": sim_ok}
                res["select"] = {"users": SMOKE_USERS, "loss_hf": hf, "loss_own": own, "loss_abs_diff": abs(hf - own),
                                 "opt_vs_deploy_same_rank_share": float((r_opt == r_dep).float().mean()),
                                 "opt_metrics": metrics(r_opt), "deploy_metrics": metrics(r_dep),
                                 "reload_same_rank_share": float((r_opt == r_rl).float().mean()),
                                 "tie_tol": TIE, "opt_vs_deploy_in_tie_share": in_tie(r_dep), "reload_in_tie_share": in_tie(r_rl),
                                 "target_tied_share": float(((t_hi > t_lo) & (t_lo < BIG)).float().mean()),
                                 "pass": sel.log[-1], "ema_finite": ema_ok, "ema_max_abs_diff_vs_raw": ema_diff,
                                 "class_baked": type(b).__name__, "class_reloaded": type(rl).__name__}
                s = res["select"]
                # after 5 steps the model is nearly untrained (many near-ties), so P1a-opt vs deployment is checked at >= 0.99 here;
                # exact equality is checked on M's trained checkpoint (r25_selcheck.py, full validation set)
                # near-ties: a rank counts as equal when it lies inside the target's tie interval (candidates within TIE of its score);
                # without codebook init every added SID row starts identical (HF mean-resizing, AGENTS.md §6), so after 5 steps most
                # candidates of an f bucket tie up to float noise (noinit gate 26597653: exact share 0.84)
                # class: the smoke process has the geometry wrapper installed, so a non-item model reloads as GeoMFDT5 (same layout,
                # ranks checked above; noitem gates 26692701/02) -> compared without the "Geo" prefix
                ok = ok and s["loss_abs_diff"] < 1e-5 and s["opt_vs_deploy_in_tie_share"] >= 0.99 and s["reload_in_tie_share"] >= 0.99 \
                    and ema_ok and all(v > 0 for v in ema_diff.values()) and len(ema_diff) == len(EMA) and type(b).__name__.removeprefix("Geo") == type(rl).__name__.removeprefix("Geo") \
                    and sim_ok
                model.train(was)
            res["ok"] = bool(ok)
            json.dump(res, open(os.path.join(OUT, "smoke_r25.json"), "w"), indent=1, default=str)
            print("[finetune_r25] smoke", json.dumps(res, default=str), flush=True)

    _init = transformers.trainer.Trainer.__init__

    def _init_hook(self, *a, **k):
        _init(self, *a, **k)
        if not DRY:
            cb = R25Callback(self)
            self.add_callback(cb)
            TRAINERS.append(cb)
    transformers.trainer.Trainer.__init__ = _init_hook

    runpy.run_path(os.path.join(here, "finetune_r24.py"), run_name="__main__")
    if LOCAL0 and TRAINERS and TRAINERS[0].sel is not None:
        stats = sys.argv[sys.argv.index("--stats_file") + 1] if "--stats_file" in sys.argv else None
        if stats and os.path.exists(stats):
            s = json.load(open(stats))
            s["r25_select"] = json.load(open(os.path.join(OUT, "r25_select.json")))
            json.dump(s, open(stats, "w"), indent=1)
