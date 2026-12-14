"""mmgen addition (docs/MFD_REPORT.md §25.6): fairness control = baseline + EMA 0.999 (macrec/finetune_cema.py), CPU tool.

  plan B          per dataset (seed 42): which EMA snapshots still need a VALIDATION evaluation for the HR rule, and the rule's
                  state. HR rule (= §25.2's ema999hr, applied to C's merged list): snapshots in epoch order from epoch START (40),
                  cadence = finetune_cema's --cema_snap (4); best (HR@10, NDCG@10) strictly greater; stop at the first evaluated
                  snapshot with epoch - best_epoch >= patience (10). Snapshots are evaluated in order in waves of WAVE; the rule is
                  applied only to the contiguous evaluated prefix. Snapshots exhausted without a stop: best so far, flagged
                  `truncated`. -> geo/r25_cema_<B>_plan.json (todo lists, selection), exit 0
  report B        C (baseline seed 42 as published / used everywhere) vs C+EMA rule checkpoints (loss = C's own rule on the same run =
                  reproduction; emaloss; avg5; emahr), and ours (mfd/<D>/r25_sel__ema999hr seed 42) vs C+EMA's emahr (and vs every
                  C+EMA rule). Per dataset (paired bootstrap, 2000) and pooled 3 datasets (stratified). Ranks from the saved beam
                  outputs (r24_baselines.ranks, which checks HR@10 against the evaluation's results file). -> geo/r25_cema_<B>.json
§25.7: B may be a tagged run name (mdmv122_f = chain under F's recipe; plan only, no report): single-list baselines (anything but
mql / macrec*) use the seqrec list (results_seqrec_20.json), and `plan B START` sets the first snapshot (chain: 12; its own lr-5e-4 run
picked epoch ~43, so 40 would be too late).
Starting at epoch 40 instead of the first snapshot: the HR rule cannot stop before validation loss stops falling steeply (C's loss
falls from ~2.7 at epoch 20 to ~1.8 at 40 on every dataset); the report lists the first evaluated points so this can be checked
(the first point must not be the best)."""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
import r24_baselines as RB  # noqa: E402
from plugin_paired import paired  # noqa: E402

R = E.R
DS, SPS = ("Arts", "Instruments", "Games"), ("valid", "test")
START, WAVE, PATIENCE = 40, 12, 10
RULES = ("loss", "emaloss", "avg5", "emahr")
OURS = "r25_sel__ema999hr"


def run_dir(D, B):
    return f"{R}/baselines_tuned/{D}/{B}_ema/seed42"


def rule_dir(D, B, rule):
    return f"{R}/baselines_tuned/{D}/{B}_ema__{rule}/seed42"


def single(B):
    return not B.startswith(("mql", "macrec"))


def merged(rd, sp, B=None):
    f = f"{rd}/eval/{sp}/results_{'seqrec' if B is not None and single(B) else 'ensemble'}_20.json"
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    d = d.get("mean_results", d)
    return d["hit@10"], d["ndcg@10"]


def plan_one(D, B, START=START):
    rd = run_dir(D, B)
    if not os.path.exists(f"{rd}/train_stats.json"):
        return {"trained": False}
    cj = json.load(open(f"{rd}/cema.json"))
    snaps = [e for e in cj["snapshots"] if e >= START]
    pts, todo, best, best_e, stop = [], [], None, None, None
    for e in snaps:
        m = merged(f"{rd}/ema_snaps/ep{e:03d}/seed42", "valid", B)
        if m is None:
            todo = [x for x in snaps if x >= e and merged(f"{rd}/ema_snaps/ep{x:03d}/seed42", "valid", B) is None][:WAVE]
            break
        pts.append([e, m[0], m[1]])
        if best is None or m > best:
            best, best_e = m, e
        elif e - best_e >= PATIENCE:
            stop = e
            break
    done = stop is not None or (not todo and len(pts) == len(snaps))
    return {"trained": True, "snapshots": snaps, "evaluated": pts, "todo": todo, "best_epoch": best_e, "best": best, "stop": stop,
            "done": done, "truncated": done and stop is None, "loss_rules": cj["rules"], "avg5": cj["avg5"],
            "first_is_best": bool(pts) and best_e == pts[0][0]}


def plan(B, start=START):
    out = {D: plan_one(D, B, int(start)) for D in DS}
    for D, p in out.items():                                  # selected snapshot -> its own rule dir (emahr), valid result included
        if p.get("done") and p["best_epoch"] is not None:
            dst = rule_dir(D, B, "emahr")
            src = f"{run_dir(D, B)}/ema_snaps/ep{p['best_epoch']:03d}/seed42"
            ck = f"{dst}/cema_ckpt.json"
            if not os.path.exists(ck) or json.load(open(ck)).get("epoch") != p["best_epoch"]:
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
                c = json.load(open(ck)); c.update({"rule": "emahr", "selected_from": src, "hr_rule": {k: p[k] for k in ("best", "stop", "truncated")}})
                json.dump(c, open(ck, "w"), indent=1)
    json.dump(out, open(f"{R}/geo/r25_cema_{B}_plan.json", "w"), indent=1)
    for D, p in out.items():
        print(D, json.dumps({k: p.get(k) for k in ("trained", "done", "best_epoch", "best", "stop", "truncated", "first_is_best", "todo")}))
        print("   evaluated (epoch, valid HR@10, NDCG@10):", p.get("evaluated"))


def ours(D, sp):
    import torch
    r = torch.load(f"{R}/mfd/{D}/{OURS}/seed42/r21_eval/ranks.pt", weights_only=False)
    return r[sp]["plain"].numpy()


def report(B):
    res, rk = {"baseline": B, "datasets": {}, "pooled": {}}, {}
    for D in DS:
        rk[D] = {sp: {"C": RB.ranks(D, B, f"{R}/baselines/{D}/{B}/seed42", sp), "ours": ours(D, sp)} for sp in SPS}
        for rule in RULES:
            d = rule_dir(D, B, rule)
            if all(merged(d, sp) for sp in SPS):
                for sp in SPS:
                    rk[D][sp][rule] = RB.ranks(D, B, d, sp)
        n = len(rk[D]["test"]["C"])
        boot = np.random.default_rng(0).integers(0, n, size=(2000, n))
        x = {}
        for sp in SPS:
            k = rk[D][sp]
            x[sp] = {name: {"hr10": float(E.hr(v).mean()), "ndcg10": float(E.ndcg(v).mean())} for name, v in k.items()}
            x[f"{sp}_vs_C"] = {r: paired(k[r], k["C"], boot) for r in k if r != "C"}
            x[f"{sp}_ours_vs"] = {r: paired(k["ours"], k[r], boot) for r in k if r not in ("ours",)}
        ck = {r: json.load(open(f"{rule_dir(D, B, r)}/cema_ckpt.json")) for r in RULES if os.path.exists(f"{rule_dir(D, B, r)}/cema_ckpt.json")}
        x["checkpoints"] = {r: {k: c.get(k) for k in ("epoch", "epochs", "value", "hr_rule")} for r, c in ck.items()}
        res["datasets"][D] = x
    rng = np.random.default_rng(0)
    common = set.intersection(*[set(rk[D]["test"]) for D in DS])
    for sp in SPS:
        p = {}
        for a in sorted(common):
            for b in sorted(common):
                if a != b and (b == "C" or a == "ours"):
                    p[f"{a} - {b}"] = {m: E.strat_boot({D: f(rk[D][sp][a]) - f(rk[D][sp][b]) for D in DS}, rng) for m, f in (("hr10", E.hr), ("ndcg10", E.ndcg))}
        tot = sum(len(rk[D][sp]["C"]) for D in DS)
        p["means"] = {a: {m: float(sum(f(rk[D][sp][a]).sum() for D in DS) / tot) for m, f in (("hr10", E.hr), ("ndcg10", E.ndcg))} for a in sorted(common)}
        res["pooled"][sp] = p
    json.dump(res, open(f"{R}/geo/r25_cema_{B}.json", "w"), indent=1)
    for sp in SPS:
        print(f"== pooled {sp} (3 datasets, seed 42)")
        for a, v in res["pooled"][sp]["means"].items():
            print(f"   {a:8s} HR@10 {v['hr10']:.4f} NDCG@10 {v['ndcg10']:.4f}")
        for k, v in res["pooled"][sp].items():
            if k != "means":
                print(f"   {k:16s} HR@10 {E.fmt(v['hr10'])}  NDCG@10 {E.fmt(v['ndcg10'])}")
    for D, x in res["datasets"].items():
        print(f"== {D} | checkpoints {json.dumps(x['checkpoints'])}")
        for sp in SPS:
            print(f"   {sp}: " + "  ".join(f"{a} {v['hr10']:.4f}/{v['ndcg10']:.4f}" for a, v in x[sp].items()))
            print(f"   {sp} vs C: " + "  ".join(f"{a} {v['hr10']['diff']:+.4f} [{v['hr10']['ci95'][0]:+.4f}, {v['hr10']['ci95'][1]:+.4f}]"
                                            for a, v in x[f"{sp}_vs_C"].items()))
            print(f"   {sp} ours vs: " + "  ".join(f"{a} {v['hr10']['diff']:+.4f} [{v['hr10']['ci95'][0]:+.4f}, {v['hr10']['ci95'][1]:+.4f}]"
                                               for a, v in x[f"{sp}_ours_vs"].items()))


if __name__ == "__main__":
    {"plan": plan, "report": report}[sys.argv[1]](*sys.argv[2:])
