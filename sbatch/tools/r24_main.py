"""mmgen addition (docs/MFD_REPORT.md §24.7 / §24.8): 3 datasets x 3 seeds tables of the main method and of round-24 re-tests (CPU).
  python r24_main.py                       main method M = P1a lr 2e-3 (mfd/<D>/r24_lr2e3), plain K_f = 50, and M + 1c (test-time view
                                           ensemble on the f term, config chosen on each seed's own validation by r21_eval):
                                           M vs C, D, P1a (lr 5e-4); M+1c vs M and C          -> geo/r24_main.json
  python r24_main.py --model r24_<VAR>     a §24.8 re-test that went to 3 x 3: X vs M and C  -> geo/r24_main_<VAR>.json
Baselines: C (MQL4GRec) and D (MACRec paper setting), each at its own (= validation-selected, §24.4 / §24.5) settings, merged
seqrec + seqimage lists; per-user ranks rebuilt from the saved beams (tools/r24_baselines.ranks, checked against each results file).
Per dataset: mean / std (ddof 1) over seeds and per-seed values of valid / test HR@10, NDCG@10; per dataset and seed: paired CIs
(r22_e10_report.strat_boot on one dataset); pooled over the three datasets: stratified paired bootstrap per seed and pooled over seeds
(per-user difference averaged over the 3 seeds; same users). Also best epoch / best step / steps per epoch per run, and the chosen 1c
configs. Missing runs are listed and skipped (a contrast is pooled only when all 3 datasets are present for that seed)."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
import r24_baselines as RB  # noqa: E402

R, DS, SEEDS, SPS = E.R, ("Arts", "Instruments", "Games"), (42, 43, 44), ("valid", "test")
MET = (("hr10", E.hr), ("ndcg10", E.ndcg))
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else None
if MODEL:
    NAMES = {"X": MODEL, "M": "r24_lr2e3"}
    CONTRASTS = (("X", "M"), ("X", "C"))
    OUT = f"{R}/geo/r24_main_{MODEL[4:]}.json"
else:
    NAMES = {"M": "r24_lr2e3", "P1a": "mfd122_mv_geoP1a"}
    CONTRASTS = (("M", "C"), ("M", "D"), ("M", "P1a"), ("M+1c", "M"), ("M+1c", "C"))
    OUT = f"{R}/geo/r24_main.json"


def mfd(D, run, S):
    rd = f"{R}/mfd/{D}/{run}/seed{S}"
    if not os.path.exists(f"{rd}/r21_eval/ranks.pt"):
        return None
    r = torch.load(f"{rd}/r21_eval/ranks.pt", weights_only=False)
    e = json.load(open(f"{rd}/r21_eval/eval.json"))
    return rd, {sp: r[sp]["plain"].numpy() for sp in SPS}, {sp: r[sp]["1c"].numpy() for sp in SPS}, e


def train(rd):
    st = json.load(open(f"{rd}/train_stats.json"))
    ts = json.load(open(f"{rd}/trainer_state.json")) if os.path.exists(f"{rd}/trainer_state.json") else {}
    best = ts.get("best_model_checkpoint") or ""
    spe = st["global_steps"] / st["epochs_run"] if st.get("epochs_run") else None
    return {"best_epoch": st.get("best_epoch"), "epochs_run": st.get("epochs_run"), "global_steps": st.get("global_steps"),
            "steps_per_epoch": spe, "best_step": int(best.rsplit("-", 1)[1]) if "checkpoint-" in best else None,
            "train_wall_seconds": st.get("train_wall_seconds"), "gpu": st.get("gpu"),
            "clip": (st.get("r24") or st.get("r21") or {}).get("clip")}


def ms(v):
    a = np.array(v, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else None, "per_seed": [float(x) for x in a]}


def main():
    out, missing, diffs = {"names": NAMES, "contrasts": [f"{a} - {b}" for a, b in CONTRASTS], "datasets": {}, "pooled": {}}, [], {}
    for D in DS:
        per, tr, cfg1c = {}, {}, {}
        for S in SEEDS:
            rk, ok = {sp: {} for sp in SPS}, True
            for k, run in NAMES.items():
                x = mfd(D, run, S)
                if x is None:
                    missing.append(f"{D} s{S} {run}")
                    ok = False
                    break
                for sp in SPS:
                    rk[sp][k] = x[1][sp]
                    if k == "M" and not MODEL:
                        rk[sp]["M+1c"] = x[2][sp]
                tr[f"{k} s{S}"] = train(x[0])
                if k == "M" and not MODEL:
                    cfg1c[f"s{S}"] = {"name": x[3]["test"]["1c"].get("name"), "w_t": x[3]["test"]["1c"].get("w_t"),
                                      "w_i": x[3]["test"]["1c"].get("w_i"), "a": x[3]["test"]["1c"].get("a")}
            if not ok:
                continue
            try:
                for sp in SPS:
                    rk[sp]["C"] = E.C_ranks(D, S, sp)
                    if any("D" == b for _, b in CONTRASTS):
                        rk[sp]["D"] = RB.ranks(D, "macrecpaper", f"{R}/baselines/{D}/macrecpaper/seed{S}", sp)
            except FileNotFoundError as e:
                missing.append(f"{D} s{S} baseline: {e.filename}")
                continue
            rng = np.random.default_rng(S)
            row = {}
            for sp in SPS:
                for k, v in rk[sp].items():
                    row[f"{k} {sp}"] = {m: float(f(v).mean()) for m, f in MET}
                for a, b in CONTRASTS:
                    row[f"{a} - {b} {sp}"] = {m: E.strat_boot({D: f(rk[sp][a]) - f(rk[sp][b])}, rng) for m, f in MET}
                    for m, f in MET:
                        diffs.setdefault((a, b, sp, m), {}).setdefault(S, {})[D] = f(rk[sp][a]) - f(rk[sp][b])
            per[S] = row
        keys = [k for k in next(iter(per.values()), {}) if " - " not in k]
        out["datasets"][D] = {"seeds": list(per), "mean_std": {k: {m: ms([per[S][k][m] for S in per]) for m, _ in MET} for k in keys},
                              "per_seed": {str(S): r for S, r in per.items()}, "train": tr, "1c_config": cfg1c}
    rng = np.random.default_rng(0)
    for (a, b, sp, m), bys in diffs.items():
        full = {S: v for S, v in bys.items() if len(v) == len(DS)}
        res = {str(S): E.strat_boot(v, rng) for S, v in full.items()}
        if len(full) == len(SEEDS):
            res["pooled_over_seeds"] = E.strat_boot({D: np.mean([full[S][D] for S in full], 0) for D in DS}, rng)
        out["pooled"][f"{a} - {b} {sp} {m}"] = res
    out["missing"] = missing
    json.dump(out, open(OUT, "w"), indent=1)
    f = E.fmt
    print("names", NAMES, "| missing:", missing or "none")
    for D, v in out["datasets"].items():
        print(f"== {D} seeds {v['seeds']}  (mean ± std over seeds; per seed)")
        for k, x in v["mean_std"].items():
            print(f"  {k:11s} HR@10 {x['hr10']['mean']:.4f} ± {x['hr10']['std'] or 0:.4f} {['%.4f' % y for y in x['hr10']['per_seed']]}  "
                  f"NDCG@10 {x['ndcg10']['mean']:.4f} ± {x['ndcg10']['std'] or 0:.4f} {['%.4f' % y for y in x['ndcg10']['per_seed']]}")
        for S, row in v["per_seed"].items():
            for k, p in row.items():
                if " - " in k:
                    print(f"  s{S} {k:16s} HR {f(p['hr10'])}  NDCG {f(p['ndcg10'])}")
        for k, t in v["train"].items():
            print(f"  train {k}: best epoch {t['best_epoch']} best step {t['best_step']} epochs {t['epochs_run']} steps {t['global_steps']} "
                  f"steps/epoch {t['steps_per_epoch']}")
        if v["1c_config"]:
            print("  1c configs:", json.dumps(v["1c_config"]))
    for k, v in out["pooled"].items():
        print(f"pooled {k:26s}: " + "  ".join(f"{s} {f(c)}" for s, c in v.items()))


if __name__ == "__main__":
    main()
