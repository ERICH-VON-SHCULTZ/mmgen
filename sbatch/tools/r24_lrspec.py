"""mmgen addition (docs/MFD_REPORT.md §24.6): is the learning-rate gain specific to full P1a (item-level input + codebook init)? (CPU)
Four models, each at its default lr and at lr 2e-3, every other setting the model's own, Arts + Instruments + Games seed 42
(Games added 2026-11-29; `--datasets Arts,Instruments` gives the earlier two-dataset report):
  P1a          mfd/<D>/mfd122_mv_geoP1a              vs mfd/<D>/r24_lr2e3
  P1a-noinit   mfd/<D>/r24_noinit                    vs mfd/<D>/r24_noinit_lr2e3     (--geo none --item_enc)
  V2-MFD       mfd/<D>/mfd122_mv_geoV2               vs mfd/<D>/r24_v2_lr2e3         (codebook init, token-level input, 200 epochs)
  MD chain     baselines/<D>/md122_a05_ep500_reassign vs baselines_tuned/<D>/md122_a05_ep500_reassign_lr2e3 (token-level, no init)
MFD models: plain K_f = 50 ranks (r21_eval); the chain: its own beam-search list (ranks rebuilt from the saved outputs and checked against
the results file, tools/r24_baselines.ranks). Per model: pooled + per-dataset valid / test HR@10 and NDCG@10 at both lrs; the gain
lr 2e-3 - default (paired, per dataset and pooled stratified bootstrap); the difference in gains vs P1a, per user
[(P1a_2e3 - P1a_def) - (X_2e3 - X_def)] (same users, pooled stratified bootstrap); training-curve stability of both runs.
Gradient norms (pre-clipping) of every run from trainer_state.json log_history (HF logs grad_norm every 50 optimizer steps, the
same for all four models): max, median, median of the first / last third; plus the every-step max where grad_norms.json exists.
Plot: logged gradient norm over training (fraction of the run's steps) for the four models at lr 2e-3 on Arts ->
mmgen_runs/geo/r24_lrspec_gradnorm_Arts.png / .csv.
A missing run is listed and its model skipped. -> geo/r24_lrspec.json (geo/r24_lrspec_2ds.json with --datasets Arts,Instruments)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
import r24_baselines as RB  # noqa: E402
from r24_report import stability  # noqa: E402

R, SPS = E.R, ("valid", "test")
DS = tuple(sys.argv[sys.argv.index("--datasets") + 1].split(",")) if "--datasets" in sys.argv else ("Arts", "Instruments", "Games")
OUT = f"{R}/geo/r24_lrspec.json" if len(DS) == 3 else f"{R}/geo/r24_lrspec_{len(DS)}ds.json"
CH = "md122_a05_ep500_reassign"
MODELS = {"P1a": ("mfd", "mfd122_mv_geoP1a", "r24_lr2e3"), "P1a-noinit": ("mfd", "r24_noinit", "r24_noinit_lr2e3"),
          "V2-MFD": ("mfd", "mfd122_mv_geoV2", "r24_v2_lr2e3"), "MD chain": ("chain", None, None)}
MET = (("hr10", E.hr), ("ndcg10", E.ndcg))


def rdir(kind, name, D, lr):
    if kind == "chain":
        return f"{R}/baselines_tuned/{D}/{CH}_lr2e3/seed42" if lr else f"{R}/baselines/{D}/{CH}/seed42"
    return f"{R}/mfd/{D}/{name}/seed42"


def load(model, lr):
    kind, a, b = MODELS[model]
    out = {}
    for D in DS:
        rd = rdir(kind, b if lr else a, D, lr)
        if kind == "chain":
            if not os.path.exists(f"{rd}/eval/test/results_seqrec_20.json"):
                return None, rd
            out[D] = {"rd": rd, **{sp: RB.ranks(D, CH, rd, sp) for sp in SPS}}
        else:
            if not os.path.exists(f"{rd}/r21_eval/ranks.pt"):
                return None, rd
            import torch
            r = torch.load(f"{rd}/r21_eval/ranks.pt", weights_only=False)
            out[D] = {"rd": rd, **{sp: r[sp]["plain"].numpy() for sp in SPS}}
    return out, None


def grads(rd):
    """logged pre-clipping gradient norms (every 50 steps) -> (steps, norms) and summary stats."""
    h = [x for x in json.load(open(f"{rd}/trainer_state.json"))["log_history"] if "grad_norm" in x]
    st, n = np.array([x["step"] for x in h]), np.array([x["grad_norm"] for x in h], dtype=float)
    k = max(1, len(n) // 3)
    out = {"logged_points": len(n), "logged_every_steps": int(st[1] - st[0]) if len(st) > 1 else None, "max": float(np.nanmax(n)),
           "median": float(np.nanmedian(n)), "median_first_third": float(np.nanmedian(n[:k])), "median_last_third": float(np.nanmedian(n[-k:]))}
    if os.path.exists(f"{rd}/grad_norms.json"):
        a = np.array(json.load(open(f"{rd}/grad_norms.json")), dtype=float)
        out.update(every_step_max=float(np.nanmax(a)), every_step_median=float(np.nanmedian(a)))
    return st, n, out


def plot(L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D, rows = "Arts", []
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m in L:
        if D not in L[m][True]:
            continue
        st, n, _ = grads(L[m][True][D]["rd"])
        fr = st / st[-1]
        rows += [(m, int(a), float(b), float(c)) for a, b, c in zip(st, fr, n)]
        ax.plot(fr, n, lw=1.1, label=m)
    ax.set_yscale("log")
    ax.set_xlabel("fraction of the run's optimizer steps")
    ax.set_ylabel("pre-clipping gradient norm (logged every 50 steps)")
    ax.set_title(f"{D}, lr 2e-3, seed 42 (clipping threshold 1.0)")
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{R}/geo/r24_lrspec_gradnorm_{D}.png", dpi=150)
    with open(f"{R}/geo/r24_lrspec_gradnorm_{D}.csv", "w") as fh:
        fh.write("model,step,fraction_of_steps,grad_norm\n" + "".join(f"{a},{b},{c:.5f},{d:.6g}\n" for a, b, c, d in rows))


def pooled(d, sp, f):
    return float(sum(f(d[D][sp]).sum() for D in DS) / sum(len(d[D][sp]) for D in DS))


def main():
    res, L, missing = {"models": {}, "missing": []}, {}, []
    for m in MODELS:
        x = {}
        for lr in (False, True):
            x[lr], miss = load(m, lr)
            if miss:
                missing.append(f"{m} {'lr 2e-3' if lr else 'default lr'}: {miss}")
        if x[False] is None or x[True] is None:
            continue
        L[m] = x
        rng = np.random.default_rng(0)
        r = {"runs": {("lr2e3" if lr else "default"): {D: x[lr][D]["rd"] for D in DS} for lr in (False, True)}}
        for sp in SPS:
            r[sp] = {}
            for lr in (False, True):
                k = "lr2e3" if lr else "default"
                r[sp][k] = {"pooled": {mm: pooled(x[lr], sp, f) for mm, f in MET},
                            **{D: {mm: float(f(x[lr][D][sp]).mean()) for mm, f in MET} for D in DS}}
            r[sp]["gain"] = {mm: {"pooled": E.strat_boot({D: f(x[True][D][sp]) - f(x[False][D][sp]) for D in DS}, rng),
                                  **{D: E.strat_boot({D: f(x[True][D][sp]) - f(x[False][D][sp])}, rng) for D in DS}} for mm, f in MET}
        st = {}
        for lr in (False, True):
            for D in DS:
                rd = x[lr][D]["rd"]
                s = json.load(open(f"{rd}/train_stats.json"))
                st[f"{'lr2e3' if lr else 'default'} {D}"] = stability(rd, s) | {"lr": (s.get("r24") or {}).get("learning_rate"), "grad": grads(rd)[2]}
        r["stability"] = st
        res["models"][m] = r
    if "P1a" in L:                                           # difference in gains vs P1a, per user (same test / valid users)
        P, rng = L["P1a"], np.random.default_rng(1)
        for m in L:
            if m == "P1a":
                continue
            X = L[m]
            res["models"][m]["P1a_gain_minus_this_gain"] = {
                sp: {mm: E.strat_boot({D: (f(P[True][D][sp]) - f(P[False][D][sp])) - (f(X[True][D][sp]) - f(X[False][D][sp])) for D in DS}, rng)
                     for mm, f in MET} for sp in SPS}
    res["missing"] = missing
    res["datasets"] = list(DS)
    json.dump(res, open(OUT, "w"), indent=1)
    if len(DS) == 3:
        plot(L)
    fm = lambda c: f"{c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
    print("missing (model skipped):", missing or "none")
    print(f"== pooled {' + '.join(DS)} seed 42, HR@10 / NDCG@10: default lr -> lr 2e-3, gain (95% CI) ==")
    for m, r in res["models"].items():
        for sp in SPS:
            a, b, g = r[sp]["default"]["pooled"], r[sp]["lr2e3"]["pooled"], r[sp]["gain"]
            print(f"{m:11s} {sp:5s} {a['hr10']:.4f} / {a['ndcg10']:.4f} -> {b['hr10']:.4f} / {b['ndcg10']:.4f} | gain HR {fm(g['hr10']['pooled'])} "
                  f"NDCG {fm(g['ndcg10']['pooled'])} | " + " ".join(f"{D} HR {fm(g['hr10'][D])}" for D in DS))
        if "P1a_gain_minus_this_gain" in r:
            d = r["P1a_gain_minus_this_gain"]
            print(f"{'':11s} P1a's gain - this gain: " + " | ".join(f"{sp} HR {fm(d[sp]['hr10'])} NDCG {fm(d[sp]['ndcg10'])}" for sp in SPS))
        for k, s in r["stability"].items():
            g = s["grad"]
            print(f"{'':11s} grad norm {k}: logged max {g['max']:.2f} median {g['median']:.3f} (first / last third {g['median_first_third']:.3f} / "
                  f"{g['median_last_third']:.3f})" + (f" | every-step max {g['every_step_max']:.2f} median {g['every_step_median']:.3f}" if "every_step_max" in g else ""))
        for k, s in r["stability"].items():
            print(f"{'':11s} stability {k}: " + json.dumps({a: (round(v, 4) if isinstance(v, float) else v) for a, v in s.items()}))


if __name__ == "__main__":
    main()
