"""mmgen addition (docs/MFD_REPORT.md §25.8 main table, §25.9 1c on F, appendix C + EMA), CPU tool.

  python r25_main.py   -> geo/r25_main.json, mmgen_runs/paper/r25_main_test.csv (+ r25_main_valid.csv), printed tables

Rows (test; mean ± std over seeds 42/43/44 where present; the seeds used are listed per cell):
  F        final recipe = P1a lr 2e-3 + EMA 0.999 + checkpoint by validation HR@10 (mfd/<D>/r25_sel__ema999hr), K_f 50, plain
  F+1c     F with the test-time view ensemble on the f term (1c; config chosen on each seed's own validation by r21_eval) [§25.9]
  M        P1a lr 2e-3, no EMA (mfd/<D>/r24_lr2e3)                 P1a   P1a lr 5e-4 (mfd/<D>/mfd122_mv_geoP1a, §19)
  C        MQL4GRec, own (validation-selected) settings, merged list    D   MACRec paper setting, own settings, merged list
  TIGER-text  own lr (5e-4): selected on POOLED 3-dataset seed-42 validation HR@10 (0.1187 vs lr 1e-3 0.1102; §24.4 picked 1e-3 on
              Arts + Instruments only, Games at 1e-3 valid 0.069 vs 0.099). TIGER-text lr1e-3 = side row (baselines_tuned/<D>/tiger_text_lr1e3),
              not in the bold comparison
  TIGER-image own settings (lr 5e-4)                               E-raw  early-fusion TIGER on raw text + image features, SEED 42 ONLY
Metrics HR@1 / HR@5 / HR@10 / NDCG@5 / NDCG@10 from per-user 0-based target ranks (MFD rows: exact ranks of r21_eval; beam-search rows:
rebuilt from the saved beams by r24_baselines.ranks, checked against each results file's HR@10). Best per dataset and metric marked.
Paired: F - C, F - D, F - M, F+1c - F, F+1c - C on every metric: pooled over 3 datasets x 3 seeds (per-user difference averaged over the
seeds, stratified bootstrap by dataset, 2000), per seed pooled over datasets, and per dataset over the 3 seeds. Validation: F, C, D.
Appendix (seed 42): C + EMA (baselines_tuned/<D>/mql_ema__emahr, = §25.6's HR rule) next to C and F, with F - (C+EMA) on every metric.
Missing runs are listed; a contrast is pooled only when every dataset has it for that seed."""
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
import r24_baselines as RB  # noqa: E402

R, DS, SEEDS, SPS = E.R, ("Arts", "Instruments", "Games"), (42, 43, 44), ("valid", "test")
RB.TASKS.setdefault("tiger_image", (("seqrec", ".index_vitemb_tiger.json"),))
RB.TASKS.setdefault("tiger_fraw", (("seqrec", ".index_fraw_tiger.json"),))
K = (("hr1", 1, False), ("hr5", 5, False), ("hr10", 10, False), ("ndcg5", 5, True), ("ndcg10", 10, True))
FN = {k: (lambda r, n=n, g=g: np.where(r < n, 1.0 / np.log2(np.minimum(r, n) + 2.0), 0.0) if g else (r < n).astype(float))
      for k, n, g in K}
ROWS = ("F", "F+1c", "M", "P1a", "C", "D", "TIGER-text", "TIGER-text lr1e-3", "TIGER-image", "E-raw")
MAIN = ("F", "M", "P1a", "C", "D", "TIGER-text", "TIGER-image", "E-raw")
MFD = {"F": ("r25_sel__ema999hr", "plain"), "F+1c": ("r25_sel__ema999hr", "1c"), "M": ("r24_lr2e3", "plain"), "P1a": ("mfd122_mv_geoP1a", "plain")}
BEAM = {"C": ("mql", "baselines/{D}/mql/seed{S}"), "D": ("macrecpaper", "baselines/{D}/macrecpaper/seed{S}"),
        "TIGER-text": ("tiger_text", "baselines/{D}/tiger_text/seed{S}"),
        "TIGER-text lr1e-3": ("tiger_text", "baselines_tuned/{D}/tiger_text_lr1e3/seed{S}"),
        "TIGER-image": ("tiger_image", "baselines/{D}/tiger_image/seed{S}"), "E-raw": ("tiger_fraw", "baselines/{D}/tiger_fraw/seed{S}"),
        "C+EMA": ("mql", "baselines_tuned/{D}/mql_ema__emahr/seed{S}")}
SEED42_ONLY = {"E-raw", "C+EMA"}
CONTRASTS = (("F", "C"), ("F", "D"), ("F", "M"), ("F+1c", "F"), ("F+1c", "C"))
_cache = {}


def ranks(row, D, S, sp):
    key = (row, D, S, sp)
    if key not in _cache:
        r = None
        if row in MFD:
            run, kind = MFD[row]
            f = f"{R}/mfd/{D}/{run}/seed{S}/r21_eval/ranks.pt"
            if os.path.exists(f):
                r = torch.load(f, weights_only=False)[sp][kind].numpy()
        elif not (row in SEED42_ONLY and S != 42):
            B, pat = BEAM[row]
            rd = f"{R}/" + pat.format(D=D, S=S)
            if os.path.exists(f"{rd}/eval/{sp}"):
                try:
                    r = RB.ranks(D, B, rd, sp)
                except FileNotFoundError:
                    r = None
        _cache[key] = r
    return _cache[key]


def ms(v):
    a = np.array(v, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else None, "per_seed": [float(x) for x in a]}


def table(rows, D, sp, seeds=SEEDS):
    out = {}
    for row in rows:
        per = {S: ranks(row, D, S, sp) for S in seeds}
        per = {S: v for S, v in per.items() if v is not None}
        if per:
            out[row] = {"seeds": list(per), **{k: ms([FN[k](v).mean() for v in per.values()]) for k, _, _ in K}}
    for k, _, _ in K:                                        # best per metric (by mean) among the main rows
        cand = {r: x[k]["mean"] for r, x in out.items() if r in MAIN}
        if cand:
            b = max(cand, key=cand.get)
            out[b][k]["best"] = True
    return out


def contrasts(pairs, seeds, sp="test", rng=None):
    rng = rng or np.random.default_rng(0)
    res = {}
    for a, b in pairs:
        x = {}
        for k, _, _ in K:
            per_seed, full = {}, {}
            for S in seeds:
                d = {D: (ranks(a, D, S, sp), ranks(b, D, S, sp)) for D in DS}
                d = {D: FN[k](u) - FN[k](v) for D, (u, v) in d.items() if u is not None and v is not None}
                if len(d) == len(DS):
                    full[S] = d
                    per_seed[str(S)] = E.strat_boot(d, rng)
            y = {"per_seed": per_seed}
            if full and len(full) == len(seeds):
                avg = {D: np.mean([full[S][D] for S in full], 0) for D in DS}
                y["pooled"] = E.strat_boot(avg, rng)
                y["per_dataset"] = {D: E.strat_boot({D: avg[D]}, rng) for D in DS}
            x[k] = y
        res[f"{a} - {b}"] = x
    return res


def main():
    out = {"rows": {r: (MFD.get(r) or BEAM.get(r)) for r in ROWS}, "test": {}, "valid": {}, "missing": []}
    for D in DS:
        out["test"][D] = table(ROWS, D, "test")
        out["valid"][D] = table(("F", "C", "D"), D, "valid")
        for row in ROWS:
            for S in ((42,) if row in SEED42_ONLY else SEEDS):
                if ranks(row, D, S, "test") is None:
                    out["missing"].append(f"{D} s{S} {row}")
    # pooled means over the 3 datasets (user-weighted), per row, over the seeds every dataset has
    out["test_pooled"] = {}
    for row in ROWS:
        seeds = [S for S in SEEDS if all(ranks(row, D, S, "test") is not None for D in DS)]
        if seeds:
            out["test_pooled"][row] = {"seeds": seeds, **{k: ms([sum(FN[k](ranks(row, D, S, "test")).sum() for D in DS)
                                                                 / sum(len(ranks(row, D, S, "test")) for D in DS) for S in seeds])
                                                          for k, _, _ in K}}
    out["paired_test"] = contrasts(CONTRASTS, SEEDS)
    out["paired_valid"] = contrasts((("F", "C"), ("F", "D")), SEEDS, "valid")
    # appendix: C + EMA (seed 42)
    out["appendix_cema"] = {"test": {D: table(("F", "C", "C+EMA"), D, "test", (42,)) for D in DS},
                            "valid": {D: table(("F", "C", "C+EMA"), D, "valid", (42,)) for D in DS},
                            "paired_test": contrasts((("F", "C+EMA"), ("C+EMA", "C")), (42,))}
    json.dump(out, open(f"{R}/geo/r25_main.json", "w"), indent=1)
    os.makedirs(f"{R}/paper", exist_ok=True)
    for sp in SPS:
        with open(f"{R}/paper/r25_main_{sp}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "method", "seeds"] + [f"{k}_{s}" for k, _, _ in K for s in ("mean", "std")] + [f"{k}_best" for k, _, _ in K])
            for D in DS:
                for row, x in out[sp][D].items():
                    w.writerow([D, row, " ".join(map(str, x["seeds"]))] + [f"{x[k][s]:.4f}" if x[k][s] is not None else ""
                                                                         for k, _, _ in K for s in ("mean", "std")]
                               + [int(bool(x[k].get("best"))) for k, _, _ in K])
    # print
    hdr = "  ".join(f"{k:>15s}" for k, _, _ in K)
    for D in DS:
        print(f"== {D} test (mean ± std; * = best)            {hdr}")
        for row, x in out["test"][D].items():
            cells = "  ".join(f"{x[k]['mean']:.4f}±{(x[k]['std'] or 0):.4f}{'*' if x[k].get('best') else ' '}" for k, _, _ in K)
            print(f"  {row:17s} s{','.join(map(str, x['seeds'])):10s} {cells}")
        for row, x in out["valid"][D].items():
            print(f"  valid {row:6s} s{','.join(map(str, x['seeds'])):10s} " + "  ".join(f"{x[k]['mean']:.4f}" for k, _, _ in K))
    print("== pooled test means (3 datasets)")
    for row, x in out["test_pooled"].items():
        print(f"  {row:17s} s{','.join(map(str, x['seeds'])):10s} " + "  ".join(f"{k} {x[k]['mean']:.4f}" for k, _, _ in K))
    for name, sec in (("test", out["paired_test"]), ("valid", out["paired_valid"])):
        print(f"== paired {name} (pooled over 3 datasets x 3 seeds; per dataset over seeds)")
        for c, x in sec.items():
            for k, _, _ in K:
                y = x[k]
                if "pooled" in y:
                    print(f"  {c:12s} {k:6s} pooled {E.fmt(y['pooled'])}  " + "  ".join(f"{D} {E.fmt(v)}" for D, v in y["per_dataset"].items()))
                else:
                    print(f"  {c:12s} {k:6s} seeds {list(y['per_seed'])} only: " + "  ".join(f"s{S} {E.fmt(v)}" for S, v in y["per_seed"].items()))
    print("== appendix C + EMA (seed 42, test)")
    for D in DS:
        for row, x in out["appendix_cema"]["test"][D].items():
            print(f"  {D:11s} {row:6s} " + "  ".join(f"{k} {x[k]['mean']:.4f}" for k, _, _ in K))
    for c, x in out["appendix_cema"]["paired_test"].items():
        print(f"  {c:10s} " + "  ".join(f"{k} {E.fmt(x[k]['per_seed']['42'])}" for k, _, _ in K if "42" in x[k]["per_seed"]))
    print("missing:", out["missing"] or "none")


if __name__ == "__main__":
    main()
