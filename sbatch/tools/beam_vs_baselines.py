"""mmgen addition (Task Beam, docs/MFD_REPORT.md §29.5): MD-MFD with text-first beam search (width 20 / 50) minus MQL4GRec (C) and MACRec (D), test, seeds 42/43/44. No model runs:
saved per-user ranks (geo/beam/mfd_<D>_s<seed>.pt; baselines through r25_main.ranks = the main table's loader, their own beam searches of width 20). Bootstrap of the main table: per-user
difference averaged over the seeds, users resampled within dataset, 2,000 resamples, 95% percentile CI; rng seed 0 for every contrast. Checks: same users, saved exact ranks = main-table
ranks (in the top 10), exact - baseline point estimates = geo/r25_main.json. -> geo/beam/report_vs_baselines.json. CPU, about a minute."""
import json
import shutil

import numpy as np
import torch

import r22_e10_report as E
import r25_main as M

DS, SEEDS = M.DS, M.SEEDS
W = {"beam20": "text_first/beam20", "beam50": "text_first/beam50", "exact50": "exact50"}
F = {(D, S): torch.load(f"{E.R}/geo/beam/mfd_{D}_s{S}.pt", weights_only=False)["test"] for D in DS for S in SEEDS}
MT = json.load(open(f"{E.R}/geo/r25_main.json"))["paired_test"]
MET = {"hr10": M.FN["hr10"], "ndcg10": M.FN["ndcg10"]}
out = {"seeds": SEEDS, "metrics": {}, "diff": {}}
val = {}
for D in DS:
    for S in SEEDS:
        r = {k: F[D, S][v].numpy() for k, v in W.items()} | {"C": M.ranks("C", D, S, "test"), "D": M.ranks("D", D, S, "test")}
        f = M.ranks("F", D, S, "test")
        assert len({len(x) for x in r.values()} | {len(f)}) == 1
        assert (np.where(f < 10, f, 99) == np.where(r["exact50"] < 10, r["exact50"], 99)).all(), (D, S)
        for k, x in r.items():
            for m, fn in MET.items():
                val[D, S, k, m] = fn(x)
avg = {(D, k, m): np.mean([val[D, S, k, m] for S in SEEDS], 0) for D in DS for k in (*W, "C", "D") for m in MET}
G = [(D, (D,)) for D in DS] + [("pooled", DS)]
for g, gd in G:
    out["metrics"][g] = {k: {m: float(np.concatenate([avg[D, k, m] for D in gd]).mean()) for m in MET} for k in (*W, "C", "D")}
    print(g, {k: f"{v['hr10']:.4f} / {v['ndcg10']:.4f}" for k, v in out["metrics"][g].items()})
for k in W:
    for b in ("C", "D"):
        for g, gd in G:
            z = {m: E.strat_boot({D: avg[D, k, m] - avg[D, b, m] for D in gd}, np.random.default_rng(0)) for m in MET}
            for m in MET:
                z[m]["excludes_0"] = bool(z[m]["ci95"][0] > 0 or z[m]["ci95"][1] < 0)
                z[m]["per_seed"] = [float(np.concatenate([val[D, S, k, m] - val[D, S, b, m] for D in gd]).mean()) for S in SEEDS]
                if k == "exact50":
                    y = MT[f"F - {b}"][m]; y = y["pooled"] if g == "pooled" else y["per_dataset"][g]
                    assert abs(y["diff"] - z[m]["diff"]) < 1e-12 and max(abs(p - q) for p, q in zip(y["ci95"], z[m]["ci95"])) < 2e-4, (b, g, m, y, z[m])
            out["diff"][f"{k} - {b}/{g}"] = z
            print(f"{k} - {b} {g:11s} " + "  ".join(f"{m} {E.fmt(z[m])}{'' if z[m]['excludes_0'] else ' n.s.'} seeds {' '.join(f'{x:+.4f}' for x in z[m]['per_seed'])}" for m in MET))
p = f"{E.R}/geo/beam/report_vs_baselines.json"
json.dump(out, open(p, "w"), indent=1); shutil.copy(p, "/scratch/yw8866/mmgen/docs/data/beam/")
print("all checks passed")
