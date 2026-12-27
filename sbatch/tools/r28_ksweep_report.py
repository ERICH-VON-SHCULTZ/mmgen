"""mmgen addition (docs/MFD_REPORT.md §28.2): MD-MFD at K_f 20 / 50 / 100 (geo/r28/ksweep, 3 seeds) + §23 batch-1 / 64 latency
(timing/r23/<D>/time_p1aopt.json: one job per dataset for all K_f). Test HR@10 / NDCG@10: mean +- std (ddof 1) over seeds per dataset;
pooled = all users of the three datasets per seed, then mean +- std over seeds. CPU. -> geo/r28/ksweep.json, ksweep.csv"""
import csv
import json

import numpy as np
import torch

from plugin_paired import ndcg

R = "/scratch/yw8866/mmgen_runs"
DS, SEEDS, KS = ("Arts", "Instruments", "Games"), (42, 43, 44), (20, 50, 100)
MET = {"hr10": lambda r: (r < 10).astype(float), "ndcg10": ndcg}


def ms(v):
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "per_seed": [float(x) for x in v]}


def main():
    RK = {(D, S): {k: v.numpy() for k, v in torch.load(f"{R}/geo/r28/ksweep/{D}_s{S}.pt", weights_only=False).items()} for D in DS for S in SEEDS}
    chk = {f"{D} s{S}": json.load(open(f"{R}/geo/r28/ksweep/{D}_s{S}.json"))["k50_check"] for D in DS for S in SEEDS}
    out, rows = {"k50_check": chk, "results": {}, "latency": {}}, []
    for D in DS:
        t = json.load(open(f"{R}/timing/r23/{D}/time_p1aopt.json"))
        out["latency"][D] = {"job": t["env"]["job"], "gpu": t["env"]["gpu"], **{f"K{k}_b{b}": t["runs"][f"P1aopt:{k}@{b}"]["ms_mean"] for k in KS for b in (1, 64)}}
    for D in DS + ("pooled",):
        for k in KS:
            x = {}
            for m, f in MET.items():
                per = [np.concatenate([f(RK[(d, S)][k]) for d in (DS if D == "pooled" else (D,))]).mean() for S in SEEDS]
                x[m] = ms(per)
            out["results"].setdefault(D, {})[k] = x
            lat = out["latency"].get(D, {})
            rows.append([D, k, *(round(x[m][s], 6) for m in MET for s in ("mean", "std")), lat.get(f"K{k}_b1"), lat.get(f"K{k}_b64")])
            print(f"{D:12s} K={k:3d} HR@10 {x['hr10']['mean']:.4f} +- {x['hr10']['std']:.4f}  NDCG@10 {x['ndcg10']['mean']:.4f} +- {x['ndcg10']['std']:.4f}  ms b1 {lat.get(f'K{k}_b1')} b64 {lat.get(f'K{k}_b64')}")
    for n, c in chk.items():
        print("K=50 check", n, "ok" if c["ok"] else "NOT OK", c["diff"], "users with a different top-10 rank:", c["users_top10_rank_differs"])
    print("latency jobs", {D: out["latency"][D]["job"] for D in DS})
    json.dump(out, open(f"{R}/geo/r28/ksweep.json", "w"), indent=1)
    with open(f"{R}/geo/r28/ksweep.csv", "w") as f:
        w = csv.writer(f); w.writerow(["dataset", "K", "hr10_mean", "hr10_std", "ndcg10_mean", "ndcg10_std", "ms_per_user_b1", "ms_per_user_b64"]); w.writerows(rows)


if __name__ == "__main__":
    main()
