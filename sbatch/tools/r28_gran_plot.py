"""mmgen addition (docs/MFD_REPORT.md §28.3): plot data of the first-code granularity figure on MD-MFD (r25_sel__ema999hr, seed 42, test,
3 datasets). For each model: distribution of the rank of the TRUE first code (1-based) in the model's first-step distribution over its own
level-1 codes, and HR@10 of the model's final list by that rank. MD-MFD: shared code (fdump, checked against r21_eval's f_rank);
MQL4GRec: text / image level 1 with their own lists, and merged = the better of the two ranks with the merged list (§22.4's rule); TIGER text /
image level 1. CPU, no model. -> geo/r28/granularity_by_rank.csv (one row per rank) and granularity_by_bucket.csv, granularity_summary.json"""
import csv
import json
import os

import numpy as np
import torch

import r22_e4_report as G

R, DS = G.R, ("Arts", "Instruments", "Games")
RUN, SHOW = "r25_sel__ema999hr", {"A01 f": "MD-MFD shared", "C text": "MQL4GRec text", "C image": "MQL4GRec image", "A text": "TIGER text", "B image": "TIGER image"}
BK = (("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-50", 21, 50), (">50", 51, 10 ** 9))


def main():
    os.makedirs(f"{R}/geo/r28", exist_ok=True)
    by_rank, by_b, summ = [], [], {}
    for D in DS:
        inter = json.load(open(f"{R}/data/{D}/{D}.inter.json"))
        tg = np.array([inter[u][-1] for u in inter])
        U = len(tg)
        rk0 = torch.load(f"{R}/mfd/{D}/{RUN}/seed42/r21_eval/ranks.pt", weights_only=False)["test"]
        Cl = G.c_lists(D, "test")
        rc = {n: G.rank_of(Cl[n], tg) for n in Cl}
        fin = {"A01 f": rk0["plain"].numpy(), "C text": rc["text"], "C image": rc["image"]}
        E = {m: torch.load(f"{R}/geo/r22/{D}/e4_{m}.pt", weights_only=False) for m in ("C", "A", "B")}
        E["A01"] = torch.load(f"{R}/geo/r22/{D}/fdump_{RUN}_s42.pt", weights_only=False)
        RK, n = {}, {}
        for p, (m, key, fn, run_) in G.PARTS.items():
            if run_:
                fin[p] = G.rank_of(G.single_list(D, run_, fn), tg)
            e = E[m][key]
            lp = e["lp"].float().numpy()
            assert len(lp) == U
            col = {t: j for j, t in enumerate(e["tokens"])}
            L1 = G.level1(D, fn)
            y = np.array([col[L1[int(t)]] for t in tg])
            RK[p], n[p] = (lp > lp[np.arange(U), y][:, None]).sum(1), lp.shape[1]
        same = float((RK["A01 f"] == rk0["f_rank"].numpy()).mean())
        assert same > 0.999, (D, same)
        rows = [(SHOW[p], RK[p] + 1, fin[p] < 10, n[p]) for p in G.PARTS]
        rows.insert(3, ("MQL4GRec merged", np.minimum(RK["C text"], RK["C image"]) + 1, rc["merged"] < 10, max(n["C text"], n["C image"])))
        summ[D] = {"users": U, "fdump_rank_equals_r21_eval_share": same}
        for name, r, hit, nc in rows:
            summ[D][name] = {"codes": int(nc), "median_rank_1based": float(np.median(r)), "hr10": float(hit.mean())}
            for k in range(1, nc + 1):
                s = r == k
                c = int(s.sum())
                by_rank.append([D, name, nc, k, c, c / U, float((r <= k).mean()), int((hit & s).sum()), float(hit[s].mean()) if c else ""])
            for b, lo, hi in BK:
                s = (r >= lo) & (r <= hi)
                c = int(s.sum())
                by_b.append([D, name, b, c, c / U, float(hit[s].mean()) if c else "", float((hit & s).mean())])
            print(D, name, summ[D][name], " | ".join(f"{x[2]}: {x[4]:.3f} / {x[5] if x[5] == '' else round(x[5], 3)}" for x in by_b[-len(BK):]))
    for f, h, rs in (("by_rank", ["dataset", "model", "codes", "rank_of_true_first_code", "users", "share", "cum_share", "hits10", "hr10"], by_rank),
                     ("by_bucket", ["dataset", "model", "rank_bucket", "users", "share", "hr10", "contribution_to_hr10"], by_b)):
        with open(f"{R}/geo/r28/granularity_{f}.csv", "w") as g:
            w = csv.writer(g); w.writerow(h); w.writerows(rs)
    json.dump(summ, open(f"{R}/geo/r28/granularity_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
