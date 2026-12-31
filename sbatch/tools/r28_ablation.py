"""mmgen addition (docs/MFD_REPORT.md §28.1 / §28.4): paired 95% CIs, F (r25_sel__ema999hr) minus every component ablation, test,
seed 42, HR@10 and NDCG@10, per dataset and pooled over the three datasets (users stratified by dataset; 2,000 resamples, seed 0).
Rows = w/o codebook init, w/o item-level encoder, w/o multi-view history, sequential decoding, each at lr 2e-3 and 5e-4 (rule: EMA 0.999 +
validation HR@10). MFD runs: r21_eval ranks; sequential decoding: saved beams, checked against its results file. The lr with the better
VALIDATION HR@10 (tie NDCG@10) is marked per dataset when both exist. Missing runs are listed. CPU. -> geo/r28/ablation.json"""
import json
import os

import numpy as np
import torch

import r22_e10_report as E
import r24_baselines as RB

R, DS = E.R, ("Arts", "Instruments", "Games")
F = "r25_sel__ema999hr"
ROWS = {"w/o codebook init": ("sel_noinit", "sel_noinit_lr5e4"), "w/o item-level encoder": ("sel_noitem", "sel_noitem_lr5e4"),
        "w/o multi-view history": ("sel_nomv", "sel_nomv_lr5e4"), "sequential decoding": ("mdmv122_f", "mdmv122_f5e4")}
CHAIN = "md122_a05_ep500_reassign"


def mfd(D, run, sp):
    f = f"{R}/mfd/{D}/{run}/seed42/r21_eval/ranks.pt"
    if not (os.path.exists(f) and os.path.exists(f"{os.path.dirname(f)}/eval.json")):
        return None
    return torch.load(f, weights_only=False)[sp]["plain"].numpy()


def ranks(D, v, sp):
    if v.startswith("mdmv"):
        rd = f"{R}/baselines_tuned/{D}/{v}_ema__emahr/seed42"
        return RB.ranks(D, CHAIN, rd, sp) if os.path.exists(f"{rd}/eval/{sp}/results_seqrec_20.json") else None
    return mfd(D, f"r25_{v}__ema999hr", sp)


def main():
    out, missing = {"F": {}, "rows": {}, "lr_picked": {}, "picked_pooled": {}}, []
    difs = {}
    FT = {D: mfd(D, F, "test") for D in DS}
    for D in DS:
        v = mfd(D, F, "valid")
        out["F"][D] = {"test": [float(E.hr(FT[D]).mean()), float(E.ndcg(FT[D]).mean())], "valid": [float(E.hr(v).mean()), float(E.ndcg(v).mean())]}
        print(f"F {D}: test {out['F'][D]['test'][0]:.4f} / {out['F'][D]['test'][1]:.4f}  valid {out['F'][D]['valid'][0]:.4f}")
    for name, vs in ROWS.items():
        for lr, v in zip(("2e-3", "5e-4"), vs):
            x, dif = {}, {"hr10": {}, "ndcg10": {}}
            difs[name, lr] = dif
            for D in DS:
                rv, rt = ranks(D, v, "valid"), ranks(D, v, "test")
                if rv is None or rt is None:
                    missing.append(f"{D}:{v}")
                    continue
                assert len(rt) == len(FT[D]), (D, v)
                x[D] = {"test": [float(E.hr(rt).mean()), float(E.ndcg(rt).mean())], "valid": [float(E.hr(rv).mean()), float(E.ndcg(rv).mean())]}
                for m, f in (("hr10", E.hr), ("ndcg10", E.ndcg)):
                    dif[m][D] = f(FT[D]) - f(rt)
                    x[D][m] = E.strat_boot({D: dif[m][D]}, np.random.default_rng(0))
            if all(D in x for D in DS):
                x["pooled"] = {m: E.strat_boot(dif[m], np.random.default_rng(0)) for m in dif}
            out["rows"][f"{name} | {lr}"] = x
        a, b = (out["rows"][f"{name} | {lr}"] for lr in ("2e-3", "5e-4"))
        out["lr_picked"][name] = {D: ("2e-3" if tuple(a[D]["valid"]) >= tuple(b[D]["valid"]) else "5e-4") for D in DS if D in a and D in b}
        pk = out["lr_picked"][name]                                           # pooled over the datasets, each at its validation-picked lr
        if len(pk) == len(DS):
            out["picked_pooled"][name] = {m: E.strat_boot({D: difs[name, pk[D]][m][D] for D in DS}, np.random.default_rng(0)) for m in ("hr10", "ndcg10")}
    out["missing"] = missing
    for k, x in out["rows"].items():
        for D in DS + ("pooled",):
            if D in x:
                t = f"{x[D]['test'][0]:.4f} / {x[D]['test'][1]:.4f} (valid {x[D]['valid'][0]:.4f})" if D != "pooled" else ""
                print(f"{k:32s} {D:12s} {t:36s} F - row: HR@10 {E.fmt(x[D]['hr10'])}  NDCG@10 {E.fmt(x[D]['ndcg10'])}")
    print("lr picked on validation:", json.dumps(out["lr_picked"]))
    for k, z in out["picked_pooled"].items():
        print(f"{k:32s} pooled, picked lr per dataset: F - row: HR@10 {E.fmt(z['hr10'])}  NDCG@10 {E.fmt(z['ndcg10'])}")
    print("missing:", missing or "none")
    os.makedirs(f"{R}/geo/r28", exist_ok=True)
    json.dump(out, open(f"{R}/geo/r28/ablation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
