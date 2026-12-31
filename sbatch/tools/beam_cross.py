"""mmgen addition (Task Beam, docs/MFD_REPORT.md §29): MD-MFD minus the sequential decoder (both seed 42, MD-RQ-VAE IDs) with the same kind of search on both
sides: exact (K = 50) on both, beam 20 on both, and exact vs the sequential decoder's beam 20 (= the Table 6 row, a check of the user alignment).
Paired bootstrap as beam_report.py. CPU, seconds. -> geo/beam/report_cross_s42.json"""
import json

import numpy as np
import torch

import r22_e10_report as E

DS = ("Arts", "Instruments", "Games")
B = "text_first/beam20"
X = {(k, D): torch.load(f"{E.R}/geo/beam/{k}_{D}_s42.pt", weights_only=False) for k in ("mfd", "seq") for D in DS}
out = {}
for sp in ("test", "valid"):
    for name, a, b in (("exact50 - seq exact50", "exact50", "exact50"), ("beam20 - seq beam20", B, B), ("exact50 - seq beam20 (Table 6)", "exact50", B)):
        for g, gd in [(D, (D,)) for D in DS] + [("pooled", DS)]:
            z = out[f"{sp}/{name}/{g}"] = {m: E.strat_boot({D: f(X["mfd", D][sp][a].numpy()) - f(X["seq", D][sp][b].numpy()) for D in gd}, np.random.default_rng(0))
                                          for m, f in (("hr10", lambda r: E.hr(r).astype(float)), ("ndcg10", E.ndcg))}
            print(f"{sp:5s} MD-MFD {name:31s} {g:11s} HR@10 {E.fmt(z['hr10'])}  NDCG@10 {E.fmt(z['ndcg10'])}")
json.dump(out, open(f"{E.R}/geo/beam/report_cross_s42.json", "w"), indent=1)
