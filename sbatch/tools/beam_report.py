"""mmgen addition (Task Beam, docs/MFD_REPORT.md §29): exact scoring vs beam search. Per dataset and pooled, valid + test: HR@10 / NDCG@10
(exact K = 50 = the reported setting, exact K = 256 = reference row, every order x width), exact (K = 50) minus beam (paired bootstrap as
the main table: per-user differences averaged over seeds, users resampled within dataset, 2,000 resamples, rng seed 0), and, as shares of
all users, lost (in the exact top 10, not in the beam's; split into pruned at each step / survived but ranked lower) and gained (in the
beam's top 10, not in the exact one); lost - gained = the HR@10 difference (asserted). No latency. CPU, seconds.
Usage: beam_report.py mfd 42[,43,44] | seq 42   -> geo/beam/report_<kind>_s<seeds>.json"""
import json
import os
import sys

import numpy as np
import torch

import r22_e10_report as E

DS = ("Arts", "Instruments", "Games")
STEPS = {"text_first": ("s", "t1", "t2", "v1", "v2"), "image_first": ("s", "v1", "v2", "t1", "t2")}


def main(kind, seeds):
    seeds = [int(s) for s in seeds.split(",")]
    have = tuple(D for D in DS if all(os.path.exists(f"{E.R}/geo/beam/{kind}_{D}_s{S}.pt") for S in seeds))
    if have != DS:
        print("PARTIAL, no pooled rows; missing:", [D for D in DS if D not in have])
    X = {(D, S): torch.load(f"{E.R}/geo/beam/{kind}_{D}_s{S}.pt", weights_only=False) for D in have for S in seeds}
    keys = X[(have[0], seeds[0])]["test"]
    beams = [k for k in keys if "/beam" in k]
    out = {"kind": kind, "seeds": seeds, "datasets": have}
    for sp in ("test", "valid"):
        r = {(D, S): {k: v.numpy() for k, v in X[(D, S)][sp].items()} for D in have for S in seeds}
        groups = {D: (D,) for D in have} | ({"pooled": DS} if have == DS else {})
        o = out[sp] = {}
        for g, gd in groups.items():
            cat = lambda f: np.concatenate([np.mean([f(r[(D, S)]) for S in seeds], 0) for D in gd])   # per-user mean over seeds
            y = o[g] = {"users": int(sum(len(r[(D, seeds[0])]["exact50"]) for D in gd)), "metrics": {}, "beam": {}}
            for k in [k for k in keys if "pruned" not in k]:
                y["metrics"][k] = [float(cat(lambda q: E.hr(q[k])).mean()), float(cat(lambda q: E.ndcg(q[k])).mean())]
            for b in beams:
                p, z = b.replace("beam", "pruned"), {}
                y["beam"][b] = z
                for m, f in (("hr10", E.hr), ("ndcg10", E.ndcg)):
                    z[m] = E.strat_boot({D: np.mean([f(r[(D, S)]["exact50"]) - f(r[(D, S)][b]) for S in seeds], 0) for D in gd}, np.random.default_rng(0))
                lost = lambda q: (q["exact50"] < 10) & (q[b] >= 10)
                z["lost"] = float(cat(lost).mean())
                z["lost_pruned_at"] = {s: float(cat(lambda q: lost(q) & (q[p] == j)).mean()) for j, s in enumerate(STEPS[b.split("/")[0]])}
                z["lost_survived_ranked_lower"] = float(cat(lambda q: lost(q) & (q[p] == 5)).mean())
                z["gained"] = float(cat(lambda q: (q["exact50"] >= 10) & (q[b] < 10)).mean())
                assert abs(z["lost"] - z["gained"] - z["hr10"]["diff"]) < 1e-9, (sp, g, b)
                assert abs(sum(z["lost_pruned_at"].values()) + z["lost_survived_ranked_lower"] - z["lost"]) < 1e-9, (sp, g, b)
            print(f"== {sp} {g} ({y['users']} users): " + "  ".join(f"{k} {v[0]:.4f}/{v[1]:.4f}" for k, v in y["metrics"].items()))
            for b, z in y["beam"].items():
                print(f"   exact50 - {b:19s} HR@10 {E.fmt(z['hr10'])}  NDCG@10 {E.fmt(z['ndcg10'])} | lost {100*z['lost']:.3f}% ("
                      + ", ".join(f"{s} {100*v:.3f}" for s, v in z["lost_pruned_at"].items())
                      + f"; ranked lower {100*z['lost_survived_ranked_lower']:.3f}) gained {100*z['gained']:.3f}%")
    json.dump(out, open(f"{E.R}/geo/beam/report_{kind}_s{'-'.join(map(str, seeds))}.json", "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
