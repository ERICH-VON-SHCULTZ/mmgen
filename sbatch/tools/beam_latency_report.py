"""mmgen addition (Task Beam part C, docs/MFD_REPORT.md §29): table of timing/r29_beam/latency.json. Per dataset and pooled (all timed users of the three
datasets), FP32 / FP16, batch 1 / 64: end-to-end ms/user (mean of 3 passes, spread = max - min), forward passes alone, and beam minus exact with a
paired bootstrap 95% CI (2,000 resamples of batches within dataset, rng seed 0; per-batch times averaged over the passes, weighted by batch size). The CI covers
the variation over users on this one GPU, not over nodes. -> timing/r29_beam/report.json"""
import json

import numpy as np

import os
R = os.environ.get("LAT_OUT", "/scratch/yw8866/mmgen_runs/timing/r29_beam")  # one GPU type per folder
DS = ("Arts", "Instruments", "Games")
PAIRS = (("beam20", "exact20"), ("beam20", "exact50"), ("beam50", "exact50"))


def boot(parts, n=2000):
    """parts: per dataset (difference in ms per batch, batch sizes) -> ms/user difference and its 95% CI"""
    rng = np.random.default_rng(0)
    U = sum(w.sum() for _, w in parts)
    s = sum(x[rng.integers(len(x), size=(n, len(x)))].sum(1) for x, _ in parts) / U
    return [float(sum(x.sum() for x, _ in parts) / U), *np.percentile(s, [2.5, 97.5]).tolist()]


def main():
    J = json.load(open(f"{R}/latency.json"))
    assert set(J["data"]) == set(DS)
    out = {"env": J["env"], "steps": J["steps"], "rows": {}}
    print("GPU", J["env"]["nvidia_smi"], "| sequential decoder steps", J["steps"])
    for dt in ("fp32", "fp16"):
        for bs in (1, 64):
            for g, gd in [(D, (D,)) for D in DS] + [("pooled", DS)]:
                x = {m: [J["data"][D]["runs"][f"{dt}/b{bs}/{m}"] for D in gd] for m in ("exact20", "beam20", "exact50", "beam50")}
                U = sum(r["users"] for r in x["beam20"])
                q = out["rows"][f"{g}/{dt}/b{bs}"] = {"users": U}
                for m, rs in x.items():
                    q[m] = {k: (np.sum([np.array(r[k]) * r["users"] for r in rs], 0) / U).tolist() for k in ("e2e_ms", "forward_ms")}
                    q[m]["hr10"] = sum(r["hr10"] * r["users"] for r in rs) / U
                print(f"== {g} {dt} batch {bs} ({U} users) e2e / forwards ms per user: " + "  ".join(
                    f"{m} {np.mean(q[m]['e2e_ms']):.3f} (range {np.ptp(q[m]['e2e_ms']):.3f}) / {np.mean(q[m]['forward_ms']):.3f}" for m in x))
                for a, b in PAIRS:
                    for k, key in (("e2e", "e2e_batch_ms_mean"), ("forward", "forward_batch_ms_mean")):
                        parts = []
                        for r, s in zip(x[a], x[b]):
                            w = np.full(r["batches"], bs); w[-1] = r["users"] - bs * (r["batches"] - 1)
                            parts.append((np.array(r[key]) - np.array(s[key]), w))
                        c = q[f"{a}-{b}/{k}"] = boot(parts)
                        ratio = np.mean(q[a][f"{k}_ms"]) / np.mean(q[b][f"{k}_ms"])
                        print(f"   {a} - {b} {k:7s} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] ms/user  ratio {ratio:.2f}")
    out["lists_vs_simulation"] = {D: J["data"][D]["lists_vs_simulation"] for D in DS}
    for D in DS:
        for k, c in out["lists_vs_simulation"][D].items():
            print("lists", D, k, json.dumps(c))
    json.dump(out, open(f"{R}/report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
