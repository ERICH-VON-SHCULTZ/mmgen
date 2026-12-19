"""Round 26 T3: FP16 vs FP32 equality from the saved lists of the timing runs (same users, same order).
python r26_fp_equal.py <timing dir, e.g. mmgen_runs/timing/r26> [dataset ...]"""
import glob, json, os, sys
import torch
root, ds = sys.argv[1], sys.argv[2:] or ["Arts", "Instruments", "Games"]
out = {}
for d in ds:
    for a in sorted(glob.glob(f"{root}/{d}/lists/*_fp32.pt")):
        b = a.replace("_fp32.pt", "_fp16.pt")
        if not os.path.exists(b):
            continue
        x, y = torch.load(a, weights_only=False), torch.load(b, weights_only=False)
        assert x["order"] == y["order"] and x["targets"] == y["targets"], a
        n = len(x["order"])
        p = list(zip(x["top10"], y["top10"]))
        hr = lambda z: sum(t in l for t, l in zip(z["targets"], z["top10"])) / n
        r = {"users": n, "overlap_top10": sum(len(set(u) & set(v)) / len(u) for u, v in p) / n,
             "same_set": sum(set(u) == set(v) for u, v in p) / n, "same_list": sum(list(u) == list(v) for u, v in p) / n,
             "hr10_fp32": hr(x), "hr10_fp16": hr(y),
             "hits_gained": sum(t in v and t not in u for t, (u, v) in zip(x["targets"], p)),
             "hits_lost": sum(t in u and t not in v for t, (u, v) in zip(x["targets"], p))}
        out[f"{d}/{os.path.basename(a)[:-8]}"] = r
        print(d, os.path.basename(a)[:-8], {k: round(v, 5) for k, v in r.items()}, flush=True)
json.dump(out, open(f"{root}/fp_equal.json", "w"), indent=1)
