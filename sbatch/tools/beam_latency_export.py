"""mmgen addition (Task Beam part C, docs/MFD_REPORT.md §29.4): target ranks of the timed users -> docs/data/beam/latency_<D>_s42.npz, and the latency report. Target = last item of
<D>.inter.json. Checks: HR@10 of every run equals the one the timing job wrote; FP32 ranks are compared with the saved ranks of beam_mfd.py (docs/data/beam/mfd_<D>_s42.npz). CPU, seconds."""
import json
import shutil

import numpy as np
import torch

R, O = "/scratch/yw8866/mmgen_runs", "/scratch/yw8866/mmgen/docs/data/beam"
J = json.load(open(f"{R}/timing/r29_beam/latency.json"))["data"]
L = torch.load(f"{R}/timing/r29_beam/latency_lists.pt", weights_only=False)
for D in ("Arts", "Instruments", "Games"):
    tgt = [int(v[-1]) for v in json.load(open(f"{R}/data/{D}/{D}.inter.json")).values()]
    sim, z = np.load(f"{O}/mfd_{D}_s42.npz"), {}
    assert len(tgt) == len(sim["test|exact50"])
    for k, run in J[D]["runs"].items():
        x = L[f"{D}/{k}"]
        o = np.array(x["order"], dtype=np.int32)
        r = np.array([t.index(tgt[u]) if tgt[u] in t else 1000000 for u, t in zip(x["order"], x["top10"])], dtype=np.int32)
        assert abs((r < 10).mean() - run["hr10"]) < 1e-9, (D, k)
        dt, bs, m = k.split("/")
        assert (z.setdefault(f"{bs}|users", o) == o).all()
        z[f"{dt}|{bs}|{m}"] = r
        ref = {"exact50": "test|exact50", "beam20": "test|text_first/beam20", "beam50": "test|text_first/beam50"}.get(m)
        if ref:
            s = sim[ref][o]; s = np.where(s < 10, s, 1000000)
            print(D, k, "users", len(o), "rank differs from the simulation:", int((s != r).sum()), "| hit differs:", int(((s < 10) != (r < 10)).sum()))
    np.savez_compressed(f"{O}/latency_{D}_s42.npz", **z)
shutil.copy(f"{R}/timing/r29_beam/report.json", f"{O}/report_latency_s42.json")
print("ok")
