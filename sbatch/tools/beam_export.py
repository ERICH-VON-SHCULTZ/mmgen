"""mmgen addition (Task Beam, docs/MFD_REPORT.md §29): per-user target ranks of the exact-vs-beam comparison -> docs/data/beam/<kind>_<D>_s<seed>.npz (compressed, for the repo),
plus the report json files. Read back and compared with the source. CPU, seconds. Keys "<split>|<name>"; see docs/data/beam/README.md."""
import glob
import os
import shutil

import numpy as np
import torch

import r22_e10_report as E

O = "/scratch/yw8866/mmgen/docs/data/beam"
os.makedirs(O, exist_ok=True)
for f in sorted(glob.glob(f"{E.R}/geo/beam/*_s4?.pt")):
    X, z = torch.load(f, weights_only=False), {}
    for sp in ("test", "valid"):
        for k, v in X[sp].items():
            v = v.numpy()
            assert np.abs(v.astype(np.float64)).max() < 2 ** 31 and (v == np.floor(v)).all(), (f, k, v.dtype)
            z[f"{sp}|{k}"] = v.astype(np.int8 if "pruned" in k else np.int32)
    g = f"{O}/{os.path.basename(f)[:-3]}.npz"
    np.savez_compressed(g, **z)
    y = np.load(g)
    assert all((y[f"{sp}|{k}"] == v.numpy()).all() for sp in ("test", "valid") for k, v in X[sp].items()), g
    print(os.path.basename(g), os.path.getsize(g) // 1024, "KB", {k: (str(v.dtype), v.shape, int(v.min()), int(v.max())) for k, v in z.items() if k.startswith("test")} if "s42" in g else "")
for f in glob.glob(f"{E.R}/geo/beam/report_*.json"):
    shutil.copy(f, O)
