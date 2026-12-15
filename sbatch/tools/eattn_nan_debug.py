# §25.10 E-attn NaN localisation (docs/MFD_REPORT.md): replays main_eattn.py's exact deterministic run (seed 2023, same args) and,
# from epoch START on, checks after every step: non-finite forward outputs per module (hooks), the loss parts, gradient norms per
# top-level module, parameter finiteness, LayerNorm input std and MHA output scale. Stops at the first non-finite value and writes
# <out>/nan_debug.json. Run from a frozen cross_index copy (cwd) with main_eattn's arguments + --debug_start / --debug_out.
import json
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.argv, extra = [a for a in sys.argv if not a.startswith("--debug_")], [a for a in sys.argv if a.startswith("--debug_")]
opt = dict(a[2:].split("=", 1) for a in extra)
START, OUT = int(opt.get("debug_start", 55)), opt["debug_out"]

import main_eattn as ME  # noqa: E402
from datasets import EmbDataset  # noqa: E402
from trainer import Trainer  # noqa: E402

seed = 2023
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
args = ME.parse_args()
data = EmbDataset(args.data_path)
model = ME.build(args, data.dim)
loader = DataLoader(data, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=True, pin_memory=True)
tr = Trainer(args, model)
m = tr.model
state = {"epoch": -1, "step": 0, "bad_fwd": [], "ln_in_std": {}}


def hook(name):
    def f(mod, inp, out):
        if state["epoch"] < START:
            return
        o = out[0] if isinstance(out, tuple) else out
        if isinstance(o, torch.Tensor) and not torch.isfinite(o).all():
            state["bad_fwd"].append(name)
        if isinstance(mod, torch.nn.LayerNorm):
            s = inp[0].detach().float().std(dim=-1)
            state["ln_in_std"][name] = [float(s.min()), float(s.median()), float(s.max())]
    return f


for n, mod in m.named_modules():
    if n:
        mod.register_forward_hook(hook(n))
log = []
top = ["text_encoder", "image_encoder", "t2i", "i2t", "ln_t", "ln_i", "ln_f", "fuse", "rq", "decoder"]


def gnorms():
    r = {}
    for k in top:
        g = [p.grad.detach().float().norm() for p in getattr(m, k).parameters() if p.grad is not None]
        r[k] = float(torch.stack(g).norm()) if g else 0.0
    return r


def done(reason, extra):
    res = {"reason": reason, "epoch": state["epoch"], "step": state["step"], "bad_forward_modules": state["bad_fwd"][:20],
           "last_steps": log[-12:], **extra}
    json.dump(res, open(f"{OUT}/nan_debug.json", "w"), indent=1)
    print("[nan_debug]", json.dumps(res)[:4000])
    raise SystemExit(0)


for ep in range(args.epochs):
    state["epoch"] = ep
    m.train()
    for x in loader:
        x = x.to(tr.device)
        state["bad_fwd"] = []
        tr.optimizer.zero_grad()
        z_t, z_i = m.text_encoder(x[:, :m.text_dim]), m.image_encoder(x[:, m.text_dim:])
        out, rq_loss, _ = m(x)
        loss, rec = m.compute_loss(out, rq_loss, xs=x)
        rec_rec = {"loss": float(loss), "rec_t_i": list(m.last_rec), "rq": float(rq_loss),
                   "z_t_norm": float(z_t.norm(dim=-1).mean()), "z_i_norm": float(z_i.norm(dim=-1).mean()),
                   "z_t_std_min": float(z_t.std(dim=-1).min()), "z_i_std_min": float(z_i.std(dim=-1).min()),
                   "z_t_dead_frac": float((z_t.abs().amax(0) == 0).float().mean()),
                   "z_i_dead_frac": float((z_i.abs().amax(0) == 0).float().mean())}
        if ep >= START:
            rec_rec["ln_in_std"] = dict(state["ln_in_std"])
        if not np.isfinite(float(loss)):
            done("nonfinite loss (forward)", {"this_step": rec_rec})
        loss.backward()
        if ep >= START:
            rec_rec["grad_norm"] = gnorms()
            bad_g = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            if bad_g:
                done("nonfinite gradient", {"this_step": rec_rec, "bad_grad_params": bad_g[:30]})
        tr.optimizer.step()
        if ep >= START:
            bad_p = [n for n, p in m.named_parameters() if not torch.isfinite(p).all()]
            rec_rec["epoch"], rec_rec["step"] = ep, state["step"]
            log.append(rec_rec)
            if bad_p:
                done("nonfinite parameter after step", {"this_step": rec_rec, "bad_params": bad_p[:30]})
        state["step"] += 1
    if (ep + 1) % args.eval_step == 0:  # = Trainer.fit: validation after epochs 1, 3, ...; replay its validation pass (k-means/RNG state identical)
        tr._valid_epoch(loader)
    if ep >= START + 30:
        done("no nan within 30 epochs of START (replay diverged from the real run?)", {})
