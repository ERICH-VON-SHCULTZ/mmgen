# mmgen addition (docs/MFD_REPORT.md §25.10): E-attn tokenizer entry. = main_single.py (MQL4GRec index/main.py, the E / TIGER
# tokenizer) with ONE change: the model is models/eattn.EAttnRQVAE (cross-attention fusion of per-modality projections, two-head
# reconstruction) instead of RQVAE on the concatenation. Same arguments, defaults, seed, data (E-raw's concat file), Trainer, epochs,
# optimizer and checkpoint rule (best_collision_model.pth). Extra arguments: --text_dim (width of the text block in the concat file;
# required), --fusion_heads (4 = MD-RQ-VAE v1), --smoke_steps N (gate: N real optimizer steps through the Trainer's own optimizer, then
# checks and exit; writes <ckpt_dir>/smoke.json).
import argparse
import json
import logging
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.eattn import EAttnRQVAE
from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Index")
    # ---- identical to main_single.py ----
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--epochs', type=int, default=500, help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size')
    parser.add_argument('--num_workers', type=int, default=4, )
    parser.add_argument('--eval_step', type=int, default=1, help='eval step')
    parser.add_argument('--learner', type=str, default="AdamW", help='optimizer')
    parser.add_argument("--data_path", type=str, default="", help="Input data path.")
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='l2 regularization weight')
    parser.add_argument("--dropout_prob", type=float, default=0.0, help="dropout ratio")
    parser.add_argument("--bn", type=bool, default=False, help="use bn or not")
    parser.add_argument("--loss_type", type=str, default="mse", help="loss_type")
    parser.add_argument("--kmeans_init", type=bool, default=True, help="use kmeans_init or not")
    parser.add_argument("--kmeans_iters", type=int, default=100, help="max kmeans iters")
    parser.add_argument('--sk_epsilons', type=float, nargs='+', default=[0.0, 0.0, 0.0], help="sinkhorn epsilons")
    parser.add_argument("--sk_iters", type=int, default=50, help="max sinkhorn iters")
    parser.add_argument("--device", type=str, default="cuda:0", help="gpu or cpu")
    parser.add_argument('--num_emb_list', type=int, nargs='+', default=[256, 256, 256], help='emb num of every vq')
    parser.add_argument('--e_dim', type=int, default=32, help='vq codebook embedding size')
    parser.add_argument('--quant_loss_weight', type=float, default=1.0, help='vq quantion loss weight')
    parser.add_argument('--layers', type=int, nargs='+', default=[2048, 1024, 512, 256, 128, 64], help='hidden sizes of every layer')
    parser.add_argument("--ckpt_dir", type=str, default="./log", help="output directory for model")
    # ---- E-attn ----
    parser.add_argument("--text_dim", type=int, required=True, help="width of the text block of the concat input")
    parser.add_argument("--fusion_heads", type=int, default=4)
    parser.add_argument("--smoke_steps", type=int, default=0)
    parser.add_argument("--pre_ln", type=int, default=1, help="LayerNorm on each projection before the fusion (models/eattn.py)")
    return parser.parse_args()


def build(args, in_dim):
    return EAttnRQVAE(text_dim=args.text_dim, in_dim=in_dim, num_emb_list=args.num_emb_list, e_dim=args.e_dim, layers=args.layers,
                      dropout_prob=args.dropout_prob, bn=args.bn, loss_type=args.loss_type, quant_loss_weight=args.quant_loss_weight,
                      kmeans_init=args.kmeans_init, kmeans_iters=args.kmeans_iters, sk_epsilons=args.sk_epsilons, sk_iters=args.sk_iters,
                      heads=args.fusion_heads, pre_ln=getattr(args, "pre_ln", 0))   # checkpoints without the arg = v0 (no pre-norm)


def smoke(args, trainer, data, loader):
    """N real steps (the loop body of Trainer._train_epoch, its optimizer), then checks."""
    from models.mdrqvae import MDRQVAE
    m, res, losses, recs = trainer.model, {"steps": args.smoke_steps}, [], []
    m.train()
    it = iter(loader)
    for _ in range(args.smoke_steps):
        x = next(it, None)
        if x is None:                               # small catalogs (Instruments: 4 batches of 2048) -> next epoch, as fit() would
            it = iter(loader); x = next(it)
        x = x.to(trainer.device)
        trainer.optimizer.zero_grad()
        out, rq_loss, _ = m(x)
        loss, _ = m.compute_loss(out, rq_loss, xs=x)
        trainer._check_nan(loss)
        loss.backward()
        trainer.optimizer.step()
        losses.append(float(loss)); recs.append(m.last_rec)
    # fusion == MD-RQ-VAE v1's module (same weights -> same output)
    md = MDRQVAE(m.text_dim, m.image_dim, e_dim=args.e_dim, layers=args.layers, fusion="xattn").to(trainer.device).eval()
    for k in ("t2i", "i2t", "ln_t", "ln_i", "ln_f", "fuse"):
        getattr(md, k).load_state_dict(getattr(m, k).state_dict())
    m.eval()
    with torch.no_grad():
        z_t, z_i = torch.randn(64, args.e_dim, device=trainer.device), torch.randn(64, args.e_dim, device=trainer.device)
        fdiff = float((m.fuse_latents(z_t, z_i) - md.fuse_latents(z_t, z_i)).abs().max())
        mod_params = {k: sum(p.numel() for p in getattr(m, k).parameters()) for k in ("text_encoder", "image_encoder", "t2i", "i2t",
                                                                                         "ln_t", "ln_i", "ln_f", "fuse", "rq", "decoder")
                       + (("ln_zt", "ln_zi") if m.pre_ln else ())}
        md_fusion = sum(p.numel() for k in ("t2i", "i2t", "ln_t", "ln_i", "ln_f", "fuse") for p in getattr(md, k).parameters())
    # the Trainer's own validation (collision rate over the whole catalog) and checkpoint save -> reload -> same codes
    maxv, minv, coll = trainer._valid_epoch(loader)
    trainer._save_checkpoint(0, collision_rate=coll, ckpt_file="smoke.pth")
    ck = torch.load(os.path.join(args.ckpt_dir, "smoke.pth"), map_location="cpu", weights_only=False)
    m2 = build(ck["args"], data.dim); m2.load_state_dict(ck["state_dict"]); m2 = m2.to(trainer.device).eval()
    xs = torch.from_numpy(data.embeddings[:2048]).float().to(trainer.device)
    same = bool((m.get_indices(xs)[0] == m2.get_indices(xs)[0]).all())
    vq_init = all(vq.initted for vq in m.rq.vq_layers)
    res.update(losses=losses, rec_text_image=recs, fusion_max_abs_diff_vs_mdrqvae=fdiff, module_params=mod_params,
               mdrqvae_v1_fusion_params=md_fusion, total_params=sum(p.numel() for p in m.parameters()), collision_rate=coll,
               reload_same_codes=same, kmeans_initted=vq_init, in_dim=data.dim, text_dim=m.text_dim, image_dim=m.image_dim,
               args={k: v for k, v in vars(args).items()})
    res["ok"] = bool(np.isfinite(losses).all() and all(np.isfinite(r).all() and min(r) > 0 for r in recs) and fdiff < 1e-6
                     and mod_params["t2i"] + mod_params["i2t"] + mod_params["ln_t"] + mod_params["ln_i"] + mod_params["ln_f"]
                     + mod_params["fuse"] == md_fusion and same and vq_init and 0 <= coll < 1)
    json.dump(res, open(os.path.join(args.ckpt_dir, "smoke.json"), "w"), indent=1, default=str)
    print("[eattn] smoke", json.dumps(res, default=str))
    return res["ok"]


if __name__ == '__main__':
    seed = 2023                                     # = main_single.py
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args = parse_args()
    print(args)
    logging.basicConfig(level=logging.DEBUG)

    data = EmbDataset(args.data_path)
    assert 0 < args.text_dim < data.dim, (args.text_dim, data.dim)
    model = build(args, data.dim)
    print(model)
    data_loader = DataLoader(data, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    trainer = Trainer(args, model)
    if args.smoke_steps:
        raise SystemExit(0 if smoke(args, trainer, data, data_loader) else 1)
    best_loss, best_collision_rate = trainer.fit(data_loader)
    print("Best Loss", best_loss)
    print("Best Collision Rate", best_collision_rate)
