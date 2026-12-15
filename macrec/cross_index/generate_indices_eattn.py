"""mmgen addition (§25.10): E-attn SIDs = generate_indices_tiger.py UNCHANGED (argmin codes at the 3 levels + TIGER's appended
collision index, no reassignment; E / TIGER's rule) with the E-attn model in place of RQVAE. Same command-line arguments.
Usage: python generate_indices_eattn.py --ckpt_path <dir>/best_collision_model.pth --content text --output_file ... --stats_file ..."""
import sys

import torch

import generate_indices_tiger as G
from models.eattn import EAttnRQVAE

ck_path = sys.argv[sys.argv.index("--ckpt_path") + 1]
a = torch.load(ck_path, map_location="cpu", weights_only=False)["args"]
G.RQVAE = lambda **kw: EAttnRQVAE(text_dim=a.text_dim, heads=a.fusion_heads, pre_ln=getattr(a, "pre_ln", 0), **kw)
G.main()
