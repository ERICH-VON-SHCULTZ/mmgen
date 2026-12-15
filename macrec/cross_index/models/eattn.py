"""mmgen addition (docs/MFD_REPORT.md §25.10): E-attn = early-fusion TIGER tokenizer (baseline E) with MD-RQ-VAE's learned
cross-attention fusion in place of concatenation.

E (E-raw, sbatch/baselines/tokenizers.sh) = MQL4GRec's single-modality RQVAE (models/rqvae.py) on concat(text, image):
    encoder MLP [4864, 2048, 1024, 512, 256, 128, 64, 32] -> RQ 3 x 256 (k-means init, no Sinkhorn) -> decoder MLP [32, ..., 2048, 4864].
E-attn changes ONLY the fusion:
  * per-modality projections = E's encoder MLP sizes applied to each modality ([d_m, 2048, ..., 64, 32]). E's first encoder layer on the
    concatenation is itself W_t x_t + W_i x_i, i.e. two per-modality projections that are then SUMMED; E-attn keeps the projections
    but replaces "sum" (and the shared upper layers) by learned fusion at the latent, where MD-RQ-VAE v1 applies it;
  * fusion = MD-RQ-VAE v1's module verbatim (`MDRQVAE.fuse_latents`, fusion="xattn": the two 32-d latents as two tokens, text->image and
    image->text nn.MultiheadAttention(32, 4 heads) with residual + LayerNorm, Linear(64 -> 32) + LayerNorm). The fused 32-d vector is
    the input of the residual quantizer (E's RQ, unchanged);
  * reconstruction (the one unavoidable addition): two heads, text and image, each with its own MSE, equal weights, from the quantized
    latent. The decoder is E's decoder unchanged ([32, ..., 2048, 4096 + 768]); its last Linear is split into the text rows (head 1)
    and the image rows (head 2). E's single MSE over the 4864-d concat weights the two modalities by their widths (4096 : 768);
    E-attn uses mse_text + mse_image.
No InfoNCE, no shared / modality-specific split. Interface = RQVAE's (forward -> (out, rq_loss, indices), compute_loss, get_indices),
so MQL4GRec's Trainer and generate_indices_tiger.py run unchanged. The input x is E-raw's own file (concat of raw LLaMA + CLIP).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLPLayers
from .rq import ResidualVectorQuantizer


class EAttnRQVAE(nn.Module):
    def __init__(self, text_dim, in_dim, num_emb_list=None, e_dim=32, layers=None, dropout_prob=0.0, bn=False, loss_type="mse",
                 quant_loss_weight=1.0, kmeans_init=False, kmeans_iters=100, sk_epsilons=None, sk_iters=100, use_linear=0, heads=4, pre_ln=0):
        super().__init__()
        assert loss_type == "mse", loss_type
        self.text_dim, self.image_dim, self.in_dim = text_dim, in_dim - text_dim, in_dim
        self.num_emb_list, self.e_dim, self.layers = num_emb_list, e_dim, layers
        self.quant_loss_weight, self.loss_type = quant_loss_weight, loss_type
        # per-modality projections (E's encoder sizes)
        self.text_encoder = MLPLayers(layers=[self.text_dim] + layers + [e_dim], dropout=dropout_prob, bn=bn)
        self.image_encoder = MLPLayers(layers=[self.image_dim] + layers + [e_dim], dropout=dropout_prob, bn=bn)
        # pre-norm of the projections (2026-12-15, pre_ln=1): without MD-RQ-VAE's text / image branches and InfoNCE, every path from
        # z_t / z_i to the loss is LayerNorm'd (scale-invariant), so their norm drifts (Instruments: 4.6k -> 24k over epochs 60-62)
        # until the attention logits overflow and the gradients go inf (NaN at epoch 63, tools/eattn_nan_debug.py). LayerNorm on each
        # projection bounds the fusion input; the fusion module itself stays v1's. pre_ln=0 = the first (v0) runs.
        self.pre_ln = int(pre_ln)
        if self.pre_ln:
            self.ln_zt, self.ln_zi = nn.LayerNorm(e_dim), nn.LayerNorm(e_dim)
        # MD-RQ-VAE v1 cross-attention fusion (models/mdrqvae.py, fusion="xattn"), same attribute names and sizes
        self.t2i = nn.MultiheadAttention(e_dim, heads, batch_first=True)
        self.i2t = nn.MultiheadAttention(e_dim, heads, batch_first=True)
        self.ln_t, self.ln_i, self.ln_f = nn.LayerNorm(e_dim), nn.LayerNorm(e_dim), nn.LayerNorm(e_dim)
        self.fuse = nn.Linear(2 * e_dim, e_dim)
        # E's quantizer and decoder, unchanged
        self.rq = ResidualVectorQuantizer(num_emb_list, e_dim, kmeans_init=kmeans_init, kmeans_iters=kmeans_iters,
                                          sk_epsilons=sk_epsilons, sk_iters=sk_iters, use_linear=use_linear)
        self.decoder = MLPLayers(layers=[e_dim] + layers[::-1] + [in_dim], dropout=dropout_prob, bn=bn)

    def fuse_latents(self, z_t, z_i):                     # = MDRQVAE.fuse_latents (fusion="xattn"), verbatim
        t, i = z_t.unsqueeze(1), z_i.unsqueeze(1)
        a_t = self.ln_t(t + self.t2i(t, i, i, need_weights=False)[0]).squeeze(1)
        a_i = self.ln_i(i + self.i2t(i, t, t, need_weights=False)[0]).squeeze(1)
        return self.ln_f(self.fuse(torch.cat([a_t, a_i], dim=-1)))

    def encode(self, x):
        z_t, z_i = self.text_encoder(x[:, :self.text_dim]), self.image_encoder(x[:, self.text_dim:])
        if self.pre_ln:
            z_t, z_i = self.ln_zt(z_t), self.ln_zi(z_i)
        return self.fuse_latents(z_t, z_i)

    def forward(self, x, use_sk=True):
        x_q, rq_loss, indices, distances = self.rq(self.encode(x), use_sk=use_sk)
        return self.decoder(x_q), rq_loss, indices         # out = [text head ; image head]

    @torch.no_grad()
    def get_indices(self, xs, use_sk=False):
        _, _, indices, distances = self.rq(self.encode(xs), use_sk=use_sk)
        return indices, distances

    def compute_loss(self, out, quant_loss, xs=None):
        d = self.text_dim
        rec_t = F.mse_loss(out[:, :d], xs[:, :d], reduction="mean")
        rec_i = F.mse_loss(out[:, d:], xs[:, d:], reduction="mean")
        loss_recon = rec_t + rec_i
        self.last_rec = (float(rec_t), float(rec_i))
        return loss_recon + self.quant_loss_weight * quant_loss, loss_recon
