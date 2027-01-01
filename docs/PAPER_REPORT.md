# MD-MFD: paper-aligned report (main line only)

Curated view of the main line for the KDD paper, under the names the paper will use. The full lab log is
`docs/MFD_REPORT.md` (§1–§25); baselines `docs/BASELINE_REPORT.md`; tokenizer `docs/MDRQVAE_REPORT.md` / `docs/MDRQVAE.md`.
Every table ends with "src:" (source section) and its seed count. Internal codes appear only in §10.
Status as of 2027-01-01. **pending results** = trained or queued, not yet evaluated (job IDs given).

Notation: an item's semantic ID is [*s* | *t₁ t₂* | *v₁ v₂*]: one shared code *s*, two text codes, two image codes (256 codes per
level). *K* = number of shared codes kept at inference. "Pooled" = Arts + Instruments + Games (81,542 test users).

---

## 0. Master table

Test HR@10 / NDCG@10. Seeds 42/43/44 = 3-seed mean; "s42" = seed 42 only. Δ vs MQL4GRec = pooled paired test HR@10
difference [95% CI] (§1.3), over the same seeds as the row.

| experiment | group | seeds | Arts | Instruments | Games | Δ HR@10 vs MQL4GRec, pooled | status | src |
|---|---|---|---|---|---|---|---|---|
| **MD-MFD** | main | 3 | **0.1329 / 0.0970** | **0.1359 / 0.1048** | **0.1067 / 0.0562** | **+0.0060 [+0.0048, +0.0072]** | done | MFD §25.8 |
| MQL4GRec | baseline | 3 | 0.1262 / 0.0898 | 0.1310 / 0.1006 | 0.1007 / 0.0537 | — | done | MFD §25.8 |
| MACRec | baseline | 3 | 0.1255 / 0.0893 | 0.1310 / 0.1011 | 0.1020 / 0.0539 | (MD-MFD − MACRec +0.0055 [+0.0043, +0.0067]) | done | MFD §25.8 |
| TIGER (text) | baseline | 3 | 0.0986 / 0.0661 | 0.1154 / 0.0876 | 0.0885 / 0.0471 | — | done | MFD §25.8 |
| TIGER (image) | baseline | 3 | 0.0957 / 0.0657 | 0.1139 / 0.0883 | 0.0782 / 0.0415 | — | done | MFD §25.8 |
| BERT4Rec, SASRec, FDSA, S3-Rec, MISSRec, P5-CID, VIP5 (reported in MACRec, not reproduced) | baseline (reported) | as reported | §4.4 | §4.4 | §4.4 | — (no per-user ranks) | done (copied; † in §4.1; MISSRec provenance §4.4) | BASELINE §13 (MACRec arXiv:2511.15122v2, Table 2) |
| SynGR (target domain only, official code) | baseline | s42 | paper setting 0.1153 / 0.0818 (code setting 0.0887 / 0.0575) | paper setting 0.1247 / 0.0977 (code setting 0.1111 / 0.0878) | paper setting 0.0782 / 0.0424 (code setting 0.0636 / 0.0338) | — | closed 2026-12-26: s42, SynGR's own checkpoint rule (lowest validation loss; the primary number, our validation HR@10 rule on every 4th epoch from 40 is a cross-check), below MD-MFD, MQL4GRec and MACRec with every CI excluding 0 (MFD §26.2); SynGR ablation, transformers 4.45.0 instead of 4.47.0: Arts 0.1177 / 0.0856, Instruments 0.1263 / 0.0991, synergy weight 0: Arts 0.1161 / 0.0829, Instruments 0.1269 / 0.0983; HR@10 not significantly different from the existing runs, below MD-MFD everywhere and below MQL4GRec (Instruments weight 0 borderline) (§4.5; MFD §26.6); seeds 43/44, fusion with MD-MFD and the remaining validation cross-checks: not run (closed 2026-12-26) | MFD §26 |
| MusicRec-style tokenizer (content only, our reimplementation) in MQL4GRec's recipe; MD-RQ-VAE plug-in on Games | appendix | s42 | MusicRec-style 0.1122 / 0.0796; plug-in 0.1172 / 0.0826 | MusicRec-style 0.1241 / 0.0965; plug-in 0.1246 / 0.0975 | MusicRec-style 0.0852 / 0.0459; plug-in 0.0932 / 0.0490 | per dataset in §9.x (all CIs < 0) | done | MFD §27 |
| TIGER (text), lr 1e-3 (side row) | baseline | 3 | 0.0961 / 0.0593 | 0.1120 / 0.0795 | 0.0629 / 0.0328 | — | done | MFD §25.8 |
| MQL4GRec + EMA (checkpoint by validation HR@10) | baseline control | s42 | 0.1284 / 0.0926 | 0.1307 / 0.1007 | 0.1012 / 0.0549 | +0.0004 [−0.0010, +0.0018] (vs MQL4GRec s42) | done | MFD §25.6 |
| MACRec + EMA (checkpoint by validation HR@10) | baseline control | s42 | 0.1282 / 0.0917 | 0.1326 / 0.1021 | 0.1007 / 0.0536 | −0.0004 [−0.0014, +0.0006] (vs MACRec s42) | done | MFD §25.6 |
| Ladder 1: MD-RQ-VAE + sequential decoding | ablation (ladder) | s42 | 0.1059 / 0.0739 | 0.1181 / 0.0932 | 0.0885 / 0.0468 | — | done | MDRQVAE_REPORT §5, §5.1 |
| Ladder 2: + MFD + multi-view history | ablation (ladder) | s42 | 0.1066 / 0.0729 | 0.1237 / 0.0959 | 0.0908 / 0.0478 | — | done (K = 100) | MFD §19.10, AGENTS §7 |
| Ladder 3: + codebook-initialized embeddings (= MD-MFD w/o item-level encoder, lr 5e-4) | ablation (ladder) | s42 | 0.1177 / 0.0833 | 0.1268 / 0.0981 | 0.0938 / 0.0488 | — | done | MFD §24.6.1 (`geo/r24_lrspec.json`) |
| Ladder 4: + item-level encoder (= MD-MFD w/o training recipe) | ablation (ladder) | 3 | 0.1233 / 0.0909 | 0.1294 / 0.1010 | 0.1004 / 0.0531 | — | done | MFD §25.8 |
| Ladder 5: + lr 2e-3 (= MD-MFD w/o EMA) | ablation (ladder) | 3 | 0.1289 / 0.0937 | 0.1325 / 0.1020 | 0.1023 / 0.0538 | +0.0019 [+0.0007, +0.0030] | done | MFD §24.7.5, §25.8 |
| Ladder 6: + EMA + checkpoint by validation HR@10 (= MD-MFD) | main | 3 | 0.1329 / 0.0970 | 0.1359 / 0.1048 | 0.1067 / 0.0562 | +0.0060 [+0.0048, +0.0072] | done | MFD §25.8 |
| MD-MFD w/o codebook-initialized embeddings (final recipe) | ablation (component) | s42 | 0.1188 / 0.0833 | 0.1141 / 0.0887 | 0.0782 / 0.0401 | — | done | MFD §25.7, §28.1 |
| MD-MFD w/o item-level encoder (final recipe) | ablation (component) | s42 | 0.1278 / 0.0898 | 0.1138 / 0.0864 | 0.1034 / 0.0542 | — | done | MFD §25.7, §28.1 |
| MD-MFD w/o multi-view history (final recipe) | ablation (component) | s42 | 0.1285 / 0.0948 | 0.1323 / 0.1033 | 0.1020 / 0.0544 | — | done | MFD §25.7, §28.1 |
| MD-RQ-VAE + sequential decoding (final recipe, lr 2e-3) | ablation (component) | s42 | 0.0746 / 0.0415 | 0.1089 / 0.0835 | 0.0474 / 0.0243 | — | done | MFD §25.7 |
| the three component ablations + sequential decoding at lr 5e-4 (+ EMA + HR checkpoint) | ablation (component) | s42 | — | — | — | — | done 2026-12-31 (all four rows, both lrs, 3 datasets). At the validation-picked lr, pooled HR@10 gap to MD-MFD: w/o codebook init +0.0079, w/o item-level encoder +0.0058, w/o multi-view history +0.0053, sequential decoding +0.0176, all CIs above 0 | MFD §25.7, §28.1 |
| exact scoring vs beam search (MD-MFD, 3 seeds; sequential decoder, s42) | ablation (search) | 3 / 1 | — | — | — | — | done 2026-12-31: MD-MFD exact − beam 20 pooled HR@10 +0.0033 [+0.0027, +0.0040], − beam 50 +0.0003 [+0.0001, +0.0004]; sequential decoder − beam 20 +0.0012 [+0.0008, +0.0017]; MD-MFD beam 20 − MQL4GRec +0.0027 [+0.0014, +0.0039], − MACRec +0.0021 [+0.0009, +0.0034] (HR@10 n.s. on Instruments vs both, Games vs MACRec); a real beam search on MD-MFD (one H200) costs the same as exact scoring at batch 1 (13.4 vs 13.8 ms/user) and is 8.6× faster at batch 64 (width 50, FP32) (§5.5, §7.6) | MFD §29 |
| lr specificity: MD-MFD w/o training recipe, lr 5e-4 → 2e-3 | ablation (lr) | s42 | 0.1227 → 0.1307 | 0.1291 → 0.1327 | 0.1009 → 0.1019 | gain pooled +0.0034 [+0.0018, +0.0050] | done | MFD §24.6.1 |
| lr specificity: w/o codebook-initialized embeddings, 5e-4 → 2e-3 | ablation (lr) | s42 | 0.1159 → 0.1176 | 0.1284 → 0.1131 | 0.0977 → 0.0703 | gain −0.0169 [−0.0186, −0.0153] | done | MFD §24.6.1 |
| lr specificity: w/o item-level encoder, 5e-4 → 2e-3 | ablation (lr) | s42 | 0.1177 → 0.0995 | 0.1268 → 0.1085 | 0.0938 → 0.0983 | gain −0.0065 [−0.0082, −0.0049] | done | MFD §24.6.1 |
| lr specificity: MD-RQ-VAE + sequential decoding, 5e-4 → 2e-3 | ablation (lr) | s42 | 0.1059 → 0.0785 | 0.1181 → 0.0979 | 0.0885 → 0.0501 | gain −0.0316 [−0.0332, −0.0299] | done | MFD §24.6.1 |
| checkpoint / averaging rules on MD-MFD w/o EMA (loss, raw-HR, avg5, EMA-loss, EMA-HR) | ablation (EMA) | s42 | §5.4 | §5.4 | §5.4 | §5.4 | done | MFD §25.2 |
| Early fusion (concat) | tokenizer-level | s42 | 0.0902 / 0.0565 | 0.1132 / 0.0870 | 0.0859 / 0.0448 | — | done | BASELINE §10 |
| Early fusion (normalized concat) | tokenizer-level | s42 | 0.0825 / 0.0520 | 0.1055 / 0.0822 | 0.0843 / 0.0454 | — | done | BASELINE §10 |
| Early fusion (cross-attention) | tokenizer-level | s42 | 0.0878 / 0.0575 | 0.1118 / 0.0867 | 0.0812 / 0.0432 | — | done; below TIGER (text) on pooled validation, so no seeds 43/44 | MFD §25.10.2 |
| MQL4GRec IDs, sequence-only training (text / image) | tokenizer-level | s42 | 0.0880 / 0.0603, 0.0921 / 0.0625 | 0.1036 / 0.0832, 0.1081 / 0.0853 | not run | — | done (Arts, Instruments) | BASELINE §11 |
| MD-MFD inference latency vs MQL4GRec (GPU-constrained) | efficiency | — | 7.3× (batch 1), 20.9× (batch 64) | 8.3×, 26.1× | 8.5×, 21.4× | — | done | MFD §23.4, §24.7.5 |
| latency FP32 + FP16, MD-MFD / MQL4GRec (GPU-constrained) / SynGR | efficiency | — | — | — | — | — | done on the H200 (main result); SynGR done on an A100: Arts, all three in one job, SynGR with the same GPU-side constraint as MQL4GRec (output-identical to its official inference): MD-MFD is 7.3× / 12.9× faster than SynGR at batch 1 / 64 in FP32, 7.6× / 19.1× in FP16, and the same vs MQL4GRec in that job (7.3× / 12.9×, 7.6× / 19.0×); Instruments done the same way: vs SynGR 7.5× / 15.4× (FP32), 7.7× / 22.5× (FP16), vs MQL4GRec the same; Games done the same way: vs SynGR 7.3× / 11.6× (FP32), 7.5× / 16.4× (FP16), vs MQL4GRec 7.2× / 11.6×, 7.4× / 16.2× (MFD §26.3; PAPER §7.5); Arts on the H200 done (MD-MFD 8.5× / 21.8× faster at batch 1 / 64 in FP32, 8.3× / 28.3× in FP16), Instruments on the H200 done (8.3× / 26.2×; 8.5× / 34.4×), Games on the H200 done (8.2× / 21.2×; 8.3× / 26.6×) | MFD §26.3 |
| granularity analysis of the first code | analysis | s42 | §8.1 | §8.1 | §8.1 | — | done on MD-MFD | MFD §28.3 |
| repeat- vs new-interest analysis | analysis | s42 | §8.2 | §8.2 | §8.2 | — | done on MD-MFD | MFD §25.2 data (`geo/r25_report.json`) |

---

## 1. Problem setup

### 1.1 Task and protocol
- Sequential recommendation with semantic IDs: given a user's history (≤ 20 most recent items), predict the next item.
- Leave-one-out split per user: train = all prefixes of items[:−2], validation target = items[−2], test target = items[−1].
- Full ranking over the whole catalog; metrics HR@1/5/10 and NDCG@5/10.
- Every selection (learning rate, checkpoint, inference setting) is made on validation only; test is evaluated once per selected
  configuration.
- Seeds 42 / 43 / 44 for the main table; single-seed (42) rows are marked.
- **Target-domain data only.** All our models and all reproduced baselines (TIGER, MQL4GRec, MACRec, SynGR) are trained on the target
  dataset alone: no cross-domain pre-training and no pre-trained recommendation checkpoint. Cross-domain pre-training is orthogonal to
  the method and is not studied here.

### 1.2 Datasets and features

| dataset | users | items | interactions |
|---|---|---|---|
| Arts | 22,171 | 9,416 | 174,079 |
| Instruments | 17,112 | 6,250 | 136,226 |
| Games | 42,259 | 13,839 | 373,514 |

Amazon 2018 as shipped by MACRec / MQL4GRec (statistics match exactly; repeat ratio 0). Text features: LLaMA-7B, mean-pooled title
+ description (4096-d). Image features: CLIP ViT-L/14 on the first valid high-resolution image (768-d). In Games, 25.1% of items share
an identical image file with another item (a generic banner). src: BASELINE §8.

### 1.3 Significance
- Paired bootstrap over the same test users, 95% percentile CI.
- Per dataset: resample that dataset's users.
- Pooled: stratified over the three datasets (each dataset's users resampled separately, the difference averaged over all users).
- Over seeds: the per-user difference is averaged over the 3 seeds first, then bootstrapped.
- src: MFD §25.2, §25.8 (`sbatch/tools/r25_main.py`, `r22_e10_report.strat_boot`).

---

## 2. Method

### 2.1 MD-RQ-VAE (tokenizer)

**Framing.** MD-RQ-VAE adopts the shared-specific decomposition used by recent multimodal tokenizers (MusicRec, AAAI 2026; Hi-SAM,
KDD 2026; MMQ, WSDM 2026); the decomposition itself is not claimed as new. Our specifics:
- one SID with a single shared code *s* followed by the text and image chains (not separate per-modality IDs);
- the shared latent comes from cross-attention fusion of the two modality latents;
- each modality branch quantizes [shared residual; modality latent];
- InfoNCE between the shared latent and each modality latent.

**Structure.** SID = [*s* | *t₁ t₂* | *v₁ v₂*] (1 + 2 + 2, length 5). 256 codes per level, 32-d codes.

**Architecture.**

| part | implementation |
|---|---|
| input | per modality, L2-normalized × √dim (also the reconstruction target) |
| encoders | per modality, MLP [2048, 1024, 512, 256, 128, 64] → 32 |
| fusion | cross-attention of the two latents as two tokens (text→image and image→text, 4 heads, residual + LayerNorm), Linear(64→32) + LayerNorm → *z_s* |
| shared quantizer | 1 level × 256 → *q_s* |
| modality branches | residual *r_s* = *z_s* − sg(*q_s*); text input = Linear([*r_s*; *z_t*]), image input = Linear([*r_s*; *z_v*]) |
| modality quantizers | residual VQ, 2 levels × 256 per chain |
| decoders | text from *q_s* + *q_t*, image from *q_s* + *q_v* (mirror MLPs) |
| codebooks | gradient-trained VQ, k-means initialization, β = 0.25; dead codes re-seeded every 10 epochs until epoch 400 |

**Loss.** MSE_text + MSE_image + VQ + 1.0 × (InfoNCE(*z_s*, *z_t*) + InfoNCE(*z_s*, *z_v*)), one-directional, learnable temperature.

**Training.** AdamW lr 1e-3, weight decay 1e-4, batch 2048, 500 epochs, whole catalog (no interactions). Checkpoint = final epoch
(no selection).

**Collisions.** Distance-based reassignment, no extra token:
- *s* never changes;
- in each full-SID collision group, the item closest to its own codes keeps its SID;
- every other item changes one code on the last level of the text or image chain, choosing the smallest increase in quantization
  distance among unused SIDs;
- deterministic.

**1+2+2 vs 1+3+3.** Under the sequential decoder (seed 42, test HR@10):
- Instruments 0.1181 vs 0.1161;
- Arts 0.1059 vs 0.1027;
- Games 0.0885 vs 0.0899.

1+2+2 is better on two of three datasets and needs one decoder step less per chain, so it is the official configuration. The SID sets
are frozen and locked; their hashes are in MFD §19.2.

**Key diagnostics** (official 1+2+2 sets):

| dataset | recon cos text / image (TIGER text / image) | codes used per level | collision before reassignment | CMI(*t₁*; *v₁* \| *s*) above permutation null, % of H(*t₁* \| *s*) (excl. shared images) |
|---|---|---|---|---|
| Arts | 0.968 / 0.914 (0.960 / 0.895) | 254–256 | 0.57% | 1.42% (0.72%) |
| Instruments | 0.960 / 0.915 (0.953 / 0.902) | 253–256 | 0.38% | 1.05% (0.68%) |
| Games | 0.956 / 0.918 (0.946 / 0.905) | 253–256 | 1.02% | 3.10% (1.82%) |

The two chains are close to conditionally independent given *s*, which is what MFD's factorization assumes.
src: MDRQVAE.md A1–A2; MDRQVAE_REPORT §2, §4, §5, §5.1, §7; tokenizer seed 42.

### 2.2 MFD (Modality-Factorized Decoding)

**Model.** T5 encoder–decoder: 4 + 4 layers, d_model 128, d_ff 1024, 6 heads, dropout 0.1; tied input/output embeddings over T5's
vocabulary plus the SID code tokens (8.9 M parameters on Arts).

**Decoder rows.** Two teacher-forced rows share the first step:
- text row: [start, *s*, ⟨T⟩, *t₁*] → [*s*, –, *t₁*, *t₂*];
- image row: [start, *s*, ⟨I⟩, *v₁*] → [–, –, *v₁*, *v₂*].

Given *s*, the text and image branches are conditionally independent; there is no *t* → *v* edge.

**Loss.** One cross-entropy over the five targets (*s* counted once), full-vocabulary softmax.

**Inference** (exact, no beam search):
1. Keep the top *K* = 50 shared codes by log P(*s*).
2. Score every catalog item whose *s* is among them:
   score = 1 · log P(*s*) + 0.5 · log P(*t₁ t₂* | *s*) + 0.5 · log P(*v₁ v₂* | *s*).
3. Ties are broken by item id.

This takes 3 sequential decoder steps:
- step 1: *s*;
- step 2: the first code of both branches for every kept *s*;
- step 3: the second code for every catalog prefix under the kept *s*.

*K* = 50 is the smallest *K* within 0.001 validation HR@10 of the best of {20, 50, 100}. The weights 1 / 0.5 / 0.5 were fixed from the
first validation sweep. src: MFD §19.3, §19.7, §24.7.2.

### 2.3 Item-level encoder
- One encoder position per history item, not one per code token.
- Each position is the sum of the embeddings of that item's codes in the current view (full: *s t₁ t₂ v₁ v₂*; text: *s t₁ t₂*;
  image: *s v₁ v₂*), plus a learned recency embedding (0 … 19 items back, zero-initialized).
- No view marker and no `</s>`.
- The encoder memory is 8.3–10.6 positions per user instead of 28–34 code tokens.
- src: MFD §19.3, §23.9.

### 2.4 Codebook-initialized embeddings
- Each SID code token's embedding is *P*_level · *c* + δ:
  - *c* is that code's vector in the MD-RQ-VAE codebook;
  - *P*_level is a learned projection per level, scaled at init to T5's mean embedding norm;
  - δ is a per-token offset, initialized to 0.
- The same table is the input embedding and the output head (tied).
- After training it is baked into a plain embedding table (logits unchanged, max difference < 1e-4).
- Reason: HF's resize gives every new code token the same initial row; codebook init gives them the tokenizer's geometry instead.
- src: MFD §19.3, §14.

### 2.5 Multi-view history augmentation
- Every (history, next item) training pair appears three times per epoch: full view, text view (*s t₁ t₂* per item) and image view
  (*s v₁ v₂*), shuffled independently.
- The target is always the full SID.
- Validation and test use the full view only.
- Pairs per epoch: Arts 107,566 / Instruments 84,890 / Games 246,737 (× 3 views).
- src: MFD §19.4.

### 2.6 Training recipe

| | value |
|---|---|
| batch | 256 × gradient accumulation 4 = 1,024, one GPU |
| optimizer | AdamW (β 0.9 / 0.999, ε 1e-8), fp32, weight decay 0.01 |
| learning rate | **2e-3**, cosine over a 400-epoch layout, warmup ratio 0.01 |
| dropout | 0.1 |
| EMA | **0.999** of all parameters (fp32 shadow, updated every optimizer step, decay min(0.999, (1+t)/(10+t))) |
| checkpoint | **EMA weights at the epoch with the best validation HR@10** (ties by NDCG@10), evaluated every 2 epochs with the exact inference of §2.7, patience 10 epochs |
| gradient clipping | max_grad_norm 1.0 |
| history | ≤ 20 items |

**Clipping and gradient accumulation (as implemented).** transformers 4.47 does not divide the loss by the accumulation steps. Each
update therefore back-propagates the sum of 4 micro-batch means, about 4× the averaged gradient. With max_grad_norm 1.0 the update is
clipped on 99.8–100% of steps (pre-clip median 1.3–1.7 at lr 2e-3). Every model and baseline trained at 256 × 4 in this repo shares
this behaviour. src: MFD §24.7.2, §25.0, AGENTS §6.

**Training length** (seed 42). Runs continue until every tracked rule has stopped: Arts 64, Instruments 52, Games 80 epochs. The
chosen EMA checkpoint is at epoch 54 / 40 / 70. Over the run this is about 20,200 / 12,900 / 57,800 optimizer steps (epochs ×
316 / 248 / 723 steps per epoch), i.e. 0.48–0.52× MQL4GRec's 39,960 / 26,622 / 111,750 at the same effective batch. src: MFD §25.2,
§19.4, §19.9.

### 2.7 Inference implementation (output-identical)
- **Prefix tree with a KV cache.** The decoder is evaluated as a prefix tree: one new token per node; the cross-attention keys and
  values are computed once per user.
- **Output projection.** It is computed only at the used depths, over the full vocabulary. A restriction to the level's codes is not
  ranking-exact and is not used.
- **Batching.** Depths 1+2 run in one call; both branches' depth 3 run in one call.
- **Check on the full test sets.** The same *s*, candidates and target ranks for every user; top-10 lists identical for 99.986–100% of
  users (the differing lists are fp32 ties ≤ 3.3e−6); HR@10 recomputed = reported.
- src: MFD §23.3, §23.2.

---

## 3. Baselines

| baseline | what it is | reproduction vs published (HR@10 / NDCG@10, 3 seeds) |
|---|---|---|
| TIGER (text) | RQ-VAE on text features (3 × 256 + collision index), T5 seq2seq, trie beam search (20 beams) | Instruments −5.5% / −7.8%, Arts −15.5% / −18.0%, Games +3.3% / +4.1% (our reading of the paper accepted) |
| TIGER (image) | the same on image features | no published target |
| MQL4GRec | text and image SIDs, multi-task T5 (5 tasks), two beam searches, merged | match: +1.4% / +0.9%, +0.6% / 0.0%, 0.0% / −0.2% |
| MACRec | cross-modal RQ-VAE tokenizers + multi-task T5 (paper setting), merged | Instruments −3.9% / −3.4% (match); Arts −5.6% / −6.3%, Games −5.4% / −4.5% (miss, reported as reproduced) |
| Early fusion (3 variants) | TIGER on a fused item feature (§6) | — |
| SynGR (ICML 2026) | MQL4GRec's framework (two SID lists, multi-task T5, beam search 20) + synergy objective; official code, target domain only (no pre-training), shipped and paper hyperparameters | not comparable (published numbers use 6-domain pre-training); our seed-42 results: §4.5 |

Our reproduced numbers are the reference everywhere. src: BASELINE §0–§2.

**Baselines we did not run** (BERT4Rec, SASRec, FDSA, S3-Rec, MISSRec, P5-CID, VIP5) are taken as reported in MACRec's paper (Table 2,
arXiv:2511.15122v2; our code is a fork of MACRec's codebase). TIGER, MQL4GRec and MACRec always use our own reproduced numbers, never
the reported ones. src: BASELINE §13.

**Methods not included.** MusicRec's reported numbers are not included: it uses a different information setting (collaborative
embeddings from a pre-trained SASRec inside the tokenizer). A content-only
MusicRec-style tokenizer (our reimplementation) is tested in the plug-in setting instead (§9.x, round 27). The same holds for RoFiGR (a MISSRec teacher). SynGR is included as a
reproduced baseline (round 26 T1).

**Learning-rate check** (Arts + Instruments, seed 42, selected on pooled validation HR@10):

| baseline | grid | selected |
|---|---|---|
| MQL4GRec | 3e-4, **5e-4 (own)**, 1e-3, 2e-3 | own 5e-4 (both neighbours lower) |
| MACRec | **1e-3 at 1,024 × 4 (own)**, 1e-3 at 256 × 4, 2e-3 | own |
| TIGER (text) | 5e-4 (own), 1e-3, 2e-3 | 1e-3 on Arts + Instruments; with Games included its own 5e-4 is better (pooled 3-dataset validation 0.1187 vs 0.1102; Games collapses at 1e-3), so the main table uses 5e-4 and lists 1e-3 as a side row |

No tuned run diverged; higher learning rates hurt MQL4GRec and MACRec a lot (MQL4GRec at 2e-3: −0.043 pooled test HR@10).
src: MFD §24.4, §24.5, §25.8; BASELINE §12.

**MQL4GRec + EMA (fairness control).**
- Setup: MQL4GRec's exact command plus our selection machinery — EMA 0.999, EMA snapshots every 4 epochs scored by merged validation
  HR@10, patience 10.
- Validation HR@10 moves (pooled +0.0017) but test does not:
  - test HR@10 vs MQL4GRec: +0.0004 [−0.0010, +0.0018], no dataset's CI excludes 0;
  - NDCG@10 +0.0012 [+0.0005, +0.0020].
- MD-MFD − (MQL4GRec + EMA): +0.0061 [+0.0044, +0.0079] HR@10 pooled; per dataset Arts +0.0059 / Instruments +0.0049 / Games
  +0.0067 (all CI > 0).
- The recipe gain is not a generic pipeline effect. The same holds for MACRec:

**MACRec + EMA (fairness control).** Same protocol on MACRec's exact command.

| test, seed 42 | Arts | Instruments | Games | pooled |
|---|---|---|---|---|
| MACRec (main-table run), HR@10 | 0.1277 | 0.1321 | 0.1019 | 0.1152 |
| MACRec + EMA (by validation HR@10), HR@10 | 0.1282 | 0.1326 | 0.1007 | 0.1149 |
| MACRec + EMA − MACRec, HR@10 | +0.0005 [−0.0012, +0.0023] | +0.0005 [−0.0016, +0.0026] | −0.0012 [−0.0028, +0.0003] | −0.0004 [−0.0014, +0.0006] |
| MACRec + EMA − MACRec, NDCG@10 | +0.0005 [−0.0003, +0.0013] | +0.0000 [−0.0010, +0.0010] | −0.0004 [−0.0011, +0.0003] | −0.0001 [−0.0005, +0.0004] |
| MD-MFD − (MACRec + EMA), HR@10 | +0.0061 [+0.0032, +0.0091] | +0.0029 [−0.0003, +0.0060] | +0.0072 [+0.0048, +0.0096] | +0.0060 [+0.0044, +0.0077] |
| MD-MFD − (MACRec + EMA), NDCG@10 | +0.0062 [+0.0044, +0.0079] | +0.0023 [+0.0005, +0.0042] | +0.0033 [+0.0019, +0.0045] | +0.0039 [+0.0029, +0.0048] |

- EMA gives MACRec no pooled test gain. MD-MFD leads MACRec + EMA pooled and on Arts and Games; on Instruments the HR@10 lead's CI includes 0, while its NDCG@10 CI excludes 0 (seed 42 only).
- src: MFD §25.6; seed 42.

---

## 4. Main results

### 4.1 Test, mean ± std over seeds 42 / 43 / 44 (generated: `sbatch/tools/paper_main_table.py` → `mmgen_runs/paper/main_table.md`)

| dataset | method | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|
| Arts | BERT4Rec† | 0.0289 | 0.0697 | 0.0922 | 0.0502 | 0.0575 |
|  | SASRec† | 0.0212 | 0.0951 | 0.1250 | 0.0610 | 0.0706 |
|  | FDSA† | 0.0380 | 0.0832 | 0.1190 | 0.0583 | 0.0695 |
|  | S3-Rec† | 0.0172 | 0.0739 | 0.1030 | 0.0511 | 0.0630 |
|  | MISSRec† | 0.0479 | <u>0.1021</u> | <u>0.1321</u> | 0.0699 | 0.0815 |
|  | P5-CID† | 0.0421 | 0.0713 | 0.0994 | 0.0607 | 0.0662 |
|  | VIP5† | 0.0474 | 0.0704 | 0.0959 | 0.0586 | 0.0635 |
|  | TIGER (text) | 0.0407 ± .0040 | 0.0763 ± .0056 | 0.0986 ± .0068 | 0.0589 ± .0049 | 0.0661 ± .0052 |
|  | TIGER (image) | 0.0425 ± .0026 | 0.0739 ± .0017 | 0.0957 ± .0015 | 0.0587 ± .0020 | 0.0657 ± .0019 |
|  | MACRec | 0.0621 ± .0015 | 0.0987 ± .0026 | 0.1255 ± .0027 | 0.0807 ± .0020 | 0.0893 ± .0021 |
|  | MQL4GRec | <u>0.0624 ± .0011</u> | 0.0996 ± .0011 | 0.1262 ± .0012 | <u>0.0813 ± .0011</u> | <u>0.0898 ± .0011</u> |
|  | MD-MFD | **0.0704 ± .0018*** | **0.1053 ± .0012*** | **0.1329 ± .0013*** | **0.0881 ± .0013*** | **0.0970 ± .0013*** |
| | rel. impr. vs best other row | +12.8% | +3.1% | +0.6% | +8.4% | +8.0% |
| Instruments | BERT4Rec† | 0.0450 | 0.0856 | 0.1081 | 0.0667 | 0.0739 |
|  | SASRec† | 0.0318 | 0.0946 | 0.1233 | 0.0654 | 0.0746 |
|  | FDSA† | 0.0530 | 0.0987 | 0.1249 | 0.0775 | 0.0859 |
|  | S3-Rec† | 0.0339 | 0.0937 | 0.1123 | 0.0693 | 0.0743 |
|  | MISSRec† | 0.0723 | <u>0.1089</u> | **0.1361** | 0.0797 | 0.0880 |
|  | P5-CID† | 0.0512 | 0.0839 | 0.1119 | 0.0678 | 0.0704 |
|  | VIP5† | 0.0737 | 0.0892 | 0.1071 | 0.0815 | 0.0872 |
|  | TIGER (text) | 0.0669 ± .0013 | 0.0940 ± .0011 | 0.1154 ± .0022 | 0.0807 ± .0012 | 0.0876 ± .0015 |
|  | TIGER (image) | 0.0696 ± .0006 | 0.0937 ± .0020 | 0.1139 ± .0019 | 0.0818 ± .0015 | 0.0883 ± .0014 |
|  | MACRec | 0.0785 ± .0012 | 0.1082 ± .0009 | 0.1310 ± .0009 | <u>0.0938 ± .0008</u> | <u>0.1011 ± .0009</u> |
|  | MQL4GRec | <u>0.0787 ± .0006</u> | 0.1069 ± .0005 | 0.1310 ± .0012 | 0.0929 ± .0007 | 0.1006 ± .0008 |
|  | MD-MFD | **0.0820 ± .0007*** | **0.1114 ± .0008*** | <u>0.1359 ± .0009*</u> | **0.0970 ± .0004*** | **0.1048 ± .0003*** |
| | rel. impr. vs best other row | +4.2% | +2.3% | -0.1% | +3.4% | +3.7% |
| Games | BERT4Rec† | 0.0115 | 0.0426 | 0.0725 | 0.0270 | 0.0366 |
|  | SASRec† | 0.0069 | 0.0587 | 0.0985 | 0.0333 | 0.0461 |
|  | FDSA† | 0.0163 | 0.0614 | 0.0988 | 0.0389 | 0.0509 |
|  | S3-Rec† | 0.0136 | 0.0527 | 0.0903 | 0.0351 | 0.0468 |
|  | MISSRec† | 0.0201 | **0.0674** | <u>0.1048</u> | 0.0385 | 0.0499 |
|  | P5-CID† | 0.0169 | 0.0532 | 0.0824 | 0.0331 | 0.0454 |
|  | VIP5† | 0.0173 | 0.0480 | 0.0758 | 0.0328 | 0.0418 |
|  | TIGER (text) | 0.0178 ± .0007 | 0.0552 ± .0011 | 0.0885 ± .0018 | 0.0365 ± .0009 | 0.0471 ± .0011 |
|  | TIGER (image) | 0.0157 ± .0010 | 0.0485 ± .0022 | 0.0782 ± .0030 | 0.0319 ± .0015 | 0.0415 ± .0018 |
|  | MACRec | 0.0202 ± .0007 | 0.0623 ± .0007 | 0.1020 ± .0019 | 0.0412 ± .0006 | <u>0.0539 ± .0010</u> |
|  | MQL4GRec | **0.0205 ± .0003** | 0.0627 ± .0014 | 0.1007 ± .0008 | <u>0.0415 ± .0009</u> | 0.0537 ± .0007 |
|  | MD-MFD | <u>0.0203 ± .0006</u> | <u>0.0658 ± .0011*</u> | **0.1067 ± .0011*** | **0.0431 ± .0007*** | **0.0562 ± .0006*** |
| | rel. impr. vs best other row | -1.0% | -2.4% | +1.8% | +3.9% | +4.3% |

- **Row blocks.** † = numbers reported in MACRec (arXiv:2511.15122v2, Table 2), not reproduced by us; provenance in §4.4. They are
  listed above our reproduced baselines. TIGER, MACRec and MQL4GRec are our own runs (3 seeds, mean ± std).
- **Marks.** **Bold** = best across ALL rows (incl. †) per dataset and metric; <u>underline</u> = second best. Ranking is on the
  shown 4-decimal values; ties share the mark.
- **Significance.** \* = MD-MFD's paired 95% CI (3 seeds, per dataset) above 0 vs both MQL4GRec and MACRec. No tests are possible
  against † rows (no per-user ranks).
- **Relative improvement** = MD-MFD / best other row (incl. †) − 1, from the shown values.
- **Count.** MD-MFD is strictly best in **12 of 15** cells. Exceptions:
  - Instruments HR@10: MISSRec† 0.1361 vs 0.1359;
  - Games HR@5: MISSRec† 0.0674 vs 0.0658;
  - Games HR@1: our MQL4GRec 0.0205 vs 0.0203 (paired CI [−0.0011, +0.0007], a tie).
  - Against the † rows alone, MD-MFD is above in 13 of 15 cells.

src: MFD §25.8 (`geo/r25_main.json`, `docs/data/r25_main_test.csv`, per seed `docs/data/r25_main_test_per_seed.csv`); BASELINE §13 (`docs/data/reported_macrec_table2.csv`);
3 seeds (ours), as reported (†).

### 4.2 Paired differences, test (3 datasets × 3 seeds)

| contrast | metric | pooled | Arts | Instruments | Games |
|---|---|---|---|---|---|
| MD-MFD − MQL4GRec | HR@1 | +0.0028 [+0.0021, +0.0035] | +0.0080 | +0.0033 | −0.0001 [−0.0011, +0.0007] |
| | HR@5 | +0.0041 [+0.0031, +0.0052] | +0.0057 | +0.0046 | +0.0031 |
| | HR@10 | **+0.0060 [+0.0048, +0.0072]** | +0.0067 | +0.0049 | +0.0060 |
| | NDCG@5 | +0.0035 [+0.0028, +0.0043] | +0.0069 | +0.0041 | +0.0015 |
| | NDCG@10 | **+0.0041 [+0.0034, +0.0048]** | +0.0072 | +0.0042 | +0.0025 |
| MD-MFD − MACRec | HR@1 | +0.0030 [+0.0024, +0.0037] | +0.0083 | +0.0034 | +0.0001 [−0.0008, +0.0011] |
| | HR@5 | +0.0043 [+0.0032, +0.0053] | +0.0066 | +0.0033 | +0.0035 |
| | HR@10 | **+0.0055 [+0.0043, +0.0067]** | +0.0074 | +0.0049 | +0.0047 |
| | NDCG@5 | +0.0037 [+0.0030, +0.0044] | +0.0075 | +0.0032 | +0.0019 |
| | NDCG@10 | **+0.0041 [+0.0034, +0.0048]** | +0.0077 | +0.0037 | +0.0023 |

Every per-dataset CI is above 0 except Games HR@1 (a tie with both). Per seed, every pooled HR@10 and NDCG@10 CI vs MQL4GRec and vs MACRec is above 0 (vs MQL4GRec HR@10: +0.0065 / +0.0054 / +0.0061 for seeds 42 / 43 / 44; `geo/r25_main.json` → `paired_test`).
src: MFD §25.8, §25.5; 3 seeds.

### 4.3 Validation (3 seeds, HR@10 / NDCG@10)

| | Arts | Instruments | Games | pooled MD-MFD − baseline, HR@10 |
|---|---|---|---|---|
| MD-MFD | 0.1505 / 0.1078 | 0.1667 / 0.1254 | 0.1210 / 0.0635 | — |
| MQL4GRec | 0.1453 / 0.1025 | 0.1594 / 0.1208 | 0.1146 / 0.0611 | +0.0063 [+0.0050, +0.0076] |
| MACRec | 0.1441 / 0.1016 | 0.1588 / 0.1201 | 0.1156 / 0.0618 | +0.0062 |

Every per-dataset validation HR@10 CI is above 0. Validation and test agree in sign and size. src: MFD §25.8; 3 seeds.


### 4.4 Reported baselines (†): source and provenance

- **Which rows.** BERT4Rec, SASRec, FDSA, S3-Rec, MISSRec, P5-CID and VIP5 are the baselines we did not run. Their numbers are copied
  digit for digit from MACRec Table 2 and appear in §4.1 marked †.
- **Comparability.** Same datasets (identical statistics), leave-one-out, full ranking, same five metrics. Not stated in MACRec:
  history length, beam size, seeds, or whether these baseline numbers were rerun or copied.
- **Our own runs.** TIGER, MACRec and MQL4GRec always use our reproduced numbers. MACRec's reported numbers for its own method are in
  §9 for reference.

**Provenance of MISSRec†** (all † rows: copied, not reproduced):
- The MISSRec numbers are copied from MACRec Table 2 (arXiv:2511.15122v2) and are identical to the MISSRec column of MQL4GRec
  Table 1 (arXiv:2504.05314v1).
- MISSRec is not in MACRec's codebase, MQL4GRec's codebase, or our fork. Neither paper documents its configuration on these splits.
  MQL4GRec's Appendix B has one sentence ("a multi-modal pre-training and transfer learning framework for sequential
  recommendation"). No setup was found in the main text, the appendix (arXiv HTML, read in full), the README, or the issues (0 hits for
  "MISSRec" / "baseline"). The arXiv / ICLR PDFs could not be text-extracted here; the HTML is the same arXiv v1.
- The original MISSRec paper (Wang et al., ACM MM 2023, arXiv:2308.11175):
  - pre-trains on 5 other Amazon domains (Food, CDs, Kindle, Movies, Home) and fine-tunes adapters + item-ID embeddings;
  - uses frozen CLIP-B/32 features;
  - uses different preprocessing (Instruments 24,962 users / 9,964 items vs. our 17,112 / 6,250; Arts 45,486 / 21,019 vs. 22,171 /
    9,416);
  - reports R@10/50 and N@10/50;
  - has no Games.
- The setup behind the reported numbers on these splits is not documented (including whether pre-training was used).
- MACRec states that it did not use pre-training for MQL4GRec "to ensure a fair comparison". Its MISSRec numbers are the same as in
  MQL4GRec's table.

src: BASELINE §13; MACRec arXiv:2511.15122v2 (Table 2, Implementation Details); MQL4GRec arXiv:2504.05314v1 (Table 1, Appendix B);
MISSRec arXiv:2308.11175v2 (Table 1, §3, §4.2).

### 4.5 SynGR, target domain only (seed 42 only; closed 2026-12-26; not in §4.1 because it has one seed)

Official code, no pre-training (the published numbers use 6-domain pre-training). Checkpoint = SynGR's own rule (lowest validation loss).
*Code setting* = shipped script (batch 8,192, synergy weight 0.1); *paper setting* = batch 1,024, synergy weight 0.003. The last two SynGR
rows change one thing in the paper setting. All rows use transformers 4.47.0 except the one marked 4.45.0 (the version SynGR's README pins).

| dataset | model (seed 42) | valid HR@10 / NDCG@10 | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|---|
| Arts | SynGR, code setting | 0.1071 / 0.0705 | 0.0327 | 0.0661 | 0.0887 | 0.0503 | 0.0575 |
| | SynGR, paper setting | 0.1353 / 0.0957 | 0.0570 | 0.0894 | 0.1153 | 0.0735 | 0.0818 |
| | paper setting, transformers 4.45.0 | 0.1390 / 0.0999 | 0.0622 | 0.0929 | 0.1177 | 0.0776 | 0.0856 |
| | paper setting, synergy weight 0 | 0.1360 / 0.0972 | 0.0587 | 0.0913 | 0.1161 | 0.0750 | 0.0829 |
| | MQL4GRec | 0.1457 / 0.1026 | | | 0.1267 | | 0.0897 |
| | MD-MFD | 0.1511 / 0.1083 | | | **0.1343** | | **0.0979** |
| Instruments | SynGR, code setting | 0.1396 / 0.1079 | 0.0712 | 0.0922 | 0.1111 | 0.0817 | 0.0878 |
| | SynGR, paper setting | 0.1535 / 0.1185 | 0.0779 | 0.1050 | 0.1247 | 0.0914 | 0.0977 |
| | paper setting, transformers 4.45.0 | 0.1547 / 0.1193 | 0.0792 | 0.1050 | 0.1263 | 0.0922 | 0.0991 |
| | paper setting, synergy weight 0 | 0.1540 / 0.1181 | 0.0777 | 0.1049 | 0.1269 | 0.0913 | 0.0983 |
| | MQL4GRec | 0.1598 / 0.1206 | | | 0.1301 | | 0.0998 |
| | MD-MFD | 0.1658 / 0.1248 | | | **0.1355** | | **0.1045** |
| Games | SynGR, code setting | not run (closed 2026-12-26) | 0.0128 | 0.0385 | 0.0636 | 0.0258 | 0.0338 |
| | SynGR, paper setting | 0.0879 / 0.0479 | 0.0172 | 0.0489 | 0.0782 | 0.0330 | 0.0424 |
| | paper setting, transformers 4.45.0 | 0.0883 / 0.0484 | 0.0179 | 0.0514 | 0.0792 | 0.0347 | 0.0436 |
| | paper setting, synergy weight 0 | 0.0872 / 0.0474 | 0.0170 | 0.0483 | 0.0790 | 0.0327 | 0.0425 |
| | MQL4GRec | 0.1154 / 0.0619 | | | 0.1016 | | 0.0544 |
| | MD-MFD | 0.1210 / 0.0639 | | | **0.1079** | | **0.0569** |

Paired test HR@10 differences (95% CI, same users):

| SynGR run | − MD-MFD | − MQL4GRec | − SynGR paper setting |
|---|---|---|---|
| Arts, code setting | −0.0456 [−0.0491, −0.0420] | −0.0380 [−0.0411, −0.0347] | −0.0266 [−0.0293, −0.0239] |
| Arts, paper setting | −0.0190 [−0.0221, −0.0157] | −0.0114 [−0.0142, −0.0085] | — |
| Arts, transformers 4.45.0 | −0.0166 [−0.0199, −0.0134] | −0.0090 [−0.0119, −0.0059] | +0.0024 [−0.0000, +0.0046] |
| Arts, synergy weight 0 | −0.0182 [−0.0215, −0.0151] | −0.0106 [−0.0135, −0.0076] | +0.0008 [−0.0013, +0.0031] |
| Instruments, code setting | −0.0244 [−0.0279, −0.0210] | −0.0191 [−0.0223, −0.0156] | −0.0136 [−0.0164, −0.0108] |
| Instruments, paper setting | −0.0108 [−0.0139, −0.0076] | −0.0054 [−0.0085, −0.0023] | — |
| Instruments, transformers 4.45.0 | −0.0092 [−0.0124, −0.0060] | −0.0039 [−0.0070, −0.0007] | +0.0016 [−0.0010, +0.0042] |
| Instruments, synergy weight 0 | −0.0086 [−0.0118, −0.0053] | −0.0033 [−0.0062, +0.0000] | +0.0022 [−0.0002, +0.0047] |
| Games, code setting | −0.0443 [−0.0471, −0.0415] | −0.0380 [−0.0405, −0.0353] | −0.0146 [−0.0165, −0.0126] |
| Games, paper setting | −0.0297 [−0.0324, −0.0271] | −0.0234 [−0.0260, −0.0209] | — |
| Games, transformers 4.45.0 | −0.0287 [−0.0314, −0.0260] | −0.0223 [−0.0250, −0.0198] | +0.0010 [−0.0007, +0.0029] |
| Games, synergy weight 0 | −0.0289 [−0.0317, −0.0262] | −0.0226 [−0.0252, −0.0200] | +0.0008 [−0.0010, +0.0026] |

- Every SynGR run is below MD-MFD on test HR@10 and NDCG@10, with CIs excluding 0. All are also below MQL4GRec on HR@10, but the
  Instruments run with synergy weight 0 only borderline (CI reaches 0). On NDCG@10 two Instruments runs tie with MQL4GRec: 4.45.0 (−0.0007
  [−0.0025, +0.0011]) and synergy weight 0 (−0.0015 [−0.0031, +0.0002]).
- The gap is largest on Games (paper setting 23% below MQL4GRec in HR@10; Arts 9%, Instruments 4%); the cause is not known.
- The paper setting is clearly better than the code setting on all three datasets.
- Neither the library version nor removing the synergy loss changes HR@10 significantly on any dataset. With 4.45.0, Games NDCG@10 rises slightly (+0.0011 [+0.0002, +0.0021]). On Arts NDCG@10 rises slightly with 4.45.0 (+0.0038
  [+0.0025, +0.0051]) and is borderline with synergy weight 0 (+0.0011 [+0.0000, +0.0022]). One seed: the CIs cover users, not training noise.
- The Instruments and Games 4.45.0 runs were each interrupted and resumed once; under 4.45.0 a resume is close but not exact.
- Seeds 43 / 44, the fusion of SynGR with MD-MFD and the remaining checkpoint cross-checks: not run (closed 2026-12-26).

src: MFD §26.2, §26.6 (`geo/r26_syngr_var_*`); latency in §7.5.

---

## 5. Ablations

### 5.1 Progression ladder (test HR@10 / NDCG@10)

| step | recipe | seeds | Arts | Instruments | Games |
|---|---|---|---|---|---|
| MD-RQ-VAE + sequential decoding | TIGER recipe (lr 5e-4, loss checkpoint), beam search | s42 | 0.1059 / 0.0739 | 0.1181 / 0.0932 | 0.0885 / 0.0468 |
| + MFD + multi-view history | lr 5e-4, loss checkpoint, *K* = 100 | s42 | 0.1066 / 0.0729 | 0.1237 / 0.0959 | 0.0908 / 0.0478 |
| + codebook-initialized embeddings | lr 5e-4, loss checkpoint, *K* = 50 | s42 | 0.1177 / 0.0833 | 0.1268 / 0.0981 | 0.0938 / 0.0488 |
| + item-level encoder | lr 5e-4, loss checkpoint, *K* = 50 | 3 (s42) | 0.1233 (0.1227) / 0.0909 | 0.1294 (0.1291) / 0.1010 | 0.1004 (0.1009) / 0.0531 |
| + lr 2e-3 | loss checkpoint | 3 (s42) | 0.1289 (0.1307) / 0.0937 | 0.1325 (0.1327) / 0.1020 | 0.1023 (0.1019) / 0.0538 |
| + EMA 0.999, checkpoint by validation HR@10 (**MD-MFD**) | final | 3 (s42) | 0.1329 (0.1343) / 0.0970 | 0.1359 (0.1355) / 0.1048 | 0.1067 (0.1079) / 0.0562 |

- The second row is the only one evaluated at *K* = 100 (*K* = 50 equals *K* = 100 to four decimals on later models).
- The largest single steps are codebook init on Arts (+0.011) and the item-level encoder on Games (+0.007).
- The multi-view step mainly helps MFD: on the sequential decoder it adds +0.0007 / +0.0002 (Instruments / Arts, s42).
- The two recipe steps add +0.0032 [+0.0023, +0.0041] (lr) and +0.0041 [+0.0032, +0.0050] (EMA + HR checkpoint) test HR@10, pooled over 3 × 3.

src: MDRQVAE_REPORT §5–5.1; MFD §19.10, §24.6.1, §24.7.5, §25.8; AGENTS §7 (multi-view chain s42: Arts 0.1061, Instruments 0.1188).

### 5.2 Component ablations under the final recipe (EMA + HR checkpoint; lr 2e-3 and 5e-4; seed 42)

Each row removes one component of MD-MFD and keeps the rest of the recipe. Test HR@10 / NDCG@10:

| model | lr | Arts | Instruments | Games | Δ HR@10 vs MD-MFD (Arts / Instruments) |
|---|---|---|---|---|---|
| MD-MFD | 2e-3 | 0.1343 / 0.0979 | 0.1355 / 0.1045 | 0.1079 / 0.0569 | — |
| w/o codebook-initialized embeddings | 2e-3 | 0.1188 / 0.0833 | 0.1141 / 0.0887 | 0.0782 / 0.0401 | −0.0155 / −0.0214 |
| | 5e-4 | **0.1207 / 0.0879** | **0.1304 / 0.1008** | **0.1018 / 0.0543** | **−0.0136 / −0.0051** (Games −0.0061) |
| w/o item-level encoder | 2e-3 | **0.1278 / 0.0898** | 0.1138 / 0.0864 | **0.1034 / 0.0542** | **−0.0065** / −0.0217 (Games **−0.0046**) |
| | 5e-4 | 0.1214 / 0.0860 | **0.1277 / 0.0990** | 0.0982 / 0.0516 | −0.0129 / **−0.0078** (Games −0.0097) |
| w/o multi-view history | 2e-3 | **0.1285 / 0.0948** | **0.1323 / 0.1033** | **0.1020 / 0.0544** | **−0.0058 / −0.0032** (Games **−0.0059**) |
| | 5e-4 | 0.1143 / 0.0864 | 0.1197 / 0.0955 | 0.0952 / 0.0515 | −0.0200 / −0.0158 (Games −0.0128) |
| MD-RQ-VAE + sequential decoding | 2e-3 | 0.0746 / 0.0415 | 0.1089 / 0.0835 | 0.0474 / 0.0243 | −0.0597 / −0.0266 |
| | 5e-4 | **0.1089 / 0.0764** | **0.1225 / 0.0953** | **0.0926 / 0.0481** | **−0.0254 / −0.0130** (Games −0.0153) |

Bold = the lr that validation HR@10 picks for that model and dataset; that is the fair row.

- **Validation HR@10** (Arts / Instruments): MD-MFD 0.1511 / 0.1658. At lr 2e-3: w/o init 0.1380 / 0.1433 (Games 0.0888, MD-MFD 0.1210), w/o item-level 0.1460 / 0.1466 (Games 0.1197),
  w/o multi-view 0.1453 / 0.1636 (Games 0.1168), sequential 0.0935 / 0.1370 (Games 0.0526). At lr 5e-4: w/o init 0.1393 / 0.1587 (Games 0.1165), w/o item-level 0.1414 / 0.1586 (Games 0.1146),
  w/o multi-view 0.1329 / 0.1505 (Games 0.1088), sequential 0.1313 / 0.1500 (Games 0.1063). Every ablation is below MD-MFD on validation too.
- **The lr 2e-3 rows alone overstate two components.** On Instruments, validation picks lr 5e-4 for w/o codebook init and w/o item-level encoder, and
  there MD-MFD leads by only 0.0051 / 0.0078 test HR@10 (0.0214 / 0.0217 at lr 2e-3). Validation picks lr 2e-3 for w/o multi-view, where the gap is 0.0032 (0.0158 at lr 5e-4).
  On Arts the choice of lr changes little for w/o codebook init: validation picks lr 5e-4, narrowly (0.1393 vs 0.1380), and the gap is 0.0136 (0.0155 at lr 2e-3).
  On Games it matters most: validation picks lr 5e-4 for w/o codebook init (0.1165 vs 0.0888), and the gap is 0.0061 (0.0297 at lr 2e-3). Report this component at
  lr 5e-4, which validation picks on all three datasets: pooled +0.0079 [+0.0064, +0.0095] HR@10, +0.0048 [+0.0040, +0.0056] NDCG@10.
- **Sequential decoding** does not tolerate lr 2e-3 (§5.3); validation picks lr 5e-4 on all three datasets, and MD-MFD still leads it on every dataset.
- **Paired 95% CIs, MD-MFD minus ablation**:

| removed component | lr | metric | Arts | Instruments | Games |
|---|---|---|---|---|---|
| w/o codebook init | 2e-3 | HR@10 | +0.0155 [+0.0125, +0.0184] | +0.0214 [+0.0180, +0.0248] | +0.0297 [+0.0272, +0.0323] |
| w/o codebook init | 2e-3 | NDCG@10 | +0.0146 [+0.0127, +0.0164] | +0.0158 [+0.0138, +0.0179] | +0.0167 [+0.0154, +0.0182] |
| w/o codebook init | 5e-4 | HR@10 | +0.0136 [+0.0106, +0.0165] | +0.0051 [+0.0023, +0.0081] | +0.0061 [+0.0039, +0.0084] |
| w/o codebook init | 5e-4 | NDCG@10 | +0.0100 [+0.0083, +0.0118] | +0.0037 [+0.0022, +0.0053] | +0.0025 [+0.0014, +0.0038] |
| w/o item-level encoder | 2e-3 | HR@10 | +0.0065 [+0.0037, +0.0092] | +0.0217 [+0.0186, +0.0251] | +0.0046 [+0.0024, +0.0069] |
| w/o item-level encoder | 2e-3 | NDCG@10 | +0.0081 [+0.0065, +0.0098] | +0.0181 [+0.0161, +0.0202] | +0.0026 [+0.0015, +0.0038] |
| w/o item-level encoder | 5e-4 | HR@10 | +0.0129 [+0.0098, +0.0157] | +0.0078 [+0.0048, +0.0109] | +0.0097 [+0.0076, +0.0120] |
| w/o item-level encoder | 5e-4 | NDCG@10 | +0.0119 [+0.0101, +0.0136] | +0.0055 [+0.0039, +0.0071] | +0.0052 [+0.0040, +0.0063] |
| w/o multi-view history | 2e-3 | HR@10 | +0.0058 [+0.0028, +0.0085] | +0.0032 [+0.0005, +0.0058] | +0.0059 [+0.0037, +0.0082] |
| w/o multi-view history | 2e-3 | NDCG@10 | +0.0031 [+0.0015, +0.0047] | +0.0012 [−0.0001, +0.0026] | +0.0025 [+0.0013, +0.0036] |
| w/o multi-view history | 5e-4 | HR@10 | +0.0200 [+0.0168, +0.0230] | +0.0158 [+0.0128, +0.0190] | +0.0128 [+0.0103, +0.0152] |
| w/o multi-view history | 5e-4 | NDCG@10 | +0.0115 [+0.0097, +0.0133] | +0.0090 [+0.0074, +0.0107] | +0.0054 [+0.0041, +0.0066] |
| sequential decoding | 2e-3 | HR@10 | +0.0598 [+0.0559, +0.0635] | +0.0266 [+0.0232, +0.0302] | +0.0606 [+0.0576, +0.0635] |
| sequential decoding | 2e-3 | NDCG@10 | +0.0564 [+0.0535, +0.0591] | +0.0210 [+0.0188, +0.0231] | +0.0326 [+0.0309, +0.0342] |
| sequential decoding | 5e-4 | HR@10 | +0.0254 [+0.0222, +0.0284] | +0.0130 [+0.0096, +0.0165] | +0.0154 [+0.0130, +0.0179] |
| sequential decoding | 5e-4 | NDCG@10 | +0.0215 [+0.0195, +0.0234] | +0.0092 [+0.0074, +0.0111] | +0.0088 [+0.0075, +0.0101] |

  Every row is significantly below MD-MFD on both metrics, except w/o multi-view history on Instruments at lr 2e-3 (NDCG@10 CI includes 0).
  Pooled over the three datasets at lr 2e-3 (HR@10 / NDCG@10): w/o codebook init +0.0241 [+0.0223, +0.0258] / +0.0159 [+0.0150, +0.0169];
  w/o item-level encoder +0.0087 [+0.0071, +0.0102] / +0.0074 [+0.0066, +0.0082];
  w/o multi-view history +0.0053 [+0.0038, +0.0068] / +0.0024 [+0.0016, +0.0032]. No gradient-norm statistics yet.

**Pooled, each dataset at the lr that validation picks (the fair comparison, use this one in the text; MD-MFD minus ablation, test, 95% CI):**

| removed component | picked lr (Arts / Instruments / Games) | HR@10 | NDCG@10 |
|---|---|---|---|
| w/o codebook init | 5e-4 / 5e-4 / 5e-4 | +0.0079 [+0.0064, +0.0095] | +0.0048 [+0.0040, +0.0056] |
| w/o item-level encoder | 2e-3 / 5e-4 / 2e-3 | +0.0058 [+0.0043, +0.0072] | +0.0047 [+0.0039, +0.0056] |
| w/o multi-view history | 2e-3 / 2e-3 / 2e-3 | +0.0053 [+0.0038, +0.0068] | +0.0024 [+0.0016, +0.0032] |
| sequential decoding | 5e-4 / 5e-4 / 5e-4 | +0.0176 [+0.0159, +0.0192] | +0.0123 [+0.0114, +0.0132] |

src: CIs MFD §28.1; MFD §25.7 (interim 2026-12-17, lr 5e-4 update 2026-12-18, sequential decoding 2026-12-19); seed 42.

### 5.3 Learning-rate specificity (seed 42, 3 datasets; default lr 5e-4 → 2e-3, loss checkpoint)

| model | test HR@10 pooled | gain HR@10 [CI] | gain NDCG@10 | MD-MFD-w/o-recipe's gain − this gain, test / valid HR@10 | max logged grad norm at 2e-3 (Arts / Instr. / Games) |
|---|---|---|---|---|---|
| MD-MFD w/o training recipe (full model) | 0.1128 → 0.1162 | **+0.0034 [+0.0018, +0.0050]** | +0.0019 | — | 5.0 / 5.9 / 5.3 |
| w/o codebook-initialized embeddings | 0.1091 → 0.0921 | −0.0169 [−0.0186, −0.0153] | −0.0114 | +0.0204 / +0.0222 | 22.9 / 74.9 / 316.5 |
| w/o item-level encoder | 0.1073 → 0.1007 | −0.0065 [−0.0082, −0.0049] | −0.0069 | +0.0100 / +0.0103 | 30.2 / 285.7 / 5.5 |
| MD-RQ-VAE + sequential decoding | 0.0994 → 0.0679 | −0.0316 [−0.0332, −0.0299] | −0.0232 | +0.0350 / +0.0401 | 56.0 / 234.2 / 2,398 |

- **Only the full model gains from the higher lr.** Every "gain − this gain" CI is above 0 on both splits and both metrics.
- **Exception: the model w/o item-level encoder gains on Games** (+0.0044), and it loses −0.018 on Arts and Instruments.
- **Gradient spikes track the losses.** Every model that loses shows logged spikes 15–600× its median; the full model stays at
  5–8 max.
- MQL4GRec and MACRec also lose at higher lr (§3).
- Gradient norms are the pre-clip norm logged every 50 steps (clip threshold 1.0).
- Figure 4: `mmgen_runs/geo/r24_lrspec_gradnorm_Arts.png`; data in the repo: `docs/data/r24_lrspec_gradnorm_Arts.csv`.

src: MFD §24.6, §24.6.1 (`geo/r24_lrspec.json`); seed 42.

### 5.4 EMA and checkpoint selection (on MD-MFD w/o EMA; seed 42, pooled 3 datasets)

| checkpoint rule | valid HR@10 | Δ valid vs loss rule (MD-MFD w/o EMA) | test HR@10 | Δ test vs MD-MFD w/o EMA | Δ test vs MQL4GRec |
|---|---|---|---|---|---|
| validation loss (MD-MFD w/o EMA) | 0.1336 | — | 0.1162 | — | +0.0018 |
| validation loss, retrain | 0.1346 | +0.0010 [−0.0007, +0.0026] | 0.1163 | +0.0001 [−0.0014, +0.0016] | +0.0019 |
| raw weights, validation HR@10 | 0.1334 | −0.0002 | 0.1158 | −0.0004 | +0.0014 |
| average of last 5 epochs | 0.1369 | +0.0033 | 0.1211 | +0.0049 [+0.0033, +0.0064] | +0.0067 |
| EMA 0.999, validation loss | 0.1365 | +0.0029 | 0.1191 | +0.0029 | +0.0047 |
| **EMA 0.999, validation HR@10 (MD-MFD)** | **0.1386** | **+0.0050 [+0.0033, +0.0065]** | **0.1209** | **+0.0047 [+0.0032, +0.0062]** | **+0.0065 [+0.0048, +0.0082]** |
| EMA 0.9999, validation HR@10 | 0.1385 | +0.0049 | 0.1212 | +0.0050 | +0.0068 |

- **The gain is weight averaging, not checkpoint choice alone.** The raw-HR rule does nothing.
- **The loss rule stops too early for averaged weights.** The EMA-HR rule picks a later epoch than the loss rule (+21 / +9 / +11 epochs).
- **EMA 0.999 and 0.9999 are equal.** MD-MFD uses 0.999.
- Over 3 × 3: MD-MFD − MD-MFD w/o EMA +0.0041 [+0.0032, +0.0050] HR@10, +0.0028 NDCG@10.
- MQL4GRec with the same treatment gains ≈ 0 on test (§3).

src: MFD §25.2, §25.8; seed 42 (3 × 3 line: 3 seeds).

### 5.5 Exact scoring vs beam search

Same checkpoints, same scores; only the search changes. Beam = catalog-constrained over [*s*, *t*1, *t*2, *v*1, *v*2], pruned by the cumulative weighted score. Width 20 = the setting of all baselines (main comparison).

**MD-MFD, test, 3 seeds (HR@10 / NDCG@10)**

| dataset | exact, *K* = 50 (reported) | beam 10 | beam 20 | beam 50 |
|---|---|---|---|---|
| Arts | 0.1329 / 0.0970 | 0.1239 / 0.0938 | 0.1292 / 0.0957 | 0.1321 / 0.0967 |
| Instruments | 0.1359 / 0.1048 | 0.1238 / 0.1006 | 0.1323 / 0.1036 | 0.1358 / 0.1048 |
| Games | 0.1067 / 0.0562 | 0.0949 / 0.0521 | 0.1037 / 0.0552 | 0.1067 / 0.0562 |
| pooled | 0.1200 / 0.0775 | 0.1088 / 0.0736 | 0.1166 / 0.0764 | 0.1197 / 0.0774 |

**Exact minus beam, test (paired 95% CI; shares of all users)**

| dataset | beam | HR@10 | NDCG@10 | lost (at *s* / 1st / 2nd / 3rd / 4th code) | gained |
|---|---|---|---|---|---|
| Arts | 10 | +0.0090 [+0.0070, +0.0108] | +0.0032 [+0.0025, +0.0039] | 2.30% (1.10 / 1.05 / 0.15 / 0.00 / 0.00) | 1.41% |
| Arts | 20 | +0.0037 [+0.0025, +0.0050] | +0.0013 [+0.0009, +0.0017] | 1.09% (0.26 / 0.74 / 0.09 / 0.00 / 0.00) | 0.73% |
| Arts | 50 | +0.0008 [+0.0003, +0.0012] | +0.0003 [+0.0001, +0.0004] | 0.19% (0.00 / 0.15 / 0.03 / 0.00 / 0.00) | 0.11% |
| Instruments | 10 | +0.0121 [+0.0099, +0.0143] | +0.0042 [+0.0034, +0.0050] | 2.39% (1.71 / 0.62 / 0.06 / 0.00 / 0.00) | 1.18% |
| Instruments | 20 | +0.0036 [+0.0023, +0.0050] | +0.0012 [+0.0007, +0.0017] | 1.01% (0.57 / 0.38 / 0.06 / 0.00 / 0.00) | 0.65% |
| Instruments | 50 | +0.0001 [−0.0001, +0.0003] | +0.0000 [−0.0000, +0.0001] | 0.04% (0.00 / 0.03 / 0.01 / 0.00 / 0.00) | 0.02% |
| Games | 10 | +0.0118 [+0.0103, +0.0134] | +0.0042 [+0.0036, +0.0047] | 2.97% (1.32 / 1.43 / 0.21 / 0.01 / 0.00) | 1.78% |
| Games | 20 | +0.0030 [+0.0022, +0.0039] | +0.0010 [+0.0007, +0.0013] | 1.07% (0.22 / 0.72 / 0.13 / 0.00 / 0.00) | 0.77% |
| Games | 50 | +0.0000 [−0.0002, +0.0003] | +0.0000 [−0.0001, +0.0001] | 0.07% (0.00 / 0.04 / 0.03 / 0.00 / 0.00) | 0.07% |
| pooled | 10 | +0.0111 [+0.0100, +0.0122] | +0.0039 [+0.0035, +0.0043] | 2.66% (1.34 / 1.16 / 0.16 / 0.00 / 0.00) | 1.55% |
| pooled | 20 | +0.0033 [+0.0027, +0.0040] | +0.0011 [+0.0009, +0.0014] | 1.06% (0.30 / 0.65 / 0.11 / 0.00 / 0.00) | 0.73% |
| pooled | 50 | +0.0003 [+0.0001, +0.0004] | +0.0001 [+0.0000, +0.0001] | 0.10% (0.00 / 0.07 / 0.03 / 0.00 / 0.00) | 0.07% |

- Exact scoring is better than the width-20 beam on every dataset, by a small margin: pooled +0.0033 [+0.0027, +0.0040] HR@10 (validation +0.0037 [+0.0030, +0.0043]).
- **Do not claim more than that:** at width 50 the pooled gap is +0.0003 [+0.0001, +0.0004]. A wider beam nearly matches exact scoring.
- The order of the modalities does not matter: image-first at width 20 +0.0034 [+0.0027, +0.0040]. Exact scoring over all 256 shared codes equals *K* = 50 within 0.0001.
- About 1% of users lose their target at width 20, all by early pruning (shared code or first two codes of the first modality); 0.7% gain it because a competitor was pruned.

**Sequential decoder (MD-RQ-VAE IDs, lr 5e-4, seed 42), exact under its top-50 shared codes minus its beam search, width 20, test**

| dataset | beam | HR@10 | NDCG@10 | lost (at *s* / 1st / 2nd / 3rd / 4th code) | gained |
|---|---|---|---|---|---|
| Arts | 20 | +0.0019 [+0.0010, +0.0029] | +0.0007 [+0.0004, +0.0010] | 0.35% (0.35 / 0.00 / 0.00 / 0.00 / 0.00) | 0.16% |
| Instruments | 20 | +0.0022 [+0.0008, +0.0036] | +0.0008 [+0.0003, +0.0013] | 0.53% (0.53 / 0.00 / 0.00 / 0.00 / 0.00) | 0.31% |
| Games | 20 | +0.0005 [−0.0000, +0.0010] | +0.0002 [−0.0000, +0.0003] | 0.17% (0.17 / 0.00 / 0.00 / 0.00 / 0.00) | 0.12% |
| pooled | 20 | +0.0012 [+0.0008, +0.0017] | +0.0004 [+0.0003, +0.0006] | 0.30% (0.30 / 0.00 / 0.00 / 0.00 / 0.00) | 0.17% |

Its beam search at width 50 gives the same metrics as exact scoring.

**MD-MFD minus sequential decoder with matched search (seed 42, test, HR@10)**

| search on both models | Arts | Instruments | Games | pooled | pooled NDCG@10 |
|---|---|---|---|---|---|
| exact vs beam 20 (= Table 6) | +0.0254 [+0.0222, +0.0284] | +0.0130 [+0.0096, +0.0165] | +0.0154 [+0.0130, +0.0179] | +0.0176 [+0.0159, +0.0192] | +0.0123 [+0.0114, +0.0132] |
| exact on both | +0.0235 [+0.0202, +0.0265] | +0.0108 [+0.0075, +0.0141] | +0.0149 [+0.0125, +0.0174] | +0.0163 [+0.0147, +0.0180] | +0.0119 [+0.0109, +0.0128] |
| beam 20 on both | +0.0213 [+0.0180, +0.0243] | +0.0096 [+0.0062, +0.0128] | +0.0118 [+0.0096, +0.0142] | +0.0139 [+0.0123, +0.0156] | +0.0111 [+0.0101, +0.0120] |

Most of the lead in §5.2 (79–93%) is therefore not due to exact scoring.

**MD-MFD with beam search vs the baselines**

MD-MFD minus baseline, test, 3 seeds, paired 95% CI with the main table's bootstrap; n.s. = the CI includes 0. The baselines' ranks are those of the main table: each runs two beam searches of width 20 (text and image list) and merges them.

| MD-MFD search | baseline | dataset | HR@10 | NDCG@10 |
|---|---|---|---|---|
| beam 20 | MQL4GRec | Arts | +0.0030 [+0.0006, +0.0053] | +0.0059 [+0.0044, +0.0073] |
| beam 20 | MQL4GRec | Instruments | +0.0013 [−0.0013, +0.0038] (n.s.) | +0.0030 [+0.0015, +0.0044] |
| beam 20 | MQL4GRec | Games | +0.0030 [+0.0012, +0.0048] | +0.0015 [+0.0005, +0.0025] |
| beam 20 | MQL4GRec | pooled | +0.0027 [+0.0014, +0.0039] | +0.0030 [+0.0023, +0.0037] |
| beam 20 | MACRec | Arts | +0.0037 [+0.0013, +0.0059] | +0.0064 [+0.0050, +0.0078] |
| beam 20 | MACRec | Instruments | +0.0013 [−0.0013, +0.0037] (n.s.) | +0.0025 [+0.0009, +0.0040] |
| beam 20 | MACRec | Games | +0.0017 [−0.0002, +0.0035] (n.s.) | +0.0013 [+0.0003, +0.0022] |
| beam 20 | MACRec | pooled | +0.0021 [+0.0009, +0.0034] | +0.0029 [+0.0022, +0.0036] |
| beam 50 | MQL4GRec | Arts | +0.0059 [+0.0037, +0.0082] | +0.0069 [+0.0055, +0.0084] |
| beam 50 | MQL4GRec | Instruments | +0.0048 [+0.0026, +0.0071] | +0.0042 [+0.0027, +0.0055] |
| beam 50 | MQL4GRec | Games | +0.0060 [+0.0042, +0.0077] | +0.0025 [+0.0016, +0.0035] |
| beam 50 | MQL4GRec | pooled | +0.0057 [+0.0045, +0.0069] | +0.0041 [+0.0033, +0.0048] |
| beam 50 | MACRec | Arts | +0.0066 [+0.0044, +0.0089] | +0.0074 [+0.0060, +0.0089] |
| beam 50 | MACRec | Instruments | +0.0048 [+0.0024, +0.0071] | +0.0037 [+0.0022, +0.0051] |
| beam 50 | MACRec | Games | +0.0047 [+0.0029, +0.0064] | +0.0023 [+0.0013, +0.0032] |
| beam 50 | MACRec | pooled | +0.0052 [+0.0040, +0.0064] | +0.0040 [+0.0033, +0.0046] |

- **Beam 20 (same width as the baselines):** the pooled lead stays significant on both metrics, NDCG@10 on every dataset. HR@10 is **not significant** on Instruments against either baseline, nor on Games against MACRec.
- **Share of the reported pooled lead (exact, *K* = 50) left at beam 20:** HR@10 45% vs MQL4GRec and 39% vs MACRec; NDCG@10 73% and 72%. More than half of the HR@10 lead over the baselines therefore needs exact scoring or a wider beam.
- **Beam 50:** significant on every dataset and metric against both. This is not a matched-width comparison: the baselines were run at width 20 only.

**Latency:** a real beam search on MD-MFD is as fast as exact scoring at batch 1 and 7–10× faster at batch 64 (§7.6), so exact scoring is not a speed advantage.

src: MFD §29 (baselines: §29.5); per-user ranks and reports `docs/data/beam/`.

---

## 6. Tokenizer-level comparison (same sequential decoder: T5, TIGER recipe, trie beam search, 20 beams)

### 6.1 Results (seed 42, test HR@10 / NDCG@10)

Caveat: the TIGER and early-fusion rows resolve collisions with an appended collision index, while MD-RQ-VAE uses distance-based
reassignment, so this table is diagnostic only.

| tokenizer | SID | Arts | Instruments | Games |
|---|---|---|---|---|
| **MD-RQ-VAE (1+2+2)** | [*s* \| *t₁ t₂* \| *v₁ v₂*] | **0.1059 / 0.0739** | **0.1181 / 0.0932** | 0.0885 / 0.0468 |
| TIGER (text), 3 seeds | 3 + collision index | 0.0986 / 0.0661 | 0.1154 / 0.0876 | 0.0885 / 0.0471 |
| TIGER (image), 3 seeds | 3 + collision index | 0.0957 / 0.0657 | 0.1139 / 0.0883 | 0.0782 / 0.0415 |
| Early fusion (concat) | 3 + collision index | 0.0902 / 0.0565 | 0.1132 / 0.0870 | 0.0859 / 0.0448 |
| Early fusion (normalized concat) | 3 + collision index | 0.0825 / 0.0520 | 0.1055 / 0.0822 | 0.0843 / 0.0454 |
| Early fusion (cross-attention) | 3 + collision index | 0.0878 / 0.0575 | 0.1118 / 0.0867 | 0.0812 / 0.0432 |
| MQL4GRec IDs, sequence-only (text / image) | 4 | 0.0880 / 0.0603, 0.0921 / 0.0625 | 0.1036 / 0.0832, 0.1081 / 0.0853 | not run |
| MQL4GRec (multi-task, merged; reference) | 4 per list | 0.1267 / 0.0897 | 0.1301 / 0.0998 | 0.1016 / 0.0544 |

- **MD-RQ-VAE beats all three early-fusion variants on every dataset**, and both TIGER variants on Arts / Instruments. Games ties TIGER
  (text).
- **MQL4GRec's IDs alone are 0.003–0.010 below TIGER's** under the same sequence-only training.
- **MQL4GRec's lead over TIGER is its multi-task training** (+0.019 to +0.031 HR@10 from the same IDs).
- **That recipe does not transfer to a single MD-RQ-VAE sequence** (−0.005 HR@10).

The plug-in result, MD IDs inside MQL4GRec's framework, is in §9.

src: MDRQVAE_REPORT §5, §5.1, §5.2; BASELINE §10, §11; MFD §25.10; seed 42 unless marked.

### 6.2 Tokenizer diagnostics (seed 42)

| tokenizer | first-level codes used (Arts / Instr. / Games) | collision before dedup / reassignment | recon cos image (Arts / Instr. / Games) | AMI of first level with TIGER text / image (Arts) |
|---|---|---|---|---|
| MD-RQ-VAE | 256 / 256 / 256 (all levels ≥ 253) | 0.6% / 0.4% / 1.0% | 0.914 / 0.915 / 0.918 | 0.35 / 0.30 |
| Early fusion (concat) | 81 / 73 / 98 | 8.4% / 8.0% / 7.1% | 0.793 / 0.818 / 0.835 | 0.68 / 0.29 |
| Early fusion (normalized concat) | 42 / 67 / 38 | 7.3% / 5.3% / 12.6% | 0.844 / 0.859 / 0.873 | 0.53 / 0.40 |
| Early fusion (cross-attention) | 63 / 62 / 45 | 9.1% / 9.0% / 28.1% | 0.838 / 0.848 / 0.858 | 0.51 / 0.39 |
| TIGER (text) / (image) | 86 / 84 / 99 ; 144 / 104 / 115 | 9.8% / 6.1% / 9.1% ; 7.0% / 6.1% / 27.8% | — ; 0.895 / 0.902 / 0.905 | 1 / 0.27 ; 0.27 / 1 |

- **Early fusion (cross-attention)** = the concat tokenizer with MD-RQ-VAE's cross-attention fusion of per-modality projections and
  two reconstruction heads (text + image MSE).
  - Each projection is LayerNorm'd before the fusion: without MD-RQ-VAE's branches and InfoNCE, the projections' scale is not tied
    to the loss and drifts until the attention overflows.
  - No InfoNCE, no shared / specific split.
- **Learned fusion balances the modalities.** It moves the first level from text-dominated (concat) to balanced, and improves
  image reconstruction.
- **The cost is codebook use.** Only MD-RQ-VAE uses its whole codebook with near-zero collisions.

src: MFD §25.10, §25.10.1 (`e_attn/diagnostics.json`); MDRQVAE_REPORT §4; BASELINE §10.

---

## 7. Efficiency

### 7.1 End-to-end latency (ms/user, one H200, mean of 3 passes; batch 1 on a fixed 2,000-user subset)

| dataset | batch | MD-MFD (*K* = 50) | MQL4GRec, GPU-constrained beam search (output-identical) | MQL4GRec (official) | speedup vs GPU-constrained / official |
|---|---|---|---|---|---|
| Arts | 1 | 15.31 | 111.91 | 118.24 | 7.3× / 7.7× |
| Arts | 64 | 2.511 | 52.44 | 64.31 | 20.9× / 25.6× |
| Arts | 256 | 2.380 | 52.48 | 63.28 | 22.0× / 26.6× |
| Instruments | 1 | 13.97 | 115.73 | 121.60 | 8.3× / 8.7× |
| Instruments | 64 | 1.985 | 51.81 | 64.79 | 26.1× / 32.6× |
| Instruments | 256 | 1.866 | 52.27 | 62.95 | 28.0× / 33.7× |
| Games | 1 | 13.71 | 116.47 | 122.91 | 8.5× / 9.0× |
| Games | 64 | 2.481 | 53.14 | 65.05 | 21.4× / 26.2× |
| Games | 256 | 2.377 | 52.74 | 63.80 | 22.2× / 26.8× |

- **What was timed.** The timings were measured on the MD-MFD-w/o-training-recipe checkpoints. The recipe changes only the weights,
  not the architecture or inference.
- **Check on the lr 2e-3 checkpoint** (Arts, same job and GPU): 13.73 vs 13.71 ms/user at batch 1 and 2.482 vs 2.473 at batch 64,
  after an equality check of the inference outputs.
- **MD-MFD itself** timed on Arts in one job with both earlier checkpoints: 14.42 vs 14.42 / 14.45 ms/user at batch 1 and 2.461 vs 2.469 / 2.475
  at batch 64, so the cost is the same (MFD §25.7).
- **Other methods at batch 64** (ms/user, Arts): MACRec 64.6, TIGER (text) 29.5, MD-RQ-VAE + sequential decoding 35.5.

src: MFD §23.4, §23.5, §24.7.5.

### 7.2 Where the speedup comes from
- **Sequential decoder steps:** MD-MFD 3 (+ encoder), MQL4GRec / MACRec 10 (5 per list, 2 encoders), TIGER 5, sequential MD-RQ-VAE 6.
- **Encoder memory:** 8.3–10.6 item positions vs 27.7–28.7 code tokens per list.
- **FLOPs:** MD-MFD does *more* arithmetic: 47 vs 5.9 GFLOP/user at *K* = 50 (mostly the full-vocabulary output projection over about
  3,400 prefix rows). Its speed comes from parallel work, not less work.
- **Compute lower bound** (the MQL4GRec beam search's model forwards replayed alone, no constraint or bookkeeping): 41.1 ms/user at
  batch 1 and 0.65 at batch 64 (Arts).
  - Batch 1: MD-MFD is 2.7–2.9× faster than this bound (the algorithmic part: 3 vs 10 sequential calls).
  - Batch 64: MD-MFD is 3.1–3.9× *slower* than the bound. The 21× there is against practical beam-search implementations (HF beam
    scorer + text decoding ≈ 47 of 52 ms).
- **Not from exact scoring.** On the same MD-MFD checkpoint, a well-built beam search (4 steps) takes the same time as exact scoring (3 steps) at batch 1 and is 7–10× faster at batch 64 (§7.6). The lead over MQL4GRec must be credited to
  the model (one short item-level encoder pass, one list, text and image decoded in parallel) and to the implementation, not to replacing beam search.
- **The implementation-independent claim is the batch-1 latency.**

src: MFD §23.7, §23.9, §23.10.

### 7.3 Effect of *K* (MD-MFD, test, mean ± std over seeds 42 / 43 / 44; Figure 3)

| dataset | metric | *K* = 20 | *K* = 50 | *K* = 100 |
|---|---|---|---|---|
| Arts | HR@10 | 0.1318 ± 0.0015 | 0.1329 ± 0.0013 | 0.1328 ± 0.0014 |
| Arts | NDCG@10 | 0.0966 ± 0.0014 | 0.0970 ± 0.0013 | 0.0969 ± 0.0014 |
| Arts | ms/user, batch 1 | 14.90 | 15.30 | 16.43 |
| Arts | ms/user, batch 64 | 1.19 | 2.51 | 4.65 |
| Instruments | HR@10 | 0.1341 ± 0.0004 | 0.1359 ± 0.0009 | 0.1360 ± 0.0008 |
| Instruments | NDCG@10 | 0.1042 ± 0.0001 | 0.1048 ± 0.0003 | 0.1048 ± 0.0003 |
| Instruments | ms/user, batch 1 | 13.42 | 13.97 | 14.85 |
| Instruments | ms/user, batch 64 | 0.94 | 1.98 | 3.60 |
| Games | HR@10 | 0.1059 ± 0.0011 | 0.1067 ± 0.0011 | 0.1067 ± 0.0011 |
| Games | NDCG@10 | 0.0560 ± 0.0006 | 0.0562 ± 0.0006 | 0.0562 ± 0.0006 |
| Games | ms/user, batch 1 | 12.67 | 13.71 | 14.79 |
| Games | ms/user, batch 64 | 1.08 | 2.48 | 4.79 |
| pooled | HR@10 | 0.1189 ± 0.0009 | 0.1200 ± 0.0008 | 0.1199 ± 0.0009 |
| pooled | NDCG@10 | 0.0771 ± 0.0007 | 0.0775 ± 0.0006 | 0.0775 ± 0.0006 |

- ***K* = 50 is enough.** *K* = 100 changes no mean by more than 0.0001 and costs about twice the batch-64 time. *K* = 20 costs 0.0008–0.0018 HR@10 (pooled 0.0011) and 0.0003–0.0006 NDCG@10.
- **At batch 1, *K* hardly matters for speed:** 12.7–14.9 ms/user at *K* = 20 against 14.8–16.4 at *K* = 100. At batch 64, *K* = 20 is 2.1–2.3 times faster than *K* = 50.
- *K* = 20 still has a higher 3-seed mean HR@10 than MQL4GRec on every dataset (0.1262 / 0.1310 / 0.1007); this comparison has no paired CI.
- **Source of the latency:** one job on one H200 per dataset for all *K* (§7.1's series, which also has the MQL4GRec timings), measured on the MD-MFD-w/o-training-recipe checkpoints (§7.1).
- *K* = 50 reproduces the numbers of §4.1 exactly. Pooled = all users of the three datasets. Plot data in the repo: `docs/data/ksweep.csv`.

src: MFD §28.2; latency MFD §23.4.

### 7.4 Training cost (seed 42)
- **Optimizer steps.** MD-MFD uses 0.48–0.52× MQL4GRec's optimizer steps at the same effective batch of 1,024 (§2.6).
- **Per-epoch data.** Within 4–6% of MQL4GRec's.
- **GPU-hours.** The lr 5e-4 model needed 0.2–0.5× MQL4GRec's GPU-hours (packed training, approximate). MD-MFD adds the
  every-2-epoch validation HR@10 pass during training; its wall time is not separately reported.
- **MACRec** runs fewer but much slower steps (1,024 × 4 batch, contrastive training).

src: MFD §19.9, §23.11, §25.2.

### 7.5 FP32 vs FP16 (ms/user, one H200, mean of 3 passes; batch 1 on 2,000 users, batch 64 on 6,400)

| dataset | batch | MD-MFD FP32 / FP16 | MQL4GRec (GPU-constrained) FP32 / FP16 | speedup FP32 / FP16 | HR@10 change in FP16, MD-MFD / MQL4GRec |
|---|---|---|---|---|---|
| Arts | 1 | 13.52 / 15.88 | 114.58 / 131.73 | 8.5× / 8.3× | 0.0000 / 0.0000 |
| Arts | 64 | 2.44 / 1.87 | 53.14 / 52.72 | 21.8× / 28.3× | −0.0005 / +0.0001 |
| Instruments | 1 | 13.98 / 15.54 | 116.00 / 131.34 | 8.3× / 8.5× | 0.0000 / 0.0000 |
| Instruments | 64 | 2.01 / 1.54 | 52.70 / 53.06 | 26.2× / 34.4× | +0.0003 / +0.0003 |
| Games | 1 | 14.11 / 15.91 | 115.49 / 131.92 | 8.2× / 8.3× | −0.0005 / −0.0010 |
| Games | 64 | 2.49 / 2.00 | 52.76 / 53.16 | 21.2× / 26.6× | −0.0004 / +0.0005 |

- **FP16 is safe.** HR@10 on the timed users moves by at most 0.001; top-10 lists overlap 0.997 (MD-MFD) and 0.992–0.994 (MQL4GRec) with FP32. No BF16 fallback was needed.
- **FP16 helps only MD-MFD at batch 64** (1.25–1.31× faster). At batch 1 both methods are 10–15% slower in FP16; MQL4GRec at batch 64 is unchanged. So MD-MFD's lead grows in FP16 at batch 64.
- **FP32 column vs §7.1:** a separate run on another H200 (Arts batch 1 MD-MFD 13.52 here vs 15.31 in §7.1); speedups agree within 1.2× at batch 1. Compare within a table only.
- **SynGR** (Arts, one A100 job with all three methods, SynGR with the same GPU-side constraint as MQL4GRec, top-10 lists identical to its official inference for every timed user):
  MD-MFD 21.11 / 23.78 ms/user at batch 1 (FP32 / FP16) and 5.17 / 3.53 at batch 64; SynGR 154.97 / 181.72 and 66.76 / 67.52; MQL4GRec 154.87 / 180.18 and 66.42 / 66.97.
  MD-MFD vs SynGR 7.3× / 7.6× at batch 1, 12.9× / 19.1× at batch 64 (vs MQL4GRec the same: 7.3× / 7.6×, 12.9× / 19.0×). SynGR costs the same as MQL4GRec (same two beam searches).
  Instruments (same kind of A100 job): MD-MFD 18.26 / 20.79 ms/user at batch 1 and 4.17 / 2.85 at batch 64; SynGR 137.68 / 159.35 and 64.29 / 64.27; MQL4GRec 137.54 / 159.24 and 63.81 / 64.20.
  MD-MFD vs SynGR 7.5× / 7.7× at batch 1, 15.4× / 22.5× at batch 64 (vs MQL4GRec 7.5× / 7.7×, 15.3× / 22.5×); FP16 moves HR@10 by at most 0.0002.
  Games (same kind of A100 job): MD-MFD 17.49 / 20.16 ms/user at batch 1 and 5.16 / 3.70 at batch 64; SynGR 126.99 / 150.33 and 60.11 / 60.61; MQL4GRec 126.40 / 149.68 and 59.79 / 59.84.
  MD-MFD vs SynGR 7.3× / 7.5× at batch 1, 11.6× / 16.4× at batch 64 (vs MQL4GRec 7.2× / 7.4×, 11.6× / 16.2×); FP16 moves HR@10 by at most 0.001.
  A100 numbers are not comparable with the H200 tables.

src: MFD §26.3 (`timing/r26/<D>/time_mdmfd_cfast_{fp32,fp16}.json`, `timing/r26/fp_equal.json`; SynGR `timing/r26_syngr/<D>/time_mdmfd_cfast_syngrfast_{fp32,fp16}.json`).

### 7.6 Exact scoring vs a real beam search on MD-MFD (one H200, one job, seed 42)

Same checkpoint and encoder. Beam = text-first, GPU-side catalog constraint, KV cache, *v*₁ computed in the same step as *t*₁. Sequential decoder steps: exact 3, beam 4. Batch 1 on 2,000 users, batch 64 on 6,400 per dataset; compare within this section only.

FP32, ms/user, end to end / model forward passes alone (mean of 3 passes):

| dataset | batch | exact, *K* = 20 | beam 20 | exact, *K* = 50 (reported) | beam 50 |
|---|---|---|---|---|---|
| Arts | 1 | 13.23 / 11.27 | 13.65 / 12.50 | 13.80 / 12.05 | 13.35 / 12.47 |
| Instruments | 1 | 13.05 / 11.20 | 13.36 / 12.41 | 13.62 / 11.71 | 13.41 / 12.47 |
| Games | 1 | 13.18 / 11.37 | 13.43 / 12.54 | 13.89 / 11.91 | 13.47 / 12.56 |
| pooled | 1 | 13.15 / 11.28 | 13.48 / 12.48 | 13.77 / 11.89 | 13.41 / 12.50 |
| Arts | 64 | 1.133 / 1.082 | 0.222 / 0.209 | 2.470 / 2.403 | 0.271 / 0.264 |
| Instruments | 64 | 0.947 / 0.899 | 0.221 / 0.209 | 2.019 / 1.956 | 0.270 / 0.264 |
| Games | 64 | 1.108 / 1.059 | 0.225 / 0.211 | 2.518 / 2.444 | 0.273 / 0.266 |
| pooled | 64 | 1.063 / 1.013 | 0.223 / 0.209 | 2.336 / 2.268 | 0.271 / 0.265 |

FP16, same layout:

| dataset | batch | exact, *K* = 20 | beam 20 | exact, *K* = 50 (reported) | beam 50 |
|---|---|---|---|---|---|
| Arts | 1 | 14.82 / 12.87 | 15.57 / 14.59 | 15.42 / 13.37 | 15.72 / 14.58 |
| Instruments | 1 | 14.82 / 12.76 | 15.83 / 14.60 | 15.22 / 13.28 | 15.68 / 14.74 |
| Games | 1 | 15.04 / 13.07 | 15.70 / 14.69 | 15.67 / 13.51 | 15.69 / 14.70 |
| pooled | 1 | 14.90 / 12.90 | 15.70 / 14.62 | 15.44 / 13.39 | 15.70 / 14.67 |
| Arts | 64 | 0.905 / 0.861 | 0.257 / 0.242 | 1.880 / 1.808 | 0.261 / 0.247 |
| Instruments | 64 | 0.785 / 0.736 | 0.258 / 0.245 | 1.553 / 1.488 | 0.264 / 0.249 |
| Games | 64 | 0.936 / 0.884 | 0.268 / 0.248 | 2.028 / 1.953 | 0.286 / 0.250 |
| pooled | 64 | 0.875 / 0.827 | 0.261 / 0.245 | 1.820 / 1.749 | 0.271 / 0.249 |

Beam minus exact, end to end, ms/user (paired 95% CI over the timed batches, one GPU):

| dataset | precision | batch | beam 20 − exact *K* = 20 | beam 20 − exact *K* = 50 | beam 50 − exact *K* = 50 | exact *K* = 50 / beam 50 |
|---|---|---|---|---|---|---|
| Arts | FP32 | 1 | +0.419 [+0.406, +0.433] | −0.151 [−0.164, −0.137] | −0.447 [−0.461, −0.433] | 1.03× |
| Instruments | FP32 | 1 | +0.307 [+0.293, +0.321] | −0.263 [−0.277, −0.248] | −0.208 [−0.223, −0.194] | 1.02× |
| Games | FP32 | 1 | +0.249 [+0.232, +0.266] | −0.460 [−0.475, −0.444] | −0.421 [−0.436, −0.407] | 1.03× |
| pooled | FP32 | 1 | +0.325 [+0.317, +0.334] | −0.291 [−0.299, −0.283] | −0.359 [−0.367, −0.351] | 1.03× |
| Arts | FP32 | 64 | −0.911 [−0.914, −0.908] | −2.248 [−2.252, −2.244] | −2.199 [−2.203, −2.195] | 9.11× |
| Instruments | FP32 | 64 | −0.726 [−0.728, −0.724] | −1.798 [−1.802, −1.795] | −1.749 [−1.752, −1.746] | 7.48× |
| Games | FP32 | 64 | −0.882 [−0.884, −0.881] | −2.293 [−2.296, −2.290] | −2.245 [−2.248, −2.243] | 9.23× |
| pooled | FP32 | 64 | −0.840 [−0.841, −0.839] | −2.113 [−2.115, −2.111] | −2.064 [−2.066, −2.063] | 8.61× |
| Arts | FP16 | 1 | +0.747 [+0.731, +0.763] | +0.146 [+0.129, +0.164] | +0.298 [+0.280, +0.314] | 0.98× |
| Instruments | FP16 | 1 | +1.003 [+0.990, +1.017] | +0.611 [+0.596, +0.627] | +0.459 [+0.441, +0.476] | 0.97× |
| Games | FP16 | 1 | +0.659 [+0.639, +0.679] | +0.031 [+0.013, +0.050] | +0.021 [+0.002, +0.040] | 1.00× |
| pooled | FP16 | 1 | +0.803 [+0.794, +0.813] | +0.263 [+0.253, +0.273] | +0.259 [+0.249, +0.269] | 0.98× |
| Arts | FP16 | 64 | −0.648 [−0.650, −0.646] | −1.623 [−1.626, −1.620] | −1.619 [−1.622, −1.616] | 7.19× |
| Instruments | FP16 | 64 | −0.526 [−0.528, −0.524] | −1.295 [−1.297, −1.292] | −1.289 [−1.291, −1.287] | 5.89× |
| Games | FP16 | 64 | −0.668 [−0.669, −0.666] | −1.760 [−1.763, −1.757] | −1.742 [−1.765, −1.698] | 7.08× |
| pooled | FP16 | 64 | −0.614 [−0.615, −0.613] | −1.559 [−1.561, −1.558] | −1.550 [−1.558, −1.535] | 6.73× |

- **Batch 1:** equal for practical purposes (within 3% of exact *K* = 50, sign depends on the precision).
- **Batch 64:** beam 50 is 8.6× (FP32) / 6.7× (FP16) faster than exact *K* = 50, beam 20 10.5× / 7.0×. Exact scoring evaluates about 3,400 prefix rows per user (Arts), a width-50 beam 201.
- **Do not claim that exact scoring is faster than beam search.** With width 50 the beam loses only 0.0003 pooled HR@10 (§5.5).
- **Check:** in FP32 the target's top-10 rank equals the simulation's (§5.5) for every timed user; 25 of 50,400 full ranked lists differ, all by rounding ties.

src: MFD §29.4; `docs/data/beam/report_latency_s42.json`.

---

## 8. Analysis

### 8.1 Granularity of the first code (MD-MFD, seed 42, test, Arts / Instruments / Games)

| first code | codes | normalized information gain | median rank of the true code (1 = top) | HR@10 when it is ranked 1 | share of users with it beyond rank 20 |
|---|---|---|---|---|---|
| shared code *s* (MD-MFD) | 256 | 0.124 / 0.104 / 0.130 | 27 / 35 / 20 | 0.652 / 0.761 / 0.414 | 0.557 / 0.614 / 0.497 |
| MQL4GRec text level 1 | 55 / 58 / 103 | 0.155 / 0.097 / 0.128 | 5 / 8 / 9 | 0.392 / 0.492 / 0.269 | 0.167 / 0.236 / 0.284 |
| MQL4GRec image level 1 | 84 / 97 / 101 | 0.114 / 0.101 / 0.135 | 12 / 15 / 8 | 0.476 / 0.552 / 0.229 | 0.359 / 0.411 / 0.255 |
| MQL4GRec merged (better of the two ranks) | — | — | 4 / 6 / 4 | 0.346 / 0.412 / 0.218 | 0.105 / 0.149 / 0.133 |
| TIGER text level 1 | 86 / 84 / 99 | 0.053 / 0.044 / 0.119 | 9 / 12 / 9 | 0.386 / 0.496 / 0.261 | 0.318 / 0.360 / 0.291 |
| TIGER image level 1 | 144 / 104 / 115 | 0.053 / 0.044 / 0.091 | 24 / 17 / 9 | 0.514 / 0.587 / 0.195 | 0.533 / 0.451 / 0.316 |

Share of users / HR@10 of the final list, by the rank of the true first code (Figure 5):

| dataset | model | rank 1 | 2–5 | 6–20 | 21–50 | > 50 |
|---|---|---|---|---|---|---|
| Arts | MD-MFD shared | 0.124 / 0.652 | 0.123 / 0.241 | 0.195 / 0.107 | 0.187 / 0.014 | 0.370 / 0.000 |
| Arts | MQL4GRec text | 0.216 / 0.392 | 0.298 / 0.087 | 0.319 / 0.025 | 0.166 / 0.000 | 0.000 / 0.000 |
| Arts | MQL4GRec image | 0.153 / 0.476 | 0.183 / 0.159 | 0.306 / 0.071 | 0.260 / 0.000 | 0.099 / 0.000 |
| Arts | MQL4GRec merged | 0.283 / 0.346 | 0.316 / 0.077 | 0.296 / 0.016 | 0.105 / 0.000 | 0.000 / 0.000 |
| Instruments | MD-MFD shared | 0.109 / 0.761 | 0.094 / 0.234 | 0.183 / 0.134 | 0.210 / 0.029 | 0.404 / 0.000 |
| Instruments | MQL4GRec text | 0.169 / 0.492 | 0.231 / 0.116 | 0.364 / 0.047 | 0.230 / 0.000 | 0.006 / 0.000 |
| Instruments | MQL4GRec image | 0.148 / 0.552 | 0.148 / 0.146 | 0.294 / 0.082 | 0.276 / 0.000 | 0.135 / 0.000 |
| Instruments | MQL4GRec merged | 0.227 / 0.412 | 0.273 / 0.100 | 0.351 / 0.027 | 0.147 / 0.000 | 0.003 / 0.000 |
| Games | MD-MFD shared | 0.084 / 0.414 | 0.160 / 0.264 | 0.259 / 0.111 | 0.210 / 0.010 | 0.287 / 0.000 |
| Games | MQL4GRec text | 0.139 / 0.269 | 0.245 / 0.161 | 0.331 / 0.063 | 0.206 / 0.000 | 0.079 / 0.000 |
| Games | MQL4GRec image | 0.164 / 0.229 | 0.259 / 0.147 | 0.322 / 0.066 | 0.189 / 0.000 | 0.066 / 0.000 |
| Games | MQL4GRec merged | 0.252 / 0.218 | 0.320 / 0.121 | 0.295 / 0.027 | 0.113 / 0.000 | 0.020 / 0.000 |

- **Granularity, not predictability.** *s* is about as predictable as MQL4GRec's level 1 (similar normalized gain) but has 2.5–4.7 times as many codes. It is worth more when right
  (HR@10 0.41–0.76 at rank 1, against 0.23–0.55 for MQL4GRec's single lists) and costs more when missed (50–61% of users have it beyond rank 20).
- **The difference is smallest on Games**, where MQL4GRec's first codes are finer (101–103 codes).
- ***s* cuts across coarse partitions.** NMI with every other partition is 0.43–0.49. For users that only MQL4GRec hits, wrong *s* codes ranked above the target lie in the target's coarse text region 2–2.7 times more often than chance.
- **Plot data:** `docs/data/granularity_by_rank.csv` in the repo (per rank); bucketed `mmgen_runs/geo/r28/granularity_by_bucket.csv`; ranks are 1-based.

src: MFD §28.3 (same analysis as §22.4, which used an earlier variant); seed 42.

### 8.2 Repeat- vs new-interest users (MD-MFD, seed 42, test)

"Repeat" = the target's shared code *s* occurs in the user's history.

| dataset | repeat share | repeat: MD-MFD / MQL4GRec HR@10 | new: MD-MFD / MQL4GRec HR@10 | true *s* median rank, new users |
|---|---|---|---|---|
| Arts | 0.190 | 0.391 / 0.369 | 0.0743 / 0.0699 | 40 |
| Instruments | 0.127 | 0.386 / 0.372 | 0.0991 / 0.0949 | 41 |
| Games | 0.170 | 0.227 / 0.197 | 0.0835 / 0.0820 | 27 |

- **Repeat users carry the largest margin:** +0.014 to +0.030 HR@10.
- **New-interest users still gain:** +0.0015 to +0.0043.
- **The recipe step closes the old gap.** Without EMA (MD-MFD w/o EMA), Games new-interest users were below MQL4GRec (0.0792 vs
  0.0820); with EMA they are above. An earlier variant (with a view-consistency loss) lost to MQL4GRec on new-interest users on every checkpoint.

src: `mmgen_runs/geo/r25_report.json` → `r25_sel__ema999hr/datasets/<D>/e6` (data of MFD §25.2); earlier variant: MFD §22.6; seed 42.

---

## 9. Appendix-only items

- **Test-time view ensemble** (history also encoded in text and image views; the *s* term combines the three with weights chosen on
  validation; 2 extra encoder + first-step passes):
  - MD-MFD + ensemble − MD-MFD: +0.0007 [+0.0003, +0.0010] HR@10, +0.0004 NDCG@10 (3 × 3);
  - means: Arts 0.1336 / 0.0975, Instruments 0.1363 / 0.1050, Games 0.1075 / 0.0566.
  - Not part of the main method. src: MFD §25.9.
- **MACRec + EMA:** done; no pooled test gain over MACRec (§3, after MQL4GRec + EMA). src: MFD §25.6.
- **Early-fusion details:**
  - concat = raw LLaMA ‖ CLIP;
  - normalized concat = each half L2-normalized, joint vector scaled to TIGER (text)'s mean norm;
  - cross-attention variant: §6.2.
  - An unscaled normalized concat collapsed the codebook (not trained). src: BASELINE §10; MFD §25.10.
- **Per-seed numbers:**
  - MD-MFD test HR@10, Arts 0.1343 / 0.1318 / 0.1325, Instruments 0.1355 / 0.1369 / 0.1353, Games 0.1079 / 0.1060 / 0.1062 (seeds
    42 / 43 / 44; NDCG@10 per seed: Arts 0.0979 / 0.0955 / 0.0975, Instruments 0.1045 / 0.1051 / 0.1049, Games 0.0569 / 0.0556 / 0.0562);
  - all metrics per seed: `docs/data/r25_main_test_per_seed.csv` (from `geo/r25_main.json`); mean ± std: `docs/data/r25_main_test.csv`;
  - baselines per seed in BASELINE §2.
  - src: MFD §25.5, §25.8.
- **MACRec reproduction gap** (our MACRec = official code with the paper's configuration, `macrecpaper`; 3-seed mean, test, vs
  MACRec Table 2):

  | dataset | metric | ours (3 seeds) | MACRec paper | abs. gap | rel. gap |
  |---|---|---|---|---|---|
  | Arts | HR@10 | 0.1255 | 0.1329 | -0.0074 | -5.6% |
  | Arts | NDCG@10 | 0.0893 | 0.0953 | -0.0060 | -6.3% |
  | Instruments | HR@10 | 0.1310 | 0.1363 | -0.0053 | -3.9% |
  | Instruments | NDCG@10 | 0.1011 | 0.1046 | -0.0035 | -3.4% |
  | Games | HR@10 | 0.1020 | 0.1078 | -0.0058 | -5.4% |
  | Games | NDCG@10 | 0.0539 | 0.0565 | -0.0026 | -4.5% |

  **Statement for the paper:** "We reproduce MACRec with its official repository under both the shipped configuration and the
  configuration reported in the paper; neither reaches the reported numbers (gap 3.4–6.3% under the paper configuration, larger under
  the shipped one). We report the paper-configuration results, averaged over 3 seeds, in the main table."

  What was done, for a reviewer (all from BASELINE §1, §6, §7, §12):
  - **Shipped configuration** (`cross_index/run_rqvae.sh` exactly as in the repository). Instruments, seed 42: test HR@10 / NDCG@10
    0.1221 / 0.0949 vs 0.1363 / 0.1046 reported (−10.4% / −9.3%). It was not extended to Arts / Games or more seeds, because the paper
    configuration is closer.
    - The script applies the cross-modal contrast on all RQ levels (`begin_cross_layer 0`), not on levels 2–3 as the paper describes.
    - `main.py` parses the contrast-weight flags but never passes them to the model, so defaults 1.0 / 1.0 / 0.001 apply instead of
      the paper's 0.1 / 0.1 / 0.001.
  - **Paper configuration** (`macrecpaper`, used in the main table). Contrast on levels 2–3 with weights 0.1 / 0.1 / 0.001. These are
    applied through a wrapper that sets the constructor defaults; no repository file is edited.
    - The rest is the repository's own settings: tokenizer 1,000 epochs, fine-tuning lr 1e-3, effective batch 4,096 (one GPU with
      gradient accumulation 4 = the repository's 2 GPUs × accumulation 2).
    - 3 seeds on all three datasets.
  - **Checks that rule out the obvious causes:**
    - dataset statistics match the paper exactly;
    - split, full ranking and trie beam search (20 beams) are the same code path as our MQL4GRec, which reproduces its paper (0.0%
      to +1.4% HR@10);
    - the paper configuration's Instruments tokenizer collision rates (2.54% / 3.17%) match the published 2.38% / 3.23% (the shipped
      one gives 0.58% / 2.64%);
    - all SIDs are unique;
    - training early-stops at epochs 101–131 of a 200-epoch cap;
    - a learning-rate check (lr 2e-3, and lr 1e-3 with batch 1,024) is worse than the repository's own setting (§3).

  The main table reports our own reproduced numbers. The paper's numbers are listed here for reference. src: BASELINE §1, §2, §6, §7,
  §12, §13; `paper_main_table.py`.
- **Draft paper text** (numbers checked against the generated table and MACRec Table 2):
  - Table note: "† Numbers reported by MACRec, identical to those in MQL4GRec. The original MISSRec paper pre-trains on five other
    Amazon domains; the setup behind the reported numbers on these splits is not documented. All models we train use target-domain
    data only."
  - Main text: "MD-MFD achieves the best result in 12 of the 15 dataset–metric cells. The exceptions are MISSRec† on Instruments
    HR@10 (0.1361 vs. 0.1359) and Games HR@5 (0.0674 vs. 0.0658), and our reproduced MQL4GRec on Games HR@1 (0.0205 vs. 0.0203;
    the difference is not significant)."
- **Plug-in:** MD-RQ-VAE IDs split into a text view [*s t₁ t₂*] and an image view [*s v₁ v₂*] and trained with MQL4GRec's exact
  multi-task recipe lose to MQL4GRec (merged test HR@10 −0.0055 Instruments, −0.0095 Arts, −0.0083 Games, seed 42, CIs < 0). src: PLUGIN_REPORT,
  AGENTS §1; Games: MFD §27.

---

### 9.x MusicRec-style tokenizer (draft; seed 42; src: MFD §27)

*Draft appendix paragraph.* MusicRec (Zhao et al., AAAI 2026) also splits item identifiers into shared and modality-specific codes, but it has no public code and adds collaborative signals from a pre-trained
SASRec, so its reported numbers are not comparable with our content-only setting. We therefore reimplement its tokenizer from the paper without the collaborative alignment (two shared levels on the projected
concatenation of both modalities, then two text-specific and two image-specific levels on the two halves of the remaining residual) and train the resulting identifiers with MQL4GRec's multi-task recipe,
exactly as in our plug-in experiment, so that only the tokenizer changes. The MusicRec-style tokenizer
is below MQL4GRec on all three datasets (test HR@10 −0.0145 on Arts, −0.0060 on Instruments, −0.0164 on Games) and below MD-MFD (−0.0221, −0.0114, −0.0227); all paired 95% confidence intervals exclude zero.
It is also below the MD-RQ-VAE plug-in on Arts and Games, and not significantly different from it on Instruments. The plug-in itself is below MQL4GRec on all three datasets.
This tests a MusicRec-style tokenizer, not MusicRec itself.

Test HR@10 / NDCG@10, seed 42:

| tokenizer / method | Arts | Instruments | Games |
|---|---|---|---|
| MusicRec-style tokenizer (our reimplementation) | 0.1122 / 0.0796 | 0.1241 / 0.0965 | 0.0852 / 0.0459 |
| MD-RQ-VAE plug-in (1+2+2) | 0.1172 / 0.0826 | 0.1246 / 0.0975 | 0.0932 / 0.0490 |
| MQL4GRec | 0.1267 / 0.0897 | 0.1301 / 0.0998 | 0.1016 / 0.0544 |
| MD-MFD | 0.1343 / 0.0979 | 0.1355 / 0.1045 | 0.1079 / 0.0569 |

Paired differences [95% CI]:

| difference | metric | Arts | Instruments | Games |
|---|---|---|---|---|
| MusicRec-style − MQL4GRec | HR@10 | −0.0145 [−0.0174, −0.0115] | −0.0060 [−0.0094, −0.0027] | −0.0164 [−0.0190, −0.0138] |
| MusicRec-style − MQL4GRec | NDCG@10 | −0.0101 [−0.0119, −0.0083] | −0.0033 [−0.0052, −0.0014] | −0.0085 [−0.0099, −0.0071] |
| plug-in − MQL4GRec | HR@10 | −0.0095 [−0.0122, −0.0064] | −0.0055 [−0.0088, −0.0023] | −0.0083 [−0.0107, −0.0060] |
| plug-in − MQL4GRec | NDCG@10 | −0.0071 [−0.0088, −0.0054] | −0.0023 [−0.0041, −0.0005] | −0.0054 [−0.0067, −0.0041] |
| MusicRec-style − MD-MFD | HR@10 | −0.0221 [−0.0252, −0.0189] | −0.0114 [−0.0150, −0.0078] | −0.0227 [−0.0254, −0.0199] |
| MusicRec-style − MD-MFD | NDCG@10 | −0.0183 [−0.0203, −0.0163] | −0.0080 [−0.0101, −0.0060] | −0.0109 [−0.0124, −0.0095] |
| plug-in − MD-MFD | HR@10 | −0.0171 [−0.0200, −0.0141] | −0.0109 [−0.0141, −0.0078] | −0.0147 [−0.0170, −0.0122] |
| plug-in − MD-MFD | NDCG@10 | −0.0153 [−0.0171, −0.0134] | −0.0070 [−0.0087, −0.0052] | −0.0078 [−0.0090, −0.0066] |
| MusicRec-style − plug-in | HR@10 | −0.0050 [−0.0078, −0.0021] | −0.0005 [−0.0040, +0.0029] | −0.0080 [−0.0106, −0.0056] |
| MusicRec-style − plug-in | NDCG@10 | −0.0030 [−0.0047, −0.0012] | −0.0010 [−0.0030, +0.0008] | −0.0031 [−0.0045, −0.0018] |

Collision rate of the full identifier before reassignment (Arts / Instruments / Games): MusicRec-style 1.30% / 0.74% / 1.32%, MD-RQ-VAE 0.57% / 0.38% / 1.02%. MusicRec-style codes used: 256 of 256 at every
level, except 255 at the first shared level on Instruments. The implementation choices the paper leaves open are listed in MFD §27.

## 10. Mapping and choices

### 10.1 Internal code → paper name

| internal | paper name |
|---|---|
| F = `r25_sel__ema999hr` (P1a + lr 2e-3 + EMA 0.999 + checkpoint by validation HR@10) | MD-MFD |
| MD-RQ-VAE (v1 1+2+2, `md122_a05_ep500_reassign`) | MD-RQ-VAE |
| MFD | MFD (Modality-Factorized Decoding) |
| f / t1 t2 / i1 i2 | *s* / *t₁ t₂* / *v₁ v₂* |
| K_f | *K* |
| M = `r24_lr2e3` | MD-MFD w/o EMA (also no HR checkpoint: checkpoint by validation loss) |
| P1a = `mfd122_mv_geoP1a` (lr 5e-4) | MD-MFD w/o training recipe |
| V2-MFD = `mfd122_mv_geoV2`; `r25_sel_noitem` | MD-MFD w/o item-level encoder (lr 5e-4, ladder) / (final recipe, §5.2) |
| P1a-noinit = `r24_noinit`; `r25_sel_noinit` | MD-MFD w/o codebook-initialized embeddings |
| `r25_sel_nomv` | MD-MFD w/o multi-view history |
| MD chain decoder (`md122_a05_ep500_reassign` baseline path; `mdmv122` with multi-view) | MD-RQ-VAE + sequential decoding |
| MFD + multi-view (`mfd122_mv`) | ladder step "+ MFD + multi-view history" |
| A / B | TIGER (text) / TIGER (image) |
| C (`mql`) | MQL4GRec |
| D (`macrecpaper`) | MACRec |
| E-raw / E-norm (`fnormj`) / E-attn (`feattn`) | Early fusion (concat) / (normalized concat) / (cross-attention) |
| `mqltext` / `mqlimage` | MQL4GRec IDs, sequence-only training |
| C + EMA (`mql_ema__emahr`) | MQL4GRec + EMA |
| D + EMA | MACRec + EMA |
| 1c | test-time view ensemble |
| P1a-opt | MD-MFD inference (our implementation) |
| C-fast / C-opt | MQL4GRec (GPU-constrained beam search, output-identical) / beam-search compute lower bound |
| E4 / E6 | granularity analysis / repeat- vs new-interest analysis |
| A01 | "earlier variant with a view-consistency loss" (not in this report's results) |
| plug122 | plug-in (§9) |
| musicrec | MusicRec-style tokenizer (§9.x) |
| (none: not run by us) | BERT4Rec, SASRec, FDSA, S3-Rec, MISSRec, P5-CID, VIP5 = reported in MACRec (§4.4) |
| `ema999loss`, `avg5`, `hr`, `ema9999hr` | checkpoint rules of §5.4 |

### 10.2 Paper section → source

| this report | source |
|---|---|
| §0 | all below |
| §1 | BASELINE §8; MFD §19.2, §25.2, §25.8 |
| §2.1 | MDRQVAE.md A1–A2; MDRQVAE_REPORT §2, §4, §5, §7 |
| §2.2–2.5 | MFD §19.3, §19.4, §19.7, §14, §24.7.2 |
| §2.6 | MFD §24.7.2, §25.0, §25.2; AGENTS §6 |
| §2.7 | MFD §23.2, §23.3 |
| §3 | BASELINE §0–§2, §12; MFD §24.4, §24.5, §25.6, §25.8 |
| §4 | MFD §25.5, §25.8; §4.4 BASELINE §13 |
| §5.1 | MDRQVAE_REPORT §5, §5.1; MFD §19.10, §24.6.1, §24.7.5, §25.8 |
| §5.2 | MFD §25.7 |
| §5.3 | MFD §24.6, §24.6.1 |
| §5.4 | MFD §25.2 |
| §6 | MDRQVAE_REPORT §4, §5, §5.2; BASELINE §10, §11; MFD §25.10 |
| §7 | MFD §19.9, §23.3–§23.11, §24.7.5, §28.2 |
| §8 | MFD §28.3 (§22.4), §22.6; `geo/r25_report.json` |
| §9 | MFD §25.5, §25.9, §25.10, §27; BASELINE §10; PLUGIN_REPORT |

### 10.3 Choices made while writing this report
- **Main-line membership.**
  - The plug-in is in §9 only (one line, and as a reference row in §9.x).
  - The view-disagreement observation (optional) is left out: it was measured with the excluded view-consistency variant.
  - §13 task mix, dense head, smoothing, region prior, auxiliary heads, E7–E10, A01 / C033 / combos, capacity, T2 schedules,
    Track B, soft labels and f-loss weighting are excluded as instructed.
- **Main-table convention (user, 2026-12-17).** † reported rows (MACRec Table 2, only for methods we did not run) form a block
  above our reproduced baselines; bold / underline are taken over all rows incl. †. The table is generated by
  `sbatch/tools/paper_main_table.py`, never hand-edited.
- **12 vs 13 of 15.** The requested sentence said 13 of 15. The generated table gives 12 of 15 over all rows: our reproduced
  MQL4GRec is above MD-MFD on Games HR@1 (a tie by its CI). 13 of 15 holds against the † rows alone. The draft text uses 12 of 15.
- **TIGER (text) row.** The main row is its own lr (5e-4), selected on pooled 3-dataset validation; lr 1e-3 (the Arts + Instruments
  choice) is a side row.
- **Ladder.**
  - The "+ MFD + multi-view" row is at *K* = 100; it was never evaluated at *K* = 50.
  - The codebook-init row uses the *K* = 50 re-evaluation of V2-MFD.
  - The ladder is seed 42 for the first three rows and 3-seed means (seed 42 in brackets) from row 4 on.
- **"MD-MFD w/o EMA" = M.** It also lacks the HR checkpoint (it uses the loss checkpoint). This is stated in §10.1 rather than
  renamed.
- **Granularity analysis.** First measured on an earlier variant (A01), re-run on MD-MFD in round 28 (MFD §28.3). The repeat/new analysis
  uses MD-MFD's own seed-42 data.
- **Latency.** MD-MFD's latency is the measured MD-MFD-w/o-training-recipe latency (same architecture and inference; equality
  checked on MD-MFD w/o EMA). MD-MFD's own EMA checkpoint was not separately timed.
- **Training steps.** MD-MFD's steps in §2.6 are computed as epochs run × steps per epoch (no separate log extraction).
