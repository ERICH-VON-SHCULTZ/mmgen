# Baseline reproduction report: TIGER, MQL4GRec, MACRec on Amazon 2018

Date: 2026-10-26; TIGER A/B 3-seed results on all datasets added 2026-10-28.
All numbers below are read from `/scratch/yw8866/mmgen_runs/baselines/baselines_all.json`
(written by `sbatch/tools/collect_baselines.py`). Each run directory also holds `run_summary.json`.

Protocol for every number:
- full ranking over all items, trie-constrained beam search, 20 beams;
- checkpoint selected on validation loss (early stopping, patience 10), metrics reported on test;
- "matched" means within 5% relative of the published HR@10 **and** NDCG@10;
- C and D are judged on the merged list (MQL4GRec / MACRec `ensemble.py`).

No cross-domain pre-training was used. No hyperparameter was tuned after seeing a result.

---

## 0. Decisions (recorded 2026-10-26)

1. **TIGER:** our reproduction is accepted as is. The paper's TIGER numbers, which we do not reach,
   are reported next to ours. The TIGER tokenizer and training settings are our own reading of the
   paper, because neither repo ships a TIGER setup.
2. **MACRec:** the paper setting (`macrecpaper`: cross-modal contrast on layers 2 and 3 only,
   weight 0.1; reconstruction 0.001 and the other weights as in the paper) is the official MACRec
   baseline. The repo-as-shipped setting (`macrec`) is recorded as a deviation that misses.
3. **MACRec on Arts and Games:** accepted and reported as is, next to the published numbers. The
   authors will not be contacted. Our MACRec ties our MQL4GRec on all three datasets.
4. **Reference numbers:** our own reproduced numbers are the reference for all comparisons;
   published numbers are listed alongside them.
5. **Data and features are frozen:** all datasets stay exactly as now, including the Games banner
   images, and every baseline uses the current text and image features.

---

## 1. Status

| baseline | Instruments | Arts | Games |
|---|---|---|---|
| A TIGER-text | **miss**, 3 seeds (−5.5% / −7.8%) | **miss**, 3 seeds (−15.5% / −18.0%) | **match**, 3 seeds (+3.3% / +4.1%) |
| B TIGER-image | 3 seeds, no published target | 3 seeds, no published target | 3 seeds, no published target |
| E-norm early fusion (rescaled, official) | seed 42, no published target | seed 42 | seed 42 |
| E-raw early fusion | seed 42 | seed 42 | seed 42 |
| C MQL4GRec (no pre-training) | **match**, 3 seeds | **match**, 3 seeds | **match**, 3 seeds |
| D MACRec, spec / paper setting (`macrecpaper`) | **match**, 3 seeds | **miss**, 3 seeds (−5.6% / −6.3%) | **miss**, 3 seeds (−5.4% / −4.5%) |
| D MACRec, repo as shipped (`macrec`) | **miss**, 1 seed (−10.4% / −9.3%) | not run | not run |

`macrecpaper` follows the task spec and the MACRec paper (cross-modal contrast on layers 2–3,
weights 0.1 / 0.1 / 0.001). `macrec` is the repo's `run_rqvae.sh` exactly as shipped, which uses
contrast on all layers and silently ignores the weight flags (see §6). `macrecpaper` is the
baseline that was extended; `macrec` is kept as a recorded variant.

---

## 2. Results per dataset (TEST, mean ± std over seeds 42/43/44)

C and D: merged list. A and B: their single list. Gap = mean / target − 1.

### Instruments

| baseline | n | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | target HR@10 / NDCG@10 | gap |
|---|---|---|---|---|---|---|---|---|
| A TIGER-text | 3 | 0.0669 ± 0.0013 | 0.0940 ± 0.0011 | 0.1154 ± 0.0022 | 0.0807 ± 0.0012 | 0.0876 ± 0.0015 | 0.1221 / 0.0950 | −5.5% / −7.8% |
| B TIGER-image | 3 | 0.0696 ± 0.0006 | 0.0937 ± 0.0020 | 0.1139 ± 0.0019 | 0.0818 ± 0.0015 | 0.0883 ± 0.0014 | — | — |
| C MQL4GRec | 3 | 0.0787 ± 0.0006 | 0.1069 ± 0.0005 | 0.1310 ± 0.0012 | 0.0929 ± 0.0007 | 0.1006 ± 0.0008 | 0.1291 / 0.0997 | +1.4% / +0.9% |
| D MACRec (spec) | 3 | 0.0785 ± 0.0012 | 0.1082 ± 0.0009 | 0.1310 ± 0.0009 | 0.0938 ± 0.0008 | 0.1011 ± 0.0009 | 0.1363 / 0.1046 | −3.9% / −3.4% |
| D MACRec (repo) | 1 | 0.0747 | 0.1020 | 0.1221 | 0.0885 | 0.0949 | 0.1363 / 0.1046 | −10.4% / −9.3% |

Extra TIGER references (MQL4GRec Table 2, Instruments): without user token 0.1216 / 0.0958
(A: −7.0% / −10.3%); with reassignment 0.1277 / 0.0987 (A: −11.4% / −13.0%).

Per seed (HR@10 / NDCG@10):
- A: 0.1131 / 0.0859, 0.1157 / 0.0884, 0.1173 / 0.0885 (best epochs 107, 128, 172).
- B: 0.1120 / 0.0867, 0.1141 / 0.0890, 0.1156 / 0.0893.
- C: 0.1301 / 0.0998, 0.1324 / 0.1013, 0.1304 / 0.1008.
- D (spec): 0.1321 / 0.1021, 0.1304 / 0.1005, 0.1306 / 0.1007.

### Arts

| baseline | n | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | target | gap |
|---|---|---|---|---|---|---|---|---|
| A TIGER-text | 3 | 0.0407 ± 0.0040 | 0.0763 ± 0.0056 | 0.0986 ± 0.0068 | 0.0589 ± 0.0049 | 0.0661 ± 0.0052 | 0.1167 / 0.0806 | −15.5% / −18.0% |
| B TIGER-image | 3 | 0.0425 ± 0.0026 | 0.0739 ± 0.0017 | 0.0957 ± 0.0015 | 0.0587 ± 0.0020 | 0.0657 ± 0.0019 | — | — |
| C MQL4GRec | 3 | 0.0624 ± 0.0011 | 0.0996 ± 0.0011 | 0.1262 ± 0.0012 | 0.0813 ± 0.0011 | 0.0898 ± 0.0011 | 0.1254 / 0.0898 | +0.6% / +0.0% |
| D MACRec (spec) | 3 | 0.0621 ± 0.0015 | 0.0987 ± 0.0026 | 0.1255 ± 0.0027 | 0.0807 ± 0.0020 | 0.0893 ± 0.0021 | 0.1329 / 0.0953 | −5.6% / −6.3% |

Per seed HR@10: A 0.0931, 0.0964, 0.1061 (the largest seed spread of any baseline); B 0.0949, 0.0949,
0.0974; C 0.1267, 0.1270, 0.1248; D 0.1277, 0.1224, 0.1264.

### Games

| baseline | n | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | target | gap |
|---|---|---|---|---|---|---|---|---|
| A TIGER-text | 3 | 0.0178 ± 0.0007 | 0.0552 ± 0.0011 | 0.0885 ± 0.0018 | 0.0365 ± 0.0009 | 0.0471 ± 0.0011 | 0.0857 / 0.0453 | +3.3% / +4.1% |
| B TIGER-image | 3 | 0.0157 ± 0.0010 | 0.0485 ± 0.0022 | 0.0782 ± 0.0030 | 0.0319 ± 0.0015 | 0.0415 ± 0.0018 | — | — |
| C MQL4GRec | 3 | 0.0205 ± 0.0003 | 0.0627 ± 0.0014 | 0.1007 ± 0.0008 | 0.0415 ± 0.0009 | 0.0537 ± 0.0007 | 0.1007 / 0.0538 | −0.0% / −0.2% |
| D MACRec (spec) | 3 | 0.0202 ± 0.0007 | 0.0623 ± 0.0007 | 0.1020 ± 0.0019 | 0.0412 ± 0.0006 | 0.0539 ± 0.0010 | 0.1078 / 0.0565 | −5.4% / −4.5% |

Per seed HR@10: A 0.0873, 0.0877, 0.0906; B 0.0767, 0.0817, 0.0763 (image is weakest on Games,
where 25% of items share an image file with another item, §8).

Validation metrics for every run and list are in `baselines_all.json` (`runs.<D>/<B>/<seed>.valid`).
Validation is consistently higher than test (e.g. Instruments C merged valid HR@10 0.1594 vs test 0.1310).

---

## 3. Single-modality lists vs merged (TEST, 3-seed mean, HR@10 / NDCG@10)

| dataset | baseline | text list | image list | merged |
|---|---|---|---|---|
| Instruments | C MQL4GRec | 0.1275 / 0.0984 | 0.1287 / 0.0988 | 0.1310 / 0.1006 |
| Instruments | D MACRec (spec) | 0.1302 / 0.0997 | 0.1285 / 0.0992 | 0.1310 / 0.1011 |
| Instruments | D MACRec (repo), 1 seed | 0.1206 / 0.0941 | 0.1206 / 0.0937 | 0.1221 / 0.0949 |
| Arts | C MQL4GRec | 0.1212 / 0.0860 | 0.1217 / 0.0871 | 0.1262 / 0.0898 |
| Arts | D MACRec (spec) | 0.1218 / 0.0861 | 0.1211 / 0.0866 | 0.1255 / 0.0893 |
| Games | C MQL4GRec | 0.0965 / 0.0513 | 0.0970 / 0.0514 | 0.1007 / 0.0537 |
| Games | D MACRec (spec) | 0.0976 / 0.0513 | 0.0975 / 0.0516 | 0.1020 / 0.0539 |

The merge adds +0.0008 to +0.0045 HR@10 over the better single list. The text and image lists are
within 0.002 of each other in every row.

---

## 4. Tokenizer diagnostics

Collision rate = share of items whose code tuple is not unique **before** reassignment (or, for
TIGER, before the appended index). After reassignment / the appended index **every SID is unique
in every tokenizer** (`all_unique = true`).

| dataset | tokenizer | text collision | image collision | text utilization per level | image utilization per level |
|---|---|---|---|---|---|
| Instruments | A/B TIGER (3×256 + index) | 6.08% (max group 15) | 6.13% (max group 10) | [84, 239, 254] | [104, 256, 256] |
| Instruments | E-norm (fused, 3×256 + index) | 5.33% (max group 6) | (one fused SID) | [67, 221, 248] | — |
| Instruments | E-raw (fused) | 8.02% (max group 13) | (one fused SID) | [73, 237, 248] | — |
| Instruments | C MQL4GRec (4×256) | 2.42% | 3.31% | [58, 225, 243, 256] | [97, 256, 256, 256] |
| Instruments | D MACRec spec | 2.54% | 3.17% | [98, 252, 255, 255] | [120, 256, 256, 256] |
| Instruments | D MACRec repo | 0.58% | 2.64% | [204, 256, 256, 256] | [227, 256, 256, 256] |
| Arts | A/B TIGER | 9.78% (max group 25) | 6.98% (max group 63) | [86, 254, 256] | [144, 256, 256] |
| Arts | E-norm (fused) | 7.33% (max group 16) | (one fused SID) | [42, 248, 255] | — |
| Arts | C MQL4GRec | 3.75% | 5.10% | [55, 238, 245, 256] | [84, 256, 256, 256] |
| Arts | D MACRec spec | 4.43% | 5.07% | [70, 245, 255, 256] | [99, 256, 256, 256] |
| Games | A/B TIGER | 9.06% (max group 13) | 27.79% (max group 2,290) | [99, 256, 256] | [115, 256, 256] |
| Games | E-norm (fused) | 12.59% (max group 105) | (one fused SID) | [38, 252, 256] | — |
| Games | C MQL4GRec | 2.34% | 25.75% | [103, 235, 244, 256] | [101, 256, 256, 256] |
| Games | D MACRec spec | 2.86% | 25.76% | [73, 240, 253, 256] | [69, 252, 256, 256] |

Published Instruments references: MACRec 2.38% / 3.23%, MQL4GRec 2.76% / 3.71%.
D spec (2.54 / 3.17) is the closest to MACRec's figures; D repo (0.58 / 2.64) is far from them.
The Games image collision rate is a data property (§8), not a tokenizer property.

---

## 5. Inference cost

Each list is one trie-constrained beam search: **5 decoder forward passes per user** (4 SID tokens +
EOS), 20 beams, so 100 beam-hypothesis evaluations per user. Test batch size 64. C and D run two
searches (text, image) plus a CPU merge.

| dataset (test users) | per search, ms/user | per search, wall | merge (C/D) | GPU |
|---|---|---|---|---|
| Instruments (17,112) | 21.5–22.3 | 368–382 s | 1.7–1.8 s | H200 |
| Arts (22,171) | 21.3–21.8 / 17.2–17.3 / 26.3–26.9 | 473–483 / 382–384 / 584–596 s | 1.8–2.5 s | H200 / H100 / A100 |
| Games (42,259) | 20.9–21.3 / 17.5–17.7 | 885–898 / 738–748 s | 3.3–4.1 s | H200 / H100 |

E-norm / E-raw (one list, 4 SID tokens): 5 passes, 20.7–21.7 ms/user on H200 on all three datasets,
the same as A/B.

So a C or D prediction costs 2 × 5 = 10 decoder passes per user (≈ 2 × 21.7 ms on H200) versus
5 for TIGER. The same GPU type gives the same ms/user across baselines; the differences between
rows come from the GPU type (H100 fastest here, A100 slowest). The search keeps the GPU only
about 12% busy at batch 64.

The valid **text-list** cost files of the five Instruments seed-42 runs came from a job that ran five
searches concurrently (≈ 470 ms/user, H100). They are contended and must not be used as cost.

Training (all packed several runs per GPU, so wall time is **contended**, not solo):

| dataset | baseline | epochs run | selected epoch | train wall (h) | peak GPU mem (GB) | pack job |
|---|---|---|---|---|---|---|
| Instruments | A TIGER-text | 117 | 107 | 1.17 | 3.12 | 20637308 (5 runs) |
| Instruments | B TIGER-image | 123 | 113 | 1.21 | 3.12 | 20637308 |
| Instruments | C seeds 42/43/44 | 102 / 114 / 109 | 92 / 104 / 99 | 2.20 / 2.58 / 2.57 | 3.27 | 20637308, 20806461 (4 runs) |
| Instruments | D spec seeds 42/43/44 | 106 / 123 / 112 | 96 / 113 / 102 | 3.40 / 3.97 / 3.85 | 12.75 | 20637308, 20806461 |
| Instruments | D repo | 144 | 134 | 3.77 | 12.76 | 20637308 |
| Arts | C seeds 42/43/44 | 120 / 128 / 138 | 110 / 118 / 128 | 5.00 / 5.43 / 5.53 | 3.27 | 20839400 (6 runs) |
| Arts | D spec seeds 42/43/44 | 111 / 120 / 112 | 101 / 110 / 102 | 7.96 / 8.07 / 7.96 | 12.74 | 20839400 |
| Games | C seeds 42/43/44 | 149 / 132 / 139 | 139 / 122 / 129 | 14.89 / 13.87 / 13.79 | 3.28 | 20839401 (6 runs) |
| Games | D spec seeds 42/43/44 | 119 / 141 / 119 | 109 / 131 / 109 | 18.83 / 19.42 / 18.83 | 12.73 | 20839401 |

All training ran on H100 80GB; packed jobs held the GPU at 97–99.8% utilization.
Peak memory is the PyTorch peak per process. D needs about 4× the memory of C (per-device batch
1024 vs 256 plus the contrastive head).

Tokenizer jobs: Instruments all tokenizers 20617400 (58 min); Arts/Games C 20806460 (C finished,
job then cancelled during k-means, §6); k-means 20813948 (CPU, 17 min); Arts/Games D 20813949 (41 min).

Eval jobs: Instruments 20802837, 20819917, 20839355; Arts 20890965–20890970; Games 20917360–20917371.
Each run's `config_eval.json` records its eval job id and git commit.

---

## 6. Deviations from the published setup

The repos' configs were treated as the source of truth. Every known difference:

1. **One GPU instead of two.** Both repos launch `torchrun --nproc_per_node=2` with
   gradient-accumulation 2. We use grad-accum 4 on one GPU, keeping the effective batch:
   A/B/C per-device 256 → effective 1024 (lr 5e-4); D per-device 1024 → effective 4096 (lr 1e-3).
   The spec says fine-tuning batch 512; the repos' launchers give the numbers above.
2. **Learning rate per repo.** C and A/B use MQL4GRec's 5e-4; D uses MACRec's 1e-3.
3. **A/B hyperparameters.** Neither repo ships a TIGER fine-tuning setup. A/B use MQL4GRec's
   fine-tuning settings with `seqrec` only. The batch 256 comes from the default output directory
   name in MQL4GRec's `ensemble.py` (`ckpt_b256_lr0.0005...`).
4. **TIGER tokenizer is our implementation.** `macrec/cross_index/generate_indices_tiger.py`:
   MQL4GRec's single-modality RQ-VAE with 3×256 levels, argmin codes (no Sinkhorn), then a 4th
   token = index of the item within its code-tuple group. Neither repo contains this code.
5. **RQ-VAE batch 2048, not 1024.** Both repos' tokenizer scripts pass `--batch_size 2048`
   (MQL4GRec `index/scripts/run.sh`, MACRec `cross_index/run_rqvae.sh`); we follow them.
   Other tokenizer settings: AdamW lr 1e-3, weight decay 1e-4, 32-dim codes, 500 epochs
   (C, TIGER) or 1000 epochs (D), Sinkhorn ε 0.003 on C's last level only.
6. **MACRec repo bugs** (no repo file edited):
   - `run_rqvae.sh` uses `begin_cross_layer 0` (contrast on all layers), not layers 2–3;
   - `cross_index/main.py` parses `--{text,image,recon}_contrast_weight` but never passes them to
     `CrossRQVAE`, so the defaults 1.0 / 1.0 / 0.001 apply;
   - `--use_cross_rq` is `type=bool`.
   The `macrecpaper` variant sets `begin_cross_layer 2` and applies 0.1 / 0.1 / 0.001 through
   `cross_index/main_cross_weights.py` (monkeypatches the constructor defaults, then runs `main.py`).
7. **numpy 2 / torch 2.6 workarounds.** The reassignment generators run under
   `np.set_printoptions(legacy='1.25')` (their str-based dedup otherwise leaves duplicates);
   `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`; `USE_TF=0`.
8. **Plain-T5 entry point.** C uses `finetune_ext.py --model_class plain` (T5ForConditionalGeneration
   with an explicit `forward` signature, needed for HF Trainer's column filtering). MQL4GRec's own
   trainer uses the same class. D uses MACRec's `CrossModalContrastive` unchanged.
9. **Dataloader workers** = 2 per run (packing several runs per node).
10. **Images.** Downloaded by us from the Amazon-2018 meta files (§8). For imageless items, the
    Instruments CLIP rows were filled from MQL4GRec's shipped file, Arts rows with the dataset mean.
11. **Training wall time is contended** (several runs per GPU). Peak memory and epochs are unaffected.
12. **Eval GPU types differ** (H200 / H100 / A100, recorded per cost file). Metrics are unaffected.
13. **`config.json` in the run directory is overwritten** by the HF model config when the model is
    saved (same output dir). The run settings survive in `config_eval.json`, `training_args.bin`
    and the pack-job logs.

---

## 7. Diagnoses of the misses

The required order was followed: data statistics → split → features → collision handling →
beam / full ranking → schedule. Nothing was tuned.

### A TIGER-text, Instruments (−7.4% / −9.6%)

1. Data statistics: match exactly (§8).
2. Split: same data files and the same `SeqRecDataset` leave-one-out split as C, which matched.
3. Features: our LLaMA text embedding equals MQL4GRec's shipped one (max abs diff 4e-5, cosine 1.0000).
4. Collision handling: 6.08% of items collide before the appended index (max group 15), against
   2.42% for C's 4-level codes. The gap is **not** concentrated on those items. Test HR@10 split by
   whether the target item is in a TIGER collision group (673 items, 2,560 test users):
   - colliding targets: A 0.3215, C text list 0.3461, D text list 0.3531;
   - all other targets (14,552 users): A 0.0764, C 0.0886, D 0.0937.
   A is lower on both subsets, so the collision index does not explain the miss.
5. Beam / full ranking: same `eval_split.py`, trie, 20 beams as C.
6. Schedule: early stopping selected epoch 107 of 117; effective batch 1024, lr 5e-4, as C.

**Unresolved.** Neither repo contains the TIGER configuration behind the published number
(tokenizer depth, collision handling, fine-tuning settings), so our A is our reading of the TIGER
paper (deviation 3–4). TIGER-image also scores below C, consistent with A.

### D MACRec as shipped (`macrec`), Instruments (−10.4% / −9.3%)

Cause identified at step 4 (collision handling / tokenizer config): the shipped script differs from
the paper setting (deviation 6). Its collision rates (0.58% / 2.64%) are far from the published
2.38% / 3.23%, while the paper setting gives 2.54% / 3.17% and matches on Instruments.

### D MACRec spec, Arts (−5.6% / −6.3%) and Games (−5.4% / −4.5%)

1. Data statistics: match exactly.
2. Split: identical code path to C, which matches on both datasets.
3. Features: the same LLaMA / CLIP files are used by C. We cannot compare Arts / Games features to
   the authors' (MQL4GRec ships Instruments features only). Games has the duplicated-image issue (§8),
   which affects C and D alike.
4. Collision handling: all SIDs unique; collision rates are close to C's (Arts 4.43 / 5.07 vs 3.75 / 5.10).
   No published Arts / Games collision figures to compare with.
5. Beam / full ranking: same code and settings as C.
6. Schedule: early stopping at epochs 101–131, well below the 200 cap; same as on Instruments.

**Unresolved, with one consistent pattern:** on all three datasets our D equals our C within noise
(Instruments 0.1310 vs 0.1310, Arts 0.1255 vs 0.1262, Games 0.1020 vs 0.1007), while the paper
reports D above C by 5.6%, 6.0% and 7.0%. D passes on Instruments only because the paper's D–C
margin is smallest there and our C runs 1.4% above its own target. What we reproduce is MQL4GRec-level accuracy
from MACRec's pipeline; the paper's MACRec margin over MQL4GRec is not reproduced by the shipped
code with the paper's settings.

---

## 8. Data notes

- **Statistics match exactly** (users / items / interactions): Instruments 17,112 / 6,250 / 136,226;
  Arts 22,171 / 9,416 / 174,079; Games 42,259 / 13,839 / 373,514. Repeat ratio 0.0 on all three.
  MACRec's and MQL4GRec's Instruments data files are byte-identical.
- Text features: LLaMA-7B (`huggyllama/llama-7b`), mean-pooled title + description, via the repo's
  `amazon_text_emb.py`.
- Image features: CLIP ViT-L/14 on the first valid URL in `imageURLHighRes`
  (meta from `mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/`).
  - Items with no image obtainable: Instruments 2, Arts 3, Games 0.
  - First URL failed, later one used: Instruments 1, Arts 18, Games 19.
  - Instruments CLIP vs MQL4GRec's shipped file: median cosine 0.99865, but 457 / 6,250 rows have
    cosine < 0.99 (min 0.645); the images behind some URLs have likely changed since the papers.
- **Duplicated images.** Items sharing the exact same image file with another item: Instruments 164,
  Arts 425, **Games 3,475 (25.1%)**. In Games, 2,287 items' first image is the same generic banner
  (`31BDm2VqflL.jpg`, an orange abstract strip, no product). This is why Games image tokenizers
  collide 25.8% before reassignment, and the reassignment then spreads those items over arbitrary
  nearby codes. We kept the first-valid-URL rule; we do not know what the authors' download gave.
- MQL4GRec's shipped Instruments text index (`.index_lemb.json`) has only 5,988 unique SIDs for
  6,250 items; we did not use it (all our SIDs are regenerated and unique).

---

## 9. Open questions (status after the 2026-10-26 decisions)

Items 1–4 below are resolved by the decisions in §0; item 5 is still open.

1. **TIGER (A/B):** decide whether to accept A as "not reproduced" with the diagnosis above, or to
   specify a TIGER setup to follow (e.g. a public TIGER implementation's tokenizer and fine-tuning
   settings). A/B were not extended to more seeds or datasets.
2. **MACRec variant:** confirm that `macrecpaper` (spec / paper setting) is the MACRec baseline and
   `macrec` (as shipped) stays a recorded deviation.
3. **MACRec on Arts / Games:** decide whether to accept the −4.5% to −6.3% misses as the
   reproducible MACRec level (it ties MQL4GRec), or to contact the authors for their exact
   tokenizer checkpoints / index files, which would separate tokenizer from fine-tuning causes.
4. **Games images:** decide whether to keep the generic-banner images (current, follows the
   download rule) or to treat them as missing; either choice should be applied to all baselines.
5. **Security, still open:** rotate the W&B key `wandb_v1_VF5U…` found in the old GRID repo.

---

## 10. Baseline E: early-fusion TIGER (added 2026-10-28)

**What it is.** TIGER with one fused input per item: concat(text feature, image feature), then the
same RQ-VAE command (MQL4GRec `main_single.py`, 3×256, checkpoint = lowest collision) and the same
SID rule as A/B (3 codes + collision index), then the same T5 (seqrec only, one list). Only the
tokenizer input differs from A/B (`macrec/data_process/fuse_features.py`; job case
`tiger_fnormj` / `tiger_fraw` in `sbatch/baselines/run_baseline.sh`).

**Variants** (`<D>.emb-fused-*.npy`; stats in `<D>.emb-fused.stats.json`):

| variant | input | status |
|---|---|---|
| **E-norm (official, `fnormj`)** | L2-normalize text and image separately, concatenate, multiply the joint vector by c, so the joint mean length equals A's mean text length (each half ≈ c). c = mean train-item text norm / √2, computed once from training items (items[:-2]) and not tuned: Instruments 37.868 (6,240 items), Arts 37.359, Games 36.744 | done, seed 42 |
| E-raw (`fraw`) | raw concat (text norm ≈ 53.5 vs image ≈ 17.7 on Instruments: text-dominated) | Instruments seed 42; Arts/Games seed 42 (tokenizer 21335767, T5 21335768, evals 21450640/41 on H100) |
| E-norm unscaled (`fnormunscaled`) | L2-normalized halves, no scale | **failed**: codebook collapse on Instruments (levels used [49, 30, 14], collision 42.86%); not trained |
| E-norm ×53 (`fnorm`) | each half × mean text norm (joint length ≈ √2 × A's) | superseded by `fnormj` (user decision); kept as a record: test HR@10 / NDCG@10 Instruments 0.1044 / 0.0811, Arts 0.0925 / 0.0578. Job 20981380 (its seeds 43/44) was cancelled |

**Results (TEST, seed 42, one list).**

| dataset | E-norm HR@1 / HR@5 / HR@10 / NDCG@5 / NDCG@10 | E-raw HR@10 / NDCG@10 | A (3-seed) | B (3-seed) |
|---|---|---|---|---|
| Instruments | 0.0651 / 0.0877 / 0.1055 / 0.0765 / 0.0822 | 0.1132 / 0.0870 | 0.1154 / 0.0876 | 0.1139 / 0.0883 |
| Arts | 0.0275 / 0.0628 / 0.0825 / 0.0457 / 0.0520 | 0.0902 / 0.0565 | 0.0986 / 0.0661 | 0.0957 / 0.0657 |
| Games | 0.0180 / 0.0530 / 0.0843 / 0.0354 / 0.0454 | 0.0859 / 0.0448 | 0.0885 / 0.0471 | 0.0782 / 0.0415 |

E-norm is below the better of A/B on every dataset (Instruments −8.6%, Arts −16.3%, Games −4.7%
HR@10) and far below C/D. It beats B only on Games. E-raw beats E-norm on Instruments by +0.0077
HR@10, more than the seed spread, so E-raw was extended to Arts and Games (agreed rule). There E-raw
beats E-norm on Arts (+0.0077 HR@10) and ties it on Games (+0.0016 HR@10, −0.0006 NDCG@10); it stays
below A on both (Arts −0.0084, Games −0.0026 HR@10). Full E-raw metrics (HR@1 / HR@5 / HR@10 / NDCG@5 /
NDCG@10): Arts 0.0283 / 0.0692 / 0.0902 / 0.0498 / 0.0565, Games 0.0153 / 0.0529 / 0.0859 / 0.0342 / 0.0448
(5 passes; evaluated on an H100, 17.5 ms/user, not comparable to the H200 cost files).
Under the final-epoch checkpoint rule (used by MD-RQ-VAE) the E-norm Instruments index is
byte-identical to the best-collision one, and a T5 rerun gives the same numbers
(`tiger_fnormj_ep500`, 0.1055 / 0.0822).

**Diagnostics.** First-level codes used (of 256): E-norm 67 / 42 / 38 (Instruments / Arts /
Games), fewer than A (84 / 86 / 99) or B (104 / 144 / 115). First-level AMI with A and B
(`sbatch/tools/ami_first_level.py` → `baselines/<D>/tok/ami_first_level.json`; A~B for reference):

| dataset | E-norm~A | E-norm~B | E-raw~A | E-raw~B | A~B |
|---|---|---|---|---|---|
| Instruments | 0.542 | 0.515 | 0.687 | 0.344 | 0.326 |
| Arts | 0.526 | 0.400 | 0.675 | 0.287 | 0.270 |
| Games | 0.465 | 0.535 | 0.624 | 0.390 | 0.283 |

E-norm's first level mixes both modalities, leaning to text on Instruments and Arts and to image on
Games. E-raw's first level is mostly text on all three datasets (AMI with A 0.69 / 0.67 / 0.62 vs with B
0.34 / 0.29 / 0.39), as its raw norms predict. First-level codes used by E-raw: Arts 81, Games 98.

**Failed or stopped E runs.** Unscaled E-norm collapse (above, not trained); the ×53 variant
superseded; job 20981380 cancelled; eval jobs 21047067 / 21047068 reported FAILED only in their
summary step (run_baseline.sh was edited while they ran; all results files exist; jobs now run a
snapshot of the script).

---

## 11. Control: C's tokenizer with seqrec only (added 2026-10-31)

Purpose: split C's lead over A/B into tokenizer vs training recipe (C trains one T5 on both SIDs with
5 tasks). `mqltext` / `mqlimage` = MQL4GRec's text / image SID files (`<D>.index_{lemb,vitemb}_mql.json`)
trained exactly like A/B (plain T5, batch 256, LR 5e-4, seqrec only, 20-beam eval). Seed 42; train
21422951, evals 21422953–56 (H100: ms/user not comparable).

| dataset | run | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | steps | best / run epochs |
|---|---|---|---|---|---|---|---|---|
| Instruments | C text SID, seqrec only | 0.0677 | 0.0883 | 0.1036 | 0.0783 | 0.0832 | 10,375 | 115 / 125 |
| Instruments | C image SID, seqrec only | 0.0688 | 0.0895 | 0.1081 | 0.0794 | 0.0853 | 10,790 | 120 / 130 |
| Arts | C text SID, seqrec only | 0.0398 | 0.0671 | 0.0880 | 0.0536 | 0.0603 | 12,720 | 110 / 120 |
| Arts | C image SID, seqrec only | 0.0380 | 0.0740 | 0.0921 | 0.0567 | 0.0625 | 12,508 | 108 / 118 |

Against A / B at seed 42 (Instruments 0.1131 / 0.1120, Arts 0.0931 / 0.0949 HR@10) C's SIDs are
0.003–0.010 lower, and against C's own multi-task single lists (Instruments 0.1271 / 0.1271, Arts
0.1189 / 0.1235) they are 0.019–0.031 lower. C's lead over TIGER comes from the multi-task training,
not its tokenizer. The MD side of this question is in `docs/MDRQVAE_REPORT.md` §5.2.

## 12. Learning-rate check of the baselines (added 2026-11-30)

When our main method moved to a higher learning rate (P1a at lr 2e-3, `docs/MFD_REPORT.md` §24.7), the baselines were tuned on the
same rule so the comparison stays fair: C (MQL4GRec) at lr 3e-4 / 1e-3 / 2e-3, D (MACRec paper setting) at lr 2e-3 and at lr 1e-3 with
a 256 × 4 batch, TIGER-text at lr 1e-3 / 2e-3, everything else at each baseline's own settings, Arts + Instruments seed 42,
selection on pooled validation HR@10. **C and D are best at their own settings** (the numbers in this report), TIGER-text gains a
little at lr 1e-3. No run diverged. Full grid, gates and paired tests: `docs/MFD_REPORT.md` §24.4 and §24.5; tuned runs in
`mmgen_runs/baselines_tuned/<D>/<baseline>_<TAG>/seed42/` (the `baselines/` tree is unchanged).

## 13. Baselines we did not run: numbers as reported in MACRec (added 2026-12-17; copied, NOT reproduced)

Source: "Multi-Aspect Cross-modal Quantization for Generative Recommendation" (MACRec), arXiv:2511.15122v2, **Table 2** ("Performance
comparison of methods on three datasets. The best and second-best results are in bold and underlined, respectively. * denotes
statistical significance (p-value < 0.05) against the best baseline."), read from https://arxiv.org/html/2511.15122v2 on 2026-12-17,
values copied digit for digit from the page text. We work in a fork of MACRec's codebase, so this is the reference table.
**Rule (user, 2026-12-17): only baselines we did NOT run ourselves are taken from it.** Its TIGER, MQL4GRec and MACRec columns are
NOT used; for those our own reproduced numbers (§2) are the reference. Check: those three columns equal the published targets used
in §2 (TIGER 0.1221 / 0.0950, MQL4GRec 0.1291 / 0.0997, MACRec 0.1363 / 0.1046 on Instruments; likewise Arts / Games), so the columns
are aligned. MACRec's MQL4GRec is without cross-domain pre-training ("we did not utilize pre-training ... to ensure a fair comparison").

**Protocol comparability.** Same three datasets with identical statistics (Table 1 of the paper: 17,112 / 6,250 / 136,226; 22,171 /
9,416 / 174,079; 42,259 / 13,839 / 373,514), leave-one-out, full ranking over all items, HR@K and NDCG@K for K = 1, 5, 10: all five
metrics comparable. Not stated in the paper: maximum history length, beam size, and whether these baseline numbers were rerun or
copied (they equal the corresponding values in MQL4GRec's paper, arXiv:2504.05314, Table 1). Its own results are "averaged over five
random seeds"; seeds for the baselines are not stated. No paired test against them is possible (no per-user ranks).

| dataset | metric | BERT4Rec | SASRec | FDSA | S3-Rec | MISSRec | P5-CID | VIP5 |
|---|---|---|---|---|---|---|---|---|
| Instruments | HR@1 | 0.0450 | 0.0318 | 0.0530 | 0.0339 | 0.0723 | 0.0512 | 0.0737 |
| | HR@5 | 0.0856 | 0.0946 | 0.0987 | 0.0937 | 0.1089 | 0.0839 | 0.0892 |
| | HR@10 | 0.1081 | 0.1233 | 0.1249 | 0.1123 | 0.1361 | 0.1119 | 0.1071 |
| | NDCG@5 | 0.0667 | 0.0654 | 0.0775 | 0.0693 | 0.0797 | 0.0678 | 0.0815 |
| | NDCG@10 | 0.0739 | 0.0746 | 0.0859 | 0.0743 | 0.0880 | 0.0704 | 0.0872 |
| Arts | HR@1 | 0.0289 | 0.0212 | 0.0380 | 0.0172 | 0.0479 | 0.0421 | 0.0474 |
| | HR@5 | 0.0697 | 0.0951 | 0.0832 | 0.0739 | 0.1021 | 0.0713 | 0.0704 |
| | HR@10 | 0.0922 | 0.1250 | 0.1190 | 0.1030 | 0.1321 | 0.0994 | 0.0959 |
| | NDCG@5 | 0.0502 | 0.0610 | 0.0583 | 0.0511 | 0.0699 | 0.0607 | 0.0586 |
| | NDCG@10 | 0.0575 | 0.0706 | 0.0695 | 0.0630 | 0.0815 | 0.0662 | 0.0635 |
| Games | HR@1 | 0.0115 | 0.0069 | 0.0163 | 0.0136 | 0.0201 | 0.0169 | 0.0173 |
| | HR@5 | 0.0426 | 0.0587 | 0.0614 | 0.0527 | 0.0674 | 0.0532 | 0.0480 |
| | HR@10 | 0.0725 | 0.0985 | 0.0988 | 0.0903 | 0.1048 | 0.0824 | 0.0758 |
| | NDCG@5 | 0.0270 | 0.0333 | 0.0389 | 0.0351 | 0.0385 | 0.0331 | 0.0328 |
| | NDCG@10 | 0.0366 | 0.0461 | 0.0509 | 0.0468 | 0.0499 | 0.0454 | 0.0418 |

Against MD-MFD (3-seed means, `docs/PAPER_REPORT.md` §4): the best reported value is below MD-MFD in 13 of the 15 dataset-metric
cells. Above it: MISSRec Instruments HR@10 0.1361 vs 0.1359 (+0.0002) and Games HR@5 0.0674 vs 0.0658 (+0.0016). MISSRec is also
the strongest of these rows on most cells.
Over ALL rows incl. our reproduced baselines, MD-MFD is strictly best in 12 of 15 cells (also below our MQL4GRec on Games HR@1,
0.0205 vs 0.0203, CI includes 0). Values in `docs/data/reported_macrec_table2.csv`; main table generated by
`sbatch/tools/paper_main_table.py`.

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

## 14. SynGR, target domain only (added 2026-12-25; seed 42 only, closed 2026-12-26)

SynGR (arXiv:2605.18920), official code, no pre-training, SynGR's own checkpoint rule (lowest validation loss). Test HR@10 / NDCG@10:

| run | Arts | Instruments | Games |
|---|---|---|---|
| code setting (batch 8,192, synergy weight 0.1) | 0.0887 / 0.0575 | 0.1111 / 0.0878 | test queued (28180174) |
| paper setting (batch 1,024, synergy weight 0.003) | 0.1153 / 0.0818 | 0.1247 / 0.0977 | 0.0782 / 0.0424 |
| paper setting, transformers 4.45.0 | 0.1177 / 0.0856 | 0.1263 / 0.0991 | 0.0792 / 0.0436 |
| paper setting, synergy weight 0 | 0.1161 / 0.0829 | 0.1269 / 0.0983 | 0.0790 / 0.0425 |
| MQL4GRec, seed 42 (reference) | 0.1267 / 0.0897 | 0.1301 / 0.0998 | 0.1016 / 0.0544 |

Seeds 43 / 44: not run (closed 2026-12-26). Not a check against the published numbers: those use 6-domain pre-training. All metrics, paired CIs and job notes: PAPER_REPORT §4.5, MFD_REPORT §26.2 / §26.6.
