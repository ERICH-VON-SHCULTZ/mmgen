# Per-user target ranks: exact scoring vs beam search (docs/MFD_REPORT.md §29)

`mfd_<dataset>_s<seed>.npz` = MD-MFD, `seq_<dataset>_s42.npz` = sequential decoder on the same IDs (lr 5e-4). `numpy.load`; written by `sbatch/tools/beam_export.py`.
Every array has one entry per user, in dataset order (the same order in all files of a dataset, so models and seeds can be paired). Keys are `<split>|<name>`, split = test or valid:

- `exact50`, `exact256`: 0-based rank of the target with exact scoring under the top 50 / all shared codes; 1000000 = not in the list. HR@10 = mean(rank < 10).
- `<order>/beam<W>`: the same for the beam search of width W; order = text_first [s t1 t2 v1 v2] or image_first [s v1 v2 t1 t2].
- `<order>/pruned<W>`: step at which the target was pruned, 0..4 in the order above; 5 = it survived.

`report_*.json`: the summary (metrics, paired CIs, lost / gained). `report_cross_s42.json`: MD-MFD minus the sequential decoder with matched search.

`latency_<dataset>_s42.npz` (written by `sbatch/tools/beam_latency_export.py`) = target ranks of the users timed in the latency job (real beam search and exact scoring, MFD_REPORT §29.4). Keys: `<batch>|users` = user index in
dataset order; `<fp32|fp16>|<b1|b64>|<method>` = 0-based rank of that user's target in the top 10, 1000000 = not in it. `report_latency_s42.json`: ms/user and paired CIs.

`report_vs_baselines.json`: MD-MFD with beam 20 / beam 50 / exact scoring minus MQL4GRec (C) and MACRec (D), test, 3 seeds (`sbatch/tools/beam_vs_baselines.py`, MFD_REPORT §29.5).
