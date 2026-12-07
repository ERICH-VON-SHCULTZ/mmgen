"""Print selected fields of the TrainingArguments a run actually trained with (<run dir>/training_args.bin), e.g. to check a field
that dry runs cannot show (docs/MFD_REPORT.md §25.0). Usage: python r25_targs.py <run dir> [<run dir> ...]"""
import json
import sys

import torch

for d in sys.argv[1:]:
    a = torch.load(f"{d}/training_args.bin", weights_only=False)
    print(d, json.dumps({k: getattr(a, k) for k in ("prediction_loss_only", "learning_rate", "gradient_accumulation_steps", "warmup_ratio",
                                                     "num_train_epochs", "adam_beta2", "max_grad_norm", "dataloader_num_workers")}))
