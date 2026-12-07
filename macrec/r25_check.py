"""§25.0 checks on an existing M checkpoint (docs/MFD_REPORT.md §25.0), inference only.
 (1) merged pipeline: <ck>/<new_sub>/ranks.pt + eval.json (sbatch/r25/run_r25_eval.sh on the pack GPU) vs the standalone H200 evaluation
     <ck>/r21_eval/ (sbatch/r22/r22_run.sbatch STEP=eval): every rank tensor identical (valid / test: plain, 1c, f ranks), the chosen 1c
     config identical, every metric identical.
 (2) per-epoch selection metric (finetune_r25.py --r25_select): validation ranks through P1a-opt (batch 256, as in training) vs the
     deployment path (r21_eval.run_deploy, plain, batch 64) on the FULL validation set, and HR@10 / NDCG@10 vs eval.json valid plain.
Out: <ck>/<new_sub>/r25_check.json; exit 1 if (1) is not identical or (2) differs in any target rank.
"""
import argparse
import json

import torch
from transformers import T5Tokenizer

from mfd_data import Catalog, view_maps
from mfd_eval import load_mfd_model, load_split
from mfd_model import BRANCH_TOKENS
from mfd_mv_infer import BIG, metrics, view_batches
from r21_eval import run_deploy
from r23_p1aopt import P1aOpt
from utils import parse_dataset_args, parse_global_args, parse_test_args


def main():
    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = parse_dataset_args(p); p = parse_test_args(p)
    p.add_argument("--new_sub", required=True)
    args = p.parse_args()
    ck = args.ckpt_path
    res = {"ckpt": ck, "gpu": torch.cuda.get_device_name(0)}
    ref, new = torch.load(f"{ck}/r21_eval/ranks.pt"), torch.load(f"{ck}/{args.new_sub}/ranks.pt")
    eref, enew = json.load(open(f"{ck}/r21_eval/eval.json")), json.load(open(f"{ck}/{args.new_sub}/eval.json"))
    same = {}
    for sp in ("valid", "test"):
        for k in ref[sp]:
            same[f"{sp}.{k}"] = bool(torch.equal(ref[sp][k].clamp(max=10), new[sp][k].clamp(max=10)))   # ranks <= 10 = every reported
            same[f"{sp}.{k}.full_identical"] = bool(torch.equal(ref[sp][k], new[sp][k]))                 # metric; deeper ranks may
            same[f"{sp}.{k}.users_differ"] = int((ref[sp][k] != new[sp][k]).sum())                       # differ (fp32 kernels)
    keys = ("hr1", "hr5", "hr10", "ndcg5", "ndcg10")
    met = {f"{sp}.{k}.{m}": (eref[sp][k][m], enew[sp][k][m]) for sp in ("valid", "test") for k in ("plain", "1c") for m in keys}
    res["merged"] = {"gpu_ref": eref.get("gpu"), "gpu_new": enew.get("gpu"), "ranks_identical": same,
                     "chosen_1c_same": eref["valid"]["1c"]["name"] == enew["valid"]["1c"]["name"],
                     "metrics_identical": all(a == b for a, b in met.values()), "metrics": met}
    ok1 = all(v for k, v in same.items() if k.count(".") == 1) and res["merged"]["chosen_1c_same"] and res["merged"]["metrics_identical"]
    # (2)
    tok = T5Tokenizer.from_pretrained(ck)
    model = load_mfd_model(ck).cuda().eval()
    model.config.use_cache = False
    cat = Catalog(args, tok, "cuda")
    T, I = tok.convert_tokens_to_ids(list(BRANCH_TOKENS))
    ds, coll = load_split(args, "valid", tok)
    vmap = view_maps(ds.indices)
    popt = P1aOpt(model, cat, T, I)
    R = []
    with torch.no_grad():
        for vb, tgt in view_batches(ds, coll, vmap, 256):
            tgt = tgt.cuda()
            user, item, score = popt.infer(vb["full"]["input_ids"].cuda(), vb["full"]["attention_mask"].cuda(), 50)
            B = len(tgt)
            hit = item == tgt[user]
            ts = torch.full((B,), float("-inf"), device="cuda"); ts[user[hit]] = score[hit]
            better = (score > ts[user]) | ((score == ts[user]) & (item < tgt[user]))
            r = torch.bincount(user[better], minlength=B)
            R.append(torch.where(torch.isfinite(ts), r, torch.full_like(r, BIG)).cpu())
    r_opt = torch.cat(R)
    plain = dict(variant="plain", K=50, w_t=0.5, w_i=0.5, a=(1, 0, 0), b=(1, 0, 0))
    r_dep, _ = run_deploy(model, cat, ds, coll, vmap, plain, T, I, 64, 0)
    mo, md = metrics(r_opt), metrics(r_dep)
    res["select_metric"] = {"users": len(r_opt), "same_rank_share": float((r_opt == r_dep).float().mean()),
                            "differing_users": int((r_opt != r_dep).sum()), "differing_top10": int(((r_opt < 10) != (r_dep < 10)).sum()),
                            "opt": mo, "deploy": md, "eval_json_valid_plain": {m: eref["valid"]["plain"][m] for m in keys},
                            "exact_scoring_ranks_vs_deploy_same_share": float((ref["valid"]["plain"] == r_dep).float().mean())}
    ok2 = res["select_metric"]["differing_top10"] == 0 and abs(mo["hr10"] - md["hr10"]) == 0 and abs(mo["ndcg10"] - md["ndcg10"]) < 1e-9
    res["ok_merged_identical"], res["ok_select_metric"] = ok1, ok2
    json.dump(res, open(f"{ck}/{args.new_sub}/r25_check.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "merged"} | {"merged": {k: v for k, v in res["merged"].items() if k != "metrics"}}, indent=1))
    raise SystemExit(0 if ok1 and ok2 else 1)


if __name__ == "__main__":
    main()
