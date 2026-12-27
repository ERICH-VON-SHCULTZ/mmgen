"""mmgen addition (docs/MFD_REPORT.md §28.2, round 28 P2): test ranks of MD-MFD (r25_sel__ema999hr) at K_f in --ks, plain
setting (w = 1/.5/.5, full view), through P1a-opt (r23_p1aopt: same rankings as the deployment path, §23.3). Inference only.
The K_f = 50 ranks are compared with the reported ones (<ckpt>/r21_eval/ranks.pt, test plain): HR@10 / NDCG@10 must agree to
< 1.5 users' worth, and the number of users whose top-10 rank differs is recorded.
Out: <out_dir>/<D>_s<seed>.pt {K: ranks (0-based, BIG = not retrieved)} and .json (metrics, check)."""
import argparse
import json
import os

import torch
from transformers import T5Tokenizer

from mfd_data import Catalog, view_maps
from mfd_eval import load_mfd_model, load_split
from mfd_model import BRANCH_TOKENS
from mfd_mv_infer import BIG, metrics, view_batches
from r23_p1aopt import P1aOpt
from utils import parse_dataset_args, parse_global_args, parse_test_args


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = parse_dataset_args(p); p = parse_test_args(p)
    p.add_argument("--ks", default="20,50,100")
    p.add_argument("--out", required=True, help="path stem")
    args = p.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    tok = T5Tokenizer.from_pretrained(args.ckpt_path)
    model = load_mfd_model(args.ckpt_path).cuda().eval()
    model.config.use_cache = False
    cat = Catalog(args, tok, "cuda")
    T, I = tok.convert_tokens_to_ids(list(BRANCH_TOKENS))
    popt = P1aOpt(model, cat, T, I)
    ds, coll = load_split(args, "test", tok)
    R = {k: [] for k in ks}
    for vb, tgt in view_batches(ds, coll, view_maps(ds.indices), args.test_batch_size, 0):
        tgt = tgt.cuda()
        ids, mask = vb["full"]["input_ids"].cuda(), vb["full"]["attention_mask"].cuda()
        B = len(tgt)
        for k in ks:                                             # rank of the target = r21_eval.run_deploy
            user, item, score = popt.infer(ids, mask, k)
            hit = item == tgt[user]
            ts = torch.full((B,), float("-inf"), device="cuda"); ts[user[hit]] = score[hit]
            better = (score > ts[user]) | ((score == ts[user]) & (item < tgt[user]))
            r = torch.bincount(user[better], minlength=B)
            R[k].append(torch.where(torch.isfinite(ts), r, torch.full_like(r, BIG)).cpu())
    R = {k: torch.cat(v) for k, v in R.items()}
    rep = torch.load(f"{args.ckpt_path}/r21_eval/ranks.pt", weights_only=False)["test"]["plain"]
    res = {"gpu": torch.cuda.get_device_name(0), "users": len(rep), "metrics": {str(k): metrics(R[k]) for k in ks}}
    a, b = metrics(R[50]), metrics(rep)
    res["k50_check"] = {"reported": {m: b[m] for m in ("hr10", "ndcg10")}, "diff": {m: a[m] - b[m] for m in ("hr10", "ndcg10")},
                        "users_top10_rank_differs": int((R[50].clamp(max=10) != rep.clamp(max=10)).sum())}
    res["k50_check"]["ok"] = all(abs(v) < 1.5 / len(rep) for v in res["k50_check"]["diff"].values())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(R, args.out + ".pt")
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    print(json.dumps(res), flush=True)
    assert res["k50_check"]["ok"], "K_f 50 does not reproduce the reported test metrics"


if __name__ == "__main__":
    main()
