"""mmgen addition (Task Beam part A, docs/MFD_REPORT.md §29): MD-MFD with exact scoring vs catalog-constrained beam search over
[s, t1, t2, v1, v2] (text first, the main comparison) and [s, v1, v2, t1, t2] (image first, sensitivity check). Same checkpoint, log-probabilities and score for both:
  log P(s) + .5 [log P(t1|s) + log P(t2|s,t1)] + .5 [log P(v1|s) + log P(v2|s,v1)]   (v from the image row: no dependence on t)
The per-code log-probabilities of ALL shared codes come from P1aOpt's decoder calls (r23_p1aopt, the path that reproduces the
reported K = 50 metrics, §28.2); every ranking is computed from this one table. Inference only.
Checks: exact K = 50 vs the reported ranks, per user (same top-10 rank for > 99.9% of users) and metrics (< 1.5 users); beam with unlimited width and all shared codes == exact K = 256
for every user, both orders; exact K = 256 == P1aOpt.infer(K = 256), the independent item scorer, on the first --check_batches batches.
Out: <out>.pt {split: {"exact50", "exact256", "<order>/beam<W>": 0-based ranks, "<order>/pruned<W>": level 0..4 or 5 = survived}},
<out>.json. No latency is measured: the beam is simulated from the full table."""
import argparse
import json
import os

import torch
from transformers import T5Tokenizer

from beam_tree import ORDERS, Tree, rank
from mfd_data import Catalog, view_maps
from mfd_eval import load_mfd_model, load_split
from mfd_model import BRANCH_TOKENS
from mfd_mv_infer import encode, metrics, view_batches
from r23_p1aopt import P1aOpt
from utils import parse_dataset_args, parse_global_args, parse_test_args


class AllCodes(P1aOpt):
    @torch.no_grad()
    def levels(self, ids, mask, w_t=0.5, w_i=0.5):
        """{order: [cumulative weighted score after step 1..5, (B, N) by item id]}; step 5 is the same tensor for both orders."""
        cat, dev, nF = self.cat, ids.device, self.cat.nF
        enc, m = encode(self.model, ids, mask)
        B = enc.shape[0]
        cx = self._crosskv(enc, m)
        ar = torch.arange(B, device=dev)
        h0, K0, V0 = self._depth(torch.full((B, 1), self.start, device=dev, dtype=torch.long), 0, [], ar, cx)
        K0, V0 = [k[:, 0] for k in K0], [v[:, 0] for v in V0]
        lpf = self._out(h0[:, 0], [cat.tok[0]], False)[0]                      # (B, nF)
        BK = B * nF                                                          # slot = user * nF + f, all shared codes
        rows = ar.repeat_interleave(nF)
        slot2 = torch.arange(BK, device=dev).repeat_interleave(2)
        tok2 = torch.stack([cat.tok[0].repeat(B)[slot2], torch.tensor([self.T, self.I], device=dev).repeat(BK)], 1)
        h12, K12, V12 = self._depth(tok2, 1, [(K0, V0, rows[slot2])], rows[slot2], cx)
        K1, V1 = [k[0::2, 0] for k in K12], [v[0::2, 0] for v in V12]
        K2, V2 = [k[:, 1] for k in K12], [v[:, 1] for v in V12]
        lv = {"t": cat.levels["t"], "i": cat.levels["i"]}
        lp1 = {"t": self._out(h12[0::2, 1], [cat.tok[lv["t"][0]]], False)[0].view(B, nF, -1),
               "i": self._out(h12[1::2, 1], [cat.tok[lv["i"][0]]], False)[0].view(B, nF, -1)}
        # catalog prefixes (f, c1) of both branches, global list per branch (sorted by f): row = user * (n_t + n_i) + prefix
        P = {b: cat.pref[(b, 1)] for b in ("t", "i")}
        fp = {b: torch.arange(nF, device=dev).repeat_interleave(P[b]["cnt"]) for b in P}
        n = {b: len(fp[b]) for b in P}
        nt, na = n["t"], n["t"] + n["i"]
        f3 = torch.cat([fp["t"], fp["i"]])
        t3 = torch.cat([cat.tok[lv[b][0]][P[b]["code"][:, 0]] for b in ("t", "i")])
        b3 = (torch.arange(na, device=dev) >= nt).long()
        code = cat.code
        gp = {b: P[b]["ptr"][code[:, 0]] + P[b]["item_local"] for b in P}        # item -> global prefix
        ct, ci = cat.tok[lv["t"][1]], cat.tok[lv["i"][1]]
        lp2 = {"t": torch.empty(B * n["t"], len(ct), device=dev), "i": torch.empty(B * n["i"], len(ci), device=dev)}
        for s0 in range(0, B * na, self.chunk):
            r = torch.arange(s0, min(s0 + self.chunk, B * na), device=dev)
            u, p = r // na, r % na
            so = u * nF + f3[p]
            h3, _, _ = self._depth(t3[p][:, None], 3, [(K0, V0, u), (K1, V1, so), (K2, V2, so * 2 + b3[p])], u, cx)
            a_t, a_i = self._out(h3[:, 0], [ct, ci], False)
            q = b3[p] == 0
            lp2["t"][(u * n["t"] + p)[q]] = a_t[q]
            lp2["i"][(u * n["i"] + p - nt)[~q]] = a_i[~q]
        it = lambda b: (lp1[b][:, code[:, 0], code[:, lv[b][0]]], lp2[b].view(B, n[b], -1)[:, gp[b], code[:, lv[b][1]]])
        (a1, a2), (v1, v2) = it("t"), it("i")                                  # (B, N) per item
        s = lpf[:, code[:, 0]]
        full = s + (w_t * (a1 + a2) + w_i * (v1 + v2))
        return {"text_first": [s, s + w_t * a1, s + w_t * (a1 + a2), s + w_t * (a1 + a2) + w_i * v1, full],
                "image_first": [s, s + w_i * v1, s + w_i * (v1 + v2), s + w_i * (v1 + v2) + w_t * a1, full]}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = parse_dataset_args(p); p = parse_test_args(p)
    p.add_argument("--widths", default="10,20,50")
    p.add_argument("--out", required=True, help="path stem")
    p.add_argument("--check_batches", type=int, default=20)
    p.add_argument("--limit", type=int, default=0, help="smoke test only: first N users")
    args = p.parse_args()
    Ws = [int(w) for w in args.widths.split(",")]
    tok = T5Tokenizer.from_pretrained(args.ckpt_path)
    model = load_mfd_model(args.ckpt_path).cuda().eval()
    model.config.use_cache = False
    cat = Catalog(args, tok, "cuda")
    T, I = tok.convert_tokens_to_ids(list(BRANCH_TOKENS))
    eng, trees = AllCodes(model, cat, T, I), {o: Tree(cat, o) for o in ORDERS}
    rep_all = torch.load(f"{args.ckpt_path}/r21_eval/ranks.pt", weights_only=False)
    out, res = {}, {"gpu": torch.cuda.get_device_name(0), "ckpt": args.ckpt_path, "levels": {o: t.n for o, t in trees.items()}, "nF": cat.nF, "splits": {}}
    for split in ("valid", "test"):
        ds, coll = load_split(args, split, tok)
        R = {k: [] for k in ["exact50", "exact256"] + [f"{o}/{a}{w}" for o in ORDERS for w in Ws for a in ("beam", "pruned")]}
        chk = {"unlimited_beam_vs_exact256_users_differ": {o: 0 for o in ORDERS}, "independent_exact256_users": 0,
               "independent_exact256_top10_rank_differs": 0, "independent_exact256_max_score_diff": 0.0}
        for bi, (vb, tgt) in enumerate(view_batches(ds, coll, view_maps(ds.indices), args.test_batch_size, args.limit)):
            tgt = tgt.cuda()
            ids, mask = vb["full"]["input_ids"].cuda(), vb["full"]["attention_mask"].cuda()
            lev = eng.levels(ids, mask)
            sc = lev["text_first"][4]                                         # (B, N): the exact score of every item
            tf = trees["text_first"]; lpf = tf.cum(lev["text_first"])[0]        # (B, nF)
            keep50 = torch.zeros_like(lpf, dtype=torch.bool).scatter_(1, lpf.topk(50, dim=1).indices, True)
            r256 = rank(sc, torch.ones_like(sc, dtype=torch.bool), tgt)
            R["exact256"].append(r256.cpu())
            R["exact50"].append(rank(sc, keep50[:, tf.pid[0]], tgt).cpu())
            for o, tree in trees.items():
                cum = tree.cum(lev[o])
                for w in Ws:
                    al = tree.beam(cum, w)
                    R[f"{o}/beam{w}"].append(rank(sc, tree.items(al[4]), tgt).cpu())
                    R[f"{o}/pruned{w}"].append(tree.pruned_at(al, tgt).cpu())
                ua = tree.beam(cum, None)
                chk["unlimited_beam_vs_exact256_users_differ"][o] += int((rank(sc, tree.items(ua[4]), tgt) != r256).sum())
            if bi < args.check_batches:
                user, item, score = eng.infer(ids, mask, cat.nF)
                full = torch.full_like(sc, float("-inf")); full[user, item] = score
                chk["independent_exact256_users"] += len(tgt)
                chk["independent_exact256_max_score_diff"] = max(chk["independent_exact256_max_score_diff"], float((full - sc).abs().max()))
                chk["independent_exact256_top10_rank_differs"] += int((rank(full, torch.isfinite(full), tgt).clamp(max=10) != r256.clamp(max=10)).sum())
        R = {k: torch.cat(v) for k, v in R.items()}
        n = len(R["exact50"])
        rep = rep_all[split]["plain"][:n]
        a, b = metrics(R["exact50"]), metrics(rep)
        chk["exact50_vs_reported"] = {"diff": {m: a[m] - b[m] for m in ("hr10", "ndcg10")},
                                      "users": n,
                                      "users_top10_rank_differs": int((R["exact50"].clamp(max=10) != rep.clamp(max=10)).sum()),
                                      "users_full_rank_differs": int((R["exact50"] != rep).sum())}
        ok = (all(abs(v) < 1.5 / n for v in chk["exact50_vs_reported"]["diff"].values())
              and chk["exact50_vs_reported"]["users_top10_rank_differs"] <= max(2, 0.001 * n)
              and not any(chk["unlimited_beam_vs_exact256_users_differ"].values())
              and chk["independent_exact256_max_score_diff"] < 1e-3
              and chk["independent_exact256_top10_rank_differs"] <= 2)
        out[split] = R
        res["splits"][split] = {"users": n, "metrics": {k: metrics(v) for k, v in R.items() if "pruned" not in k}, "checks": chk, "ok": ok}
        print(split, json.dumps(res["splits"][split]), flush=True)
    assert all(x["ok"] for x in res["splits"].values()), "a check failed; nothing written"
    if not args.limit:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save(out, args.out + ".pt")
        json.dump(res, open(args.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
