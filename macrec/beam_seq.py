"""mmgen addition (Task Beam part B, docs/MFD_REPORT.md §29): the sequential decoder (MD-RQ-VAE IDs, plain T5, lr 5e-4, mdmv122_f5e4_ema__emahr)
with exact scoring of every catalog item under its top-50 shared codes vs its catalog-constrained beam search (order s t1 t2 v1 v2).
Score of both = the model's own chain log-probability, unweighted: log P(s) + log P(t1|s) + log P(t2|s,t1) + log P(v1|s,t1,t2) +
log P(v2|s,t1,t2,v1) + log P(EOS|all) (HF beam search adds the EOS step after the 5 codes, so the exact score has it too; the ranks
without it are counted in the checks). One table holds the cumulative score of every catalog prefix, all shared codes, computed as a prefix tree
with P1aOpt's decoder (KV cache, full-vocabulary log-softmax). Inference only; the evaluation's own data path (SeqRecDataset seqrec + TestCollatorSave).
  text_first/beam20 = the EXISTING saved HF beam search (ranks from save_seqrec_20.json); its pruning step comes from the table.
  text_first/beam50 = the same search at width 50, from the table; also run with HF generate on the first --hf_users users as a check.
Checks: saved width-20 lists and scores vs the table's beam, every user; HF generate at width 50; unlimited beam == exact over all shared
codes; HF teacher-forced scores of random items. Out: <out>.pt / .json in the format of beam_mfd.py."""
import argparse
import json
import os

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

from beam_tree import BIG, Tree, rank
from collator import TestCollatorSave
from data import SeqRecDataset
from generation_trie import Trie
from mfd_data import Catalog, load_index
from mfd_mv_infer import metrics
from r23_p1aopt import P1aOpt
from utils import parse_dataset_args, parse_global_args, parse_test_args, prefix_allowed_tokens_fn


class SeqAll(P1aOpt):
    def __init__(self, model, cat, tree, chunk=16384):
        super().__init__(model, cat, None, None, chunk=chunk)
        self.tree, self.eos = tree, model.config.eos_token_id
        with torch.no_grad():                                                 # 6 decoder positions: start s t1 t2 v1 v2
            self.pos_bias = model.decoder.block[0].layer[0].SelfAttention.compute_bias(6, 6)[0].to(self.E.dtype)
        self.causal = torch.triu(torch.full((6, 6), torch.finfo(self.E.dtype).min, device=self.E.device, dtype=self.E.dtype), 1)
        self.anc = []                                                         # anc[d][j]: level-d prefix -> its level-j ancestor
        for d in range(5):
            a = [torch.arange(tree.n[d], device=self.E.device)]
            for j in range(d, 0, -1):
                a.insert(0, tree.parent[j][a[0]])
            self.anc.append(a)

    @torch.no_grad()
    def table(self, ids, mask):
        """-> ([cum_1 .. cum_5] (B, n_d) by prefix, eos (B, n_5) = log P(EOS | the 5 codes))"""
        t, dev = self.tree, ids.device
        enc = self.model.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        B, cx = enc.shape[0], self._crosskv(enc, mask)
        h, K, V = self._depth(torch.full((B, 1), self.start, device=dev, dtype=torch.long), 0, [], torch.arange(B, device=dev), cx)
        kv = [([k[:, 0] for k in K], [v[:, 0] for v in V])]
        cum = [self._out(h[:, 0], [self.cat.tok[0]], False)[0][:, t.last[0]]]
        for d in range(5):                                                    # feed the code of level d+1 (position d+1)
            n = t.n[d]
            tok = self.cat.tok[d][t.last[d]]
            cols = self.cat.tok[d + 1] if d < 4 else torch.tensor([self.eos], device=dev)
            out = torch.empty(B * n, len(cols), device=dev)
            if d < 4:
                nk = [torch.empty(B * n, self.H, self.dk, device=dev, dtype=enc.dtype) for _ in self.layers]
                nv = [torch.empty_like(x) for x in nk]
            for s0 in range(0, B * n, self.chunk):
                r = torch.arange(s0, min(s0 + self.chunk, B * n), device=dev)
                u, p = r // n, r % n
                anc = [(*kv[0], u)] + [(*kv[j + 1], u * t.n[j] + self.anc[d][j][p]) for j in range(d)]
                h, K, V = self._depth(tok[p][:, None], d + 1, anc, u, cx)
                out[r] = self._out(h[:, 0], [cols], False)[0]
                if d < 4:
                    for l in range(len(nk)):
                        nk[l][r], nv[l][r] = K[l][:, 0], V[l][:, 0]
            if d == 4:
                return cum, out.view(B, n)
            kv.append((nk, nv))
            cum.append(cum[-1][:, t.parent[d + 1]] + out.view(B, n, -1)[:, t.parent[d + 1], t.last[d + 1]])


def ranked(score, keep, W):
    """(B, W) item ids by score, ties by item id; -1 where fewer than W are kept."""
    s, o = torch.sort(score.masked_fill(~keep, float("-inf")), dim=1, descending=True, stable=True)
    return torch.where(torch.isfinite(s[:, :W]), o[:, :W], torch.full_like(o[:, :W], -1)), s[:, :W]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p = parse_global_args(p); p = parse_dataset_args(p); p = parse_test_args(p)
    p.add_argument("--out", required=True, help="path stem")
    p.add_argument("--hf_users", type=int, default=1024)
    p.add_argument("--limit", type=int, default=0, help="smoke test only: first N users")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = args.device
    tok = T5Tokenizer.from_pretrained(args.ckpt_path)
    model = T5ForConditionalGeneration.from_pretrained(args.ckpt_path).to(dev).eval()
    assert model.dtype == torch.float32
    cat = Catalog(args, tok, dev)
    idx = load_index(args)
    assert all([x[:2] for x in v] == ["<s", "<t", "<t", "<v", "<v"] for v in idx.values())   # = the training / generation order
    s2i = {"".join(v): int(k) for k, v in idx.items()}
    tree = Tree(cat, "text_first")
    eng = SeqAll(model, cat, tree)
    coll = TestCollatorSave(args, tok)
    trie = prefix_allowed_tokens_fn(Trie([[0] + tok.encode("".join(v)) for v in idx.values()]))
    item_seq = torch.cat([cat.item_tok, torch.full((cat.N, 1), eng.eos, device=dev)], 1)     # (N, 6) targets
    out, res = {}, {"device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "ckpt": args.ckpt_path, "levels": tree.n, "splits": {}}
    for split in ("valid", "test"):
        ds = SeqRecDataset(args, task="seqrec", mode=split, sample_num=args.sample_num)
        ds.set_prompt(0)
        U = len(ds)
        sv = json.load(open(f"{args.ckpt_path}/eval/{split}/save_seqrec_20.json"))
        assert sorted(sv["all_users"]) == list(range(U)) and len(sv["all_outputs"]) == 20 * U
        s_item, s_score = torch.full((U, 20), -1), torch.zeros(U, 20)
        for k, u in enumerate(sv["all_users"]):
            assert s2i[sv["all_targets"][k]] == s2i[ds[u]["labels"]]
            s_item[u] = torch.tensor([s2i[x.strip().replace(" ", "")] for x in sv["all_outputs"][20 * k:20 * k + 20]])
            s_score[u] = torch.tensor(sv["all_scores"][20 * k:20 * k + 20])
        n = min(U, args.limit) if args.limit else U
        R = {k: [] for k in ("exact50", "exact256", "text_first/beam20", "text_first/pruned20", "text_first/beam50", "text_first/pruned50")}
        c = {"users": n, "unlimited_beam_vs_exact256_users_differ": 0, "beam20_users_item_set_differs": 0, "beam20_users_order_differs": 0,
             "beam20_users_top10_rank_differs": 0, "beam20_max_score_diff": 0.0, "hf50_users": 0, "hf50_users_item_set_differs": 0,
             "hf50_users_top10_rank_differs": 0, "teacher_forced_max_score_diff": 0.0, "exact50_users_top10_rank_differs_without_eos": 0}
        for s0 in range(0, n, args.test_batch_size):
            users = list(range(s0, min(s0 + args.test_batch_size, n)))
            inp, tg, us = coll([ds[u] for u in users])
            assert list(us) == users
            ids, mask = inp["input_ids"].to(dev), inp["attention_mask"].to(dev)
            tgt = torch.tensor([s2i[t] for t in tg], device=dev)
            cum, eos = eng.table(ids, mask)
            sc = tree.items(cum[4] + eos)                                     # (B, N) exact score of every item
            every = torch.ones_like(sc, dtype=torch.bool)
            keep50 = torch.zeros_like(cum[0], dtype=torch.bool).scatter_(1, cum[0].topk(50, dim=1).indices, True)[:, tree.pid[0]]
            r256, r50 = rank(sc, every, tgt), rank(sc, keep50, tgt)
            R["exact256"].append(r256.cpu()); R["exact50"].append(r50.cpu())
            c["exact50_users_top10_rank_differs_without_eos"] += int((rank(tree.items(cum[4]), keep50, tgt).clamp(max=10) != r50.clamp(max=10)).sum())
            c["unlimited_beam_vs_exact256_users_differ"] += int((rank(sc, tree.items(tree.beam(cum, None)[4]), tgt) != r256).sum())
            al = {W: tree.beam(cum, W) for W in (20, 50)}
            keep = {W: tree.items(al[W][4]) for W in al}
            for W in al:
                R[f"text_first/pruned{W}"].append(tree.pruned_at(al[W], tgt).cpu())
            R["text_first/beam50"].append(rank(sc, keep[50], tgt).cpu())
            # width 20: the saved HF search is the reported one; the table must reproduce it
            si = s_item[users].to(dev)
            hit = si == tgt[:, None]
            saved = torch.where(hit.any(1), hit.long().argmax(1), torch.full_like(tgt, BIG))
            R["text_first/beam20"].append(saved.cpu())
            it, _ = ranked(sc, keep[20], 20)
            c["beam20_users_item_set_differs"] += int((it.sort(1).values != si.sort(1).values).any(1).sum())
            c["beam20_users_order_differs"] += int((it != si).any(1).sum())
            c["beam20_users_top10_rank_differs"] += int((rank(sc, keep[20], tgt).clamp(max=10) != saved.clamp(max=10)).sum())
            c["beam20_max_score_diff"] = max(c["beam20_max_score_diff"], float((sc.gather(1, si) - 6 * s_score[users].to(dev)).abs().max()))  # HF: sum / 6 generated tokens
            if s0 < args.hf_users:
                g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=10, prefix_allowed_tokens_fn=trie, num_beams=50,
                                   num_return_sequences=50, output_scores=True, return_dict_in_generate=True, early_stopping=True)
                hi = torch.tensor([s2i[x.strip().replace(" ", "")] for x in tok.batch_decode(g["sequences"], skip_special_tokens=True)], device=dev).view(len(users), 50)
                hh = hi == tgt[:, None]
                hr = torch.where(hh.any(1), hh.long().argmax(1), torch.full_like(tgt, BIG))
                it, _ = ranked(sc, keep[50], 50)
                c["hf50_users"] += len(users)
                c["hf50_users_item_set_differs"] += int((it.sort(1).values != hi.sort(1).values).any(1).sum())
                c["hf50_users_top10_rank_differs"] += int((rank(sc, keep[50], tgt).clamp(max=10) != hr.clamp(max=10)).sum())
                rnd = torch.randint(cat.N, (len(users),), device=dev, generator=torch.Generator(dev).manual_seed(s0))   # HF teacher forcing, one random item per user
                y = item_seq[rnd]
                lg = model(input_ids=ids, attention_mask=mask, decoder_input_ids=torch.cat([torch.full_like(y[:, :1], eng.start), y[:, :-1]], 1)).logits.log_softmax(-1)
                tf = lg.gather(2, y[..., None])[..., 0].sum(1)
                c["teacher_forced_max_score_diff"] = max(c["teacher_forced_max_score_diff"], float((sc.gather(1, rnd[:, None])[:, 0] - tf).abs().max()))
        R = {k: torch.cat(v) for k, v in R.items()}
        tol = max(2, 0.001 * n)
        ok = (c["unlimited_beam_vs_exact256_users_differ"] == 0 and c["beam20_users_top10_rank_differs"] <= tol and c["beam20_users_item_set_differs"] <= tol
              and c["beam20_max_score_diff"] < 1e-3 and c["hf50_users_top10_rank_differs"] <= 2 and c["hf50_users_item_set_differs"] <= 2
              and c["teacher_forced_max_score_diff"] < 1e-3)
        if not args.limit:
            rep = json.load(open(f"{args.ckpt_path}/eval/{split}/results_seqrec_20.json"))["mean_results"]
            m = metrics(R["text_first/beam20"])
            c["saved_beam_vs_reported"] = {"hr10": m["hr10"] - rep["hit@10"], "ndcg10": m["ndcg10"] - rep["ndcg@10"]}
            ok = ok and all(abs(v) < 1.5 / n for v in c["saved_beam_vs_reported"].values())
        out[split] = R
        res["splits"][split] = {"users": n, "metrics": {k: metrics(v) for k, v in R.items() if "pruned" not in k}, "checks": c, "ok": ok}
        print(split, json.dumps(res["splits"][split]), flush=True)
    assert all(x["ok"] for x in res["splits"].values()), "a check failed; nothing written"
    if not args.limit:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save(out, args.out + ".pt")
        json.dump(res, open(args.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
