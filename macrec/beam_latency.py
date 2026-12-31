"""mmgen addition (Task Beam part C, docs/MFD_REPORT.md §29): latency of a real beam search on MD-MFD (beam_opt.BeamOpt, widths 20 / 50) next to exact
scoring (P1aOpt.infer, K = 20 / 50), same checkpoint (r25_sel__ema999hr, seed 42), same encoder, ONE job on one GPU for all datasets, FP32 and FP16.
Protocol = the paper's latency tables (r23_timing.py, round 26 T3): inputs tokenised before timing; timed region per batch = host->device copy + inference +
top-10 item ids on the host; warm-up on >= 200 users, then 3 full passes; batch 1 = the fixed 2,000-user subset, batch 64 = the first 6,400 users of
test_ddp_save's order. Two times per method: end to end, and the model forward passes alone (encoder, cross-attention keys, decoder calls, output
projections; the recorded decoder inputs are replayed without any candidate selection or scoring; one sync per batch). Per-batch times are kept.
Check: the ranked list of the real beam (all W items) == the simulation (beam_mfd.AllCodes + beam_tree) for every timed user; FP32: a user whose list differs is traced to the
first step with a different beam (or to the final order); the exchanged prefixes must tie at the cut (scores within TIE = 5e-5, i.e. rounding), else the job fails. FP16 is compared with the FP32 simulation and reported.
--check: lists only, no timing (also on --device cpu). Out: --out_file (json) + <stem>_lists.pt."""
import argparse
import json
import math
import time

import numpy as np
import torch

import r23_timing as T
from beam_mfd import AllCodes
from beam_opt import BeamOpt, ExactReplay
from beam_seq import ranked
from beam_tree import Tree
from mfd_data import Catalog, view_maps
from mfd_eval import load_mfd_model, load_split
from mfd_model import BRANCH_TOKENS
from r23_p1aopt import P1aOpt
from transformers import T5Tokenizer

RUN, METHODS = "r25_sel__ema999hr", (("exact", 20), ("beam", 20), ("exact", 50), ("beam", 50))
TIE = 5e-5
REPLAY16 = 0.1                                                                # a wrong decoder input changes log-probabilities by whole units


def max_diff(A, B):
    """largest |difference| over the outputs of two runs (inf: other calls / shapes, or NaN)"""
    if len(A) != len(B) or any(x.shape != y.shape for p, q in zip(A, B) for x, y in zip(p, q)):
        return float("inf")
    d = [float((x - y).abs().max()) for p, q in zip(A, B) for x, y in zip(p, q) if x.numel()]
    return float("inf") if any(v != v for v in d) else max(d)


class M(T.MFDMethod):
    """MFDMethod's data, model and top-10 code (r23_timing), with the beam engine next to P1aOpt."""

    def __init__(self, D, dtype, dev):
        self.ck = f"{T.R}/mfd/{D}/{RUN}/seed42"
        self.args = T.mk_args(D, T.I122, T.I122, ["--max_his_len", "20", "--tasks", "seqrec_mv", "--prompt_num", "4"])
        self.tok = T5Tokenizer.from_pretrained(self.ck)
        self.dev = dev
        self.model = load_mfd_model(self.ck).to(dev).eval().to(T.DTYPE[dtype])
        self.model.config.use_cache = False
        self.cat = Catalog(self.args, self.tok, dev)
        self.T, self.I = self.tok.convert_tokens_to_ids(list(BRANCH_TOKENS))
        self.ds, self.coll = load_split(self.args, "test", self.tok)
        self.vmap = view_maps(self.ds.indices)
        self.targets = [self.ds.sid2item[d["item"]] for d in self.ds.inter_data]
        self.U = len(self.targets)
        self.exact, self.bm = P1aOpt(self.model, self.cat, self.T, self.I), BeamOpt(self.model, self.cat, self.T, self.I)
        self.rep = ExactReplay(self.exact)
        self.sim_eng, self.sim_tree = AllCodes(self.model, self.cat, self.T, self.I), Tree(self.cat, "text_first")

    def collate(self, idx):
        if self.dev == "cuda":
            return super().collate(idx)
        x = self.coll([dict(input_ids="".join(self.vmap["full"][h] for h in self.ds.inter_data[j]["inters"]), labels=self.targets[j]) for j in idx])
        return x["input_ids"], x["attention_mask"]

    def to(self, b):
        return b[0].to(self.dev, non_blocking=True), b[1].to(self.dev, non_blocking=True)

    def e2e(self, kind, W, b):
        ids, mask = self.to(b)
        if kind == "exact":
            return self.top10(*self.exact.infer(ids, mask, W), len(ids))
        item, sc = self.bm.beam(ids, mask, W)                                 # sorted by score; ties by item id as in rank_lists
        o = torch.argsort(item, dim=1)
        item, sc = item.gather(1, o), sc.gather(1, o)
        return item.gather(1, torch.sort(sc, dim=1, descending=True, stable=True)[1][:, :10]).cpu().tolist()


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def passes(fn, pre, nw, repeats, each_sync):
    """-> (repeats, batches) seconds, outputs of the first pass. End to end ends every batch with the host copy of the result."""
    for i in range(min(nw, len(pre))):
        fn(i)
    S, first = [], None
    for r in range(repeats):
        out = []
        sync("cuda"); ts = [time.perf_counter()]
        for i in range(len(pre)):
            out.append(fn(i))
            if each_sync:
                torch.cuda.synchronize()
            ts.append(time.perf_counter())
        torch.cuda.synchronize(); ts[-1] = time.perf_counter()
        S.append(np.diff(ts))
        if r == 0 and not each_sync:
            first = [l for o in out for l in o]
        del out
    return np.array(S), first


@torch.no_grad()
def simulate(m, users, bs=64):
    """FP32 simulation: {user: {W: (items, scores)}} for all timed users."""
    eng, tree, out = m.sim_eng, m.sim_tree, {}
    for s in range(0, len(users), bs):
        u = users[s:s + bs]
        lev = eng.levels(*m.to(m.collate(u)))["text_first"]
        cum = tree.cum(lev)
        r = {W: [x.cpu() for x in ranked(lev[4], tree.items(tree.beam(cum, W)[4]), W)] for W in (20, 50)}
        for j, x in enumerate(u):
            out[x] = {W: (r[W][0][j], r[W][1][j]) for W in r}
    return out


@torch.no_grad()
def tie_gap(m, x, W, kept, items):
    """User x: first step whose beam differs from the simulation -> (step, largest distance of an exchanged prefix's simulated score from the cut).
    Same beams at every step -> (6, largest simulated score gap between the two lists' items at the same position)."""
    lev = m.sim_eng.levels(*m.to(m.collate([x])))["text_first"]
    cum = m.sim_tree.cum(lev)
    al = m.sim_tree.beam(cum, W)
    for d in range(5):
        p, c = kept[d]
        a, b = set(al[d][0].nonzero()[:, 0].tolist()), set(p[torch.isfinite(c)].tolist())
        if a != b:
            s = cum[d][0].clone()
            if d:
                s[~al[d - 1][0][m.sim_tree.parent[d]]] = float("-inf")
            cut = float(s.topk(W).values[-1])
            return d + 1, max(abs(float(s[q]) - cut) for q in a ^ b)
    it, _ = ranked(lev[4], m.sim_tree.items(al[4]), W)
    ok = (it[0] >= 0) & (items.to(it.device) >= 0)
    return 6, float((lev[4][0][it[0][ok]] - lev[4][0][items.to(it.device)[ok]]).abs().max())


@torch.no_grad()
def compare(m, order, bs, W, sim, trace):
    """real beam lists (all W items) vs the simulation, per user"""
    c = {"users": len(order), "identical_ranked_list": 0, "identical_top10": 0, "top10_overlap": 0.0, "max_score_diff_identical_lists": 0.0,
         "rounding_ties": [], "unexplained": []}
    for s in range(0, len(order), bs):
        u, plan = order[s:s + bs], {}
        it, sc = m.bm.beam(*m.to(m.collate(u)), W, plan)
        it, sc = it.cpu(), sc.cpu()
        for j, x in enumerate(u):
            a, b = sim[x][W]
            o = torch.argsort(it[j]); o = o[torch.sort(sc[j][o], descending=True, stable=True)[1]]
            i, v = it[j][o], sc[j][o]
            c["identical_top10"] += bool((i[:10] == a[:10]).all())
            c["top10_overlap"] += len(set(i[:10].tolist()) & set(a[:10].tolist())) / 10 / len(order)
            if bool((i == a).all()):
                c["identical_ranked_list"] += 1
                c["max_score_diff_identical_lists"] = max(c["max_score_diff_identical_lists"], float((v - b)[i >= 0].abs().max()))
            elif trace:
                step, gap = tie_gap(m, x, W, [(p[j], q[j]) for p, q in plan["kept"]], i)
                c["rounding_ties" if gap < TIE else "unexplained"].append({"user": x, "step": step, "gap": gap})
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="Instruments,Arts,Games")
    p.add_argument("--out_file", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N users of each order")
    p.add_argument("--check", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtypes", default="fp32,fp16")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    res, lists = {"env": T.env_info() if a.device == "cuda" else {}, "run": RUN, "repeats": a.repeats, "steps": {"exact": ExactReplay.steps, "beam": BeamOpt.steps}, "data": {}}, {}
    for D in a.datasets.split(","):
        r = res["data"][D] = {"runs": {}, "lists_vs_simulation": {}, "replay_check": {}}
        sim = None
        for dt in a.dtypes.split(","):
            m = M(D, dt, a.device)
            orders = {1: T.subset(D)}
            keep = set(T.sampler_order(m.U)[:6400])
            orders[64] = [u for u in range(m.U) if u in keep]
            if a.limit:
                orders = {b: o[:a.limit] for b, o in orders.items()}
            if sim is None:
                sim = simulate(m, sorted(set(orders[1]) | set(orders[64])))
            r["users"] = {b: len(o) for b, o in orders.items()}
            for bs, order in orders.items():
                for W in (20, 50):
                    c = r["lists_vs_simulation"][f"{dt}/b{bs}/beam{W}"] = compare(m, order, bs, W, sim, dt == "fp32")
                    print(f"[lists] {D} {dt} b{bs} beam{W}", json.dumps(c), flush=True)
                    assert dt != "fp32" or not c["unexplained"], "the real beam search does not match the simulation"
                pre = [m.collate(order[s:s + bs]) for s in range(0, len(order), bs)]
                nw = max(1, math.ceil(200 / bs))
                for kind, W in METHODS:
                    # replay == the real run: log-probabilities of every decoder call of the first batch. The real run is repeated as well, to show its own
                    # run-to-run difference. FP32: within 1e-4. FP16 (one rounding step of a logit near 10 is 0.008): within REPLAY16, same shapes, no NaN.
                    grab, eng = [], m.exact if kind == "exact" else m.bm
                    real = eng._out
                    eng._out = lambda *x, **k: (grab.append(real(*x, **k)), grab[-1])[1]
                    calls = []
                    for what in ("real", "again", "replay"):
                        grab.clear()
                        if what == "replay":
                            (m.rep if kind == "exact" else m.bm).forwards(*m.to(pre[0]), plan0)
                        elif kind == "exact":
                            q0, _ = m.rep.record(*m.to(pre[0]), W)
                        else:
                            q0 = {}; m.bm.beam(*m.to(pre[0]), W, q0)
                        if what == "real":
                            plan0 = q0
                        calls.append(list(grab))
                    del eng._out
                    c = r["replay_check"][f"{dt}/b{bs}/{kind}{W}"] = {"replay_max_diff": max_diff(calls[0], calls[2]), "real_run_repeated_max_diff": max_diff(calls[0], calls[1])}
                    print(f"[replay] {D} {dt} b{bs} {kind}{W}", json.dumps(c), flush=True)
                    json.dump(res, open(a.out_file, "w"), indent=1)
                    assert c["replay_max_diff"] <= (1e-4 if dt == "fp32" else REPLAY16), "forward-only replay differs from the real run"
                    del calls, grab
                    if a.check:
                        continue
                    plans = []
                    for b in pre:
                        if kind == "exact":
                            plans.append(m.rep.record(*m.to(b), W)[0])
                        else:
                            q = {}; m.bm.beam(*m.to(b), W, q); q.pop("kept"); plans.append(q)
                    fw = m.rep.forwards if kind == "exact" else m.bm.forwards
                    S, top = passes(lambda i: m.e2e(kind, W, pre[i]), pre, nw, a.repeats, False)

                    def fwd(i):
                        fw(*m.to(pre[i]), plans[i])
                    F, _ = passes(fwd, pre, nw, a.repeats, True)
                    del plans
                    n = len(order)
                    x = r["runs"][f"{dt}/b{bs}/{kind}{W}"] = {
                        "users": n, "batches": len(pre), "e2e_ms": (1000 * S.sum(1) / n).tolist(), "forward_ms": (1000 * F.sum(1) / n).tolist(),
                        "hr10": T.hr10(top, [m.targets[u] for u in order]),
                        "e2e_batch_ms_mean": (1000 * S.mean(0)).tolist(), "forward_batch_ms_mean": (1000 * F.mean(0)).tolist()}
                    lists[f"{D}/{dt}/b{bs}/{kind}{W}"] = {"order": order, "top10": top}
                    print(f"[time] {D} {dt} batch {bs} {kind}{W}: e2e {np.mean(x['e2e_ms']):.3f} ms/user {np.round(x['e2e_ms'], 3).tolist()}  forwards {np.mean(x['forward_ms']):.3f}"
                          f" {np.round(x['forward_ms'], 3).tolist()}  HR@10 {x['hr10']:.4f}", flush=True)
                    json.dump(res, open(a.out_file, "w"), indent=1)
            del m
            if a.device == "cuda":
                torch.cuda.empty_cache()
    json.dump(res, open(a.out_file, "w"), indent=1)
    torch.save(lists, a.out_file.replace(".json", "_lists.pt"))
    print("all checks passed")


if __name__ == "__main__":
    main()
