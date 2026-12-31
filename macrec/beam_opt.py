"""mmgen addition (Task Beam part C, docs/MFD_REPORT.md §29): a real catalog-constrained beam search on MD-MFD, order s t1 t2 v1 v2, pruned by the
cumulative weighted score (1, .5, .5): the search that beam_mfd.py simulates. Written to be fast, as the counterpart of P1a-opt:
  4 sequential decoder calls (P1a-opt: 3), W = beam width, KV cache over the tree, full-vocabulary log-softmax as everywhere:
    1  [start]            1 row        -> P(s);            keep W codes
    2  [s, <T>|<I>]       2 W rows     -> P(t1|s) AND P(v1|s) (v1 depends on s only);   keep W (s, t1)
    3  [t1]               W rows       -> P(t2|s,t1);      keep W (s, t1, t2);   then v1 from call 2, no decoder call: keep W (s, t1, t2, v1)
    4  [v1]               W rows       -> P(v2|s,v1);      keep W items
  The catalog constraint is a padded child table per level on the GPU; every shape is fixed (W rows per user), so there is no Python loop over users or
  beams, no host sync before the result, and cross-attention needs no per-user padding. No HF generate."""
import torch

from beam_tree import Tree
from mfd_eval import excl_cumsum
from mfd_mv_infer import encode
from r23_p1aopt import P1aOpt, _rms

NEG = float("-inf")


class BeamOpt(P1aOpt):
    steps = 4

    def __init__(self, model, cat, T, I, w_t=0.5, w_i=0.5):
        super().__init__(model, cat, T, I)
        self.w = (w_t, w_t, w_i, w_i)
        tr = Tree(cat, "text_first")
        self.ch, self.cc = [], []                                             # level d -> d+1: child prefix ids (-1 = padding), child codes
        for d in range(1, 5):
            par = tr.parent[d]
            cnt = torch.bincount(par, minlength=tr.n[d - 1])
            assert bool((par[1:] >= par[:-1]).all()) and int(cnt.min()) > 0
            i = torch.arange(len(par), device=par.device)
            pos = i - excl_cumsum(cnt)[par]
            ch = torch.full((tr.n[d - 1], int(cnt.max())), -1, dtype=torch.long, device=par.device)
            cc = torch.zeros_like(ch)
            ch[par, pos] = i
            cc[par, pos] = tr.last[d]
            self.ch.append(ch); self.cc.append(cc)
        self.item = tr.rep[4]
        self.tok1, self.tok2, self.tok4 = cat.tok[0], cat.tok[1][tr.last[1]], cat.tok[3][tr.last[3]]   # token fed after level 1 / 2 / 4 (by prefix)
        self.TI = torch.tensor([T, I], device=self.item.device)

    def _ud(self, tok, p0, anc, cx):
        """_depth for a fixed number of rows per user: tok (B, R, P); anc = [(K_l, V_l)] of positions 0 .. p0-1, K_l (B, R|1, H, dk)."""
        Kc, Vc, mb = cx
        B, R, P = tok.shape
        H, dk, inner = self.H, self.dk, self.inner
        h = self.E[tok]
        bias = self.pos_bias[:, p0:p0 + P, :p0 + P] + self.causal[p0:p0 + P, :p0 + P]
        Ks, Vs = [], []
        for l, L in enumerate(self.layers):
            q, k, v = (_rms(h, L["ln_s"], self.eps) @ L["qkv"]).view(B, R, P, 3, H, dk).unbind(3)   # (B, R, P, H, dk)
            Ks.append(k); Vs.append(v)
            if P == 1:
                q1 = q[:, :, 0]
                kk, vv = [a[0][l] for a in anc] + [k[:, :, 0]], [a[1][l] for a in anc] + [v[:, :, 0]]
                s = torch.stack([(q1 * x).sum(-1) for x in kk], -1) + bias[:, 0]
                w = torch.softmax(s.float(), -1).type_as(s)
                o = sum(w[..., j:j + 1] * vv[j] for j in range(len(vv))).reshape(B, R, 1, inner)
            else:
                keys = torch.cat([a[0][l].expand(B, R, H, dk)[:, :, None] for a in anc] + [k], 2)
                vals = torch.cat([a[1][l].expand(B, R, H, dk)[:, :, None] for a in anc] + [v], 2)
                s = torch.einsum("brphd,brjhd->brhpj", q, keys) + bias
                w = torch.softmax(s.float(), -1).type_as(s)
                o = torch.einsum("brhpj,brjhd->brphd", w, vals).reshape(B, R, P, inner)
            h = h + o @ L["o"]
            cq = (_rms(h, L["ln_c"], self.eps) @ L["cq"]).view(B, R * P, H, dk).transpose(1, 2)
            s = torch.matmul(cq, Kc[l].transpose(3, 2)) + mb
            a = torch.softmax(s.float(), -1).type_as(s)
            h = h + torch.matmul(a, Vc[l]).transpose(1, 2).reshape(B, R, P, inner) @ L["co"]
            h = h + torch.relu(_rms(h, L["ln_f"], self.eps) @ L["wi"]) @ L["wo"]
        return _rms(h, self.lnf, self.eps), Ks, Vs

    # ------------------------------------------------------------- the 4 model calls (used by the search and by the forward-only replay)
    def _start(self, ids, mask):
        enc, m = encode(self.model, ids, mask)
        cx = self._crosskv(enc, m)
        h, K, V = self._ud(torch.full((len(ids), 1, 1), self.start, device=ids.device, dtype=torch.long), 0, [], cx)
        return cx, ([k[:, :, 0] for k in K], [v[:, :, 0] for v in V]), self._out(h[:, 0, 0], [self.cat.tok[0]], False)[0]

    def _second(self, cx, kv0, tok2):
        """tok2 (B, 2 W, 2), row = slot * 2 + branch -> kv of s (B, W), kv of <T>, kv of <I>, log P(t1|s), log P(v1|s)"""
        h, K, V = self._ud(tok2, 1, [kv0], cx)
        g = lambda r, p: ([k[:, r::2, p] for k in K], [v[:, r::2, p] for v in V])
        a, b = self._o(h[:, 0::2, 1], self.cat.tok[1]), self._o(h[:, 1::2, 1], self.cat.tok[3])
        return g(0, 0), g(0, 1), g(1, 1), a, b

    def _o(self, h, col):
        B, R, d = h.shape
        return self._out(h.reshape(B * R, d), [col], False)[0].view(B, R, -1)

    def _next(self, cx, kv0, kvs, kvb, slot, tok, col):
        """one new position after [start, s, branch] of beam slot `slot` (B, W) -> log P(col)"""
        flat = (slot + self._base(slot)).reshape(-1)
        pick = lambda kv: tuple([x.flatten(0, 1)[flat].view(*slot.shape, self.H, self.dk) for x in y] for y in kv)
        h, _, _ = self._ud(tok[..., None], 3, [kv0, pick(kvs), pick(kvb)], cx)
        return self._o(h[:, :, 0], col)

    @staticmethod
    def _base(slot):
        return torch.arange(slot.shape[0], device=slot.device)[:, None] * slot.shape[1]

    def _prune(self, cum, lp, pid, d):
        """expand prefixes pid (B, W) of level d by their catalog children, keep the W best -> (cum, parent slot, child prefix)"""
        W = pid.shape[1]
        ch, cc = self.ch[d - 1][pid], self.cc[d - 1][pid]                    # (B, W, C)
        s = (cum[..., None] + self.w[d - 1] * lp.gather(2, cc)).masked_fill(ch < 0, NEG)
        cum, i = s.flatten(1).topk(W, dim=1)
        return cum, i // ch.shape[2], ch.flatten(1).gather(1, i).clamp(min=0)

    @torch.no_grad()
    def beam(self, ids, mask, W, plan=None):
        """-> item ids (B, W) by descending score (-1 = fewer than W items), scores. plan: dict that receives the inputs of the decoder calls."""
        cat = self.cat
        cx, kv0, lps = self._start(ids, mask)
        cum, p1 = lps.topk(W, dim=1)
        c1 = cum
        tok2 = torch.stack([self.tok1[p1][..., None].expand(-1, -1, 2), self.TI.expand(*p1.shape, 2)], -1).flatten(1, 2)
        kvs, kvt, kvi, lt1, lv1 = self._second(cx, kv0, tok2)
        cum, slot, p2 = self._prune(cum, lt1, p1, 1)
        c2, s3, t3 = cum, slot, self.tok2[p2]
        cum, par, p3 = self._prune(cum, self._next(cx, kv0, kvs, kvt, s3, t3, cat.tok[2]), p2, 2)
        c3 = cum
        slot = slot.gather(1, par)
        cum, par, p4 = self._prune(cum, lv1.gather(1, slot[..., None].expand(-1, -1, lv1.shape[2])), p3, 3)
        c4 = cum
        slot = slot.gather(1, par)
        s4, t4 = slot, self.tok4[p4]
        cum, par, p5 = self._prune(cum, self._next(cx, kv0, kvs, kvi, s4, t4, cat.tok[4]), p4, 4)
        if plan is not None:
            plan.update(tok2=tok2, s3=s3, t3=t3, s4=s4, t4=t4, kept=[(p1, c1), (p2, c2), (p3, c3), (p4, c4), (p5, cum)])
        return torch.where(torch.isfinite(cum), self.item[p5], torch.full_like(p5, -1)), cum

    @torch.no_grad()
    def forwards(self, ids, mask, plan):
        """the model calls of beam() alone (encoder, 4 decoder calls, output projections), inputs from the recorded plan"""
        cx, kv0, _ = self._start(ids, mask)
        kvs, kvt, kvi, _, _ = self._second(cx, kv0, plan["tok2"])
        self._next(cx, kv0, kvs, kvt, plan["s3"], plan["t3"], self.cat.tok[2])
        return self._next(cx, kv0, kvs, kvi, plan["s4"], plan["t4"], self.cat.tok[4])


class ExactReplay:
    """The model calls of P1aOpt.infer (exact scoring) alone: record() stores the inputs of its decoder calls, forwards() re-runs them."""
    steps = 3

    def __init__(self, eng):
        self.e = eng

    def record(self, ids, mask, K):
        e, plan = self.e, []
        real = e._depth

        def rec(tok, p0, anc, u, cx):
            plan.append((tok, [a[2] for a in anc], u))
            return real(tok, p0, anc, u, cx)
        e._depth = rec
        try:
            r = e.infer(ids, mask, K)
        finally:
            del e._depth
        return plan, r

    @torch.no_grad()
    def forwards(self, ids, mask, plan):
        e, cat = self.e, self.e.cat
        lt, li = cat.levels["t"], cat.levels["i"]
        enc, m = encode(e.model, ids, mask)
        cx = e._crosskv(enc, m)
        h, K0, V0 = e._depth(plan[0][0], 0, [], plan[0][2], cx)
        K0, V0 = [k[:, 0] for k in K0], [v[:, 0] for v in V0]
        e._out(h[:, 0], [cat.tok[0]], False)
        tok, (r,), u = plan[1]
        h, K, V = e._depth(tok, 1, [(K0, V0, r)], u, cx)
        K1, V1 = [k[0::2, 0] for k in K], [v[0::2, 0] for v in V]
        K2, V2 = [k[:, 1] for k in K], [v[:, 1] for v in V]
        e._out(h[0::2, 1], [cat.tok[lt[0]]], False); e._out(h[1::2, 1], [cat.tok[li[0]]], False)
        for tok, (a0, a1, a2), u in plan[2:]:
            h, _, _ = e._depth(tok, 3, [(K0, V0, a0), (K1, V1, a1), (K2, V2, a2)], u, cx)
            out = e._out(h[:, 0], [cat.tok[lt[1]], cat.tok[li[1]]], False)
        return out
