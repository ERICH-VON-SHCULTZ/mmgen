"""mmgen addition (Task Beam, docs/MFD_REPORT.md §29): exact scoring vs catalog-constrained beam search on ONE table of prefix scores.

Tree over the catalog SIDs in one decoding order, text first [s, t1, t2, v1, v2] or image first [s, v1, v2, t1, t2]: level d = 1..5 holds the distinct catalog prefixes of length d (all shared codes).
cum[d] (B, n_d) = cumulative (weighted) score of every prefix for every user; cum[5] = the item score of exact scoring.
  beam(cum, W): keep the W best prefixes of level 1; at every next level expand the kept prefixes by their catalog children and
  keep the W best by cumulative score (= HF beam search under a catalog trie: full-vocabulary log-probabilities, no renormalisation).
  Survivors of level 5 are the returned list, ranked by the final score. W = None: nothing is pruned."""
import torch

BIG = 10 ** 6
ORDERS = {"text_first": (0, 1, 2, 3, 4), "image_first": (0, 3, 4, 1, 2)}     # columns of cat.code (s t1 t2 v1 v2)


class Tree:
    def __init__(self, cat, order="text_first"):
        code = cat.code[:, list(ORDERS[order])]                                                      # (N, 5) local code indices, order s t1 t2 v1 v2
        assert code.shape[1] == 5
        self.N = len(code)
        self.pid, self.parent, self.last = [], [], []                          # per level: item -> prefix; prefix -> parent / own code
        for d in range(1, 6):
            uk, inv = torch.unique(code[:, :d], dim=0, return_inverse=True)     # lexicographic: children of a prefix are contiguous
            rep = torch.empty(len(uk), dtype=torch.long, device=code.device).scatter_(0, inv, torch.arange(self.N, device=code.device))
            self.pid.append(inv)
            self.parent.append(self.pid[d - 2][rep] if d > 1 else None)
            self.last.append(uk[:, -1])
        self.rep = [torch.empty(len(l), dtype=torch.long, device=code.device).scatter_(0, p, torch.arange(self.N, device=code.device))
                    for l, p in zip(self.last, self.pid)]                       # one item of every prefix
        self.n = [len(x) for x in self.last]
        assert self.n[4] == self.N, "SIDs are not unique"

    def beam(self, cum, W):
        """-> list of 5 bool masks (B, n_d): prefixes alive after the pruning of level d."""
        alive = []
        for d in range(5):
            s = cum[d]
            if d:
                s = s.masked_fill(~alive[-1][:, self.parent[d]], float("-inf"))
            if W is None or W >= s.shape[1]:
                alive.append(torch.isfinite(s))
            else:
                v, i = s.topk(W, dim=1)
                alive.append(torch.zeros_like(s, dtype=torch.bool).scatter_(1, i, torch.isfinite(v)))
        return alive

    def cum(self, lev):
        """lev: 5 tensors (B, N) by item, the cumulative score after each step -> list of (B, n_d) by prefix."""
        return [x[:, r] for x, r in zip(lev, self.rep)]

    def items(self, x):
        """level-5 tensor (B, N) by prefix -> by item id"""
        return x[:, self.pid[4]]

    def pruned_at(self, alive, tgt):
        """0-based level at which the target's prefix was pruned; 5 = the target survived."""
        ar = torch.arange(len(tgt), device=tgt.device)
        ok = torch.stack([a[ar, self.pid[d][tgt]] for d, a in enumerate(alive)], 1)   # monotone: once out, always out
        return ok.long().sum(1)


def rank(score, keep, tgt):
    """0-based rank of tgt among items with keep; ties by item id (= r21_eval); BIG = not in the list. score, keep (B, N) by item id."""
    ar = torch.arange(len(tgt), device=tgt.device)
    ts = score[ar, tgt][:, None]
    ids = torch.arange(score.shape[1], device=tgt.device)[None]
    r = (keep & ((score > ts) | ((score == ts) & (ids < tgt[:, None])))).sum(1)
    return torch.where(keep[ar, tgt], r, torch.full_like(r, BIG))
