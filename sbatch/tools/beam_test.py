"""Task Beam: beam_tree.Tree.beam / pruned_at / rank against a plain Python beam search (dict of prefixes, one user at a time) on random
catalogs with random per-prefix scores, both orders, widths 1 / 3 / 10 / 20 / 50 / unlimited. CPU, seconds."""
import random
import sys
import types

import torch

sys.path.insert(0, "/scratch/yw8866/mmgen/macrec")
from beam_tree import BIG, ORDERS, Tree, rank  # noqa: E402

random.seed(0); torch.manual_seed(0)
n_cmp = 0
for trial in range(6):
    codes = list({(random.randrange(30),) + tuple(random.randrange(6) for _ in range(4)) for _ in range(600)})
    random.shuffle(codes)
    cat, N, B = types.SimpleNamespace(code=torch.tensor(codes)), len(codes), 8
    for o, col in ORDERS.items():
        t = Tree(cat, o)
        seq = [tuple(c[j] for j in col) for c in codes]
        inc = [{} for _ in range(B)]                                   # per user: score increment of every prefix (<= 0)
        cumd = [{} for _ in range(B)]
        for u in range(B):
            for q in seq:
                for d in range(1, 6):
                    if q[:d] not in cumd[u]:
                        cumd[u][q[:d]] = (cumd[u][q[:d - 1]] if d > 1 else 0.0) - random.random() * 4
        lev = [torch.tensor([[cumd[u][q[:d]] for q in seq] for u in range(B)], dtype=torch.float64) for d in range(1, 6)]
        cum, sc = t.cum(lev), lev[4]
        tgt = torch.tensor([random.randrange(N) for _ in range(B)])
        for W in (1, 3, 10, 20, 50, None):
            al = t.beam(cum, W)
            r, p = rank(sc, t.items(al[4]), tgt), t.pruned_at(al, tgt)
            for u in range(B):
                beam, dead = [()], None
                for d in range(1, 6):
                    cand = sorted({q[:d] for q in seq if q[:d - 1] in set(beam)}, key=lambda x: -cumd[u][x])
                    beam = cand if W is None else cand[:W]
                    if dead is None and seq[tgt[u]][:d] not in beam:
                        dead = d - 1
                assert int(p[u]) == (5 if dead is None else dead)
                assert int(r[u]) == (beam.index(seq[tgt[u]]) if dead is None else BIG)
                assert {seq[i] for i in t.items(al[4])[u].nonzero().flatten().tolist()} == set(beam)
                n_cmp += 1
print("beam test ok:", n_cmp, "user x width x order comparisons")
