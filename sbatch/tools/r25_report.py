"""mmgen addition (docs/MFD_REPORT.md §25): round-25 report, screening and selection (CPU, from saved ranks / fdumps / stats).

Every run = a run dir mfd/<D>/<run>/seed<S> with r21_eval (K_f 50, plain): r25_<VAR>, r25_<VAR>__<rule> (checkpoint rules of `sel`
runs), r25_E9k4_lr1e3 / r24_E9k4_lr2e3 / r25_E9k4_lr3e3. M = r24_lr2e3 (main method), C = MQL4GRec (own settings), D = MACRec paper.
Screening (seed 42, all three datasets): per dataset valid / test HR@10, NDCG@10 and paired CIs vs M and C; POOLED 3-dataset valid /
test vs M and C (stratified paired bootstrap); a config is a WINNER when its pooled valid HR@10 > M's pooled valid HR@10.
Also per run: best epoch (or the rule's epoch), epochs run, clip fraction and gradient-norm stats, E6 split (repeat-f / new-f HR@10,
from its fdump), and for `sel` runs the per-epoch validation curves (r25_select.jsonl).
  --stage e1     E9k4 lr search: best of lr 1e-3 / 2e-3 / 3e-3 by pooled 3-dataset valid HR@10 -> geo/r25_stage_e1.json
  --stage t      T1-T4 screen: winners among the `sel` rule checkpoints (hr, ema*, avg5; `loss` = the retrained M, never a winner),
                 T2 (cos100, cos100_wu05, bs2048_lr3e3, b2098) and T3 (dm256_lr1e3, l6_lr1e3); combination of the compatible winners:
                 the best winning rule (-> token sel, and that rule's checkpoint), the best winning schedule (cos100 | cos100_wu05),
                 bs2048_lr3e3, b2098, the best winning T3 config; lr conflicts (T2c's lr 3e-3 vs T3's lr 1e-3) keep the better one
                 -> geo/r25_stage_t.json (combo VAR and the run name to read; null when < 2 components: nothing new to train)
  --stage best   EMA-by-HR alone (r25_sel__<T rule>) unless the combination's pooled valid HR@10 is > it + 0.001 (user rule 2026-12-10)
                 -> geo/r25_stage_best.json
  --final RUN    3 datasets x 3 seeds: RUN vs M, C, D (per dataset mean / std / per seed; per dataset and seed paired CIs; pooled over
                 datasets per seed and pooled over seeds), per-dataset 3-seed means vs the targets -> geo/r25_final_<RUN>.json
Stages exit 2 when a result they need is missing (stage jobs run with afterany).
Out: geo/r25_report.json + printed tables.   Usage: python r25_report.py [--stage e1|t|best] [--final RUN]"""
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
import r24_baselines as RB  # noqa: E402
from plugin_paired import paired  # noqa: E402
from r22_runs_report import f_analysis  # noqa: E402

R = E.R
DS, SEEDS, SPS = ("Arts", "Instruments", "Games"), (42, 43, 44), ("valid", "test")
KEYS = ("hr1", "hr5", "hr10", "ndcg5", "ndcg10")
MET = (("hr10", E.hr), ("ndcg10", E.ndcg))
M = "r24_lr2e3"
TARGET = {"Arts": 0.131, "Instruments": 0.136, "Games": 0.105}           # professor's target, 3-seed test HR@10
E1 = ("r25_E9k4_lr1e3", "r24_E9k4_lr2e3", "r25_E9k4_lr3e3")
RULES = ("hr", "ema999loss", "ema999hr", "ema9999loss", "ema9999hr", "avg5")
T2 = ("cos100", "cos100_wu05", "bs2048_lr3e3", "b2098")
T3 = ("dm256_lr1e3", "l6_lr1e3")
ORDER = ("sel", "cos100", "wu05", "bs2048", "b2098", "dm256", "l6", "lr1e3", "lr3e3")


def rd(D, run, S):
    return f"{R}/mfd/{D}/{run}/seed{S}"


def ev(D, run, S):
    d = rd(D, run, S)
    if not os.path.exists(f"{d}/r21_eval/ranks.pt"):
        return None
    r = torch.load(f"{d}/r21_eval/ranks.pt", weights_only=False)
    return json.load(open(f"{d}/r21_eval/eval.json")), {sp: r[sp]["plain"].numpy() for sp in SPS}


def train(D, run, S):
    """training info; a rule checkpoint reads its parent run (r25_<VAR>) and its own r25_ckpt.json."""
    parent = run.split("__")[0]
    f = f"{rd(D, parent, S)}/train_stats.json"
    if not os.path.exists(f):
        return None
    st = json.load(open(f))
    clip = (st.get("r24") or st.get("r21") or {}).get("clip")
    out = {"epochs_run": st.get("epochs_run"), "best_epoch_loss": st.get("best_epoch"), "global_steps": st.get("global_steps"),
           "wall_s": st.get("train_wall_seconds"), "gpu": st.get("gpu"), "clip": clip}
    g = f"{rd(D, parent, S)}/grad_norms.json"
    if os.path.exists(g):
        n = np.array(json.load(open(g)))
        out["grad"] = {"median": float(np.median(n)), "p90": float(np.percentile(n, 90)), "max": float(n.max()),
                       "max_over_median": float(n.max() / np.median(n)), "nonfinite": int((~np.isfinite(n)).sum())}
    ck = f"{rd(D, run, S)}/r25_ckpt.json"
    if os.path.exists(ck):
        c = json.load(open(ck))
        out["rule_epoch"], out["rule_value"] = c["epoch"], c["value"]
    sel = f"{rd(D, parent, S)}/r25_select.json"
    if os.path.exists(sel):
        out["select"] = json.load(open(sel))["checkpoints"]
    return out


def curves(D, run, S):
    f = f"{rd(D, run.split('__')[0], S)}/r25_select.jsonl"
    if not os.path.exists(f):
        return None
    return [json.loads(l) for l in open(f)]


def e6(D, run, S, test_ranks):
    fa = f_analysis(D, f"{R}/geo/r22/{D}/fdump_{run}_s{S}.pt", "1+2+2", test_ranks, E.C_ranks(D, S, "test"))
    return fa[0]["e6"] if fa else None


def screen(run, S=42):
    """per dataset + pooled 3-dataset, vs M and C; None when a dataset is missing."""
    res, rk, rm, rc = {"run": run, "seed": S, "datasets": {}}, {}, {}, {}
    for D in DS:
        x, m = ev(D, run, S), ev(D, M, S)
        if x is None or m is None:
            return None
        rk[D], rm[D] = x[1], m[1]
        rc[D] = {sp: E.C_ranks(D, S, sp) for sp in SPS}
        n = len(x[1]["test"])
        boot = np.random.default_rng(0).integers(0, n, size=(2000, n))
        d = {sp: {k: x[0][sp]["plain"][k] for k in KEYS} for sp in SPS}
        for sp in SPS:
            d[f"vs_M_{sp}"] = paired(x[1][sp], m[1][sp], boot)
            d[f"vs_C_{sp}"] = paired(x[1][sp], rc[D][sp], boot)
            d[f"M_{sp}"] = {k: m[0][sp]["plain"][k] for k in KEYS}
        d["e6"] = e6(D, run, S, x[1]["test"])
        d["M_e6"] = e6(D, M, S, m[1]["test"])
        d["train"] = train(D, run, S)
        d["f_test"] = x[0]["test"].get("f")
        res["datasets"][D] = d
    rng = np.random.default_rng(0)
    for sp in SPS:
        tot = sum(len(rk[D][sp]) for D in DS)
        mean = lambda rr, f: float(sum(f(rr[D][sp]).sum() for D in DS) / tot)
        res[sp] = {"model": {m: mean(rk, f) for m, f in MET}, "M": {m: mean(rm, f) for m, f in MET},
                   "C": {m: mean(rc, f) for m, f in MET}}
        for b, rr in (("M", rm), ("C", rc)):
            res[sp][f"vs_{b}"] = {m: E.strat_boot({D: f(rk[D][sp]) - f(rr[D][sp]) for D in DS}, rng) for m, f in MET}
    res["winner"] = res["valid"]["model"]["hr10"] > res["valid"]["M"]["hr10"]
    return res


def key(s):
    return (s["valid"]["model"]["hr10"], s["valid"]["model"]["ndcg10"])


def canon(tokens):
    return "_".join(t for t in ORDER if t in tokens)


def print_screen(s):
    f = E.fmt
    print(f"{s['run']:28s} pooled valid HR@10 {s['valid']['model']['hr10']:.4f} (M {s['valid']['M']['hr10']:.4f}, C {s['valid']['C']['hr10']:.4f}) "
          f"vs M {f(s['valid']['vs_M']['hr10'])} NDCG {f(s['valid']['vs_M']['ndcg10'])} | test HR@10 {s['test']['model']['hr10']:.4f} "
          f"vs M {f(s['test']['vs_M']['hr10'])} vs C {f(s['test']['vs_C']['hr10'])} NDCG vs M {f(s['test']['vs_M']['ndcg10'])} "
          f"vs C {f(s['test']['vs_C']['ndcg10'])} | winner {s['winner']}")
    for D, d in s["datasets"].items():
        pc = lambda p: f"{p['diff']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"
        t = d["train"] or {}
        cl = t.get("clip") or {}
        g = t.get("grad") or {}
        print(f"   {D:11s} valid {d['valid']['hr10']:.4f} / {d['valid']['ndcg10']:.4f} (vs M {pc(d['vs_M_valid']['hr10'])}) | test "
              f"{d['test']['hr10']:.4f} / {d['test']['ndcg10']:.4f} (vs M {pc(d['vs_M_test']['hr10'])}, NDCG {pc(d['vs_M_test']['ndcg10'])}; "
              f"vs C {pc(d['vs_C_test']['hr10'])}, NDCG {pc(d['vs_C_test']['ndcg10'])})")
        e, em = d.get("e6") or {}, d.get("M_e6") or {}
        print(f"      epochs {t.get('epochs_run')} best(loss) {t.get('best_epoch_loss')} rule epoch {t.get('rule_epoch')} | clip "
              f"{cl.get('clipped_share', float('nan')):.3f} grad median {g.get('median', float('nan')):.2f} p90 {g.get('p90', float('nan')):.2f} "
              f"max {g.get('max', float('nan')):.2f} | E6 {json.dumps({k: round(v, 4) for k, v in e.items() if isinstance(v, float)})[:200]} "
              f"M {json.dumps({k: round(v, 4) for k, v in em.items() if isinstance(v, float)})[:120]}")


def all_runs():
    names = set()
    for p in glob.glob(f"{R}/mfd/Arts/r25_*/seed42/r21_eval/ranks.pt") + [f"{R}/mfd/Arts/{r}/seed42/r21_eval/ranks.pt" for r in E1]:
        names.add(p.split("/")[-4])
    return sorted(n for n in names if os.path.exists(f"{R}/mfd/Arts/{n}/seed42/r21_eval/ranks.pt"))


def stage_e1():
    S = {r: screen(r) for r in E1}
    miss = [r for r, s in S.items() if s is None]
    if miss:
        print("E1 stage: missing", miss)
        sys.exit(2)
    best = max(S, key=lambda r: key(S[r]))
    out = {"pooled_valid_hr10": {r: S[r]["valid"]["model"]["hr10"] for r in S}, "M_pooled_valid_hr10": S[best]["valid"]["M"]["hr10"],
           "selected": best, "var": best[4:], "beats_M_on_valid": S[best]["winner"]}
    json.dump(out, open(f"{R}/geo/r25_stage_e1.json", "w"), indent=1)
    print("E1 stage:", json.dumps(out))


def stage_t():
    cand = [f"r25_sel__{r}" for r in RULES] + [f"r25_{v}" for v in T2 + T3]
    S = {r: screen(r) for r in cand}
    miss = [r for r, s in S.items() if s is None and r != "r25_sel__avg5"]
    if miss:
        print("T stage: missing", miss)
        sys.exit(2)
    win = {r: s for r, s in S.items() if s is not None and s["winner"]}
    comp, why = [], []
    rules = [r for r in win if r.startswith("r25_sel__")]
    rule = max(rules, key=lambda r: key(win[r])) if rules else None
    if rule:
        comp.append("sel"); why.append(f"checkpoint rule {rule.split('__')[1]}")
    sch = [r for r in win if r in ("r25_cos100", "r25_cos100_wu05")]
    if sch:
        b = max(sch, key=lambda r: key(win[r])); comp += b[4:].split("_"); why.append(f"schedule {b[4:]}")
    if "r25_b2098" in win:
        comp.append("b2098"); why.append("b2098")
    t2c = win.get("r25_bs2048_lr3e3")
    t3 = [r for r in win if r[4:] in T3]
    t3b = max(t3, key=lambda r: key(win[r])) if t3 else None
    if t2c and t3b:                                       # lr 3e-3 vs lr 1e-3: keep the better one
        keep = "r25_bs2048_lr3e3" if key(t2c) >= key(win[t3b]) else t3b
        why.append(f"T2c / T3 lr conflict -> {keep[4:]}")
        comp += keep[4:].split("_")
    elif t2c:
        comp += ["bs2048", "lr3e3"]; why.append("bs2048_lr3e3")
    elif t3b:
        comp += t3b[4:].split("_"); why.append(t3b[4:])
    n_comp = len(why)                                      # one entry per component (a resolved lr conflict = one)
    var = canon(set(comp)) if comp else None
    out = {"winners": {r: win[r]["valid"]["model"]["hr10"] for r in win}, "M_pooled_valid_hr10": next(iter(S.values()))["valid"]["M"]["hr10"],
           "pooled_valid_hr10": {r: (s["valid"]["model"]["hr10"] if s else None) for r, s in S.items()},
           "components": why, "rule": rule.split("__")[1] if rule else None,
           "combo_var": var if n_comp >= 2 else None,
           "combo_run": (f"r25_{var}__{rule.split('__')[1]}" if rule else f"r25_{var}") if n_comp >= 2 else None}
    json.dump(out, open(f"{R}/geo/r25_stage_t.json", "w"), indent=1)
    print("T stage:", json.dumps(out, indent=1))


def stage_best():
    t = json.load(open(f"{R}/geo/r25_stage_t.json"))
    cand = list(t["winners"]) + ([t["combo_run"]] if t["combo_run"] else [])
    S = {r: screen(r) for r in cand}
    miss = [r for r, s in S.items() if s is None]
    if miss:
        print("best stage: missing", miss)
        sys.exit(2)
    # 2026-12-10 rule (user): the combination is adopted only if its pooled valid HR@10 beats EMA-by-HR alone (r25_sel__<T rule>) by
    # MORE than 0.001; otherwise the selected config is EMA 0.999 + validation-HR checkpointing alone (`sel`, rule checkpoint).
    base = f"r25_sel__{t['rule']}"
    win = {r: s for r, s in S.items() if s["winner"]}
    best, why = None, "no winner"
    if base in win:
        best, why = base, "EMA-by-HR alone"
        cr = t["combo_run"]
        if cr in S and S[cr]["valid"]["model"]["hr10"] > S[base]["valid"]["model"]["hr10"] + 0.001:
            best, why = cr, "combination > EMA-by-HR + 0.001"
        elif cr in S:
            why = f"combination {S[cr]['valid']['model']['hr10']:.4f} not > EMA-by-HR {S[base]['valid']['model']['hr10']:.4f} + 0.001"
    elif win:
        best, why = max(win, key=lambda r: key(win[r])), "best winner (EMA-by-HR not a winner)"
    var = best[4:].split("__")[0] if best else None
    out = {"pooled_valid_hr10": {r: s["valid"]["model"]["hr10"] for r, s in S.items()}, "best_run": best, "best_var": var, "why": why,
           "M_pooled_valid_hr10": next(iter(S.values()))["valid"]["M"]["hr10"] if S else None}
    json.dump(out, open(f"{R}/geo/r25_stage_best.json", "w"), indent=1)
    print("best stage:", json.dumps(out, indent=1))


def final(run):
    out, diffs, missing = {"run": run, "datasets": {}, "pooled": {}, "targets": TARGET}, {}, []
    for D in DS:
        per = {}
        for S in SEEDS:
            x, m = ev(D, run, S), ev(D, M, S)
            if x is None or m is None:
                missing.append(f"{D} s{S}")
                continue
            rk = {sp: {"X": x[1][sp], "M": m[1][sp], "C": E.C_ranks(D, S, sp),
                       "D": RB.ranks(D, "macrecpaper", f"{R}/baselines/{D}/macrecpaper/seed{S}", sp)} for sp in SPS}
            rng, row = np.random.default_rng(S), {}
            for sp in SPS:
                for k, v in rk[sp].items():
                    row[f"{k} {sp}"] = {mm: float(f(v).mean()) for mm, f in MET}
                for b in ("M", "C", "D"):
                    row[f"X - {b} {sp}"] = {mm: E.strat_boot({D: f(rk[sp]["X"]) - f(rk[sp][b])}, rng) for mm, f in MET}
                    for mm, f in MET:
                        diffs.setdefault((b, sp, mm), {}).setdefault(S, {})[D] = f(rk[sp]["X"]) - f(rk[sp][b])
            row["train"] = train(D, run, S)
            per[S] = row
        keys = [k for k in next(iter(per.values()), {}) if " - " not in k and k != "train"]
        ms = lambda a: {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)) if len(a) > 1 else None, "per_seed": [float(y) for y in a]}
        out["datasets"][D] = {"seeds": list(per), "mean_std": {k: {mm: ms([per[S][k][mm] for S in per]) for mm, _ in MET} for k in keys},
                              "per_seed": {str(S): r for S, r in per.items()}}
        if per:
            out["datasets"][D]["test_hr10_vs_target"] = out["datasets"][D]["mean_std"]["X test"]["hr10"]["mean"] - TARGET[D]
    rng = np.random.default_rng(0)
    for (b, sp, mm), bys in diffs.items():
        full = {S: v for S, v in bys.items() if len(v) == len(DS)}
        res = {str(S): E.strat_boot(v, rng) for S, v in full.items()}
        if len(full) == len(SEEDS):
            res["pooled_over_seeds"] = E.strat_boot({D: np.mean([full[S][D] for S in full], 0) for D in DS}, rng)
        out["pooled"][f"X - {b} {sp} {mm}"] = res
    out["missing"] = missing
    json.dump(out, open(f"{R}/geo/r25_final_{run}.json", "w"), indent=1, default=str)
    f = E.fmt
    print(f"final {run} | missing: {missing or 'none'}")
    for D, v in out["datasets"].items():
        print(f"== {D} seeds {v['seeds']}  target test HR@10 {TARGET[D]}  (X test mean − target {v.get('test_hr10_vs_target', float('nan')):+.4f})")
        for k, x in v["mean_std"].items():
            print(f"  {k:8s} HR@10 {x['hr10']['mean']:.4f} ± {x['hr10']['std'] or 0:.4f} {['%.4f' % y for y in x['hr10']['per_seed']]}  "
                  f"NDCG@10 {x['ndcg10']['mean']:.4f} ± {x['ndcg10']['std'] or 0:.4f}")
        for S, row in v["per_seed"].items():
            for k, p in row.items():
                if " - " in k:
                    print(f"  s{S} {k:12s} HR {f(p['hr10'])}  NDCG {f(p['ndcg10'])}")
    for k, v in out["pooled"].items():
        print(f"pooled {k:20s}: " + "  ".join(f"{s} {f(c)}" for s, c in v.items()))


def main():
    a = sys.argv[1:]
    if "--final" in a:
        return final(a[a.index("--final") + 1])
    st = a[a.index("--stage") + 1] if "--stage" in a else None
    if st == "e1":
        return stage_e1()
    if st == "t":
        return stage_t()
    if st == "best":
        return stage_best()
    rep = {}
    for r in all_runs():
        s = screen(r)
        if s is None:
            print(f"{r}: not all three datasets yet")
            continue
        rep[r] = s
        print_screen(s)
        c = curves("Arts", r, 42)
        if c and "__" not in r:
            print("   Arts curves (epoch: raw loss / HR@10; ema999 HR; ema9999 HR):",
                  " ".join(f"{x['epoch']}:{x['raw_loss']:.4f}/{x.get('raw_hr10', float('nan')):.4f}/{x.get('ema999_hr10', float('nan')):.4f}/"
                           f"{x.get('ema9999_hr10', float('nan')):.4f}" for x in c))
    json.dump(rep, open(f"{R}/geo/r25_report.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
