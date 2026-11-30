"""mmgen addition (docs/MFD_REPORT.md §24): round-24 report and selection (CPU, from saved ranks / fdumps / stats).
Every run mfd/<D>/r24_<VAR>/seed<S> with r21_eval (plain K_f = 50): valid / test HR@1/5/10, NDCG@5/10; paired CIs vs P1a and vs C
of the same seed; E6 split (repeat-f / new-f HR@10, C - model, true-f median rank on new-f users) from its fdump; f diagnostics;
best epoch, optimizer steps, wall time, clipping, examples per epoch; ms/user. POOLED seed-42 Arts + Instruments (the screening
set) per VAR: HR@10 / NDCG@10 vs P1a and C, stratified paired bootstrap (r22_e10_report.strat_boot), valid and test.
Selection (validation only): a VAR "qualifies" when its pooled Arts + Instruments seed-42 valid HR@10 > P1a's.
  --stage a1     A1 = lr3e4 lr1e3 lr2e3 | do02 do03 wd01 gn5 | the pair lr1e3_do02: carry rule in main() (tested pair if it is the
                 best run; else best qualifying lr + best qualifying regularisation); stops (exit 2) if any A1 result is missing
                 -> geo/r24_stage_a1.json (carry, rule, reasons)
  --stage lrpeak best pure lr among 1e-3 .. 4e-3 -> geo/r24_stage_lrpeak.json (baselines get it too when it is above 2e-3)
  --stage ab     (stops if any A1 / A2 / B / 2026-11-25 result is missing) A-best = best qualifying Track A VAR (A1 + A2), B-best = best qualifying of B1 / B2; combo = A-best tokens
                 (+ the carried lr if A-best has none) + B token (if both exist) -> geo/r24_stage_ab.json
  --stage best   best of {A-best, B-best, combo} by pooled valid HR@10 (qualifying only) -> geo/r24_stage_best.json
  --stage retest §24.8 re-tests at lr 2e-3 (A01 / C033 / E9k4, each its own settings + lr 2e-3, runs r24_<VAR>_lr2e3): a re-test
                 qualifies when its pooled Arts + Instruments seed-42 valid HR@10 > that of M = P1a lr 2e-3 (r24_lr2e3, the main
                 method); stops (exit 2) if any is missing -> geo/r24_stage_retest.json
§24.8: every run is also compared with M (paired CIs vs M of the same seed, pooled vs M); M's E6 split and clipping are printed
next to each run's (round-21 / 22 entries keep their clip stats under train_stats r21).
Out: geo/r24_report.json + printed tables.  Usage: python r24_report.py [--stage a1|ab|best]"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
from plugin_paired import paired  # noqa: E402
from r22_runs_report import ev, f_analysis  # noqa: E402

R = E.R
KEYS = ("hr1", "hr5", "hr10", "ndcg5", "ndcg10")
SCREEN = ("Arts", "Instruments")
LRS = ("lr3e4", "lr1e3", "lr2e3")
REG = ("do02", "do03", "wd01", "gn5")
COMBO = "lr1e3_do02"                                        # the one lr + regularisation pair A1 tests directly (added 2026-11-24)
A1 = LRS + REG + (COMBO,)
EXTRA = ("lr3e3", "lr4e3", "lr2e3_do02")                     # added 2026-11-25: lr peak; lr 2e-3 + dropout 0.2 at P1a's size (so A2 can be read)
PEAK = ("lr1e3", "lr2e3", "lr3e3", "lr4e3")                  # pure learning-rate runs of the peak decision
RETEST = ("A01_lr2e3", "C033_lr2e3", "E9k4_lr2e3")          # §24.8: earlier P1a extensions at lr 2e-3 (selection vs M)
MAIN = "lr2e3"                                               # M = the main method since §24.7 (P1a at lr 2e-3)


def runs():
    out = {}
    for p in sorted(glob.glob(f"{R}/mfd/*/r24_*/seed*/r21_eval/ranks.pt")):
        rd = p.rsplit("/r21_eval/", 1)[0]
        D, V, S = rd.split("/")[-3], rd.split("/")[-2][4:], int(rd.split("/")[-1][4:])
        if {"v2", "noinit"} & set(V.split("_")):           # §24.6 other models (lr-specificity question): tools/r24_lrspec.py
            continue
        out[(D, V, S)] = rd
    return out


def stability(rd, st):
    """training-curve health: non-finite losses, largest epoch-to-epoch rise of the validation loss (and its epoch), rise of the last
    epoch over the best, median gradient norm in the first / last third of the steps and the largest norm."""
    h = [(e, l) for e, l in st.get("eval_history", [])]
    ls = [l for _, l in h]
    fin = [l for l in ls if l is not None and np.isfinite(l)]
    ups = [(b - a, h[i + 1][0]) for i, (a, b) in enumerate(zip(ls, ls[1:])) if np.isfinite(a) and np.isfinite(b)]
    out = {"nonfinite_eval_losses": len(ls) - len(fin), "max_epoch_rise": max(ups)[0] if ups else None, "max_rise_epoch": max(ups)[1] if ups else None,
           "best_eval_loss": min(fin) if fin else None, "last_minus_best": ls[-1] - min(fin) if fin else None,
           "epochs_to_best": st.get("best_epoch"), "epochs_run": st.get("epochs_run")}
    g = f"{rd}/grad_norms.json"
    if os.path.exists(g):
        n = np.array(json.load(open(g)))
        k = max(1, len(n) // 3)
        out.update(nonfinite_grad_norms=int((~np.isfinite(n)).sum()), grad_norm_median_first_third=float(np.median(n[:k])),
                   grad_norm_median_last_third=float(np.median(n[-k:])), grad_norm_max=float(np.nanmax(n)))
    return out


def one(D, V, S, rd):
    e, rk = ev(rd)
    eb, rb = E.ev(D, "P1a", S)
    em = E.ev(D, f"r24_{MAIN}", S) if V != MAIN else None
    n = len(rk["test"])
    boot = np.random.default_rng(0).integers(0, n, size=(2000, n))
    r = {"D": D, "var": V, "seed": S}
    for sp in ("valid", "test"):
        rc = E.C_ranks(D, S, sp)
        r[sp] = {k: e[sp]["plain"][k] for k in KEYS}
        r[f"P1a_{sp}"] = {k: eb[sp]["plain"][k] for k in KEYS}
        r[f"C_{sp}"] = {"hr10": float(E.hr(rc).mean()), "ndcg10": float(E.ndcg(rc).mean())}
        r[f"vs_P1a_{sp}"] = paired(rk[sp], rb[sp], boot)
        r[f"vs_C_{sp}"] = paired(rk[sp], rc, boot)
        if em:
            r[f"M_{sp}"] = {k: em[0][sp]["plain"][k] for k in KEYS}
            r[f"vs_M_{sp}"] = paired(rk[sp], em[1][sp], boot)
    r["f_test"] = e["test"].get("f")
    r["ms_per_user"] = e["test"]["plain"].get("ms_per_user")
    Ct = E.C_ranks(D, S, "test")
    fa = f_analysis(D, f"{R}/geo/r22/{D}/fdump_r24_{V}_s{S}.pt", "1+2+2", rk["test"], Ct)
    fb = f_analysis(D, E.fdump_path(D, "P1a", S), "1+2+2", rb["test"], Ct)
    r["e6"] = fa[0]["e6"] if fa else None
    r["P1a_e6"] = fb[0]["e6"] if fb else None
    if em:
        fm = f_analysis(D, E.fdump_path(D, f"r24_{MAIN}", S), "1+2+2", em[1]["test"], Ct)
        r["M_e6"] = fm[0]["e6"] if fm else None
        sm = json.load(open(f"{E.run_dir(D, f'r24_{MAIN}', S)}/train_stats.json"))
        r["M_clip"] = (sm.get("r24") or {}).get("clip")
    r["ig_norm"] = fa[0]["info_gain"]["ig_norm"] if fa else None
    st = json.load(open(f"{rd}/train_stats.json"))
    r["train"] = {k: st.get(k) for k in ("epochs_run", "best_epoch", "global_steps", "train_wall_seconds", "gpu",
                                         "train_examples_per_epoch", "train_examples_per_task", "peak_gpu_mem_gb")}
    r["train"]["r24"] = st.get("r24")
    r["train"]["clip"] = (st.get("r24") or st.get("r21") or {}).get("clip")
    r["stability"] = stability(rd, st)
    return r


def pooled(V, S=42):
    """pooled Arts + Instruments seed S: model vs P1a and vs C, valid and test."""
    res, rng = {}, np.random.default_rng(0)
    for sp in ("valid", "test"):
        rk, rb, rc, rm = {}, {}, {}, {}
        for D in SCREEN:
            rd = f"{R}/mfd/{D}/r24_{V}/seed{S}"
            if not os.path.exists(f"{rd}/r21_eval/ranks.pt"):
                return None
            rk[D] = ev(rd)[1][sp]
            rb[D] = E.ev(D, "P1a", S)[1][sp]
            rc[D] = E.C_ranks(D, S, sp)
            x = E.ev(D, f"r24_{MAIN}", S)
            if x and V != MAIN:
                rm[D] = x[1][sp]
        tot = sum(len(v) for v in rk.values())
        m = lambda d, f: float(sum(f(v).sum() for v in d.values()) / tot)
        res[sp] = {"model": {"hr10": m(rk, E.hr), "ndcg10": m(rk, E.ndcg)}, "P1a": {"hr10": m(rb, E.hr), "ndcg10": m(rb, E.ndcg)},
                   "C": {"hr10": m(rc, E.hr), "ndcg10": m(rc, E.ndcg)}}
        if len(rm) == len(SCREEN):
            res[sp]["M"] = {"hr10": m(rm, E.hr), "ndcg10": m(rm, E.ndcg)}
        for b, rr in (("P1a", rb), ("C", rc)) + ((("M", rm),) if len(rm) == len(SCREEN) else ()):
            res[sp][f"vs_{b}"] = {mm: E.strat_boot({D: f(rk[D]) - f(rr[D]) for D in SCREEN}, rng)
                                  for mm, f in (("hr10", E.hr), ("ndcg10", E.ndcg))}
    res["qualifies"] = res["valid"]["model"]["hr10"] > res["valid"]["P1a"]["hr10"]
    if "M" in res["valid"]:
        res["qualifies_vs_M"] = res["valid"]["model"]["hr10"] > res["valid"]["M"]["hr10"]
    return res


def key(p):
    return (p["valid"]["model"]["hr10"], p["valid"]["model"]["ndcg10"])


def main():
    stage = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else None
    rs = runs()
    out = {"runs": {f"{D} {V} s{S}": one(D, V, S, rd) for (D, V, S), rd in rs.items()}}
    vars42 = sorted({V for (D, V, S) in rs if S == 42})
    out["pooled_screen"] = {V: p for V in vars42 if (p := pooled(V))}
    json.dump(out, open(f"{R}/geo/r24_report.json", "w"), indent=1)
    P = out["pooled_screen"]
    fmt = lambda c: f"{c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
    print("== pooled Arts + Instruments, seed 42 (valid | test) ==")
    for V, p in P.items():
        v, t = p["valid"], p["test"]
        print(f"{V:14s} valid HR@10 {v['model']['hr10']:.4f} (P1a {v['P1a']['hr10']:.4f}, C {v['C']['hr10']:.4f}) vs P1a {fmt(v['vs_P1a']['hr10'])}"
              f" | test HR@10 {t['model']['hr10']:.4f} vs P1a {fmt(t['vs_P1a']['hr10'])} vs C {fmt(t['vs_C']['hr10'])}"
              f" NDCG vs C {fmt(t['vs_C']['ndcg10'])} | qualifies {p['qualifies']}")
        if "vs_M" in v:
            print(f"{'':14s} vs M (P1a lr 2e-3, valid {v['M']['hr10']:.4f} / {v['M']['ndcg10']:.4f}): valid HR {fmt(v['vs_M']['hr10'])} NDCG "
                  f"{fmt(v['vs_M']['ndcg10'])} | test HR {fmt(t['vs_M']['hr10'])} NDCG {fmt(t['vs_M']['ndcg10'])} | qualifies vs M {p['qualifies_vs_M']}")
    for k, r in out["runs"].items():
        print(f"\n=== {k}")
        for sp in ("valid", "test"):
            print(f"{sp:5s} " + " ".join(f"{m} {r[sp][m]:.4f}" for m in KEYS) + f" | vs P1a HR {fmt(r[f'vs_P1a_{sp}']['hr10'])} NDCG "
                  f"{fmt(r[f'vs_P1a_{sp}']['ndcg10'])} | vs C HR {fmt(r[f'vs_C_{sp}']['hr10'])} NDCG {fmt(r[f'vs_C_{sp}']['ndcg10'])}"
                  + (f" | vs M HR {fmt(r[f'vs_M_{sp}']['hr10'])} NDCG {fmt(r[f'vs_M_{sp}']['ndcg10'])}" if f"vs_M_{sp}" in r else ""))
        for name, g in (("model", r["e6"]), ("P1a", r["P1a_e6"]), ("M", r.get("M_e6"))):
            if g:
                print(f"  E6 {name:5s} repeat {g['repeat']['share']:.3f}: HR@10 {g['repeat']['hr10']:.4f} C-m {g['repeat']['C_minus_model']:+.4f}"
                      f" | new-f HR@10 {g['new_f']['hr10']:.4f} C-m {g['new_f']['C_minus_model']:+.4f} f-rank med {g['new_f']['true_f_rank_median']:.0f}")
        t = r["train"]
        print(f"  f {json.dumps(r['f_test'])} | IG {r['ig_norm']} | ms/user {r['ms_per_user']}")
        print(f"  stability {json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r['stability'].items()})}")
        print(f"  train epochs {t['epochs_run']} best {t['best_epoch']} steps {t['global_steps']} wall {t['train_wall_seconds']} s "
              f"{t['gpu']} examples/epoch {t['train_examples_per_task']} | clip {json.dumps(t['clip'])}"
              + (f" | M clip {json.dumps(r['M_clip'])}" if r.get("M_clip") else ""))
    if stage == "a1":
        # Pooled Arts + Instruments seed-42 validation HR@10 (NDCG@10 tie-break); only settings above P1a count.
        # User rule (2026-11-23): best lr and best regularisation are carried together, even if never tested together.
        # 2026-11-24: lr2e3 and the pair lr1e3_do02 were added, so for that pair the measurement replaces the assumption:
        #   1 the pair is the best A1 run                      -> carry the pair
        #   2 best lr + best regularisation IS the pair, but a single setting measured better -> carry that single setting
        #   3 otherwise                                        -> carry best lr + best regularisation (untested if both exist)
        missing = [V for V in A1 if V not in P]
        if missing:
            print("\nSTAGE a1: NOT DECIDED, no pooled result for", missing, "(missing eval)")
            raise SystemExit(2)
        p1a = P[COMBO]["valid"]["P1a"]["hr10"]
        q = lambda Vs: [V for V in Vs if P[V]["qualifies"]]
        top = lambda Vs: max(Vs, key=lambda V: key(P[V])) if Vs else ""
        best_lr, best_reg, best_all = top(q(LRS)), top(q(REG)), top(q(A1))
        union = "_".join(t for t in (best_lr, best_reg) if t)
        if best_all == COMBO:
            carry, rule = COMBO, "1: the directly tested pair is the best A1 run"
        elif union == COMBO:
            carry, rule = best_all, f"2: best lr + best regularisation is the tested pair {COMBO}, but {best_all} alone measured better"
        else:
            carry, rule = union, "3: best lr + best regularisation" if union else "no A1 setting beats P1a on pooled validation"
        toks = carry.split("_") if carry else []
        carried_lr = next((t for t in toks if t in LRS), "")
        untested = carry not in A1 and bool(carry)
        why = []
        for V in A1:
            v = P[V]["valid"]["model"]
            tag = "does not beat P1a" if not P[V]["qualifies"] else "carried" if V == carry else \
                "carried as part of the combination" if V in toks else \
                "best of its kind, not carried (rule 2 or 1)" if V in (best_lr, best_reg) else "qualifies, not the best of its kind"
            why.append(f"{V}: pooled valid HR@10 {v['hr10']:.4f} / NDCG@10 {v['ndcg10']:.4f} vs P1a {p1a:.4f} -> {tag}")
        res = {"qualifying_A1": q(A1), "best_lr": best_lr, "best_regularisation": best_reg, "best_A1_run": best_all, "carry": carry,
               "rule": rule, "carried_lr": carried_lr, "lr_and_reg_untested_together": untested,
               "best_lr_at_grid_edge": best_lr in ("lr3e4", "lr2e3"), "reasons": why,
               "pooled_valid_hr10": {V: P[V]["valid"]["model"]["hr10"] for V in A1}, "P1a_pooled_valid_hr10": p1a}
        json.dump(res, open(f"{R}/geo/r24_stage_a1.json", "w"), indent=1)
        print("\nSTAGE a1:", json.dumps(res, indent=1))
    elif stage == "lrpeak":                                     # best pure learning rate; baselines get it too if it is above 2e-3
        missing = [V for V in PEAK if V not in P]
        if missing:
            print("\nSTAGE lrpeak: NOT DECIDED, no pooled result for", missing)
            raise SystemExit(2)
        pk = max(PEAK, key=lambda V: key(P[V]))
        res = {"peak": pk, "extend_baselines": pk if pk in ("lr3e3", "lr4e3") else None, "peak_at_grid_edge": pk == "lr4e3",
               "pooled_valid_hr10": {V: P[V]["valid"]["model"]["hr10"] for V in PEAK}}
        json.dump(res, open(f"{R}/geo/r24_stage_lrpeak.json", "w"), indent=1)
        print("\nSTAGE lrpeak:", json.dumps(res))
    elif stage == "ab":
        carry0 = json.load(open(f"{R}/geo/r24_stage_a1.json"))["carry"]
        need = A1 + EXTRA + ("B1", "B2") + tuple(f"{c}{'_' + carry0 if carry0 else ''}" for c in ("dm256", "l6"))
        missing = [V for V in need if V not in P]
        if missing:
            print("\nSTAGE ab: NOT DECIDED, no pooled result for", missing)
            raise SystemExit(2)
        A = [V for V in P if P[V]["qualifies"] and not any(t in V.split("_") for t in ("B1", "B2"))]
        B = [V for V in ("B1", "B2") if V in P and P[V]["qualifies"]]
        a = max(A, key=lambda V: key(P[V])) if A else None
        b = max(B, key=lambda V: key(P[V])) if B else None
        a1 = json.load(open(f"{R}/geo/r24_stage_a1.json"))
        lr = a1.get("carried_lr") or ""
        ca = a                                                   # the carried lr goes into the combination (user, 2026-11-23)
        if a and lr and not any(t.startswith("lr") for t in a.split("_")):
            ca = f"{a}_{lr}"
        res = {"A_best": a, "B_best": b, "combo": f"{ca}_{b}" if a and b else None, "A_qualifying": A, "B_qualifying": B,
               "carried_lr": lr or None, "combo_adds_carried_lr": ca != a,
               "note": None if ca == a else f"A-best {a} has no lr token; the carried lr {lr} is added to the combination (untested with {a})"}
        json.dump(res, open(f"{R}/geo/r24_stage_ab.json", "w"), indent=1)
        print("\nSTAGE ab:", json.dumps(res))
    elif stage == "retest":                                     # §24.8: re-tests at lr 2e-3 vs M on pooled validation
        missing = [V for V in RETEST if V not in P]
        if missing:
            print("\nSTAGE retest: NOT DECIDED, no pooled result for", missing)
            raise SystemExit(2)
        q = [V for V in RETEST if P[V]["qualifies_vs_M"]]
        res = {"qualifying": q, "M_pooled_valid_hr10": P[RETEST[0]]["valid"]["M"]["hr10"],
               "pooled_valid_hr10": {V: P[V]["valid"]["model"]["hr10"] for V in RETEST},
               "pooled_valid_ndcg10": {V: P[V]["valid"]["model"]["ndcg10"] for V in RETEST}}
        json.dump(res, open(f"{R}/geo/r24_stage_retest.json", "w"), indent=1)
        print("\nSTAGE retest:", json.dumps(res))
    elif stage == "best":
        ab = json.load(open(f"{R}/geo/r24_stage_ab.json"))
        cand = [V for V in (ab["A_best"], ab["B_best"], ab["combo"]) if V and V in P and P[V]["qualifies"]]
        res = {"candidates": cand, "best": max(cand, key=lambda V: key(P[V])) if cand else None,
               "pooled_valid_hr10": {V: P[V]["valid"]["model"]["hr10"] for V in cand}}
        json.dump(res, open(f"{R}/geo/r24_stage_best.json", "w"), indent=1)
        print("\nSTAGE best:", json.dumps(res))


if __name__ == "__main__":
    main()
