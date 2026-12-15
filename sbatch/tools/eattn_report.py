"""§25.10.2 E-attn downstream (CPU tool; uses r25_main's per-user ranks, metrics and stratified paired bootstrap).

  python eattn_report.py --stage   lr selection + seed decision. Needs seed-42 valid of E-attn at lr5e4 and lr1e3 on all 3 datasets
                                   (exit 2 otherwise). Selected lr = higher POOLED (3 datasets, user-weighted) seed-42 validation HR@10
                                   (tie -> lr5e4, the default). Seeds 43 / 44 when the selected E-attn's pooled seed-42 validation
                                   HR@10 > TIGER-text's (its own, validation-selected lr 5e-4, §25.8); paired CI reported alongside.
                                   -> mmgen_runs/e_attn/stage.json; prints SELECTED=<TAG> SEEDS=<0|1>
  python eattn_report.py --final   tables + paired results -> mmgen_runs/e_attn/report.json

Rows: E-attn (selected lr, baselines_tuned/<D>/tiger_feattn_<TAG>), E-attn other lr (side row), E-raw, E-norm (fnormj, the official
E-norm), TIGER-text (own lr 5e-4), TIGER-image, MD 1+2+2 chain decoder (md122_a05_ep500_reassign: same TIGER downstream on the v1
SID), C, D, F (r25_sel__ema999hr). Seed-42 table: every row; 3-seed table (only when E-attn has seeds 43 / 44): E-attn, TIGER-text,
TIGER-image, C, D, F. Paired (test and validation, every metric): seed 42 pooled over the 3 datasets + per dataset: MD chain - E-attn,
F - E-attn, E-attn - TIGER-text, E-attn - E-raw; with 3 seeds also F - E-attn and E-attn - TIGER-text pooled over 3 x 3."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
import r24_baselines as RB  # noqa: E402
import r25_main as M  # noqa: E402

R, DS = M.R, M.DS
OUT = f"{R}/e_attn"
for B, f in (("tiger_feattn", ".index_feattn_tiger.json"), ("tiger_fnormj", ".index_fnormj_tiger.json")):
    RB.TASKS.setdefault(B, (("seqrec", f),))
TAGS = ("lr5e4", "lr1e3")


def add_rows(sel):
    other = [t for t in TAGS if t != sel][0]
    M.BEAM.update({"E-attn": ("tiger_feattn", f"baselines_tuned/{{D}}/tiger_feattn_{sel}/seed{{S}}"),
                   f"E-attn {other}": ("tiger_feattn", f"baselines_tuned/{{D}}/tiger_feattn_{other}/seed{{S}}"),
                   "E-norm": ("tiger_fnormj", "baselines/{D}/tiger_fnormj/seed{S}"),
                   "MD chain": ("md122_a05_ep500_reassign", "baselines/{D}/md122_a05_ep500_reassign/seed{S}")})
    M.SEED42_ONLY |= {"E-raw", "E-norm", "MD chain", f"E-attn {other}"}
    return other


def pooled(row, S, sp, k="hr10"):
    r = [M.ranks(row, D, S, sp) for D in DS]
    if any(x is None for x in r):
        return None
    return float(sum(M.FN[k](x).sum() for x in r) / sum(len(x) for x in r))


def stage():
    for t in TAGS:
        M.BEAM[f"E-attn {t}"] = ("tiger_feattn", f"baselines_tuned/{{D}}/tiger_feattn_{t}/seed{{S}}")
    v = {t: pooled(f"E-attn {t}", 42, "valid") for t in TAGS}
    tt = pooled("TIGER-text", 42, "valid")
    if any(x is None for x in v.values()) or tt is None:
        print("missing seed-42 validation results:", v, "TIGER-text", tt)
        sys.exit(2)
    sel = "lr1e3" if v["lr1e3"] > v["lr5e4"] else "lr5e4"
    ci = M.contrasts(((f"E-attn {sel}", "TIGER-text"),), (42,), "valid")[f"E-attn {sel} - TIGER-text"]["hr10"]["per_seed"]["42"]
    test = {t: pooled(f"E-attn {t}", 42, "test") for t in TAGS}
    out = {"valid_hr10_pooled_s42": v, "test_hr10_pooled_s42 (not used for selection)": test, "selected": sel,
           "tiger_text_valid_hr10_pooled_s42": tt, "selected_minus_tiger_text_valid": ci, "seeds": bool(v[sel] > tt),
           "rule": "lr = higher pooled seed-42 valid HR@10 (tie -> lr5e4); seeds 43/44 iff selected pooled valid HR@10 > TIGER-text's"}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/stage.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"SELECTED={sel} SEEDS={int(out['seeds'])}")


def final():
    st = json.load(open(f"{OUT}/stage.json"))
    sel = st["selected"]
    other = add_rows(sel)
    rows42 = ("E-attn", f"E-attn {other}", "E-raw", "E-norm", "TIGER-text", "TIGER-image", "MD chain", "C", "D", "F")
    M.MAIN = tuple(r for r in rows42 if r != f"E-attn {other}")
    out = {"stage": st, "rows": {r: M.MFD.get(r) or M.BEAM.get(r) for r in rows42}, "seed42": {}, "missing": []}
    for sp in ("test", "valid"):
        out["seed42"][sp] = {D: M.table(rows42, D, sp, (42,)) for D in DS}
        out["seed42"][sp + "_pooled"] = {r: {k: pooled(r, 42, sp, k) for k, _, _ in M.K} for r in rows42}
    for D in DS:
        for r in rows42:
            if M.ranks(r, D, 42, "test") is None:
                out["missing"].append(f"{D} s42 {r}")
    pairs = (("MD chain", "E-attn"), ("F", "E-attn"), ("E-attn", "TIGER-text"), ("E-attn", "E-raw"))
    out["paired_s42"] = {sp: M.contrasts(pairs, (42,), sp) for sp in ("test", "valid")}
    three = all(M.ranks("E-attn", D, S, "test") is not None for D in DS for S in M.SEEDS)
    if three:
        rows3 = ("E-attn", "TIGER-text", "TIGER-image", "C", "D", "F")
        out["three_seeds"] = {sp: {D: M.table(rows3, D, sp) for D in DS} for sp in ("test", "valid")}
        out["paired_3x3"] = {sp: M.contrasts((("F", "E-attn"), ("E-attn", "TIGER-text")), M.SEEDS, sp) for sp in ("test", "valid")}
    json.dump(out, open(f"{OUT}/report.json", "w"), indent=1)
    # print
    print(f"E-attn selected lr: {sel} (pooled seed-42 valid HR@10 {st['valid_hr10_pooled_s42']}; TIGER-text {st['tiger_text_valid_hr10_pooled_s42']:.4f}; "
          f"seeds 43/44 {'run' if st['seeds'] else 'not run'})")
    hdr = "  ".join(f"{k:>7s}" for k, _, _ in M.K)
    for sp in ("test", "valid"):
        for D in DS:
            print(f"== seed 42 {sp} {D:11s}       {hdr}")
            for r, x in out["seed42"][sp][D].items():
                print(f"  {r:14s} " + "  ".join(f"{x[k]['mean']:.4f}{'*' if x[k].get('best') else ' '}" for k, _, _ in M.K))
        print(f"== seed 42 {sp} pooled (3 datasets) {hdr}")
        for r, x in out["seed42"][sp + "_pooled"].items():
            print(f"  {r:14s} " + "  ".join(f"{x[k]:.4f} " if x[k] is not None else "   --   " for k, _, _ in M.K))
    for sp in ("test", "valid"):
        print(f"== paired seed 42 {sp} (pooled over datasets; per dataset)")
        for c, x in out["paired_s42"][sp].items():
            for k, _, _ in M.K:
                if "pooled" in x[k]:
                    print(f"  {c:22s} {k:6s} pooled {E.fmt(x[k]['pooled'])}  " + "  ".join(f"{D} {E.fmt(v)}" for D, v in x[k]["per_dataset"].items()))
    if three:
        for sp in ("test", "valid"):
            print(f"== 3 seeds {sp} (mean ± std)")
            for D in DS:
                for r, x in out["three_seeds"][sp][D].items():
                    print(f"  {D:11s} {r:11s} " + "  ".join(f"{k} {x[k]['mean']:.4f}±{(x[k]['std'] or 0):.4f}" for k, _, _ in M.K))
            for c, x in out["paired_3x3"][sp].items():
                for k, _, _ in M.K:
                    if "pooled" in x[k]:
                        print(f"  {c:20s} {k:6s} pooled 3x3 {E.fmt(x[k]['pooled'])}  " + "  ".join(f"{D} {E.fmt(v)}" for D, v in x[k]["per_dataset"].items()))
    json.dump(out, open(f"{OUT}/report.json", "w"), indent=1)
    print("missing:", out["missing"] or "none")


if __name__ == "__main__":
    {"--stage": stage, "--final": final}[sys.argv[1]]()
