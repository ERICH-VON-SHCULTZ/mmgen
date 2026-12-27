"""mmgen addition (docs/PAPER_REPORT.md §4.1): per-seed test results of our rows of the main table (stdlib only, no model).
  python3 sbatch/tools/main_table_per_seed.py -> docs/data/r25_main_test_per_seed.csv
Source geo/r25_main.json (tools/r25_main.py, per-user ranks). Every value is checked against the run's own evaluation file (MD-MFD: r21_eval/
eval.json; two-list baselines: results_ensemble_20.json; TIGER: results_seqrec_20.json), and mean / std against paper/r25_main_test.csv."""
import csv
import json
import os
import statistics as st

R = "/scratch/yw8866/mmgen_runs"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../docs/data/r25_main_test_per_seed.csv")
ROWS = (("TIGER (text)", "TIGER-text", "tiger_text"), ("TIGER (image)", "TIGER-image", "tiger_image"),
        ("MACRec (paper configuration)", "D", "macrecpaper"), ("MQL4GRec", "C", "mql"), ("MD-MFD", "F", None))
K = {"hr1": "hit@1", "hr5": "hit@5", "hr10": "hit@10", "ndcg5": "ndcg@5", "ndcg10": "ndcg@10"}


def reported(D, run, S):
    if run is None:
        e = json.load(open(f"{R}/mfd/{D}/r25_sel__ema999hr/seed{S}/r21_eval/eval.json"))["test"]["plain"]
        return {k: e[k] for k in K}
    f = "seqrec" if run.startswith("tiger") else "ensemble"
    e = json.load(open(f"{R}/baselines/{D}/{run}/seed{S}/eval/test/results_{f}_20.json"))
    e = e.get("mean_results", e)
    return {k: e[v] for k, v in K.items()}


def main():
    J = json.load(open(f"{R}/geo/r25_main.json"))["test"]
    M = {(r["dataset"], r["method"]): r for r in csv.DictReader(open(f"{R}/paper/r25_main_test.csv"))}
    rows, worst = [], 0.0
    for D in ("Arts", "Instruments", "Games"):
        for name, key, run in ROWS:
            x = J[D][key]
            assert x["seeds"] == [42, 43, 44], (D, name, x["seeds"])
            for k in K:
                v = x[k]["per_seed"]
                assert f"{st.mean(v):.4f}" == M[D, key][f"{k}_mean"] and f"{st.stdev(v):.4f}" == M[D, key][f"{k}_std"], (D, name, k)
            for i, S in enumerate(x["seeds"]):
                rep = reported(D, run, S)
                for k in K:
                    d = abs(rep[k] - x[k]["per_seed"][i])
                    worst = max(worst, d)
                    assert d < 5e-5, (D, name, S, k, rep[k], x[k]["per_seed"][i])
                rows.append([D, name, S] + [f"{x[k]['per_seed'][i]:.6f}" for k in K])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "method", "seed"] + list(K))
        w.writerows(rows)
    print(len(rows), "rows; largest difference from the runs' own evaluation files:", worst)


if __name__ == "__main__":
    main()
