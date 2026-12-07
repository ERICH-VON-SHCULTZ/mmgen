"""§25.0 identity check, comparison part on CPU (docs/MFD_REPORT.md §25.0): <ck>/<sub>/ranks.pt + eval.json (merged evaluation on a pack
GPU) vs <ck>/r21_eval/ (standalone H200 evaluation). Per rank tensor: identical in full, identical after clamping at 10 (= everything
HR@k / NDCG@k for k <= 10 read), number of users that differ and the smallest differing rank; plus every metric and the chosen 1c config.
OK = all clamped tensors identical, metrics identical, 1c config identical. Usage: python r25_rankcmp.py <ck> <sub> -> prints + exit code"""
import json
import sys

import torch


def main():
    ck, sub = sys.argv[1:3]
    ref, new = torch.load(f"{ck}/r21_eval/ranks.pt", weights_only=False), torch.load(f"{ck}/{sub}/ranks.pt", weights_only=False)
    er, en = json.load(open(f"{ck}/r21_eval/eval.json")), json.load(open(f"{ck}/{sub}/eval.json"))
    out, ok = {"gpu_ref": er.get("gpu"), "gpu_new": en.get("gpu"), "tensors": {}}, True
    for sp in ("valid", "test"):
        for k in ref[sp]:
            a, b = ref[sp][k], new[sp][k]
            d = a != b
            c10 = bool(torch.equal(a.clamp(max=10), b.clamp(max=10)))
            out["tensors"][f"{sp}.{k}"] = {"identical": bool(torch.equal(a, b)), "identical_clamped_at_10": c10, "users_differ": int(d.sum()),
                                           "smallest_differing_rank": int(torch.minimum(a[d], b[d]).min()) if d.any() else None}
            if k != "f_rank":
                ok &= c10
    mk = ("hr1", "hr5", "hr10", "ndcg5", "ndcg10")
    out["metrics_identical"] = all(er[sp][k][m] == en[sp][k][m] for sp in ("valid", "test") for k in ("plain", "1c") for m in mk)
    out["f_diag_identical"] = all(er[sp]["f"] == en[sp]["f"] for sp in ("valid", "test"))
    out["chosen_1c_same"] = er["valid"]["1c"]["name"] == en["valid"]["1c"]["name"]
    out["ok"] = bool(ok and out["metrics_identical"] and out["chosen_1c_same"])
    json.dump(out, open(f"{ck}/{sub}/r25_rankcmp.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
