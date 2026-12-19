"""Round 26: is an interrupted + resumed SynGR run the same as an uninterrupted one? Tiny real data (first users of --dataset), SynGR's own
training through syngr_train.py, small batches with an incomplete accumulation group at the epoch end, high lr + patience 2 so that early
stopping happens. Run A = uninterrupted, run B = clean stop after the epochs --stops (one process per part). Compares evaluation-loss curves,
number of epochs, best epoch, final weights and snapshots. Last line: "[resume_test] OK|FAIL {...}"; result -> <out>/result.json."""
import argparse
import json
import os
import shutil
import subprocess
import sys

p = argparse.ArgumentParser()
for k in ("sg", "wrap", "out", "data", "dataset"):
    p.add_argument("--" + k, required=True)
p.add_argument("--fp16", action="store_true")
p.add_argument("--users", type=int, default=130)
p.add_argument("--stops", default="1+3")
p.add_argument("--epochs", default="8")
p.add_argument("--bs", default="50")
p.add_argument("--lr", default="5e-3")
p.add_argument("--tol", type=float, default=None, help="max |difference| of losses and weights; default 0 on CPU, 2e-3 on GPU")
a = p.parse_args()
D = a.dataset
os.makedirs(f"{a.out}/data/{D}", exist_ok=True)
it = json.load(open(f"{a.data}/{D}/{D}.inter.json"))
json.dump(dict(list(it.items())[:a.users]), open(f"{a.out}/data/{D}/{D}.inter.json", "w"))
for m in ("lemb", "vitemb"):
    shutil.copy(f"{a.data}/{D}/{D}.index_{m}_syngr.json", f"{a.out}/data/{D}/")


def run(name, stops, resume):
    o = f"{a.out}/{name}"
    c = [sys.executable, "-u", f"{a.wrap}/syngr_train.py", "--snap_every", "2", "--seed", "42", "--data_path", f"{a.out}/data", "--dataset", D,
         "--output_dir", o, "--per_device_batch_size", a.bs, "--gradient_accumulation_steps", "4", "--learning_rate", a.lr, "--epochs", a.epochs,
         "--weight_decay", "0.01", "--save_and_eval_strategy", "epoch", "--logging_step", "50", "--max_his_len", "20", "--prompt_num", "4",
         "--patient", "2", "--index_file", ".index_lemb_syngr.json", "--image_index_file", ".index_vitemb_syngr.json", "--tasks",
         "seqrec,seqimage,seqitem2image,seqimage2item,masktext,maskimg", "--alpha", "0.1", "--mask_ratio", "0.3", "--valid_task", "seqrec"]
    c += ["--stop_at_epochs", stops] if stops else []
    c += ["--fp16"] if a.fp16 else []
    c += ["--resume_from_checkpoint", resume] if resume else []
    env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_END_TIME"}
    env["WANDB_MODE"] = "disabled"
    if not torch.cuda.is_available():            # CPU test: the overlay's deepspeed needs a GPU to import; accelerate only wants the class name
        os.makedirs(f"{a.out}/cpu_stub/deepspeed", exist_ok=True)
        open(f"{a.out}/cpu_stub/deepspeed/__init__.py", "w").write("class DeepSpeedEngine:\n    pass\n")
        env["PYTHONPATH"] = f"{a.out}/cpu_stub:" + env.get("PYTHONPATH", "")
    return subprocess.run(c, cwd=a.sg, env=env).returncode


def last(o):
    c = [(int(x.split("-")[1]), f"{o}/{x}") for x in os.listdir(o) if x.startswith("checkpoint-") and os.path.exists(f"{o}/{x}/wrap_state.pt")]
    return max(c)[1]


import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

for n in ("A", "B"):
    if os.path.isdir(f"{a.out}/{n}"):
        shutil.rmtree(f"{a.out}/{n}")
rcs = [run("A", "", None), run("B", a.stops, None)]
while rcs[-1] == 75:
    rcs.append(run("B", a.stops, last(f"{a.out}/B")))
res = {"return_codes": rcs, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "fp16": a.fp16}
if rcs[0] == 0 and rcs[-1] == 0 and len(rcs) == 2 + len(a.stops.split("+")):
    st = [json.load(open(f"{a.out}/{n}/trainer_state.json")) for n in "AB"]
    cv = [[(h["step"], h["eval_loss"]) for h in s["log_history"] if "eval_loss" in h] for s in st]
    sn = [sorted(os.listdir(f"{a.out}/{n}/snaps")) for n in "AB"]
    diff = lambda x, y: max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
    res.update(epochs=[len(c) for c in cv], best_step=[os.path.basename(s["best_model_checkpoint"]) for s in st], steps=[s["global_step"] for s in st],
               snapshots_equal=sn[0] == sn[1], loss_curve_A=[round(v, 6) for _, v in cv[0]],
               max_loss_diff=max(abs(x[1] - y[1]) for x, y in zip(*cv)),
               max_weight_diff=diff(*[load_file(f"{a.out}/{n}/model.safetensors") for n in "AB"]),
               max_last_snapshot_diff=diff(*[load_file(f"{a.out}/{n}/snaps/{sn[0][-1]}/seed42/model.safetensors") for n in "AB"]))
    tol = a.tol if a.tol is not None else (2e-3 if torch.cuda.is_available() else 0.0)
    res["early_stopped"] = len(cv[0]) < int(a.epochs)
    res["ok"] = bool([x[0] for x in cv[0]] == [x[0] for x in cv[1]] and res["best_step"][0] == res["best_step"][1] and res["snapshots_equal"]
                     and max(res["max_loss_diff"], res["max_weight_diff"], res["max_last_snapshot_diff"]) <= tol)
else:
    res["ok"] = False
json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)
print("[resume_test]", "OK" if res["ok"] else "FAIL", json.dumps(res), flush=True)
sys.exit(0 if res["ok"] else 1)
