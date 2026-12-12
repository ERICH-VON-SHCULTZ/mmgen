#!/bin/bash
# §25.6 fairness control, chaining (CPU). Each round: tools/r25_cema.py plan B (HR rule on the evaluated EMA snapshots, emahr rule dir
# when a dataset's rule has stopped) -> submit sbatch/r25/cema.sbatch MODE=eval jobs for everything still missing:
#   rule dirs loss / emaloss / avg5 (valid + test), the next wave of EMA snapshots (valid only, in epoch order), emahr (test; its
#   valid result is the snapshot's) -> resubmit itself after those jobs (afterany; ROUND <= 12).
# Nothing missing -> r25_cema.py report B (-> geo/r25_cema_<B>.json). Previous round's jobs have finished when a round starts (afterany),
# so a missing result is either not yet submitted or failed, and is (re)submitted once per round. Job IDs -> logs/round25_jobs.txt.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_cema_stage
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
REPO=/scratch/yw8866/mmgen; RUNS=/scratch/yw8866/mmgen_runs; L=$RUNS/logs/round25_jobs.txt
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
: "${B:?}"; ROUND=${ROUND:-1}
tool() { singularity exec --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
source /ext3/env.sh && conda activate py310 && cd $T && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u r25_cema.py $*"; }
tool plan $B
JOBS=$(B=$B RUNS=$RUNS REPO=$REPO python3 - <<'EOF'
import json, os, subprocess
B, R, REPO = os.environ["B"], os.environ["RUNS"], os.environ["REPO"]
plan = json.load(open(f"{R}/geo/r25_cema_{B}_plan.json"))
def merged(rd, sp):
    return os.path.exists(f"{rd}/eval/{sp}/results_ensemble_20.json")
items = []                                                     # (D, OUTROOT, SPLITS)
for D, p in plan.items():
    if not p.get("trained"):
        continue
    for rule in ("loss", "emaloss", "avg5"):
        rr = f"{R}/baselines_tuned/{D}/{B}_ema__{rule}"
        miss = [sp for sp in ("valid", "test") if not merged(f"{rr}/seed42", sp)]
        if miss and os.path.exists(f"{rr}/seed42/model.safetensors"):
            items.append((D, rr, "+".join(miss)))   # "+" separates splits (no commas in --export values)
    for e in p.get("todo", []):
        items.append((D, f"{R}/baselines_tuned/{D}/{B}_ema/seed42/ema_snaps/ep{e:03d}", "valid"))
    if p.get("done") and p.get("best_epoch") is not None and not merged(f"{R}/baselines_tuned/{D}/{B}_ema__emahr/seed42", "test"):
        items.append((D, f"{R}/baselines_tuned/{D}/{B}_ema__emahr", "test"))
if not all(p.get("trained") for p in plan.values()):
    print("UNTRAINED")
    raise SystemExit(0)
ids = []
CH = {"Arts": 3, "Instruments": 4, "Games": 2}                 # sequential evaluations per job (< 2 h on an A100; one = 2 lists + merge)
for D in ("Arts", "Instruments", "Games"):
    mine = [x for x in items if x[0] == D]
    ch = CH[D]
    if any("+" in x[2] for x in mine):                         # rule dirs need valid + test: two evaluations' worth
        mine = [x for x in mine if "+" in x[2]] + [x for x in mine if "+" not in x[2]]
    for i in range(0, len(mine), ch):
        ev = " ".join(f"{d}:{B}:{o}:{s}" for d, o, s in mine[i:i + ch])
        j = subprocess.run(["sbatch", "--parsable", f"--export=ALL,MODE=eval,EVALS={ev}", f"{REPO}/sbatch/r25/cema.sbatch"],
                           capture_output=True, text=True, check=True).stdout.strip()
        ids.append(j)
print(" ".join(ids))
EOF
)
if [ "$JOBS" = UNTRAINED ]; then echo "--- $(date +%F) §25.6 cema stage $B: a training is missing (see the plan), nothing chained" | tee -a $L; exit 1; fi
if [ -n "$JOBS" ]; then
  if [ $ROUND -ge 12 ]; then echo "--- $(date +%F) §25.6 cema stage $B round $ROUND: still missing results after 12 rounds, stopping" | tee -a $L; exit 1; fi
  S=$(sbatch --parsable --dependency=afterany:${JOBS// /:} --export=ALL,B=$B,ROUND=$((ROUND + 1)) $REPO/sbatch/r25/cema_stage.sbatch)
  echo "--- $(date +%F) §25.6 cema stage $B round $ROUND: evals $JOBS; next round $S" | tee -a $L
else
  tool report $B
  echo "--- $(date +%F) §25.6 cema stage $B round $ROUND: all results in -> geo/r25_cema_$B.json" | tee -a $L
fi
