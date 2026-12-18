#!/bin/bash
# Round 26 T1: SynGR evaluation chaining (CPU). Each round: tools/syngr_report.py plan SEEDS -> submit syngr_eval.sbatch jobs for every
# missing evaluation (own rule valid + test; snapshot validations; then the HR-rule snapshot's test) -> resubmit itself after them
# (afterany; ROUND <= 8). Nothing missing and every run trained -> syngr_report.py report SEEDS (-> geo/r26_syngr.json).
# SEEDS: "+"-separated (no commas in --export values), e.g. 42 or 42+43+44. Job IDs -> logs/round26_jobs.txt.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_syngr_stage
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
REPO=/scratch/yw8866/mmgen; RUNS=/scratch/yw8866/mmgen_runs; L=$RUNS/logs/round26_jobs.txt
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
SEEDS=${SEEDS:-42}; ROUND=${ROUND:-1}
tool() { singularity exec --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
source /ext3/env.sh && conda activate py310 && cd $T && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u syngr_report.py $*"; }
tool plan $SEEDS
JOBS=$(RUNS=$RUNS REPO=$REPO python3 - <<'PY'
import json, os, subprocess
R, REPO = os.environ["RUNS"], os.environ["REPO"]
plan = json.load(open(f"{R}/geo/r26_syngr_plan.json"))
if not all(p["trained"] for p in plan.values()):
    print("UNTRAINED"); raise SystemExit(0)
CH = {"Arts": 3, "Instruments": 4, "Games": 2}            # merged evaluations per job (< 2 h); valid+test counts twice
ids = []
for D in ("Arts", "Instruments", "Games"):
    items = [t for p in plan.values() for t in p["todo"] if t[0] == D]
    w = lambda t: 2 if "+" in t[3] else 1
    cur, n = [], 0
    for t in items + [None]:
        if t is None or (cur and n + w(t) > CH[D]):
            if cur:
                ev = " ".join(f"{d}:{s}:{o}:{sp}" for d, s, o, sp in cur)
                ids.append(subprocess.run(["sbatch", "--parsable", f"--export=ALL,EVALS={ev}", f"{REPO}/sbatch/syngr/syngr_eval.sbatch"],
                                          capture_output=True, text=True, check=True).stdout.strip())
            cur, n = [], 0
        if t is not None:
            cur.append(t); n += w(t)
print(" ".join(ids))
PY
)
if [ "$JOBS" = UNTRAINED ]; then echo "--- $(date +%F) T1 syngr stage seeds $SEEDS: a training is missing (plan geo/r26_syngr_plan.json), nothing chained" | tee -a $L; exit 1; fi
if [ -n "$JOBS" ]; then
  if [ $ROUND -ge 8 ]; then echo "--- $(date +%F) T1 syngr stage seeds $SEEDS round $ROUND: still missing after 8 rounds, stopping" | tee -a $L; exit 1; fi
  S=$(sbatch --parsable --dependency=afterany:${JOBS// /:} --export=ALL,SEEDS=$SEEDS,ROUND=$((ROUND + 1)) $REPO/sbatch/syngr/syngr_stage.sbatch)
  echo "--- $(date +%F) T1 syngr stage seeds $SEEDS round $ROUND: evals $JOBS; next round $S" | tee -a $L
else
  tool report $SEEDS > $RUNS/geo/r26_syngr_report_${SEEDS}.txt
  echo "--- $(date +%F) T1 syngr stage seeds $SEEDS round $ROUND: all results in -> geo/r26_syngr.json, geo/r26_syngr_report_${SEEDS}.txt" | tee -a $L
fi
