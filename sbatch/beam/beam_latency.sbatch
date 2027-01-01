#!/bin/bash
# Task Beam part C (docs/MFD_REPORT.md §29): latency of a real beam search on MD-MFD vs exact scoring, one job on one H200 for all three datasets.
# macrec/beam_latency.py -> timing/r29_beam/latency.json + latency_lists.pt (an existing result stops the job).
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=96GB
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:h200:1
#SBATCH --job-name=mmgen_beam
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
REPO=/scratch/yw8866/mmgen; RUNS=/scratch/yw8866/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
export HF_HOME=/scratch/yw8866/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 TOKENIZERS_PARALLELISM=false
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"; export TRITON_CACHE_DIR=$TMPDIR/triton
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
O=${LAT_OUT:-$RUNS/timing/r29_beam}; mkdir -p $O   # LAT_OUT: separate folder for another GPU type (never mix GPUs in one table)
[ -f $O/latency_lists.pt ] && { echo "exists $O/latency_lists.pt"; exit 0; }
echo "job $SLURM_JOB_ID on $(hostname) commit $(cd $REPO && git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
singularity exec --nv --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
cd $M
for D in Arts Instruments Games; do
  [ \"\$(sha256sum < $RUNS/data/\$D/\$D.index_md122_a05_ep500_reassign.json | cut -d' ' -f1)\" = \"\$(cut -d' ' -f1 $RUNS/md/sids/v1/\$D/1+2+2/index.sha256)\" ] || { echo 'index != v1'; exit 1; }
done
echo \"== smoke \$(date +%T)\"; python -u beam_latency.py --limit 128 --repeats 1 --out_file $O/smoke.json
echo \"== full \$(date +%T)\"; python -u beam_latency.py --out_file $O/latency.json
date +%T
"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo done
