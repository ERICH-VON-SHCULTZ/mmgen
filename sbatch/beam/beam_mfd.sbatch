#!/bin/bash
# Task Beam part A (docs/MFD_REPORT.md §29): MD-MFD (r25_sel__ema999hr), exact scoring vs beam search 10 / 20 / 50, valid + test, no training.
# Env: D (dataset), SEEDS ("42" | "43 44"). macrec/beam_mfd.py -> geo/beam/mfd_<D>_s<S>.{pt,json}; existing results are skipped.
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 6
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_beam
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
REPO=/scratch/yw8866/mmgen; RUNS=/scratch/yw8866/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
export HF_HOME=/scratch/yw8866/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"; export TRITON_CACHE_DIR=$TMPDIR/triton
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
IDX=.index_md122_a05_ep500_reassign.json
echo "job $SLURM_JOB_ID on $(hostname) D=$D SEEDS=$SEEDS commit $(cd $REPO && git rev-parse --short HEAD)"
singularity exec --nv --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
cd $M
[ \"\$(sha256sum < $RUNS/data/$D/$D$IDX | cut -d' ' -f1)\" = \"\$(cut -d' ' -f1 $RUNS/md/sids/v1/$D/1+2+2/index.sha256)\" ] || { echo 'index != v1'; exit 1; }
for S in $SEEDS; do
  O=$RUNS/geo/beam/mfd_${D}_s\$S
  [ -f \$O.json ] && { echo \"exists \$O\"; continue; }
  A=\"--ckpt_path $RUNS/mfd/$D/r25_sel__ema999hr/seed\$S --data_path $RUNS/data --dataset $D --index_file $IDX --image_index_file $IDX --max_his_len 20 --test_batch_size 64 --tasks seqrec_mv --prompt_num 4 --out \$O\"
  echo \"== smoke $D s\$S \$(date +%T)\"; python -u beam_mfd.py \$A --limit 640 --check_batches 3
  echo \"== full $D s\$S \$(date +%T)\"; python -u beam_mfd.py \$A
  date +%T
done
"
echo done
