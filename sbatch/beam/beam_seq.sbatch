#!/bin/bash
# Task Beam part B (docs/MFD_REPORT.md §29): sequential decoder (mdmv122_f5e4_ema__emahr, seed 42), exact scoring under its top-50 shared codes vs beam search 20 (saved) / 50.
# Env: D (dataset). macrec/beam_seq.py -> geo/beam/seq_<D>_s42.{pt,json}; an existing result is skipped.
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
echo "job $SLURM_JOB_ID on $(hostname) D=$D commit $(cd $REPO && git rev-parse --short HEAD)"
singularity exec --nv --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
cd $M
[ \"\$(sha256sum < $RUNS/data/$D/$D$IDX | cut -d' ' -f1)\" = \"\$(cut -d' ' -f1 $RUNS/md/sids/v1/$D/1+2+2/index.sha256)\" ] || { echo 'index != v1'; exit 1; }
O=$RUNS/geo/beam/seq_${D}_s42
[ -f \$O.json ] && { echo \"exists \$O\"; exit 0; }
A=\"--ckpt_path $RUNS/baselines_tuned/$D/mdmv122_f5e4_ema__emahr/seed42 --data_path $RUNS/data/ --dataset $D --index_file $IDX --image_index_file $IDX --max_his_len 20 --test_batch_size 32 --out \$O\"
echo \"== smoke $D \$(date +%T)\"; python -u beam_seq.py \$A --limit 256 --hf_users 64
echo \"== full $D \$(date +%T)\"; python -u beam_seq.py \$A
date +%T
"
echo done
