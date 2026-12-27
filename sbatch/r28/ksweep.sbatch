#!/bin/bash
# Round 28 P2 (docs/MFD_REPORT.md §28.2): MD-MFD (r25_sel__ema999hr) at K_f 20 / 50 / 100, test, 3 datasets x seeds 42-44, no training.
# macrec/r28_ksweep.py -> geo/r28/ksweep/<D>_s<S>.{pt,json}; finished ones are skipped. Report: tools/r28_ksweep_report.py.
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_r28_ksweep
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
echo "job $SLURM_JOB_ID on $(hostname) commit $(cd $REPO && git rev-parse --short HEAD)"
singularity exec --nv --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
cd $M
FAIL=0
for D in Instruments Arts Games; do
  [ \"\$(sha256sum < $RUNS/data/\$D/\$D$IDX | cut -d' ' -f1)\" = \"\$(cut -d' ' -f1 $RUNS/md/sids/v1/\$D/1+2+2/index.sha256)\" ] || { echo 'index != v1'; exit 1; }
  for S in 42 43 44; do
    O=$RUNS/geo/r28/ksweep/\${D}_s\$S
    [ -f \$O.json ] && { echo \"exists \$O\"; continue; }
    echo \"== \$D s\$S \$(date +%T)\"
    python -u r28_ksweep.py --ckpt_path $RUNS/mfd/\$D/r25_sel__ema999hr/seed\$S --data_path $RUNS/data --dataset \$D --index_file $IDX \
      --image_index_file $IDX --max_his_len 20 --test_batch_size 64 --tasks seqrec_mv --prompt_num 4 --out \$O || FAIL=1
  done
done
exit \$FAIL
"
echo done
