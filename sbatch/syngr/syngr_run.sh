#!/bin/bash
# Round 26 T1: one SynGR fine-tuning run (inside the container), target domain only = SynGR's script/finetune.sh WITHOUT
# --load_model_name (no pre-trained checkpoint, no source-domain stage). Everything else as shipped: tasks, lr 5e-4, 200 epochs,
# wd 0.01, per-device batch 2048, early stopping patience 10 on validation (seqrec) loss, prompt_num 4, max_his_len 20, fp16, alpha 0.1,
# mask_ratio 0.3, temperature 0.07. Shipped launch = torchrun 2 GPUs x 2048 x grad-accum 2 (utils.py default) = 8,192 per step;
# here 1 GPU x 2048 x grad-accum 4 = 8,192 (transformers 4.45 averages over accumulation steps, so the update is the same).
# Env: D, SEED, SG (snapshot of third_party/SynGR), W (snapshot of third_party/syngr_wrap), SMOKE (0 = full run; N = N steps, gate).
set -euo pipefail
: "${D:?}" "${SEED:?}" "${SG:?}" "${W:?}"
DATA=/scratch/yw8866/mmgen_runs/data
export PYTHONPATH=/scratch/yw8866/envs/syngr_tf445   # transformers 4.45.0 + tokenizers 0.20.3 (SynGR's README pin) before the overlay's 4.47
SMOKE=${SMOKE:-0}
if [ "$SMOKE" != 0 ]; then OUT=/scratch/yw8866/mmgen_runs/syngr/gate/$D; rm -rf $OUT; EXTRA="--smoke_steps $SMOKE"
else OUT=/scratch/yw8866/mmgen_runs/syngr/$D/seed$SEED; EXTRA=""; fi
mkdir -p $OUT
RESUME=""; LAST=$(ls -d $OUT/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
if [ "$SMOKE" = 0 ] && [ -f $OUT/model.safetensors ] && [ -f $OUT/trainer_state.json ]; then echo "$D seed $SEED already trained"; exit 0; fi
if [ "$SMOKE" = 0 ] && [ -n "$LAST" ]; then RESUME="--resume_from_checkpoint $LAST"; echo "resume from $LAST"; fi
cat > $OUT/run_cmd.json <<J
{"dataset":"$D","seed":$SEED,"syngr_commit":"$(cat $SG/SYNGR_COMMIT)","wrapper":"third_party/syngr_wrap/syngr_train.py","job":"${SLURM_JOB_ID:-}",
 "repo_commit":"$(cd /scratch/yw8866/mmgen && git rev-parse HEAD)","pythonpath":"$PYTHONPATH","resume":"$RESUME"}
J
cd $SG
python -u $W/syngr_train.py $EXTRA --snap_every ${SNAP_EVERY:-2} --seed $SEED --data_path $DATA --dataset $D --output_dir $OUT \
  --per_device_batch_size 2048 --gradient_accumulation_steps 4 --learning_rate 5e-4 --epochs 200 --weight_decay 0.01 \
  --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
  --index_file .index_lemb_syngr.json --image_index_file .index_vitemb_syngr.json \
  --tasks seqrec,seqimage,seqitem2image,seqimage2item,masktext,maskimg --fp16 --alpha 0.1 --mask_ratio 0.3 --temperature 0.07 \
  --valid_task seqrec $RESUME >> $OUT/train.log 2>&1
echo "done $D seed $SEED"
