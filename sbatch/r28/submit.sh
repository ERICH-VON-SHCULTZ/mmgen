#!/bin/bash
# Round 28 submission (docs/MFD_REPORT.md §28). P1 (Games, lr 2e-3) and P2 at normal priority, P4 (lr 5e-4) at nice 100; one job per run
# (sbatch/r25/pack_r25.sbatch with ONE entry). Cut-off runs restart (the EMA weights are not in the checkpoints, so no exact resume):
# their folders are moved to mfd_cut_20261218/. P4 gates run after the P1 trainings have started (the gates rewrite shared gate files).
# Usage: bash sbatch/r28/submit.sh
set -euo pipefail
REPO=/scratch/yw8866/mmgen; RUNS=/scratch/yw8866/mmgen_runs; L=$RUNS/logs/round28_jobs.txt; CUT=$RUNS/mfd_cut_20261218
cd $REPO
aside() {   # $1 dataset, $2 VAR: only runs without train_stats.json (unfinished) are moved
  local d=$RUNS/mfd/$1/r25_$2
  [ -f $d/seed42/train_stats.json ] && { echo "$1 $2 is finished, not moved"; exit 1; }
  mkdir -p $CUT/$1
  for x in $d ${d}__*; do [ -e $x ] && mv -n $x $CUT/$1/; done
  [ ! -e $d ] || { echo "$d still there"; exit 1; }
}
aside Games sel_noitem; aside Games sel_nomv
aside Games sel_noinit_lr5e4; aside Games sel_noitem_lr5e4; aside Games sel_nomv_lr5e4
aside Arts sel_noinit_lr5e4; aside Arts sel_nomv_lr5e4
gate() { sbatch --parsable "$@" sbatch/r25/r25_gate.sbatch; }
run() { sbatch --parsable --job-name=mmgen_r28_abl "$@" sbatch/r25/pack_r25.sbatch; }
export EVAL_RULES=ema999hr
echo "=== $(date '+%F %T') round 28, commit $(git rev-parse --short HEAD)" >> $L
E1=$(EVAL_ONLY=1 RUNS="r25:Games:sel_noinit" run --time=06:00:00 --export=ALL)
G1=$(D=Games R25VARS="sel_noitem sel_nomv" gate --export=ALL)
T1=$(RUNS="r25:Games:sel_noitem" run --time=30:00:00 --dependency=afterok:$G1 --export=ALL)
T2=$(RUNS="r25:Games:sel_nomv" run --time=30:00:00 --dependency=afterok:$G1 --export=ALL)
A1=$(TOOL=r28_ablation.py sbatch --parsable --dependency=afterany:$E1:$T1:$T2 --export=ALL sbatch/r21/r21_tool.sbatch)
echo "  P1 Games: noinit eval $E1; gate $G1 -> noitem $T1, nomv $T2; paired CIs $A1" >> $L
K1=$(sbatch --parsable sbatch/r28/ksweep.sbatch)
K2=$(TOOL=r28_ksweep_report.py sbatch --parsable --dependency=afterok:$K1 --export=ALL sbatch/r21/r21_tool.sbatch)
echo "  P2 K sweep $K1 -> report $K2" >> $L
G2=$(D=Games R25VARS="sel_noinit_lr5e4 sel_noitem_lr5e4 sel_nomv_lr5e4" gate --nice=100 --dependency=after:$T1+10:$T2+10 --export=ALL)
G3=$(D=Arts R25VARS="sel_noinit_lr5e4 sel_nomv_lr5e4" gate --nice=100 --export=ALL)
P=""
for v in noinit noitem nomv; do P="$P:$(RUNS="r25:Games:sel_${v}_lr5e4" run --nice=100 --time=40:00:00 --dependency=afterok:$G2 --export=ALL)"; done
for v in noinit nomv; do P="$P:$(RUNS="r25:Arts:sel_${v}_lr5e4" run --nice=100 --time=40:00:00 --dependency=afterok:$G3 --export=ALL)"; done
A2=$(TOOL=r28_ablation.py sbatch --parsable --dependency=afterany$P --export=ALL sbatch/r21/r21_tool.sbatch)
echo "  P4 gates Games $G2 Arts $G3 -> Games noinit / noitem / nomv, Arts noinit / nomv (lr 5e-4) ${P#:}; paired CIs $A2" >> $L
tail -4 $L
