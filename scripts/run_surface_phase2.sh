#!/usr/bin/env bash
# Phase 2 on one GPU, start to finish, unattended (docs/GPU_RUNBOOK.md, step 4).
#
#   nohup bash scripts/run_surface_phase2.sh > phase2.log 2>&1 &
#
# 1. Two short learning-rate runs at the chosen training noise level (the 1e-3
#    run already exists from the noise-level step).
# 2. Picks the best learning rate on identical test shots.
# 3. Long runs (1e8 samples): d5 seed 0, d7 seed 0, d5 seeds 1 and 2.
# 4. Scores every long run against PyMatching on the evaluation grid.
#
# Safe to rerun at any time: finished runs are skipped and an interrupted run
# resumes from its latest.pt. Edit the settings below if needed.
set -euo pipefail
cd "$(dirname "$0")/.."

P_TRAIN=${P_TRAIN:-0.005}   # winner of the noise-level step (2026-12-04)
BATCH=${BATCH:-1024}
HIDDEN=${HIDDEN:-128}
SAMPLES=${SAMPLES:-1e8}
TUNE_SAMPLES=${TUNE_SAMPLES:-1e7}
PICK_SHOTS=${PICK_SHOTS:-200000}
EVAL_SHOTS=${EVAL_SHOTS:-1000000}
EVAL_PS=${EVAL_PS:-"0.001 0.002 0.003 0.005"}
RUNS=${RUNS:-runs}                        # output folder (overridable for dry runs)
RESULTS=${RESULTS:-results/neural.jsonl}
EXTRA=${EXTRA:-}                          # extra train_cascade.py flags (dry runs)
COMMON="--noise uniform --p-train $P_TRAIN --batch $BATCH --hidden $HIDDEN --curriculum 0.02 $EXTRA"

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

train() {  # train OUT_DIR args...  (skips finished runs)
  local out=$1; shift
  if [[ -f "$out/final.pt" ]]; then say "skip $out (already finished)"; return; fi
  say "start $out"
  python scripts/train_cascade.py "$@" --out "$out"
  say "done $out"
}

say "phase 2 queue starting on $(python -c 'import torch; print(torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU (no GPU found!)")')"

# 1. learning-rate runs (d = 5, short)
BASE=$RUNS/tune_d5_p${P_TRAIN}
train "$BASE" --code surface_d5 $COMMON --layers 5 --samples $TUNE_SAMPLES --lr 1e-3
for LR in 3e-4 3e-3; do
  train "$RUNS/tune_d5_p${P_TRAIN}_lr${LR}" --code surface_d5 $COMMON --layers 5 --samples $TUNE_SAMPLES --lr $LR
done

# 2. pick the learning rate on identical test shots (table saved to lr_choice.txt)
say "scoring learning-rate runs"
LR=$(python scripts/pick_best.py "$BASE" "$RUNS/tune_d5_p${P_TRAIN}_lr3e-4" "$RUNS/tune_d5_p${P_TRAIN}_lr3e-3" \
    --noise uniform --p 0.003 --shots $PICK_SHOTS --print lr 2> "$RUNS/lr_choice.txt")
cat "$RUNS/lr_choice.txt"
say "chosen learning rate: $LR"

# 3. long runs, most informative first
train $RUNS/cascade_d5_uniform_s0 --code surface_d5 $COMMON --layers 5 --samples $SAMPLES --lr $LR --seed 0
train $RUNS/cascade_d7_uniform_s0 --code surface_d7 $COMMON --layers 7 --samples $SAMPLES --lr $LR --seed 0
train $RUNS/cascade_d5_uniform_s1 --code surface_d5 $COMMON --layers 5 --samples $SAMPLES --lr $LR --seed 1
train $RUNS/cascade_d5_uniform_s2 --code surface_d5 $COMMON --layers 5 --samples $SAMPLES --lr $LR --seed 2

# 4. score against PyMatching on the evaluation grid (results/neural.jsonl)
say "scoring long runs"
for RUN in cascade_d5_uniform_s0 cascade_d7_uniform_s0 cascade_d5_uniform_s1 cascade_d5_uniform_s2; do
  for P in $EVAL_PS; do
    python scripts/eval_checkpoint.py "$RUNS/$RUN/final.pt" --noise uniform --p $P --shots $EVAL_SHOTS --out "$RESULTS"
  done
done

touch "$RUNS/PHASE2_DONE"
say "ALL DONE. Stop the machine now: on your Mac, run  brev stop ndbench"
