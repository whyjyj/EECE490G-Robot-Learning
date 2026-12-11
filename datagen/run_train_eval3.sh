#!/bin/bash
# Round 3 launcher (round 2 launcher plus a training seed). Train one model with the unmodified train.py, then evaluate it with the official evaluate_multitask.py.
# Usage: run_train_eval3.sh MODEL GPU RUN_NAME DATA EPISODES_PER_TASK [EVAL_SEEDS, default "42 101"] [EPOCHS, default 40] [TRAIN_SEED, default 0]
# Logs:   ~/EECE490G-Robot-Learning/datagen/logs/train_RUN_NAME.log|.err and eval_RUN_NAME_seedS.log|.err
# Output: /path/to/data/checkpoints/RUN_NAME
# (run_train_eval.sh is the round 1 launcher. Do not edit it while a run uses it.)
set -u
MODEL=$1; GPU=$2; RUN=$3; DATA=$4; EPT=$5; SEEDS=${6:-"42 101"}; EPOCHS=${7:-40}; TSEED=${8:-0}
ROOT=/path/to/EECE490G-Robot-Learning; LOGS=$ROOT/datagen/logs; OUT=/path/to/data/checkpoints/$RUN
cd $ROOT/RL_project || exit 1
echo "start $(date '+%F %T') model=$MODEL gpu=$GPU data=$DATA episodes_per_task=$EPT epochs=$EPOCHS train_seed=$TSEED out=$OUT" > $LOGS/train_$RUN.log
CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python train.py --model "$MODEL" --data "$DATA" \
    --episodes-per-task "$EPT" --epochs "$EPOCHS" --seed "$TSEED" --out "$OUT" >> $LOGS/train_$RUN.log 2> $LOGS/train_$RUN.err
# Since 15:49 on 12-08: GPUs 5 and 7 belong to another project. Evaluations of a run trained there use GPU 3 (from 5) or GPU 1 (from 7).
case $GPU in 5) GPU=3;; 7) GPU=1;; esac
echo "end $(date '+%F %T')" >> $LOGS/train_$RUN.log
for S in $SEEDS; do
    if grep -q '^best val' $LOGS/train_$RUN.log; then
        CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python evaluate_multitask.py \
            --ckpt-dir "$OUT" --seed "$S" > $LOGS/eval_${RUN}_seed$S.log 2> $LOGS/eval_${RUN}_seed$S.err
    else
        echo "training did not finish; evaluation skipped" > $LOGS/eval_${RUN}_seed$S.log
    fi
done
