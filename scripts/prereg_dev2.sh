#!/bin/bash
# Held-out dev half (docs/prereg_fair_sweep.md, amendment 2026-11-27), a gpuq payload: score Stage B runs' checkpoints
# at steps 400-600 on dev2 (fresh-dev rows 500-999), written next to their dev evals (RUN_DIR/prereg_eval/dev2_stepN).
# Resumable: finished (split, step) items are skipped. usage: prereg_dev2.sh RUN_DIR ...
# PREREG_SMOKE=1: 8 questions of one step into $GPUQ_RUN_DIR (plumbing check; touches no run dir)
trap '' USR1
cd /home/rrenaud/rlcr-exact
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_HUB_OFFLINE=1
for d in "$@"; do
  if [ "${PREREG_SMOKE:-0}" = 1 ]; then
    /home/rrenaud/envs/vllm/bin/python scripts/prereg_eval.py --split dev2 --run-dir $d --steps 600 --limit 8 \
      --out $GPUQ_RUN_DIR || exit $?
  else
    /home/rrenaud/envs/vllm/bin/python scripts/prereg_eval.py --split dev2 --run-dir $d --steps 400,450,500,550,600 \
      || exit $?
  fi
done
