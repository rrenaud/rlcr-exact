#!/bin/bash
# gpuq payload on Beast: continue_run.py with Beast's paths. usage: continue_beast.sh ORIG_RUN_ID STEP_FROM STEP_TO [stageB]
# ORIG_RUN_ID: e.g. rlcr-prereg-A/run-...; its export is read from ~/rlcr-exact/runs, its checkpoint from ~/prune-data.
set -e
export RLCR_DATA=/home/rrenaud/prune-data/gpuq-runs/rrenaud HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=src
cd "$(dirname "$0")/.."
run=$1 from=$2 to=$3
ckpt=$(ls -d $RLCR_DATA/$run/checkpoints/*/step$from)
PY=/home/rrenaud/envs/train-rocm/bin/python; [ "${4:-}" = stageB ] && PY=/home/rrenaud/envs/vllm-rocm/bin/python
export PY
$PY scripts/continue_run.py /home/rrenaud/rlcr-exact/runs/$run $ckpt $from $to
$PY scripts/compare_continuation.py /home/rrenaud/rlcr-exact/runs/$run $GPUQ_RUN_DIR
