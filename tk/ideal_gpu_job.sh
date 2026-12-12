#!/bin/bash
# gpuq payload: GPU gradient check, a 2-group smoke, then the full rlcr11-shape benchmark of tk/ideal_gpu.py.
set -e
cd /home/rrenaud/rlcr-exact/rlcr11-tinker
PY=/home/rrenaud/envs/pytorch/bin/python
OUT=${GPUQ_RUN_DIR:-data_tinker/ideal_gpu}; mkdir -p $OUT
$PY -W ignore tk/ideal_gpu.py check
export PYTORCH_ALLOC_CONF=expandable_segments:True
$PY -W ignore tk/ideal_gpu.py bench --groups 16 --steps 3 --json $OUT/bench.json
cp $OUT/bench.json data_tinker/ideal_gpu_bench.json
echo "=== done $(date -Is)"
