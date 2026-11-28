#!/bin/bash
# gpuq payload: SMOKE=1 pava_run.sh for an offline (A0 sampled) and an online (B2 exact) config, each through prereg_eval.
cd "$(dirname "$0")/.."
for a in "A0 sampled 40" "B2 exact 10"; do
  set -- $a; mkdir -p ${GPUQ_RUN_DIR:-.}/$1_$2
  GPUQ_RUN_DIR=${GPUQ_RUN_DIR:-.}/$1_$2 SMOKE=1 bash scripts/pava_run.sh $1 $2 $3; echo "smoke $1 $2 exit $?"
done
