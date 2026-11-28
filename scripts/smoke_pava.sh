#!/bin/bash
# gpuq payload: smoke of --pava-half-life (online isotonic calibration of the Brier term) on Stage C's online recipe
# (released RLCR-hotpot, rlcr11, fresh rollouts every step, answer PG), both arms, 10 steps of 2 questions x 8 rollouts.
# Checks: the table moves off the identity in the train log, dev eval reports *_iso_*, gen_dev reports brier_iso, a
# resume save carries the PAVA state, and each process exits 0.
trap '' USR1
cd "$(dirname "$0")/.."
C4=/data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-cache/run-20261019T233718Z-4511bf5189
export TASK=hotpot-rlcr-11 NO_TEST=1 GEN_EVAL=0 PY=/home/rrenaud/envs/vllm/bin/python
for arm in exact sampled; do
  mkdir -p ${GPUQ_RUN_DIR:-.}/$arm
  extra=$([ $arm = sampled ] && echo "--pg-reward sampled" || echo "--pg-reward exact")
  timeout 2400 bash scripts/run_frozen.sh $arm 2.4e-4 300 --answer-kl 0.0054 --steps 10 --skip-initial-eval \
    --eval-every 10 --dev-limit 16 --drift-rows 4 --gen-dev-every 10 --resume-every 5 --backend vllm --refresh-every 1 \
    --answer-pg 1 --pg-balance rlcr $extra --problems-per-step 2 --train-questions $C4/rollouts_hotpot_fresh_train4k.jsonl \
    --pava-half-life 2 --pava-prior 1 --out ${GPUQ_RUN_DIR:-.}/$arm
  echo "arm $arm exit $?"
done
