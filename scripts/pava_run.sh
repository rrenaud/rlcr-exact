#!/bin/bash
# gpuq payload: a pre-registered config (docs/prereg*/configs.json) re-run with --pava-half-life H, everything else as
# prereg_run.sh (same seed, lr, W, F, steps, saved checkpoints, dev scoring by greedy generation), so the prereg run of
# the same CID and arm is its RLCR-reward baseline. Runs from this script's checkout (a frozen snapshot), not main.
# Stage A (offline, cached rollouts, 4 x 8 per step); B/C (online, 16 x 8 fresh rollouts per step).
# usage: [SMOKE=1] pava_run.sh CID ARM H [PRIOR]    (SMOKE=1: a few steps, plumbing check)
cid=$1 arm=$2 H=$3 prior=${4:-5} base=${1%%r*} rep=0; [ "$base" != "$1" ] && rep=${1#*r}
trap '' USR1
cd "$(dirname "$0")/.."
cfg=docs/prereg/configs.json; [ "${base:0:1}" = C ] && cfg=docs/prereg_rlcr_init/configs.json
read stage seed lr W F < <(python3 -c "
import json; c = {c['cid']: c for c in json.load(open('$cfg'))['configs']}['$base']
print(c['stage'], c['seed'] + 1000 * $rep, c['lr'], c['W'], c['F'])")
C4=/data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-cache/run-20261019T233718Z-4511bf5189
VLLM=/home/rrenaud/envs/vllm/bin/python
model=mehuldamani/hotpot-v2-correctness-7b task=hotpot-rlvr-11
[ "$stage" = C ] && model=mehuldamani/hotpot-v2-brier-7b-no-split task=hotpot-rlcr-11
export TASK=$task NO_TEST=1 GEN_EVAL=0 HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_HUB_OFFLINE=1
P="--pava-half-life $H --pava-prior $prior"
if [ "$stage" = A ]; then
  steps=$(seq -s, 50 50 100),$(seq -s, 200 100 1000) n=1000
  [ "${SMOKE:-0}" = 1 ] && steps=2,4 n=4
  bash scripts/run_frozen.sh $arm $lr $seed --answer-kl $W --support-floor $F --steps $n --skip-initial-eval \
    --eval-every 100000 --save-steps $steps --train $C4/rollouts_hotpot_fresh_train4k.jsonl --ref-topk $C4/ref_topk_train4k \
    $P || exit $?
else
  steps=$(seq -s, 50 50 600) n=600
  [ "${SMOKE:-0}" = 1 ] && steps=1,2 n=2
  PY=$VLLM bash scripts/run_frozen.sh $arm $lr $seed --answer-kl $W --steps $n --skip-initial-eval --eval-every 100000 \
    --save-steps $steps --backend vllm --refresh-every 1 --answer-pg 1 --pg-balance rlcr --pg-reward $arm \
    --problems-per-step 16 --train-questions $C4/rollouts_hotpot_fresh_train4k.jsonl $P || exit $?
fi
$VLLM scripts/prereg_eval.py --split dev --run-dir $GPUQ_RUN_DIR --steps $steps --model $model || exit $?
