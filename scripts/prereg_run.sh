#!/bin/bash
# One pre-registered run (docs/prereg_fair_sweep.md), a gpuq payload: train config CID under ARM (exact | sampled),
# saving the adapter at the registered steps, then score every saved checkpoint on dev by greedy generation. Test is
# not touched here. Both parts are resumable: a preempted run (exit 75) is requeued by gpuq and picks up where it was.
# usage: prereg_run.sh CID ARM    (CID = a config of docs/prereg/configs.json, or CIDrK: its K-th replicate, seed + 1000 K)
# LR_MULT=k: the config's lr times k (an lr probe off the registered config; the run name records the lr).
# SCORER=digit9 | digit9-stop: the same run with the single-digit confidence format (TASK hotpot-rlvr-$SCORER), its
# answer-KL reference under the digit prompt (Stage A: DIGIT9_REF, from ref_topk_digit9.sh; Stage B: computed online from the
# base under the digit prompt) and the dev eval under the digit prompt. Stage B generates under the digit prompt.
cid=$1 arm=$2 base=${1%%r*} rep=0; [ "$base" != "$1" ] && rep=${1#*r}
trap '' USR1  # the trainer and evaluator poll $GPUQ_PREEMPT_FILE; untrapped, SIGUSR1 would end this shell
cd /home/rrenaud/rlcr-exact/trie-minimization
read stage seed lr W F < <(python3 -c "
import json; c = {c['cid']: c for c in json.load(open('docs/prereg/configs.json'))['configs']}['$base']
print(c['stage'], c['seed'] + 1000 * $rep, '%g' % (c['lr'] * float('${LR_MULT:-1}')), c['W'], c['F'])")
C4=/data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-cache/run-20261019T233718Z-4511bf5189
VLLM=/home/rrenaud/envs/vllm/bin/python
REF=$C4/ref_topk_train4k TASK=hotpot-rlvr-11 EVAL=
if [ "${SCORER:-rlcr11}" = digit9 ] || [ "${SCORER:-rlcr11}" = digit9-stop ]; then
  [ "$stage" = C ] && { echo "SCORER=digit9: Stage A or B only"; exit 2; }
  TASK=hotpot-rlvr-$SCORER EVAL=--digit9
  [ "$stage" = A ] && REF=${DIGIT9_REF:?ref_topk_digit9.sh output dir}
fi
export TASK NO_TEST=1 GEN_EVAL=0 HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_HUB_OFFLINE=1
# PREREG_SMOKE=1: the same commands at a few steps (plumbing check; not a registered run)
if [ "$stage" = A ]; then  # offline: one pass over the 4k cached questions (4 per step x 1000 steps)
  steps=$(seq -s, 50 50 100),$(seq -s, 200 100 1000) n=1000
  [ "${PREREG_SMOKE:-0}" = 1 ] && steps=2,4 n=4
  bash scripts/run_frozen.sh $arm $lr $seed --answer-kl $W --support-floor $F --steps $n --skip-initial-eval \
    --eval-every 100000 --save-steps $steps --train $C4/rollouts_hotpot_fresh_train4k.jsonl --ref-topk $REF \
    || exit $?
else  # online: 16 questions x 8 fresh rollouts per step from the same 4k questions
  steps=$(seq -s, 50 50 600) n=600
  [ "${PREREG_SMOKE:-0}" = 1 ] && steps=1,2 n=2
  PY=$VLLM bash scripts/run_frozen.sh $arm $lr $seed --answer-kl $W --steps $n --skip-initial-eval --eval-every 100000 \
    --save-steps $steps --backend vllm --refresh-every 1 --answer-pg 1 --pg-balance rlcr --pg-reward $arm \
    --problems-per-step 16 --train-questions $C4/rollouts_hotpot_fresh_train4k.jsonl || exit $?
fi
$VLLM scripts/prereg_eval.py --split dev --run-dir $GPUQ_RUN_DIR --steps $steps $EVAL || exit $?
