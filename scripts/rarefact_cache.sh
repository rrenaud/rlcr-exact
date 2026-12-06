#!/bin/bash
# gpuq payload: base Qwen3-8B rollouts for the rarefact task (scripts/cache_rarefact.py), into $GPUQ_RUN_DIR.
#   dev.greedy.jsonl          greedy on the first DEV_N val questions (gen_dev's base reference, --dev)
#   train.k8.jsonl            8 rollouts at T 0.7 on TRAIN_N train questions (--train rows; online runs resample)
#   test_*_flat.greedy.jsonl  greedy on the flat test sets (unless NO_TEST=1)
# SMOKE=1: 16 questions each.
set -e
cd /home/rrenaud/rlcr-exact-rarefact
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_HUB_OFFLINE=1
PY=/home/rrenaud/envs/vllm/bin/python D=data/rarefact O=${GPUQ_RUN_DIR:-.}
n_dev=${DEV_N:-1000} n_train=${TRAIN_N:-64} lim=""
[ "${SMOKE:-0}" = 1 ] && n_dev=16 n_train=16 lim="--limit 16"
$PY scripts/cache_rarefact.py --questions $D/dev.jsonl --k 0 --limit $n_dev --out $O/dev.greedy.jsonl
$PY scripts/cache_rarefact.py --questions $D/train.jsonl --k 8 --limit $n_train --out $O/train.k8.jsonl
if [ "${NO_TEST:-0}" != 1 ]; then
  for s in test_seen_flat test_heldout_flat; do
    $PY scripts/cache_rarefact.py --questions $D/$s.jsonl --k 0 $lim --out $O/$s.greedy.jsonl
  done
fi
echo CACHE_DONE
