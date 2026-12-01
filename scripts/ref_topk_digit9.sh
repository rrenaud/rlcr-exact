#!/bin/bash
# gpuq payload: the untrained RLVR model's top-64 reference for the Stage A 4k training rows re-posed under the digit
# prompt (scorer digit9; prereg_run.sh SCORER=digit9 DIGIT9_REF=$GPUQ_RUN_DIR/ref_topk_train4k_digit9).
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C4=/data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-cache/run-20261019T233718Z-4511bf5189
cd /home/rrenaud/rlcr-exact/trie-minimization
n=${N:-}  # N=200: a smoke on the first 200 questions
src=$C4/rollouts_hotpot_fresh_train4k.jsonl
if [ -n "$n" ]; then head -n $n $src > $GPUQ_RUN_DIR/train_head.jsonl; src=$GPUQ_RUN_DIR/train_head.jsonl; fi
exec timeout 10800 /home/rrenaud/envs/pytorch/bin/python scripts/ref_topk.py $src "$GPUQ_RUN_DIR/ref_topk_train4k_digit9" \
  --k 64 --digit9 --model mehuldamani/hotpot-v2-correctness-7b
