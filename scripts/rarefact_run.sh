#!/bin/bash
# gpuq payload: one online Stage B run on the rarefact task (Qwen3-8B, LoRA, shared-weight vLLM), then greedy
# generation evals of the final adapter on the flat test sets.
# usage: rarefact_run.sh ARM SEED CACHE_RUN_DIR [extra train_frozen.py args]     ARM = exact | sampled
#   CACHE_RUN_DIR: a rarefact_cache.sh run (dev.greedy.jsonl, train.k8.jsonl, test_*_flat.greedy.jsonl)
# env: STEPS (300), LR (1e-4), W (0.02), PPS (16 questions per step), K (8 rollouts), GEN_DEV_EVERY (25),
#      SMOKE=1 (2 steps, 16 dev / 16 test questions), NO_TEST=1 (skip the test generation eval)
set -e
arm=$1 seed=$2 C=$3; shift 3
cd /home/rrenaud/rlcr-exact-rarefact
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_HUB_OFFLINE=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/rrenaud/envs/vllm/bin/python O=${GPUQ_RUN_DIR:-.}
steps=${STEPS:-300} every=${GEN_DEV_EVERY:-25} dev_n=500 lim=""
[ "${SMOKE:-0}" = 1 ] && steps=2 every=2 dev_n=16 lim="--limit 16"
obj=$arm; pg=exact; [ $arm = sampled ] && pg=sampled
trap '' USR1
[ -f $O/train_done ] || {
  $PY scripts/train_frozen.py --objective $obj --lr ${LR:-1e-4} --seed $seed --scorer rarefact11 --model Qwen/Qwen3-8B \
    --train $C/train.k8.jsonl --dev $C/dev.greedy.jsonl --dev-limit $dev_n --max-prefix 1024 \
    --backend vllm --refresh-every 1 --answer-pg 1 --pg-balance rlcr --pg-reward $pg --answer-kl ${W:-0.02} \
    --train-questions data/rarefact/train.jsonl --rlcr rarefact --gen-max-new 512 --gen-temperature 0.7 \
    --problems-per-step ${PPS:-16} --rollouts-per-question ${K:-8} --lora-first-layer 18 \
    --steps $steps --save-steps $(seq -s, 50 50 $steps),$steps --eval-every 100000 \
    --gen-dev-every $every "$@"
  touch $O/train_done
}
[ "${NO_TEST:-0}" = 1 ] && exit 0
ck=$(dirname "$(ls $O/checkpoints/*/adapter_config.json | head -1)")  # the final adapter
for s in test_seen_flat test_heldout_flat; do
  $PY scripts/cache_rarefact.py --questions data/rarefact/$s.jsonl --k 0 $lim --adapter $ck \
    --base $C/$s.greedy.jsonl --metrics $O/gen_$s.json --out $O/gen_$s.jsonl
done
echo RUN_DONE
