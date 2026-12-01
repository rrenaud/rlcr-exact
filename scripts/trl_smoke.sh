#!/bin/bash
# gpuq payload: three short TRL runs of the digit-confidence trainer (exact with its own scoring pass, exact reusing
# TRL's old-policy pass, sampled k = 1), each MAX_STEPS steps. Writes $GPUQ_RUN_DIR/{exact_own,exact_old,sampled}/.
# usage: trl_smoke.sh [MAX_STEPS] [MODEL]
steps=${1:-10} model=${2:-Qwen/Qwen2.5-1.5B-Instruct}
out=${GPUQ_RUN_DIR:?}
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_DATASETS_CACHE=/home/rrenaud/.cache/huggingface/datasets HF_HUB_OFFLINE=1
ex=/home/rrenaud/rlcr-exact/trie-minimization/portable/examples/trl_hotpot_smoke.py
py=/home/rrenaud/envs/trl/bin/python
$py $ex --out $out/exact_own --model $model --exact 1 --steps-per-generation 1 --max-steps $steps || echo "FAILED exact_own"
$py $ex --out $out/exact_old --model $model --exact 1 --steps-per-generation 2 --max-steps $steps || echo "FAILED exact_old"
$py $ex --out $out/sampled --model $model --exact 0 --steps-per-generation 1 --max-steps $steps || echo "FAILED sampled"
