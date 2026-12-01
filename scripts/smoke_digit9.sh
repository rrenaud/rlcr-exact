#!/bin/bash
# gpuq payload: digit9 scorer (one digit 0..9 at the digit position, nothing appended) on RLVR-hotpot, the rows of the
# rlcr11 smoke re-posed under the digit prompt. Same settings as smoke_rlcr11.sh (10 steps per objective, live KL
# reference) for step time and memory; the step-0 dev eval on 200 rows checks re-posing against digit_probe.sh's
# fresh digit-prompt rollouts (RLVR: digit mass 0.99, E_q Brier 0.427, AUROC 0.597).
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/rrenaud/rlcr-exact/trie-minimization/src
for obj in exact sampled; do
  GEN_EVAL=0 TASK=hotpot-rlvr-digit9 timeout 1800 /bin/bash scripts/run_frozen.sh $obj 3e-4 0 --steps 10 --eval-every 10 \
    --dev-limit $([ $obj = exact ] && echo 200 || echo 32) --drift-rows 16 --answer-kl 0.02 --support-floor 0.05 || echo "FAILED train $obj"
done
