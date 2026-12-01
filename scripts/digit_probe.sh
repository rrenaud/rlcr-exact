#!/bin/bash
# gpuq payload: digit_probe.py for RLVR-hotpot and RLCR-hotpot, each with the digit and the original prompt, on the
# first N fresh dev questions. Writes $GPUQ_RUN_DIR/probe_{rlvr,rlcr}_{digit,rlcr}.jsonl, then the summary.
# usage: digit_probe.sh [N] [K]
n=${1:-500} k=${2:-4}
out=${GPUQ_RUN_DIR:?}
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_CACHE=/scratch/hf/hub HF_DATASETS_CACHE=/home/rrenaud/.cache/huggingface/datasets HF_HUB_OFFLINE=1
here=$(dirname "$(readlink -f "$0")")
for m in rlvr:mehuldamani/hotpot-v2-correctness-7b rlcr:mehuldamani/hotpot-v2-brier-7b-no-split; do
  for p in digit rlcr; do
    timeout 3600 /home/rrenaud/envs/vllm/bin/python "$here/digit_probe.py" --model "${m#*:}" --prompt $p \
      --data /home/rrenaud/rlcr-exact/data/hotpot_fresh_dev.jsonl --n $n --k $k --out "$out/probe_${m%%:*}_$p.jsonl" \
      || echo "FAILED ${m%%:*} $p"
  done
done
/home/rrenaud/envs/pytorch/bin/python "$here/digit_probe_summary.py" "$out"/probe_*.jsonl | tee "$out/summary.txt"
