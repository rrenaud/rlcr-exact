#!/bin/bash
# gpuq payload on Beast: Stage B perf probes (GEMM TunableOp / hipBLAS, FlexAttention trie mask, vLLM KV size and
# vLLM-vs-HF reference top-k). Results in $GPUQ_RUN_DIR/perf_*.jsonl.
cd "$(dirname "$0")/.."
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=src
PY=/home/rrenaud/envs/vllm-rocm/bin/python
D=/home/rrenaud/prune-data/gpuq-runs/rrenaud
A=$(ls -d $D/rlcr-prereg-B/run-20261127T113033Z-94ca2d6060/checkpoints/*/step300)
Q=$D/rlcr-hotpot-rlvr-cache/run-20261019T233718Z-4511bf5189/rollouts_hotpot_fresh_train4k.jsonl
for p in ${PROBES:-gemm flex vllm}; do
  case $p in
    gemm) $PY scripts/perf_gemm_probe.py ;;
    flex) $PY scripts/perf_flex_probe.py ;;
    vllm) for kv in 2 6 12; do $PY scripts/perf_vllm_probe.py $A $Q --kv-gb $kv $([ $kv = 12 ] && echo --ref); done ;;
  esac
done
