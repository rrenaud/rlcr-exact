#!/bin/bash
# gpuq payload: experimental AOTriton flash/mem-efficient SDPA on the W7900 (training env), then vLLM aiter FA backends.
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
PY=/home/rrenaud/envs/pytorch/bin/python
timeout 600 $PY scripts/sdpa_probe.py || echo "FAILED sdpa_probe default"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 timeout 600 $PY scripts/sdpa_probe.py || echo "FAILED sdpa_probe experimental"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 timeout 1800 $PY scripts/smoke_rocm_7b.py || echo "FAILED smoke_rocm_7b experimental"
bash scripts/bench_vllm_rocm.sh \
  "seqs512_aiterfa|VLLM_ROCM_USE_AITER=1|--max-num-seqs 512 --attn ROCM_AITER_FA" \
  "seqs512_aiterunified|VLLM_ROCM_USE_AITER=1|--max-num-seqs 512 --attn ROCM_AITER_UNIFIED_ATTN"
