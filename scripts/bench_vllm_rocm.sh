#!/bin/bash
# gpuq payload: bench_vllm_rocm.py under several configs, each in its own process. usage: bench_vllm_rocm.sh CONFIG...
# CONFIG is "tag|ENV=VAL ENV2=VAL|extra args" (empty fields allowed).
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=1800
cd "$(dirname "$0")/.."
for cfg in "$@"; do
  IFS='|' read -r tag envs args <<< "$cfg"
  echo "=== $tag ($envs) $args"
  env $envs timeout 2400 /home/rrenaud/envs/vllm-rocm/bin/python scripts/bench_vllm_rocm.py --tag "$tag" $args || echo "FAILED $tag"
done
