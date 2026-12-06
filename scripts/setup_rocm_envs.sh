#!/bin/bash
# Beast (AMD W7900, gfx1100) Python envs from pip wheels only (no system ROCm needed). See NOTES.md "Beast" section.
#   ~/envs/train-rocm  torch 2.13+rocm10, transformers 5.22.2, peft: training/scoring (fast SDPA kernels, correct grads)
#   ~/envs/vllm-rocm   vllm 0.34.0+rocm100 (same torch): rollouts
# ~/envs/pytorch (torch 2.9.1+rocm6.4) is the account's stock env: its experimental SDPA backward has a wrong dq.
set -euo pipefail
IDX="--extra-index-url https://wheels.vllm.ai/rocm/ --index-strategy unsafe-best-match"
ARCH=gfx1100
if [ ! -x ~/envs/train-rocm/bin/python ]; then
  uv venv -p 3.12 ~/envs/train-rocm
  # amd-torch-device-gfx110x carries the AOTriton (flash / mem-efficient SDPA) kernel images: without it SDPA
  # hits hipErrorInvalidValue. The arch package alone is not enough.
  uv pip install --python ~/envs/train-rocm/bin/python $IDX "torch==2.13.0+rocm10.0.0" "amd-torch-device-$ARCH==2.13.0+rocm10.0.0" \
    "amd-torch-device-gfx110x==2.13.0+rocm10.0.0" "rocm-sdk-device-$ARCH==10.0.0" "transformers==5.22.2" peft accelerate \
    datasets numpy scipy scikit-learn pandas pytest psutil
fi
if [ ! -x ~/envs/vllm-rocm/bin/python ]; then
  uv venv -p 3.12 ~/envs/vllm-rocm
  uv pip install --python ~/envs/vllm-rocm/bin/python $IDX "vllm==0.34.0+rocm100"
fi
for e in train-rocm vllm-rocm; do
  ~/envs/$e/bin/python -c "import torch, transformers; print('$e', torch.__version__, torch.version.hip, transformers.__version__)"
done
