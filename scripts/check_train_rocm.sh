#!/bin/bash
# gpuq payload: sanity-check a ROCm training env (default ~/envs/train-rocm, torch 2.13+rocm10) with and without the
# experimental AOTriton SDPA kernels. usage: check_train_rocm.sh [PYTHON]
PY=${1:-/home/rrenaud/envs/train-rocm/bin/python}
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=src
cd "$(dirname "$0")/.."
$PY -c "import torch, transformers, peft; print(torch.__version__, torch.version.hip, transformers.__version__, peft.__version__)"
for exp in 0 1; do
  echo "=== GPU test suite, experimental=$exp"
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=$exp timeout 900 $PY - <<'P' || echo "FAILED gpu pytest exp=$exp"
import sys, torch, pytest
torch.set_default_device("cuda")
sys.exit(pytest.main(["-q", "tests/", "--deselect", "tests/test_grading.py::test_normalize_matches_rlcr", "-p", "no:cacheprovider"]))
P
done
echo "=== sdpa speed"
for exp in 0 1; do TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=$exp timeout 600 $PY scripts/sdpa_probe.py || echo "FAILED sdpa_probe exp=$exp"; done
echo "=== sdpa grad error"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 timeout 600 $PY scripts/sdpa_grad_probe.py || echo "FAILED sdpa_grad_probe"
echo "=== paired 7B check"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 timeout 2400 $PY scripts/check_flash_rocm.py || echo "FAILED check_flash_rocm"
echo "=== 7B smoke, experimental"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 timeout 1800 $PY scripts/smoke_rocm_7b.py || echo "FAILED smoke_rocm_7b"
