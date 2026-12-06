#!/bin/bash
# gpuq payload: ROCm (Beast W7900) smoke. 1) device + bf16 matmul, 2) the CPU test suite with torch's default
# device set to the GPU, 3) smoke_rocm_7b.py on the real math checkpoint.
export HF_HOME=/home/rrenaud/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONPATH=src
PY=/home/rrenaud/envs/pytorch/bin/python
cd "$(dirname "$0")/.."
timeout 300 $PY - <<'P' || echo "FAILED matmul"
import torch, time
print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30)
for dt in (torch.bfloat16, torch.float32):
    a = torch.randn(8192, 8192, device="cuda", dtype=dt); b = torch.randn_like(a)
    for _ in range(3): a @ b
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20): a @ b
    torch.cuda.synchronize(); print(dt, "TFLOPS", round(20 * 2 * 8192**3 / (time.time() - t) / 1e12, 1))
P
timeout 900 $PY - <<'P' || echo "FAILED gpu pytest"
import sys, torch, pytest
torch.set_default_device("cuda")
sys.exit(pytest.main(["-q", "tests/", "--deselect", "tests/test_grading.py::test_normalize_matches_rlcr", "-p", "no:cacheprovider"]))
P
[ "$1" = quick ] || timeout 1800 $PY scripts/smoke_rocm_7b.py || echo "FAILED 7b"
