"""Do Qwen2.5-7B's training GEMMs get faster on ROCm with TunableOp, or with the hipBLAS library instead of
hipBLASLt? Base weights are frozen, so per linear: forward X @ W^T and input-grad G @ W (no weight grad).
For each M: default time; then tune that shape with TunableOp and time the tuned pick; then time M + 37 (a
shape not in the tuning file, as a packed sequence of another length would be) with tuning off.
Writes $GPUQ_RUN_DIR/perf_gemm_probe.jsonl and the TunableOp results file next to it."""
import json, os, time

import torch

RUN = os.environ.get("GPUQ_RUN_DIR", ".")
OUT = os.path.join(RUN, "perf_gemm_probe.jsonl")
dev, dt = "cuda", torch.bfloat16
LINEARS = {"qkv": (3584, 4608), "o": (3584, 3584), "gate_up": (3584, 37888), "down": (18944, 3584), "lm_head": (3584, 152064)}
torch.manual_seed(0)
W = {n: torch.randn(N, K, device=dev, dtype=dt) / K ** 0.5 for n, (K, N) in LINEARS.items()}


def bench(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000


def ops(M):
    for n, (K, N) in LINEARS.items():
        m = min(M, 1536) if n == "lm_head" else M  # the head runs on completion positions only
        x = torch.randn(m, K, device=dev, dtype=dt); g = torch.randn(m, N, device=dev, dtype=dt)
        yield n, "fwd", m, (lambda x=x, w=W[n]: x @ w.T)
        yield n, "dgrad", m, (lambda g=g, w=W[n]: g @ w)


def emit(rec):
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


tun = torch.cuda.tunable
tun.set_filename(os.path.join(RUN, "tunableop_results%d.csv"))
tun.set_max_tuning_duration(100); tun.set_max_tuning_iterations(30)
tot = {}
for M in (2048, 4096):
    for name, kind, m, fn in ops(M):
        rec = dict(M=m, linear=name, op=kind, tflops=None)
        flops = 2 * m * LINEARS[name][0] * LINEARS[name][1]
        torch.backends.cuda.preferred_blas_library("hipblaslt"); rec["hipblaslt_ms"] = round(bench(fn), 3)
        torch.backends.cuda.preferred_blas_library("hipblas"); rec["hipblas_ms"] = round(bench(fn), 3)
        torch.backends.cuda.preferred_blas_library("hipblaslt")
        tun.enable(True); tun.tuning_enable(True)
        t = time.time(); fn(); torch.cuda.synchronize(); rec["tune_s"] = round(time.time() - t, 2)
        tun.tuning_enable(False)
        rec["tuned_ms"] = round(bench(fn), 3)
        tun.enable(False)
        best = min(rec["hipblaslt_ms"], rec["hipblas_ms"], rec["tuned_ms"])
        rec["tflops_default"] = round(flops / rec["hipblaslt_ms"] / 1e9, 1)
        rec["tflops_best"] = round(flops / best / 1e9, 1)
        for k in ("hipblaslt_ms", "hipblas_ms", "tuned_ms"):
            tot[(M, k)] = tot.get((M, k), 0) + rec[k]
        emit(rec)
    # an untuned neighbouring shape with TunableOp on (tuning off): does it fall back to the default cost?
    for name, kind, m, fn in ops(M + 37):
        tun.enable(True); tun.tuning_enable(False)
        emit(dict(M=m, linear=name, op=kind, untuned_neighbour_ms=round(bench(fn), 3)))
        tun.enable(False)
getattr(tun, "write_file", lambda: None)()  # 2.13 writes the results file at exit
emit({"totals_ms": {f"{M}:{k}": round(v, 2) for (M, k), v in tot.items()}})
