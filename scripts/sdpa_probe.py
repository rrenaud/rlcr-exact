"""SDPA kernels on ROCm at Qwen2.5-7B attention shapes (28 q heads, 4 kv heads, d=128, bf16): forward+backward time,
peak memory and max |diff| vs the math kernel, for a causal mask and for a dense float mask like trie_score's
(causal here, but passed as a tensor). Run with and without TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.
Writes $GPUQ_RUN_DIR/sdpa_probe.jsonl."""
import json, os, time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "sdpa_probe.jsonl")
EXP = os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
KERNELS = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION}
torch.manual_seed(0)
for L in (512, 2048, 4096):
    q = torch.randn(1, 28, L, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 28, L, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # kv already repeated (as HF does)
    v = torch.randn_like(k, requires_grad=True)
    g = torch.randn_like(q)
    fmask = torch.full((L, L), float("-inf"), device="cuda", dtype=torch.bfloat16).triu(1)[None, None]
    ref = {}
    for mname, kw in (("causal", dict(is_causal=True)), ("floatmask", dict(attn_mask=fmask))):
        for kname, kern in KERNELS.items():
            rec = dict(experimental=EXP, L=L, mask=mname, kernel=kname)
            try:
                with sdpa_kernel([kern]):
                    for _ in range(2):
                        q.grad = k.grad = v.grad = None
                        o = F.scaled_dot_product_attention(q, k, v, **kw); o.backward(g)
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                    t = time.time()
                    for _ in range(5):
                        q.grad = k.grad = v.grad = None
                        o = F.scaled_dot_product_attention(q, k, v, **kw); o.backward(g)
                    torch.cuda.synchronize()
                rec.update(ms=round((time.time() - t) / 5 * 1000, 2), peak_mb=round((torch.cuda.max_memory_allocated() - base) / 2**20, 1))
                out = (o.detach().float(), q.grad.float())
                if kname == "math":
                    ref[mname] = out
                else:
                    rec.update(max_diff_out=(out[0] - ref[mname][0]).abs().max().item(), max_diff_dq=(out[1] - ref[mname][1]).abs().max().item())
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
            print(json.dumps(rec), flush=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
