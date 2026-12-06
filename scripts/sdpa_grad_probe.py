"""Relative error of SDPA forward and backward on ROCm vs an fp32 math reference, per kernel and mask, at
Qwen-7B head shapes with realistic-scale inputs. Which experimental path (flash causal / efficient causal /
efficient float mask) is inaccurate? Run with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.
Writes $GPUQ_RUN_DIR/sdpa_grad_probe.jsonl."""
import json, os

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "sdpa_grad_probe.jsonl")
K = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION}


def rel(a, b):
    return ((a.float() - b).norm() / b.norm()).item()


for L in (256, 1024, 4096):
    for H, D in ((28, 128), (4, 64)):
        torch.manual_seed(0)
        q32, k32, v32 = (torch.randn(1, H, L, D, device="cuda") for _ in range(3))
        g32 = torch.randn(1, H, L, D, device="cuda")
        fmask32 = torch.full((L, L), float("-inf"), device="cuda").triu(1)[None, None]
        for mname in ("causal", "floatmask", "floatmask_padded"):
            def call(q, k, v, dt):
                if mname == "causal":
                    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
                m = fmask32.to(dt)
                if mname == "floatmask_padded":  # trie-like: some rows see only a prefix + few extra columns
                    m = m.clone(); m[..., L // 2:, L // 4: L // 2] = float("-inf")
                return F.scaled_dot_product_attention(q, k, v, attn_mask=m)
            leaves = [t.clone().requires_grad_() for t in (q32, k32, v32)]
            with sdpa_kernel([SDPBackend.MATH]):
                o = call(*leaves, torch.float32); o.backward(g32)
            ref = [o.detach()] + [t.grad for t in leaves]
            for kname, kern in K.items():
                rec = dict(L=L, H=H, D=D, mask=mname, kernel=kname, exp=os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0"))
                try:
                    leaves = [t.to(torch.bfloat16).requires_grad_() for t in (q32, k32, v32)]
                    with sdpa_kernel([kern]):
                        o = call(*leaves, torch.bfloat16); o.backward(g32.to(torch.bfloat16))
                    got = [o.detach()] + [t.grad for t in leaves]
                    rec.update({f"rel_{n}": round(rel(a, b), 5) for n, a, b in zip(("out", "dq", "dk", "dv"), got, ref)})
                except Exception as e:
                    rec["error"] = str(e).splitlines()[0][:120]
                print(json.dumps(rec), flush=True)
                with open(OUT, "a") as f:
                    f.write(json.dumps(rec) + "\n")
