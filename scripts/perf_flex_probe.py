"""FlexAttention vs SDPA (dense float mask, as trie_score passes it) on a Stage B packed layout at Qwen2.5-7B
attention shapes (28 q heads, 4 kv heads, d 128, bf16): [shared prompt][suffix_b][trie_b] x 8 rows.
Reports fwd+bwd ms per layer call and max/mean |diff| of out, dq, dk, dv vs an fp32 math reference.
Writes $GPUQ_RUN_DIR/perf_flex_probe.jsonl."""
import json, os, random, time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

OUT = os.path.join(os.environ.get("GPUQ_RUN_DIR", "."), "perf_flex_probe.jsonl")
dev = "cuda"
random.seed(0); torch.manual_seed(0)


def layout(shared, suffixes, n_trie):
    """The allowed[q, k] matrix of trie_score.packed_candidate_logps (default layout), with a random tree for the trie."""
    parents = [-1] + [random.randrange(-1, i) for i in range(n_trie - 1)]
    anc = torch.zeros(n_trie, n_trie, dtype=torch.bool)
    for i in range(n_trie):
        j = i
        while j >= 0:
            anc[i, j] = True; j = parents[j]
    total = shared + sum(suffixes) + n_trie * len(suffixes)
    allowed = torch.zeros(total, total, dtype=torch.bool)
    allowed[:shared, :shared] = torch.tril(torch.ones(shared, shared, dtype=torch.bool))
    pos = shared
    for ls in suffixes:
        s0, e0, t0 = pos, pos + ls, pos + ls
        allowed[s0:e0, :shared] = True
        allowed[s0:e0, s0:e0] = torch.tril(torch.ones(ls, ls, dtype=torch.bool))
        if n_trie:
            allowed[t0:t0 + n_trie, :shared] = True
            allowed[t0:t0 + n_trie, s0:e0] = True
            allowed[t0:t0 + n_trie, t0:t0 + n_trie] = anc
        pos = t0 + n_trie
    return allowed


def timeit(fn, reps=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1000


def emit(rec):
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


flex = torch.compile(flex_attention, dynamic=False)
cases = [("stageB", 2500, [random.randint(120, 260) for _ in range(8)], 0),       # ref / answer forward (no trie)
         ("stageB_trie", 2500, [random.randint(120, 260) for _ in range(8)], 24),  # confidence trie rows
         ("long", 3800, [random.randint(150, 400) for _ in range(8)], 24)]
for name, shared, suffixes, n_trie in cases:
    allowed = layout(shared, suffixes, n_trie).to(dev)
    L = allowed.shape[0]
    q = torch.randn(1, 28, L, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 4, L, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 4, L, 128, device=dev, dtype=torch.bfloat16)
    g = torch.randn_like(q)
    fmask = torch.zeros(L, L, device=dev, dtype=torch.bfloat16).masked_fill_(~allowed, torch.finfo(torch.bfloat16).min)

    def run(fn, dtype=torch.bfloat16):
        qq, kk, vv = (t.detach().to(dtype).requires_grad_() for t in (q, k, v))
        o = fn(qq, kk, vv)
        o.backward(g.to(dtype))
        return o.detach().float(), qq.grad.float(), kk.grad.float(), vv.grad.float()

    def sdpa(qq, kk, vv, mask=fmask):  # as HF's sdpa path: kv repeated to 28 heads
        kk, vv = kk.repeat_interleave(7, 1), vv.repeat_interleave(7, 1)
        return F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask.to(qq.dtype)[None, None])

    with sdpa_kernel([SDPBackend.MATH]):
        ref = run(sdpa, torch.float32)
    t = time.time()
    bm = create_block_mask(lambda b, h, qi, ki: allowed[qi, ki], 1, 1, L, L, device=dev)
    torch.cuda.synchronize(); bm_ms = (time.time() - t) * 1000
    blocks_dense = ((L + 127) // 128) ** 2
    density = allowed.float().mean().item()
    variants = {
        "sdpa_default": lambda qq, kk, vv: sdpa(qq, kk, vv),
        "sdpa_efficient": lambda qq, kk, vv: sdpa(qq, kk, vv),
        "flex": lambda qq, kk, vv: flex(qq, kk, vv, block_mask=bm, enable_gqa=True),
    }
    for vname, fn in variants.items():
        rec = dict(case=name, L=L, density=round(density, 3), variant=vname)
        try:
            ctx = sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]) if vname == "sdpa_efficient" else torch.autocast("cuda", enabled=False)
            with ctx:
                out = run(fn)
                rec["ms"] = round(timeit(lambda: run(fn)), 2)
            for tag, a, b in zip(("out", "dq", "dk", "dv"), out, ref):
                rec[f"max_{tag}"] = round((a - b).abs().max().item(), 5)
                rec[f"rel_{tag}"] = round(((a - b).norm() / b.norm()).item(), 6)
            if vname == "flex":
                rec.update(block_mask_ms=round(bm_ms, 1), sparsity=round(bm.sparsity(), 1))
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
        emit(rec)
