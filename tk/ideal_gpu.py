"""GPU implementation of the tailored expected-reward call (docs/tinker_interface.md, CPU reference semantics in
tk/ideal_interface.py), benchmarked at the rlcr11-on-Tinker step shape against per-sequence layouts.

Packed tree, flex attention. Each group (one prompt, its k rollouts, a candidate trie at each well-formed rollout's
cut) is laid out in depth-first preorder. Then node j is an ancestor-or-self of node i iff j <= i < end[j], where end[j]
is one past the last node of j's subtree, so tree attention is a two-comparison mask_mod and flex skips every block
of a branch that another branch can't see. Position (RoPE) = depth. One forward with the LoRA adapter, one without
(the KL reference: the base weights already in memory); logits are computed only at rows that predict a scored token
(completion tokens and trie nodes), never at prompt rows.

Loss (per step, n = rollouts in the step; A stop-gradient):
    L = -(1/n) sum_i [ A_i log p(completion_i) + sum_c q_i(c) R(c, y_i) ] + (W/n) sum_i sum_{t in completion_i} KL(pi || ref)_t
q_i(c) = product of the candidate's trie-edge probabilities, r_i = sum_c q R, A_i = r_i - group mean.

Compared layouts (same model, same loss; bf16 weights, LoRA rank 4 trained):
  packed     : the call above.                                                          exact
  tinker     : one datum per rollout (prompt + completion + one sampled candidate path), q from a no-grad pre-pass
               (prefix KV cache, 11 candidates batched), reference forward per datum.  head exact, tails sampled
  all-paths  : rollout datums + every candidate as its own datum (11 x the prefix), q pre-pass as in tinker.  exact

usage: ideal_gpu.py check            (fp32 gradient check, packed vs all-paths, small model; runs on CPU or GPU)
       ideal_gpu.py bench [--groups 16] [--steps 3] [--d 1024 --layers 12 --vocab 32768] [--json OUT]
"""
import argparse, json, math, os, random, sys, time
import torch, torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

# rlcr11 candidate token structure (symbolic ids at the top of the vocabulary): `0 . d` / `1 . 0` + 6 tail tokens
def candidate_seqs(V, tail=6):
    ZERO, ONE, DOT = V - 1, V - 2, V - 3
    DIG = [V - 4 - d for d in range(10)]
    TAIL = [V - 14 - t for t in range(tail)]              # `<` `/` `confidence` `>` end_message end_sampling
    seqs = [[ZERO, DOT, DIG[d]] + TAIL for d in range(10)] + [[ONE, DOT, DIG[0]] + TAIL]
    return seqs, torch.linspace(0, 1, 11)


class Trie:
    """Candidate trie in preorder: tok, parent (-1 = the cut), depth (1-based), subtree end, and each candidate's
    node path."""

    def __init__(self, seqs):
        kids, toks = {(): {}}, {}
        for s in seqs:
            for d in range(len(s)):
                kids.setdefault(tuple(s[: d + 1]), {}); kids[tuple(s[:d])][s[d]] = tuple(s[: d + 1])
        self.tok, self.parent, self.depth, self.end, idx = [], [], [], [], {}

        def visit(key, parent):
            i = len(self.tok); idx[key] = i
            self.tok.append(key[-1]); self.parent.append(parent); self.depth.append(len(key)); self.end.append(None)
            for k in kids[key].values():
                visit(k, i)
            self.end[i] = len(self.tok)
        for k in kids[()].values():
            visit(k, -1)
        self.paths = torch.tensor([[idx[tuple(s[: d + 1])] for d in range(len(s))] for s in seqs])
        self.n = len(self.tok)


class LoRALinear(torch.nn.Module):
    def __init__(self, i, o, r, g, dtype):
        super().__init__()
        self.w = torch.nn.Parameter((torch.randn(o, i, generator=g) / math.sqrt(i)).to(dtype), requires_grad=False)
        self.a = torch.nn.Parameter((torch.randn(r, i, generator=g) / math.sqrt(i)).to(dtype))
        self.b = torch.nn.Parameter((torch.randn(o, r, generator=g) * 0.02).to(dtype))  # nonzero: a drifted adapter

    def forward(self, x, adapter=True):
        y = x @ self.w.T
        return y + (x @ self.a.T) @ self.b.T if adapter else y


class LM(torch.nn.Module):
    """Llama-shaped LM (RMSNorm, RoPE at given positions, SwiGLU), LoRA on every linear; attention is a callable so
    the packed tree (flex) and per-sequence batches (SDPA) share weights and code."""

    def __init__(self, V, D, L, H, r=4, seed=0, dtype=torch.bfloat16, maxpos=8192):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.V, self.D, self.H = V, D, H
        self.emb = torch.nn.Parameter((torch.randn(V, D, generator=g) * 0.5).to(dtype), requires_grad=False)
        self.out = torch.nn.Parameter((torch.randn(V, D, generator=g) / math.sqrt(D)).to(dtype), requires_grad=False)
        F_ = (8 * D // 3 + 127) // 128 * 128
        self.layers = torch.nn.ModuleList([torch.nn.ModuleDict(dict(
            qkv=LoRALinear(D, 3 * D, r, g, dtype), o=LoRALinear(D, D, r, g, dtype),
            up=LoRALinear(D, 2 * F_, r, g, dtype), down=LoRALinear(F_, D, r, g, dtype))) for _ in range(L)])
        hd = D // H
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.arange(maxpos).float()[:, None] * inv[None]
        self.register_buffer("cos", ang.cos().to(dtype), persistent=False)
        self.register_buffer("sin", ang.sin().to(dtype), persistent=False)
        self.register_buffer("bias", torch.zeros(V, dtype=dtype), persistent=False)  # check(): makes q non-negligible

    def rope(self, x, pos):  # x [B, H, N, hd], pos [B, N]
        c, s = self.cos[pos][:, None], self.sin[pos][:, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)

    def forward(self, ids, pos, attn, adapter=True, past=None, keep_kv=False):
        """ids, pos [B, N]; attn(q, k, v) -> [B, H, N, hd]; past: per-layer (k, v) prepended (prefix KV cache)."""
        B, N = ids.shape
        x, kv = self.emb[ids], []
        for li, l in enumerate(self.layers):
            h = F.rms_norm(x, (self.D,))
            q, k, v = l["qkv"](h, adapter).view(B, N, 3, self.H, -1).permute(2, 0, 3, 1, 4)
            q, k = self.rope(q, pos), self.rope(k, pos)
            if keep_kv:
                kv.append((k, v))
            if past is not None:
                pk, pv = past[li]
                k, v = torch.cat([pk.expand(B, -1, -1, -1), k], 2), torch.cat([pv.expand(B, -1, -1, -1), v], 2)
            x = x + l["o"](attn(q, k, v).transpose(1, 2).reshape(B, N, self.D), adapter)
            u, gt = l["up"](F.rms_norm(x, (self.D,)), adapter).chunk(2, -1)
            x = x + l["down"](F.silu(gt) * u, adapter)
        x = F.rms_norm(x, (self.D,))
        return (x, kv) if keep_kv else x

    def logprobs(self, h):  # fp32 log-softmax over the vocabulary at the given hidden rows
        return (h @ self.out.T + self.bias).to(torch.promote_types(h.dtype, torch.float32)).log_softmax(-1)


def reward_table(values, y):  # RLCR: 0.5 format + 0.5 correct + 0.5 Brier
    return 0.5 * (1 + y[:, None] + 1 - (y[:, None] - values[None]) ** 2)


# ------------------------------------------------------------------------------------------------ problem
def make_step(G, k, P, comp_mean, V, seed, good_rate=127 / 128, comp_lo=None, comp_hi=None, plain=None):
    plain = plain or V - 32                                  # ordinary tokens: below the candidate ids
    rng = random.Random(seed)
    lo, hi = comp_lo or int(comp_mean * 0.4), comp_hi or int(comp_mean * 1.6)
    groups = []
    for _ in range(G):
        rows = [dict(comp=[rng.randrange(plain) for _ in range(rng.randint(lo, hi))], good=rng.random() < good_rate,
                     y=float(rng.random() < 0.55)) for _ in range(k)]
        groups.append(dict(prompt=[rng.randrange(plain) for _ in range(P)], rows=rows))
    return groups


# ------------------------------------------------------------------------------------------------ packed tree
_flex = None


def flex(q, k, v, block_mask):
    global _flex
    if _flex is None:
        # one compiled kernel per padded length; past dynamo's default limit of 8 flex silently falls back to the
        # unfused path that materializes N x N scores (an OOM at N ~ 10k)
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 256
        # compiled (fused, block-sparse) on GPU; the float64 check runs the reference eager path
        _flex = torch.compile(flex_attention, dynamic=False) if q.is_cuda and q.dtype != torch.float64 else flex_attention
    return _flex(q, k, v, block_mask=block_mask)


def pack_group(grp, trie, dev, pad_to=2048):
    """Preorder layout of one group: ids, pos, end (subtree end), and index tensors for the loss."""
    P = len(grp["prompt"])
    ids, pos = list(grp["prompt"]), list(range(P))
    end = [None] * P
    ans_pred, ans_tok, ans_row, trie_base, good = [], [], [], [], []
    tt, tp, td, te = trie.tok, trie.parent, trie.depth, trie.end
    for i, r in enumerate(grp["rows"]):
        start = len(ids); C = len(r["comp"])
        ids += r["comp"]; pos += range(P, P + C)
        ans_pred += [P - 1] + list(range(start, start + C - 1)); ans_tok += r["comp"]; ans_row += [i] * C
        cut = start + C - 1                                   # the node the trie hangs from
        if r["good"]:
            b = len(ids); trie_base.append((i, b, cut)); good.append(i)
            ids += tt; pos += [P + C - 1 + d for d in td]
        blk_end = len(ids)
        end += [blk_end] * C                                  # completion tokens see their own branch only
        if r["good"]:
            end += [b + e for e in te]
    end = [len(ids) if e is None else e for e in end]        # prompt: visible to the whole group
    n_real = len(ids); N = (n_real + pad_to - 1) // pad_to * pad_to
    ids += [0] * (N - n_real); pos += [0] * (N - n_real); end += list(range(n_real + 1, N + 1))
    # trie targets: node's token predicted from its parent (trie root's parent = the cut)
    t_pred, t_tok = [], []
    for i, b, cut in trie_base:
        t_pred += [cut if p < 0 else b + p for p in tp]; t_tok += tt
    T = lambda x, dt=torch.long: torch.tensor(x, dtype=dt, device=dev)
    return dict(ids=T(ids)[None], pos=T(pos)[None], end=T(end), N=N, n_real=n_real,
                ans_pred=T(ans_pred), ans_tok=T(ans_tok), ans_row=T(ans_row), t_pred=T(t_pred), t_tok=T(t_tok),
                good=T(good), y=T([r["y"] for r in grp["rows"]], torch.float32), k=len(grp["rows"]))


def packed_group_loss(model, pk, trie, values, n_total, W):
    end = pk["end"]
    mask_mod = lambda b, h, q, kv: (kv <= q) & (q < end[kv])
    bm = create_block_mask(mask_mod, None, None, pk["N"], pk["N"], device=end.device)
    attn = lambda q, k, v: flex(q, k, v, bm)
    h = model(pk["ids"], pk["pos"], attn)[0]
    with torch.no_grad():
        h_ref = model(pk["ids"], pk["pos"], attn, adapter=False)[0]
    k = pk["k"]
    # expected reward from the trie: logq [good, 11]
    r = torch.zeros(k, device=h.device, dtype=torch.promote_types(h.dtype, torch.float32))
    if len(pk["good"]):
        lt = model.logprobs(h[pk["t_pred"]]).gather(1, pk["t_tok"][:, None])[:, 0].view(len(pk["good"]), trie.n)
        logq = lt[:, trie.paths.to(h.device)].sum(-1)
        rg = (logq.exp() * reward_table(values.to(h.device), pk["y"][pk["good"]])).sum(-1)
        r = r.index_put((pk["good"],), rg)
    A = (r - r.mean()).detach()
    la = model.logprobs(h[pk["ans_pred"]])
    with torch.no_grad():
        lr_ = model.logprobs(h_ref[pk["ans_pred"]])
    ans = la.gather(1, pk["ans_tok"][:, None])[:, 0]
    kl = (la.exp() * (la - lr_)).sum(-1)
    loss = -(A[pk["ans_row"]] * ans).sum() / n_total - r.sum() / n_total + W * kl.sum() / n_total
    return loss, r.detach()


def run_packed(model, groups, trie, values, W, dev):
    n_total = sum(len(g["rows"]) for g in groups); rs = []
    for grp in groups:
        loss, r = packed_group_loss(model, pack_group(grp, trie, dev), trie, values, n_total, W)
        loss.backward(); rs.append(r)
    return torch.cat(rs)


# ------------------------------------------------------------------------------------------------ per-sequence
def sdpa_causal(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def pad_batch(seqs, dev):
    N = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), N, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, device=dev)
    return ids, torch.arange(N, device=dev).expand(len(seqs), N)


@torch.no_grad()
def q_prepass(model, prefix, seqs, dev):
    """log q of every candidate after one prefix: prefix forward once (KV kept), candidates batched on top of it."""
    ids = torch.tensor(prefix, device=dev)[None]
    _, kv = model(ids, torch.arange(len(prefix), device=dev)[None], sdpa_causal, keep_kv=True)
    hp = model(ids[:, -1:], torch.tensor([[len(prefix) - 1]], device=dev), lambda q, k, v: F.scaled_dot_product_attention(
        q, k, v), past=[(a[:, :, :-1], b[:, :, :-1]) for a, b in kv])  # last prefix row: predicts candidate token 0
    c = torch.tensor(seqs, device=dev); C, Lc = c.shape
    m = torch.ones(Lc, len(prefix) + Lc, dtype=torch.bool, device=dev); m[:, len(prefix):] = torch.ones(Lc, Lc, device=dev).tril().bool()
    hc = model(c, (len(prefix) + torch.arange(Lc, device=dev)).expand(C, Lc),
               lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=m), past=kv)
    first = model.logprobs(hp[0, -1:]).expand(C, -1).gather(1, c[:, :1])[:, 0]
    rest = model.logprobs(hc[:, :-1].reshape(-1, model.D)).gather(1, c[:, 1:].reshape(-1, 1)).view(C, Lc - 1).sum(-1)
    return first + rest


def run_perseq(model, groups, seqs, values, W, dev, all_paths, micro=4):
    """Per-sequence layouts. all_paths=False: Tinker as run (one sampled path per datum, head exact via the 2D-target
    identity: gradient sum_c qR grad log q(c) estimated on the path's tail); True: every candidate as its own datum."""
    n_total = sum(len(g["rows"]) for g in groups); vals = values.to(dev); rs = []
    cand = torch.tensor(seqs, device=dev)
    for grp in groups:
        P = len(grp["prompt"]); rows = grp["rows"]
        y = torch.tensor([r["y"] for r in rows], device=dev)
        r = torch.zeros(len(rows), device=dev, dtype=torch.promote_types(model.emb.dtype, torch.float32)); qR = {}
        for i, row in enumerate(rows):                                    # q pre-pass (the sampler's job on Tinker)
            if row["good"]:
                lq = q_prepass(model, grp["prompt"] + row["comp"], seqs, dev)
                qR[i] = lq.exp() * reward_table(vals, y[i:i + 1])[0]; r[i] = qR[i].sum()
        A = r - r.mean(); rs.append(r)
        datums = []                                                       # (tokens, weights on predicted tokens)
        for i, row in enumerate(rows):
            full = grp["prompt"] + row["comp"]; C = len(row["comp"])
            if row["good"] and not all_paths:                             # sampled path, weights qR / q(path) on it
                j = torch.multinomial(qR[i] / qR[i].sum(), 1).item()
                w = torch.zeros(len(full) + len(seqs[j]) - 1, device=dev)
                w[P - 1:P - 1 + C] = A[i]; w[P - 1 + C:] = r[i]           # unbiased: E_j[r grad log q(j)] = sum qR grad log q
                datums.append((full + seqs[j], w, P, C))
            else:
                w = torch.zeros(len(full) - 1, device=dev); w[P - 1:] = A[i]
                datums.append((full, w, P, C))
            if row["good"] and all_paths:
                for j, s in enumerate(seqs):
                    w = torch.zeros(len(full) + len(s) - 1, device=dev); w[P - 1 + C:] = qR[i][j]
                    datums.append((full + s, w, P, -1))                   # -1: no KL on candidate datums
        for b in range(0, len(datums), micro):
            chunk = datums[b:b + micro]
            ids, pos = pad_batch([d[0] for d in chunk], dev)
            h = model(ids, pos, sdpa_causal)
            with torch.no_grad():
                kl_rows = [d for d in chunk if d[3] > 0]
                h_ref = model(ids, pos, sdpa_causal, adapter=False) if kl_rows else None
            loss = 0.0
            for bi, (toks, w, P_, C) in enumerate(chunk):
                n = len(toks) - 1; first = P_ - 1                         # only rows with weight or KL need logits
                lp = model.logprobs(h[bi, first:n])
                tgt = torch.tensor(toks[first + 1:], device=dev)
                loss = loss - (w[first:] * lp.gather(1, tgt[:, None])[:, 0]).sum() / n_total
                if C > 0:
                    lr_ = model.logprobs(h_ref[bi, first:first + C])
                    la = lp[:C]
                    loss = loss + W * (la.exp() * (la - lr_)).sum() / n_total
            loss.backward()
    return torch.cat(rs)


# ------------------------------------------------------------------------------------------------ check / bench
def lora_grads(model):
    return torch.cat([p.grad.double().flatten() for p in model.parameters() if p.requires_grad])


def check(dev):
    """float64: packed tree (flex) == all-paths per-sequence, the gradient of the same exact loss. Short candidate tails
    and a logit bias toward candidate tokens keep q away from 0 so the reward terms carry real gradient."""
    torch.manual_seed(0)
    V, tail = 24, 1
    model = LM(V, D=64, L=2, H=4, dtype=torch.float64, seed=1).to(dev)
    model.bias[V - 14 - tail + 1:] = 2.5
    seqs, values = candidate_seqs(V, tail); trie = Trie(seqs)
    assert trie.n == 2 + 10 + 10 * tail + 3 + tail and Trie(candidate_seqs(256)[0]).n == 81
    groups = make_step(G=2, k=4, P=30, comp_mean=12, V=V, seed=3, good_rate=0.75, plain=V - 14 - tail)
    flipped = [dict(g, rows=[dict(r, y=1 - r["y"]) for r in g["rows"]]) for g in groups]
    for W in (0.0, 0.05):
        model.zero_grad(); r1 = run_packed(model, groups, trie, values, W, dev); g1 = lora_grads(model)
        model.zero_grad(); r2 = run_perseq(model, groups, seqs, values, W, dev, all_paths=True); g2 = lora_grads(model)
        err = ((g1 - g2).norm() / g2.norm()).item()
        model.zero_grad(); run_packed(model, flipped, trie, values, W, dev); shift = ((lora_grads(model) - g1).norm() / g1.norm()).item()
        print(f"W={W}: packed vs all-paths rel grad diff {err:.2e}; r max diff {(r1 - r2).abs().max().item():.2e}; "
              f"mean r of good rows {r1[r1 > 0].mean().item():.2e}; flipping labels moves grad by {shift:.2f}")
        assert err < 1e-6 and (W > 0 or shift > 0.05), (err, shift)
    print("check ok")


def bench(a, dev):
    seqs, values = candidate_seqs(a.vocab); trie = Trie(seqs)
    model = LM(a.vocab, a.d, a.layers, a.heads, seed=1).to(dev)
    groups_all = [make_step(a.groups, a.k, a.prompt, a.comp, a.vocab, seed=100 + s) for s in range(a.steps + 1)]
    res = {}
    for name in a.methods.split(","):
        fn = {"packed": lambda g: run_packed(model, g, trie, values, a.W, dev),
              "tinker": lambda g: run_perseq(model, g, seqs, values, a.W, dev, all_paths=False, micro=a.micro),
              "all-paths": lambda g: run_perseq(model, g, seqs, values, a.W, dev, all_paths=True, micro=a.micro)}[name]
        ts = []
        torch.cuda.reset_peak_memory_stats()
        for s, groups in enumerate(groups_all):
            model.zero_grad(set_to_none=True); torch.cuda.synchronize(); t0 = time.time()
            fn(groups); torch.cuda.synchronize(); ts.append(time.time() - t0)
            print(f"{name} step {s}: {ts[-1]:.2f} s", flush=True)
        res[name] = dict(step_s=sum(ts[1:]) / len(ts[1:]), warmup_s=ts[0],
                         peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        print(json.dumps({name: res[name]}), flush=True)
    g = groups_all[1]
    P, n = a.prompt, sum(len(gr["rows"]) for gr in g); C = sum(len(r["comp"]) for gr in g for r in gr["rows"])
    good = sum(r["good"] for gr in g for r in gr["rows"])
    res["tokens"] = dict(packed=a.groups * P + C + good * trie.n, tinker=n * P + C + good * 9,
                         all_paths=n * P + C + good * 11 * (P + C / n + 9), trie_nodes=trie.n)
    res["config"] = vars(a)
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "bench"])
    ap.add_argument("--groups", type=int, default=16); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=1772); ap.add_argument("--comp", type=int, default=774)
    ap.add_argument("--d", type=int, default=1024); ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=16); ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--W", type=float, default=0.0054); ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--methods", default="packed,tinker,all-paths"); ap.add_argument("--json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    check(dev) if a.mode == "check" else bench(a, dev)
    sys.stdout.flush(); os._exit(0)
