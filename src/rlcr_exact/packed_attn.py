"""Split attention for trie_score.packed_candidate_logps' layout, [shared][suffix_b][trie_b]..., in place of one SDPA
call with the dense float mask (which runs the memory-efficient kernel over all L x L scores, ~57% of them masked).

Pieces, each its own SDPA call (gradients reach the shared keys through torch.cat):
- shared: causal over itself (is_causal: flash kernel);
- suffix_b: keys [shared, suffix_b], causal aligned lower-right (causal_lower_right: no dense mask);
- trie_b: keys [shared, suffix_b, trie_b] with the small ancestor mask (float mask, n x (S + len_b + n)).
Same values as the dense call up to bf16 kernel blocking.

Enabled by RLCR_PACKED_ATTN=1 (read at import). packed_candidate_logps then tags its 4D mask tensor with the layout
(`mask._packed_layout`); HF passes a prepared 4D mask through unchanged, and gradient checkpointing's recompute
gets the same tensor object, so the layout travels with it. Any SDPA call without a tagged mask runs as before.
"""
import os

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

ENABLED = os.environ.get("RLCR_PACKED_ATTN", "0") == "1"
_installed = False


def make_layout(shared, spans, n, anc):
    """spans: (suffix start, suffix end, trie start or None); anc: [n, n] bool ancestor matrix (trie node i may
    attend node j) or None."""
    return dict(shared=shared, spans=[tuple(s) for s in spans], n=n, anc=anc)


def packed_attention(query, key, value, layout, scaling):
    """query [1, H, L, d], key/value [1, KV, L, d] -> [1, H, L, d]."""
    rep = query.shape[1] // key.shape[1]
    S, n = layout["shared"], layout["n"]
    kv = lambda k: k.repeat_interleave(rep, dim=1) if rep > 1 else k
    pieces = []  # (query start, output)
    if S:
        pieces.append((0, F.scaled_dot_product_attention(query[:, :, :S], kv(key[:, :, :S]), kv(value[:, :, :S]),
                                                         is_causal=True, scale=scaling)))
    anc_bias = None
    if n:
        anc = layout["anc"].to(query.device)
        anc_bias = torch.zeros(n, n, device=query.device, dtype=query.dtype).masked_fill_(~anc, torch.finfo(query.dtype).min)
    for s0, e0, t0 in layout["spans"]:
        ls = e0 - s0
        k_b = torch.cat([key[:, :, :S], key[:, :, s0:e0]], dim=2)
        v_b = torch.cat([value[:, :, :S], value[:, :, s0:e0]], dim=2)
        pieces.append((s0, F.scaled_dot_product_attention(query[:, :, s0:e0], kv(k_b), kv(v_b),
                                                          attn_mask=causal_lower_right(ls, S + ls), scale=scaling)))
        if t0 is not None and n:
            k_t = torch.cat([k_b, key[:, :, t0:t0 + n]], dim=2)
            v_t = torch.cat([v_b, value[:, :, t0:t0 + n]], dim=2)
            bias = torch.cat([anc_bias.new_zeros(n, S + ls), anc_bias], dim=1)
            pieces.append((t0, F.scaled_dot_product_attention(query[:, :, t0:t0 + n], kv(k_t), kv(v_t),
                                                              attn_mask=bias[None, None], scale=scaling)))
    pieces.sort(key=lambda p: p[0])
    out = torch.cat([p[1] for p in pieces], dim=2)
    assert out.shape[2] == query.shape[2], (out.shape, query.shape)
    return out


def install():
    """Wrap transformers' "sdpa" attention: a mask tagged with _packed_layout takes the split path."""
    global _installed
    if _installed:
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    base = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def sdpa_or_packed(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        layout = getattr(attention_mask, "_packed_layout", None)
        if layout is None:
            return base(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        assert query.shape[0] == 1 and not dropout
        return packed_attention(query, key, value, layout, scaling).transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_or_packed
    _installed = True
