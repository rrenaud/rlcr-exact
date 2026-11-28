"""Vendored from rlcr-reward-conf-weighted-tt-scaling/logprob_spans.py (its commit d555959), so this repo runs
without that checkout beside it. Keep the format identical: cached rollouts were cut and logged with it.

Locate answer/confidence tokens in a sampled completion and pull their top-K log-probs from vLLM's FlatLogprobs.
"""
import re


def bytes_to_unicode():
    """GPT-2 byte-level BPE alphabet (Qwen2 uses the same), inverted below to map tokens back to raw bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


def make_token_bytes(tok):
    """token id -> the raw bytes it contributes to the decoded text (special tokens contribute none)."""
    byte = {v: k for k, v in bytes_to_unicode().items()}
    special = set(tok.all_special_ids)
    return lambda t: b"" if t in special else bytes(byte[c] for c in tok.convert_ids_to_tokens(t))


def span_topk(text, ids, flat, tag, k, token_bytes):
    """Top-k log-probs at every token overlapping the last <tag>...</tag> content (None if there is none).

    A token can straddle the span edge (e.g. '>Z' joins the tag's '>' and the answer's 'Z'); `edge` flags those.
    """
    m = list(re.finditer(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL))
    if not m or not ids:
        return None
    s, e = len(text[:m[-1].start(1)].encode()), len(text[:m[-1].end(1)].encode())
    out = dict(positions=[], token_ids=[], edge=[], sampled_logprob=[], sampled_rank=[], top_ids=[], top_logprobs=[])
    pos = 0
    for p, t in enumerate(ids):
        b0, pos = pos, pos + len(token_bytes(t))
        if pos <= s or b0 >= e or b0 == pos:
            continue
        lo, hi = flat.start_indices[p], flat.end_indices[p]
        tids, lps, rks = flat.token_ids[lo:hi], flat.logprobs[lo:hi], flat.ranks[lo:hi]
        # vLLM puts the sampled token in slot 0 and the top-k after it, so a sampled top-k token appears twice.
        assert tids[0] == t, "slot 0 should hold the sampled token"
        j = 0
        top = sorted((r, ti, lp) for ti, lp, r in zip(tids[1:], lps[1:], rks[1:]) if r is not None and r <= k)
        out["positions"].append(p); out["token_ids"].append(t); out["edge"].append(b0 < s or pos > e)
        out["sampled_logprob"].append(round(lps[j], 5)); out["sampled_rank"].append(rks[j])
        out["top_ids"].append([ti for _, ti, _ in top]); out["top_logprobs"].append([round(lp, 5) for _, _, lp in top])
    return out


def sampled_logprobs(ids, flat):
    """Log-prob of each sampled token."""
    out = []
    for p, t in enumerate(ids):
        lo = flat.start_indices[p]
        assert flat.token_ids[lo] == t, "slot 0 should hold the sampled token"
        out.append(round(flat.logprobs[lo], 5))
    return out


def cut_point(text, ids, mode, token_bytes):
    """Tokens to keep so a policy can rewrite the rest: through the last </answer> (mode 'answer') or through the
    <confidence> tag opening the final <confidence>...</confidence> (mode 'confidence'). None if the tag is absent.

    A token straddling the cut is dropped, so the policy regenerates it.
    """
    if mode == "confidence":
        m = list(re.finditer(r"<confidence>(.*?)</confidence>", text, re.DOTALL))
        end = m[-1].start(1) if m else None
    else:
        m = list(re.finditer(r"</answer>", text))
        end = m[-1].end() if m else None
    if end is None:
        return None
    target, pos = len(text[:end].encode()), 0
    for p, t in enumerate(ids):
        pos += len(token_bytes(t))
        if pos > target:
            return p
    return len(ids)
