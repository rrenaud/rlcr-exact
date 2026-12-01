"""CPU check: trie scoring equals scoring each candidate as its own full sequence (tiny random Qwen2, fp32)."""
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from rlcr_exact.trie_score import build_trie, candidate_logps


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128, attn_implementation="sdpa")
    return Qwen2ForCausalLM(cfg).eval()


def full_logps(model, prefix, cands):
    out = []
    for c in cands:
        ids = torch.tensor([prefix + c])
        logp = model(input_ids=ids).logits[0].float().log_softmax(-1)
        out.append(sum(logp[len(prefix) - 1 + i, t] for i, t in enumerate(c)))
    return torch.stack(out)


CANDS = [[5, 7, 9, 3, 1], [5, 7, 9, 4, 3, 1], [5, 7, 8, 3, 1], [6, 3, 1], [6, 7, 9, 3, 1], [5, 7, 9, 4, 4, 3, 1]]
PREFIX = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]


def test_matches_full_sequences():
    model = tiny_model()
    with torch.no_grad():
        got = candidate_logps(model, PREFIX, build_trie(CANDS))
        want = full_logps(model, PREFIX, CANDS)
    assert torch.allclose(got, want, atol=1e-4), (got, want)


def test_gradients_match_through_lora():
    model = get_peft_model(tiny_model(), LoraConfig(r=4, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False))
    w = torch.randn(len(CANDS))
    (candidate_logps(model, PREFIX, build_trie(CANDS)) * w).sum().backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad()
    (full_logps(model, PREFIX, CANDS) * w).sum().backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.allclose(got[n], p.grad, atol=1e-5), n


def test_greedy_matches_generate():
    model = tiny_model(seed=3)
    with torch.no_grad():
        out = model.generate(torch.tensor([PREFIX]), max_new_tokens=6, do_sample=False)[0, len(PREFIX):].tolist()
    # The greedy continuation is found among distractors...
    _, k = candidate_logps(model, PREFIX, build_trie(CANDS + [out[:6]]), greedy=True)
    assert k == len(CANDS)
    # ...and when every candidate leaves it at the third token, greedy decoding exits the trie.
    off = (out[2] + 1) % 64
    _, k = candidate_logps(model, PREFIX, build_trie([out[:2] + [off, 1], out[:2] + [off, 2]]), greedy=True)
    assert k is None


def test_packed_matches_per_row():
    from rlcr_exact.trie_score import packed_candidate_logps
    prefixes = [PREFIX + [40, 41], PREFIX + [42], PREFIX + [43, 44, 45], PREFIX + [40, 41]]  # shared prompt, own suffixes
    trie = build_trie(CANDS)
    model = tiny_model(seed=2)
    with torch.no_grad():
        got, picks, states = packed_candidate_logps(model, prefixes, trie, greedy=True, hidden=True)
        for b, p in enumerate(prefixes):
            want, pick, want_states = candidate_logps(model, p, trie, greedy=True, hidden=True)
            assert torch.allclose(got[b], want, atol=1e-4), (b, got[b], want)
            assert picks[b] == pick
            assert torch.allclose(states[b], want_states[: len(p)], atol=1e-4)
        # No common start at all also works (the shared part is empty).
        mixed = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
        assert torch.allclose(packed_candidate_logps(model, mixed, trie),
                              torch.stack([candidate_logps(model, p, trie) for p in mixed]), atol=1e-4)


def test_packed_gradients_match_per_row():
    from rlcr_exact.trie_score import packed_candidate_logps
    prefixes = [PREFIX + [40, 41], PREFIX + [42], PREFIX + [43, 44, 45]]
    trie = build_trie(CANDS)
    w = torch.randn(len(prefixes), len(CANDS))
    def grads(packed):
        model = get_peft_model(tiny_model(), LoraConfig(r=4, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False))
        logps = packed_candidate_logps(model, prefixes, trie) if packed else torch.stack([candidate_logps(model, p, trie) for p in prefixes])
        (logps * w).sum().backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    a, b = grads(True), grads(False)
    assert all(torch.allclose(a[n], b[n], atol=1e-5) for n in a)


def test_tries_last_and_no_trie_layouts_match():
    from rlcr_exact.trie_score import packed_candidate_logps
    prefixes = [PREFIX + [40, 41], PREFIX + [42], PREFIX + [43, 44, 45]]
    trie = build_trie(CANDS)
    model = tiny_model(seed=3)
    with torch.no_grad():
        a, pa, sa = packed_candidate_logps(model, prefixes, trie, greedy=True, hidden=True)
        b, pb, sb = packed_candidate_logps(model, prefixes, trie, greedy=True, hidden=True, tries_last=True)
        sc = packed_candidate_logps(model, prefixes, None, hidden=True)
    assert torch.allclose(a, b, atol=1e-5) and pa == pb
    for x, y, z in zip(sa, sb, sc):
        assert torch.allclose(x, y, atol=1e-5) and torch.allclose(x, z, atol=1e-5)


def test_packed_temperature_matches_full_sequences():
    """temperature=T: each candidate's logp with every token drawn from softmax(logits / T); T = 1 is the plain one."""
    from rlcr_exact.trie_score import packed_candidate_logps
    prefixes = [PREFIX + [40, 41], PREFIX + [42]]
    trie = build_trie(CANDS)
    model = tiny_model(seed=4)
    with torch.no_grad():
        cand, states, cand_t = packed_candidate_logps(model, prefixes, trie, hidden=True, temperature=0.7)
        assert torch.allclose(packed_candidate_logps(model, prefixes, trie, temperature=1.0)[1], cand, atol=1e-5)
        for b, p in enumerate(prefixes):
            want = []
            for c in CANDS:
                logp = (model(input_ids=torch.tensor([p + c])).logits[0].float() / 0.7).log_softmax(-1)
                want.append(sum(logp[len(p) - 1 + i, t] for i, t in enumerate(c)))
            assert torch.allclose(cand_t[b], torch.stack(want), atol=1e-4), (b, cand_t[b], want)


def test_one_level_trie_appends_nothing_and_matches_plain_forward():
    # A trie of single tokens (digit9) is read at each row's last prefix position: no nodes are appended, and the
    # logps, greedy picks, hidden states and gradients equal a plain causal forward of each row.
    from rlcr_exact.trie_score import packed_candidate_logps
    prefixes = [PREFIX + [40, 41], PREFIX + [42], PREFIX + [43, 44, 45]]
    digits = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
    trie = build_trie([[t] for t in digits])
    model = get_peft_model(tiny_model(seed=4), LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
    base = model.get_base_model()
    calls = []
    hook = base.model.register_forward_hook(lambda m, args, kw, out: calls.append(kw["input_ids"].shape[1]), with_kwargs=True)
    got, picks, states = packed_candidate_logps(model, prefixes, trie, greedy=True, hidden=True)
    hook.remove()
    shared = len(PREFIX)
    assert calls == [shared + sum(len(p) - shared for p in prefixes)]  # prompt once + each row's suffix, nothing more
    w = torch.randn(len(prefixes), len(digits))
    (got * w).sum().backward()
    packed_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad()
    want = []
    for b, p in enumerate(prefixes):
        logp = base(input_ids=torch.tensor([p])).logits[0, -1].float().log_softmax(-1)
        want.append(logp[digits])
        best = int(logp.argmax())
        assert picks[b] == (digits.index(best) if best in digits else None)
        with torch.no_grad():
            assert torch.allclose(states[b], base.model(input_ids=torch.tensor([p])).last_hidden_state[0], atol=1e-4)
    want = torch.stack(want)
    assert torch.allclose(got, want, atol=1e-4)
    (want * w).sum().backward()
    assert all(torch.allclose(packed_grads[n], p.grad, atol=1e-5) for n, p in model.named_parameters() if p.requires_grad)
