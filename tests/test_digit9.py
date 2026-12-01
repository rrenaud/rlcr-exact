"""digit9: rows re-posed under the digit prompt and cut at the digit position (needs the Qwen tokenizer and the
RLVR-hotpot rollout cache; skipped without them)."""
import json, os, sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
os.environ.setdefault("HF_HUB_CACHE", "/scratch/hf/hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

CACHE = "/data/gpuq-runs/rrenaud/rlcr-hotpot-rlvr-cache/run-20261016T073943Z-04bf759137/rollouts_hotpot_fresh_dev.jsonl"


@pytest.fixture(scope="module")
def setup():
    if not os.path.exists(CACHE):
        pytest.skip("no rollout cache")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("mehuldamani/hotpot-v2-correctness-7b")
    except Exception as e:
        pytest.skip(str(e))
    with open(CACHE) as f:
        qs = [json.loads(next(f)) for _ in range(20)]
    return tok, qs


def test_rows_are_reposed_and_cut_at_the_digit(setup):
    from rlcr_exact.confidence import digit9_candidates
    from rlcr_exact.digit9 import NEW_FINAL, NEW_LEVEL, OLD_LEVEL, Reprompter
    from train_frozen import load_rows, make_token_bytes, question_rows
    tok, qs = setup
    rp = Reprompter(tok)
    token_bytes = make_token_bytes(tok)
    plain, digit, dropped = [], [], {}
    import collections
    dropped = collections.Counter()
    for q in qs:
        plain += question_rows(q, token_bytes, 10 ** 6, True, dropped)
        digit += question_rows(q, token_bytes, 10 ** 6, True, dropped, reprompt=rp)
    assert len(digit) == len(plain) > 10  # the same rows as the rlcr11 set
    cands = digit9_candidates(tok)
    for q, a, b in zip(qs, plain, digit):
        prompt = tok.decode(b.prefix[: b.start])
        assert NEW_LEVEL in prompt and NEW_FINAL in prompt and OLD_LEVEL not in prompt
        assert tok.decode(a.prefix[: a.start]).replace(OLD_LEVEL, NEW_LEVEL).split("<|im_start|>user")[1] == prompt.split("<|im_start|>user")[1]
        assert (a.qid, a.j, a.correct) == (b.qid, b.j, b.correct)
        completion = b.prefix[b.start:]
        tail = tok.decode(completion)
        assert tail.rstrip().endswith("<confidence>"), tail[-40:]  # cut after the tag and any whitespace
        assert completion == a.prefix[a.start:] + completion[len(a.prefix) - a.start:]  # extends the rlcr11 cut
        nxt = q["completion_ids"][b.j][len(completion)]
        assert tok.decode([nxt]).strip(), "the next cached token is the first non-whitespace one"
    assert len(cands.strings) == 10 and float(cands.values[-1]) == 1.0


def test_digit9_stop_scores_the_tail_after_the_fixed_digit(setup):
    """digit9-stop's logps equal log p(d | prefix) + log p(tail | prefix, fixed digit) from plain forwards, on a tiny
    random model over the real vocabulary; with temperature, the same at logits / T; and the hidden states are the
    prefix's own (answer_kl's positions)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from rlcr_exact.confidence import digit9_tail
    from train_frozen import make_scorer
    tok, qs = setup
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, attn_implementation="sdpa")
    model = Qwen2ForCausalLM(cfg).eval()
    _, score, _ = make_scorer("digit9-stop", tok)
    shared = list(range(1000, 1040))
    prefixes = [shared + [2000 + i for i in range(n)] + tok("<confidence> ", add_special_tokens=False).input_ids for n in (3, 7)]
    tail, digits = digit9_tail(tok), [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    with torch.no_grad():
        got, picks, hidden, got_t = score(model, prefixes, greedy=True, hidden=True, temperature=0.7)
        for b, p in enumerate(prefixes):
            for T, g in ((1.0, got), (0.7, got_t)):
                lp = (model(input_ids=torch.tensor([p + tail[:-1]])).logits[0].float() / T).log_softmax(-1)
                tail_lp = sum(lp[len(p) - 1 + i, t] for i, t in enumerate(tail) if i > 0)
                want = lp[len(p) - 1, digits] + tail_lp
                assert torch.allclose(g[b], want, atol=1e-4), (g[b], want)
            ref = model.model(input_ids=torch.tensor([p])).last_hidden_state[0]
            assert hidden[b].shape == ref.shape and torch.allclose(hidden[b], ref, atol=1e-4)
    assert len(picks) == 2
