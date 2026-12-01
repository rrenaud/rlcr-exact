"""CPU checks for portable/digit_confidence.py: positions, alignment with a plain forward, exactness vs sampling."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "portable"))
import digit_confidence as dc
from transformers import Qwen2Config, Qwen2ForCausalLM


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128, attn_implementation="sdpa")
    return Qwen2ForCausalLM(cfg).eval()

DIGITS = list(range(30, 40))  # stand-in digit ids for the tiny model's 64-token vocabulary


def test_logits_at_position_equal_prefix_forward():
    """Completion-aligned logits (entry t predicts completion token t) at the digit position equal the next-token
    logits of the prefix that ends just before the digit: the one row the training forward already has."""
    model = tiny_model()
    prompt, completion, pos = [11, 12, 13, 14], [20, 21, 22, 33, 8, 9], 3
    with torch.no_grad():
        full = model(input_ids=torch.tensor([prompt + completion])).logits
        aligned = full[:, len(prompt) - 1:-1]
        _, at = dc.gather_positions(aligned, [pos])
        ref = model(input_ids=torch.tensor([prompt + completion[:pos]])).logits[:, -1]
    assert torch.allclose(dc.digit_probs(at, DIGITS), dc.digit_probs(ref, DIGITS), atol=1e-5)


def test_expected_equals_average_of_sampled():
    """sum_d p(d) B(y, d/9) is the mean of the sampled reward over every token the policy could put there."""
    torch.manual_seed(0)
    logits = torch.randn(3, 64)
    y = torch.tensor([1.0, 0.0, 1.0])
    probs = logits.softmax(-1)
    for b in range(3):
        mean = sum(probs[b, t].item() * dc.sampled_brier([t], 0, DIGITS, y[b].item()) for t in range(64))
        assert abs(mean - dc.expected_brier(dc.digit_probs(logits, DIGITS), y)[b].item()) < 1e-5


def test_loss_gradient_moves_mass_the_right_way():
    logits = torch.zeros(2, 64, requires_grad=True)
    dc.confidence_loss(logits, DIGITS, torch.tensor([1.0, 0.0])).sum().backward()
    g = -logits.grad  # ascent direction
    assert g[0, DIGITS[9]] > g[0, DIGITS[0]] and g[1, DIGITS[0]] > g[1, DIGITS[9]]
    assert (g[:, [t for t in range(64) if t not in DIGITS]] < 0).all()  # off-digit mass earns 0: pushed down


def test_mask_from():
    m = dc.mask_from(torch.ones(2, 5), [2, None])
    assert m.tolist() == [[1, 1, 0, 0, 0], [1] * 5]


@pytest.fixture(scope="module")
def qwen_tok():
    os.environ.setdefault("HF_HUB_CACHE", "/scratch/hf/hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("mehuldamani/hotpot-v2-correctness-7b")
    except Exception as e:  # no cached tokenizer on this machine
        pytest.skip(str(e))


@pytest.mark.parametrize("text,expect", [
    ("<answer>x</answer> <analysis>a</analysis> <confidence> 7 </confidence>", "7"),
    ("<confidence>3</confidence><confidence>\n5\n</confidence>", "5"),  # the last tag counts
    ("<confidence>0.9</confidence>", "0"),  # a 0.x habit: scored as digit 0
    ("<confidence>high</confidence>", "high"),  # scored, earns only its digit mass
    ("no tag at all", None),
])
def test_digit_position_qwen(qwen_tok, text, expect):
    ids = qwen_tok(text, add_special_tokens=False).input_ids
    pos = dc.digit_position(ids, qwen_tok)
    assert (None if pos is None else qwen_tok.decode([ids[pos]])) == expect
    assert len(dc.digit_token_ids(qwen_tok)) == 10
