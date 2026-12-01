"""CPU checks for portable/trl_digit_confidence.py (needs trl; envs/trl): the digit log-probs TRL's fused head returns at
the confidence position equal a plain forward's, and the training loss gains exactly the confidence term."""
import os
import sys

import pytest
import torch

trl = pytest.importorskip("trl")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "portable"))
import digit_confidence as dc
from trl_digit_confidence import DigitConfidenceGRPOTrainer

os.environ.setdefault("HF_HUB_CACHE", "/scratch/hf/hub")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
TEMP = 0.7


@pytest.fixture(scope="module")
def setup():
    from datasets import Dataset
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception as e:
        pytest.skip(str(e))
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    model = Qwen2ForCausalLM(cfg)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": "q"}]}] * 4)
    correct = lambda completions, **kw: [1.0] * len(completions)
    trainer = DigitConfidenceGRPOTrainer(
        model=model, processing_class=tok, train_dataset=ds, reward_funcs=[correct], correctness_func=correct,
        args=trl.GRPOConfig(output_dir="/tmp/claude-1002/trl_test", per_device_train_batch_size=2, num_generations=2,
                            max_completion_length=8, temperature=TEMP, use_cpu=True, bf16=False, report_to=[], logging_steps=1))
    trainer.current_gradient_accumulation_steps = 1  # set by train(); the tests call the loss directly
    return trainer, tok


def batch(tok):
    prompts = [tok("hello there", add_special_tokens=False).input_ids, tok("hi", add_special_tokens=False).input_ids]
    comps = [tok("<answer>x</answer> <confidence> 7 </confidence>", add_special_tokens=False).input_ids,
             tok("no tag here", add_special_tokens=False).input_ids]
    P, C = max(map(len, prompts)), max(map(len, comps))
    ids = torch.tensor([[tok.pad_token_id] * (P - len(p)) + p + c + [tok.pad_token_id] * (C - len(c)) for p, c in zip(prompts, comps)])
    mask = torch.tensor([[0] * (P - len(p)) + [1] * (len(p) + len(c)) + [0] * (C - len(c)) for p, c in zip(prompts, comps)])
    return prompts, comps, ids, mask, P, C


def test_digit_logp_matches_plain_forward(setup):
    trainer, tok = setup
    prompts, comps, ids, mask, P, C = batch(tok)
    with torch.no_grad():
        trainer._get_per_token_logps_and_entropies(trainer.model, ids, mask, C, batch_size=1)
        got = trainer._last_digit_logp
        pos = dc.digit_position(comps[0], tok)
        assert tok.decode([comps[0][pos]]) == "7"
        prefix = torch.tensor([prompts[0] + comps[0][:pos]])
        ref = (trainer.model(input_ids=prefix).logits[0, -1].float() / TEMP).log_softmax(-1)[trainer.digit_ids]
    assert torch.allclose(got[0], ref, atol=1e-4), (got[0], ref)
    assert torch.isinf(got[1]).all()  # no tag: no position


def test_loss_gains_confidence_term(setup):
    trainer, tok = setup
    prompts, comps, ids, mask, P, C = batch(tok)
    pos = [dc.digit_position(c, tok) for c in comps]
    inputs = dict(prompt_ids=ids[:, :P], prompt_mask=mask[:, :P], completion_ids=ids[:, P:], completion_mask=mask[:, P:],
                  advantages=torch.tensor([0.5, -0.5]), num_items_in_batch=mask[:, P:].sum(),
                  tool_mask=dc.mask_from(torch.ones_like(mask[:, P:]), pos), digit_y=torch.tensor([1.0, 0.0]),
                  digit_pos=torch.tensor([-1 if p is None else p for p in pos]))
    trainer.model.train()
    trainer.conf_coef = 0.0
    base = trainer._compute_loss(trainer.model, inputs)
    trainer.conf_coef = 1.0
    full = trainer._compute_loss(trainer.model, inputs)
    p = trainer._last_digit_logp[:1].exp()
    expect = -dc.expected_brier(p, torch.tensor([1.0])).sum() / 2 / trainer.current_gradient_accumulation_steps
    assert torch.allclose(full - base, expect, atol=1e-5)
    full.backward()
    assert trainer.model.lm_head.weight.grad[trainer.digit_ids].abs().sum() > 0
