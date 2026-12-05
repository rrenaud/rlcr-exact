"""CPU checks for the anytime-accuracy pieces: the branched multi-cut trie scorer equals scoring each truncated
sequence on its own (values and LoRA gradients), and the candidate / cut / return helpers."""
import torch
from peft import LoraConfig, get_peft_model

from rlcr_exact.anytime import (answer_candidates, anytime_reward, budget_cuts, budget_weights, forced_suffix,
                                think_end, token_returns)
from rlcr_exact.trie_score import branched_candidate_logps, build_trie
from test_trie_score import CANDS, full_logps, tiny_model

PROMPT = [11, 12, 13, 14, 15]
ROWS = [PROMPT + [20, 21, 22, 23, 24, 25], PROMPT + [20, 30, 31], PROMPT + [40, 41, 42, 43]]
CUTS = [[3, 5, 7, 11], [6, 8], [5, 9, 1]]  # inside the shared prompt, at its end, mid-completion, at the very end
SUFFIX = [50, 51]


def separate(model):
    return [torch.stack([full_logps(model, row[:c] + SUFFIX, CANDS) for c in cs]) for row, cs in zip(ROWS, CUTS)]


def test_branched_matches_separate_sequences():
    model = tiny_model()
    with torch.no_grad():
        got = branched_candidate_logps(model, ROWS, CUTS, SUFFIX, build_trie(CANDS))
        want = separate(model)
    for g, w in zip(got, want):
        assert torch.allclose(g, w, atol=1e-4), (g, w)


def test_branched_without_suffix():
    model = tiny_model(seed=1)
    with torch.no_grad():
        got = branched_candidate_logps(model, ROWS, CUTS, [], build_trie(CANDS))
    for g, row, cs in zip(got, ROWS, CUTS):
        want = torch.stack([full_logps(model, row[:c], CANDS) for c in cs])
        assert torch.allclose(g, want, atol=1e-4)


def test_branched_gradients_match_through_lora():
    model = get_peft_model(tiny_model(), LoraConfig(r=4, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=False))
    ws = [torch.randn(len(cs), len(CANDS)) for cs in CUTS]
    sum((g * w).sum() for g, w in zip(branched_candidate_logps(model, ROWS, CUTS, SUFFIX, build_trie(CANDS)), ws)).backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad()
    sum((g * w).sum() for g, w in zip(separate(model), ws)).backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.allclose(got[n], p.grad, atol=1e-5), n


class CharTok:
    """One token per character (ids are code points)."""
    def __call__(self, s, add_special_tokens=False):
        return type("Enc", (), {"input_ids": [ord(c) for c in s]})()

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_answer_candidates():
    outs = ["<think>x</think>\n<answer> Paris</answer>", "<think>y</think>\n<answer> paris.</answer>",
            "<think>z</think>\n<answer> Lyon</answer>", "<think>no answer</think>", "<answer> </answer>"]
    c = answer_candidates(CharTok(), "Paris", outs)
    assert c.strings == ["Paris", " Paris", " paris.", " Lyon"]  # gold as is, gold in the rollouts' style, the rest
    assert c.em.tolist() == [1, 1, 1, 0] and c.f1.tolist() == [1, 1, 1, 0]
    assert len(c.trie.leaf_paths) == 4


def test_think_end_and_suffix():
    tok = CharTok()
    text = "<think>abc</think>\n<answer>A</answer>"
    ids = tok(text).input_ids
    assert think_end(tok.decode, text, ids) == len("<think>abc")
    assert think_end(tok.decode, "no marker", ids) is None
    assert forced_suffix([text, text, "<think>q</think> <answer>B</answer>"]) == "</think>\n<answer>"
    assert forced_suffix(["nothing"]) == "</think>\n<answer>"


def test_cuts_weights_returns():
    assert budget_cuts(100, [0, 32, 64, 128]) == [0, 32, 64, 100, 100]
    w = budget_weights(5, end_weight=0.6)
    assert torch.allclose(w, torch.tensor([0.1, 0.1, 0.1, 0.1, 0.6])) and torch.isclose(w.sum(), torch.tensor(1.0))
    assert budget_weights(1).tolist() == [1.0]
    acc = torch.tensor([0.2, 0.5, 1.0])
    w = torch.tensor([0.25, 0.25, 0.5])
    assert torch.isclose(anytime_reward(acc, w), torch.tensor(0.05 + 0.125 + 0.5))
    g = token_returns(acc, [2, 4, 6], w, 8)
    # tokens 0-1 are seen by all three cuts, 2-3 by the last two, 4-5 by the last, 6-7 (after thinking) by none
    assert torch.allclose(g, torch.tensor([0.675, 0.675, 0.625, 0.625, 0.5, 0.5, 0.0, 0.0]))
