"""Anytime accuracy: how likely the model is to answer correctly if its reasoning is cut off after b tokens.

Per question, a trie of candidate answers (the gold answer in the rollouts' own surface style, plus every distinct
answer the question's rollouts gave) is hung off each cut point of each rollout, after a forced
"</think>\\n<answer>" (trie_score.branched_candidate_logps). Then

    acc_t = sum over candidates a that match gold of q_t(a)

is the exact probability that an answer forced at cut t is correct, with no sampled truncated answer to grade. Mass
off the trie (an answer nobody in the group gave) counts as wrong.

Weights w over the cut points (sum 1) give the anytime reward R = sum_t w_t acc_t: expected accuracy when the reasoning
is stopped at a random budget T ~ w. All weight on the end cut is plain accuracy (RLCR's correctness term); weight on
early cuts charges for tokens that do not raise accuracy, which is the terseness pressure. acc_t depends only on
tokens before cut t, so token i's return is sum over cuts t after i of w_t acc_t (token_returns).

See docs/anytime_design.md.
"""
import collections
from dataclasses import dataclass

import torch

from .grading import last_answer, normalize_answer, token_f1
from .trie_score import Trie, build_trie

THINK_CLOSE, ANSWER_OPEN, ANSWER_CLOSE = "</think>", "<answer>", "</answer>"
DEFAULT_SUFFIX = "</think>\n<answer>"


@dataclass
class AnswerCandidates:
    strings: list[str]  # raw text as it would follow <answer> (leading whitespace kept)
    normalized: list[str]
    em: torch.Tensor  # [K] 1.0 where the candidate matches gold after normalize_answer (RLCR's grading)
    f1: torch.Tensor  # [K] 1.0 where token F1 against gold >= 0.5 (the lenient tier)
    trie: Trie


def answer_candidates(tok, gold: str, outputs: list[str], close: str = ANSWER_CLOSE) -> AnswerCandidates:
    """The gold answer (as is, and with the rollouts' most common leading whitespace) and each distinct rollout
    answer, each followed by close. Candidates that normalise to "" or tokenise identically are dropped."""
    raws = [last_answer(t) for t in outputs if ANSWER_OPEN in t]
    lead = collections.Counter(r[: len(r) - len(r.lstrip())] for r in raws).most_common(1)
    forms = [gold, (lead[0][0] if lead else "") + gold.strip()] + raws
    strings, normalized, seqs, seen = [], [], [], set()
    for s in forms:
        n = normalize_answer(s)
        ids = tuple(tok(s + close, add_special_tokens=False).input_ids)
        if not n or ids in seen:
            continue
        seen.add(ids)
        strings.append(s); normalized.append(n); seqs.append(list(ids))
    g = normalize_answer(gold)
    em = torch.tensor([float(n == g) for n in normalized])
    f1 = torch.tensor([float(token_f1(s, gold) >= 0.5) for s in strings])
    return AnswerCandidates(strings, normalized, em, f1, build_trie(seqs))


def think_end(decode, text: str, ids: list[int], marker: str = THINK_CLOSE):
    """Number of completion tokens before the first `marker` (the largest k with len(decode(ids[:k])) <= its
    character offset), or None when text has no marker. decode: token ids -> text (the tokenizer's decode)."""
    at = text.find(marker)
    if at < 0:
        return None
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(decode(ids[:mid])) <= at:
            lo = mid
        else:
            hi = mid - 1
    return lo


def forced_suffix(outputs: list[str]) -> str:
    """The text the question's rollouts most often write from </think> through <answer> (DEFAULT_SUFFIX if none)."""
    found = []
    for t in outputs:
        a = t.find(THINK_CLOSE)
        b = t.find(ANSWER_OPEN, a)
        if a >= 0 and b >= 0 and b - a < 32:
            found.append(t[a: b + len(ANSWER_OPEN)])
    return collections.Counter(found).most_common(1)[0][0] if found else DEFAULT_SUFFIX


def budget_cuts(think_tokens: int, budgets: list[int]) -> list[int]:
    """Completion-token cut offsets for each budget, then the end of thinking: min(b, think_tokens) per budget.
    A budget past the end of thinking cuts at its end (the model already stopped: its answer there is its final one)."""
    return [min(b, think_tokens) for b in budgets] + [think_tokens]


def budget_weights(n_cuts: int, end_weight: float = 0.5) -> torch.Tensor:
    """[n_cuts] weights: end_weight on the last (end of thinking) cut, the rest spread evenly over the budgets.
    end_weight=1 is plain final accuracy."""
    if n_cuts == 1:
        return torch.ones(1)
    w = torch.full((n_cuts,), (1 - end_weight) / (n_cuts - 1))
    w[-1] = end_weight
    return w


def anytime_reward(acc: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """sum_t w_t acc_t over the last dimension (acc [..., cuts])."""
    return (acc * weights).sum(-1)


def token_returns(acc: torch.Tensor, cuts: list[int], weights: torch.Tensor, length: int) -> torch.Tensor:
    """[length] per completion token i: sum over cuts t with i < cuts[t] of w_t acc_t (cut t sees tokens before it).
    Tokens after the end of thinking (the answer, analysis, confidence) are credited by no cut. Pass acc centred
    per budget across the group (acc - group mean) to get per-token advantages."""
    out = torch.zeros(length, dtype=acc.dtype)
    for a, c, w in zip(acc, cuts, weights):
        out[: min(c, length)] += w * a
    return out
