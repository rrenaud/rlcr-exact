"""Exact confidence rewards for RL with a single-digit stated confidence. Depends only on torch; copy this file.

The completion ends in `<confidence>d</confidence>` with d one digit 0-9, read as v = d/9. Instead of rewarding the
one digit the policy happened to sample (RLCR-style, k = 1), use the policy's whole distribution p(d) at the digit
position, which the training forward already computes:

  answer tokens:    the usual policy gradient with the reward  task_reward + coef * sum_d p(d) B(y, v_d),
                    B(y, v) = 1 - (y - v)^2 the Brier reward and y in {0, 1} the answer's correctness;
  the digit token:  the analytic gradient of that same expected reward, via confidence_loss (no sampling noise);
  tokens after the digit: not scored (mask them out of the policy-gradient loss with mask_from).

Mass that p puts on non-digit tokens earns 0, which also teaches the format. There are no extra forward positions:
p is the softmax at the one position where the digit was sampled, so this needs only the logits at that position.

Integration in a trainer:
  1. after generation: pos = digit_position(completion_ids, tokenizer) for each completion (None: no tag);
  2. reward: y from your grader, p from the logits at pos (the rollout engine's top-k log-probs, or a no-grad
     forward such as the old-policy log-prob pass), reward = task_reward + coef * expected_brier(p, y);
  3. loss: policy-gradient loss over mask_from(completion_mask, pos), plus coef * confidence_loss(logits at pos, y)
     averaged over completions that have a pos.
sampled_brier gives the RLCR-style k = 1 reward instead (the digit stays in the policy-gradient loss), for A/B runs.
"""
import torch

LEVELS = torch.arange(10, dtype=torch.float32) / 9


def digit_token_ids(tokenizer) -> list[int]:
    """Token ids of "0" .. "9"; each must be a single token (true for Qwen, Llama 3, Mistral, GPT-style BPEs)."""
    ids = []
    for d in range(10):
        enc = tokenizer.encode(str(d), add_special_tokens=False)
        assert len(enc) == 1, f"digit {d} is not one token: {enc}"
        ids.append(enc[0])
    return ids


def digit_position(completion_ids: list[int], tokenizer, tag: str = "<confidence>", cache: dict | None = None) -> int | None:
    """Index in completion_ids of the confidence token: the first non-whitespace token after the last `tag`.

    That token is the one scored (whatever it is: a non-digit there is mass off the digits). None when the
    completion has no tag or nothing after it. `cache`, a dict kept across calls, memoises token decoding.
    """
    cache = {} if cache is None else cache
    pieces = []
    for t in completion_ids:
        if t not in cache:
            cache[t] = tokenizer.decode([t])
        pieces.append(cache[t])
    text = "".join(pieces)
    at = text.rfind(tag)
    if at < 0:
        return None
    start, end = at + len(tag), 0
    for j, piece in enumerate(pieces):
        end += len(piece)
        if end > start and text[max(start, end - len(piece)):end].strip():
            return j
    return None


def digit_probs(logits: torch.Tensor, digit_ids: list[int]) -> torch.Tensor:
    """[B, 10] probabilities of the ten digits from [B, V] logits at the digit position (softmax over the full
    vocabulary, so the rows sum to the digit mass, at most 1). Pass temperature-scaled logits if the policy samples
    at a temperature and the trainer's log-probs are tempered too."""
    return logits.float().softmax(-1)[:, digit_ids]


def brier_table(y: torch.Tensor) -> torch.Tensor:
    """[B, 10] the Brier reward 1 - (y - v_d)^2 of each digit for correctness y [B]."""
    return 1 - (y.float()[:, None] - LEVELS.to(y.device)[None]) ** 2


def expected_brier(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """[B] sum_d p(d) B(y, v_d): the exact expected confidence reward (off-digit mass earns 0)."""
    return (p * brier_table(y)).sum(-1)


def confidence_loss(logits: torch.Tensor, digit_ids: list[int], y: torch.Tensor) -> torch.Tensor:
    """[B] minus the expected Brier reward, differentiable in the logits at the digit position."""
    return -expected_brier(digit_probs(logits, digit_ids), y)


def sampled_brier(completion_ids: list[int], pos: int | None, digit_ids: list[int], y: float) -> float:
    """RLCR-style reward of the one sampled digit: B(y, d/9), or 0 when the token at pos is not a digit."""
    if pos is None or completion_ids[pos] not in digit_ids:
        return 0.0
    v = digit_ids.index(completion_ids[pos]) / 9
    return 1 - (y - v) ** 2


def mask_from(mask: torch.Tensor, positions: list[int | None]) -> torch.Tensor:
    """[B, T] completion mask with each row's digit position and everything after it zeroed (rows without a
    position unchanged): the digit gets the analytic gradient instead, and what follows it is not scored."""
    mask = mask.clone()
    for b, pos in enumerate(positions):
        if pos is not None:
            mask[b, pos:] = 0
    return mask


def gather_positions(seq: torch.Tensor, positions: list[int | None]) -> tuple[torch.Tensor, torch.Tensor]:
    """(rows [n], values [n, ...]) for the rows that have a position: seq[b, pos_b] from a [B, T, ...] tensor
    aligned with the completion (entry t predicts completion token t)."""
    rows = [b for b, p in enumerate(positions) if p is not None]
    idx = torch.tensor(rows, device=seq.device, dtype=torch.long)
    cols = torch.tensor([positions[b] for b in rows], device=seq.device, dtype=torch.long)
    return idx, seq[idx, cols]
