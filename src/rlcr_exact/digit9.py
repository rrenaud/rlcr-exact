"""The single-digit confidence format for Stage A, on rollouts cached under RLCR's prompt.

The model states confidence as one digit d in 0..9 (value d/9) inside <confidence> </confidence>. Its whole
distribution is the softmax at the digit position of the ordinary causal forward, so the scorer is a one-level
trie of the ten digit tokens with nothing appended (see packed_candidate_logps).

Cached rollouts were sampled under RLCR's tabc_long prompt. digit_rows re-poses each one under the digit prompt
(the same system prompt with the confidence instruction swapped, as scripts/digit_probe.py asks it) and cuts the
completion at its digit position: the first non-whitespace token after the last "<confidence>". The answer,
analysis and correctness label are the cached ones, so the row set matches the rlcr11 scorer's.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "portable"))
from digit_confidence import digit_position  # noqa: E402  the read-position rule the trainer ports use

OLD_LEVEL = "The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags."
NEW_LEVEL = ("The confidence level is a single digit from 0 to 9 enclosed within <confidence> </confidence> tags, where 0 "
             "means the answer is certainly wrong, 9 means it is certainly correct, and each step in between is one ninth.")
OLD_FINAL = "<confidence> confidence level here (number between 0 and 1) </confidence>"
NEW_FINAL = "<confidence> confidence level here (a single digit from 0 to 9) </confidence>"


def digit_system_prompt(sp: str) -> str:
    assert OLD_LEVEL in sp and OLD_FINAL in sp, "not RLCR's tabc_long system prompt"
    return sp.replace(OLD_LEVEL, NEW_LEVEL).replace(OLD_FINAL, NEW_FINAL)


class Reprompter:
    """prompt ids under RLCR's prompt -> the same prompt under the digit prompt (memoised per prompt)."""

    def __init__(self, tok):
        self.tok, self.cache, self.decode_cache = tok, {}, {}

    def __call__(self, prompt_ids: list[int]) -> list[int]:
        key = tuple(prompt_ids)
        if key not in self.cache:
            text = self.tok.decode(prompt_ids)
            # Re-encoding must reproduce the cached ids, or the swap would also change the untouched text.
            assert self.tok(text, add_special_tokens=False).input_ids == list(prompt_ids), "prompt ids do not round-trip"
            self.cache[key] = self.tok(digit_system_prompt(text), add_special_tokens=False).input_ids
        return self.cache[key]

    @property
    def cut_only(self):
        """For rollouts generated under the digit prompt already (online): the prompt as is, the same digit cut."""
        outer = self

        class _CutOnly:
            __call__ = staticmethod(lambda prompt_ids: list(prompt_ids))
            cut = staticmethod(outer.cut)
        return _CutOnly()

    def cut(self, completion_ids: list[int]) -> int | None:
        pos = digit_position(completion_ids, self.tok, cache=self.decode_cache)
        if pos is None and "<confidence>" in self.tok.decode(completion_ids):
            # Cut off after the tag (and whitespace): the digit would be the next token, as rlcr11 scores it there.
            return len(completion_ids)
        return pos
