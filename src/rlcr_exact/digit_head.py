"""A trainable correction to the digit rows of the (frozen) lm_head.

The LoRA adapts transformer blocks only, so the output rows of "0" .. "9" are fixed: the confidence is read off h along
directions chosen at pretraining. DigitHead adds a trainable delta to those rows only:

    logits = W h,  then  logits[ids] += delta @ h

which is the same as training W[ids] (delta starts at 0). The rows are shared with every other place the model
writes a digit, answers included: the answer-KL penalty (over the full vocabulary) is what keeps those in check.

Because the change is a plain row update, a checkpoint's delta can be added to an inference engine's lm_head weight
in place (patch_rows), up to bf16 rounding of W[ids] + delta. Qwen2.5-7B's lm_head is not tied to the input
embeddings; tied models are refused (the input side would move too).
"""
import os

import torch

FILE = "digit_head.pt"


def digit_ids(tok) -> list[int]:
    ids = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    assert all(isinstance(i, int) and i >= 0 for i in ids) and len(set(ids)) == 10, ids
    return ids


class DigitHead(torch.nn.Module):
    """Wraps an lm_head Linear; returns float32 logits (every caller casts to float before the softmax anyway, and a
    small delta added to bf16 logits of size ~20 would round away)."""

    def __init__(self, base: torch.nn.Linear, ids: list[int]):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.register_buffer("ids", torch.tensor(ids, device=dev), persistent=False)
        self.delta = torch.nn.Parameter(torch.zeros(len(ids), base.weight.shape[1], device=dev, dtype=torch.float32))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, h):
        out = self.base(h).float()
        return out.index_add(out.dim() - 1, self.ids, h.float() @ self.delta.T)

    def save(self, path):
        torch.save(dict(ids=self.ids.tolist(), delta=self.delta.detach().cpu()), os.path.join(path, FILE))

    def load(self, path) -> bool:
        f = os.path.join(path, FILE)
        if not os.path.exists(f):
            return False
        d = torch.load(f)
        assert d["ids"] == self.ids.tolist(), "digit_head.pt was saved for other token ids"
        with torch.no_grad():
            self.delta.copy_(d["delta"])
        return True


def install(model, ids: list[int]) -> DigitHead:
    """Replace the HF CausalLM's lm_head by a DigitHead (call after get_peft_model, which freezes non-LoRA params)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    assert not base.config.tie_word_embeddings, "tied lm_head: a digit-row delta would also move the input embeddings"
    head = DigitHead(base.lm_head, ids)
    base.lm_head = head
    return head


def unwrap(lm_head):
    """The frozen lm_head under a DigitHead (for the untrained reference side of the answer KL)."""
    return lm_head.base if isinstance(lm_head, DigitHead) else lm_head


def patch_rows(weight: torch.Tensor, checkpoint_dir: str | None, original: dict | None = None) -> dict:
    """Set weight[ids] = original rows + the checkpoint's delta, in place (an inference engine's lm_head weight; the
    rows past the vocabulary vLLM pads with are untouched). With no digit_head.pt there, restore the original rows.
    Returns the original rows ({id: row}), to pass back on the next call."""
    original = dict(original or {})
    with torch.no_grad():
        for i, row in original.items():  # undo the previous checkpoint's patch
            weight[i].copy_(row)
        f = os.path.join(checkpoint_dir, FILE) if checkpoint_dir else None
        if f and os.path.exists(f):
            d = torch.load(f)
            for i, dr in zip(d["ids"], d["delta"]):
                original.setdefault(i, weight[i].clone())
                weight[i].copy_((original[i].float() + dr.to(weight.device)).to(weight.dtype))
    return original
