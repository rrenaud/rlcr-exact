"""CPU check for portable/verl_digit_confidence.py (needs verl; envs/verl): the expected Brier reward from the three
digit moments the patched engine emits equals the direct sum over digits."""
import os
import sys

import pytest
import torch

pytest.importorskip("verl")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "portable"))
import digit_confidence as dc
import verl_digit_confidence as vdc


def test_moments_give_expected_brier():
    torch.manual_seed(0)
    logits = torch.randn(5, 64)
    digits = list(range(30, 40))
    y = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.5])
    m = vdc._moments(logits, digits)
    assert torch.allclose(vdc.expected_brier_from_moments(m, y), dc.expected_brier(dc.digit_probs(logits, digits), y), atol=1e-6)
