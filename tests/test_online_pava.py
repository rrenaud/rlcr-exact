"""CPU checks for online_pava: weighted PAVA against sklearn, the identity prior, decay, and the reward through T."""
import os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rlcr_exact.confidence import exact_objective, rlcr_reward
from rlcr_exact.online_pava import OnlineIsotonic, pava


def test_pava_matches_sklearn():
    from sklearn.isotonic import IsotonicRegression
    rng = np.random.default_rng(0)
    for _ in range(50):
        y, w = rng.random(11), rng.random(11) + 0.01
        ref = IsotonicRegression().fit(np.arange(11), y, sample_weight=w).predict(np.arange(11))
        got = pava(torch.tensor(y, dtype=torch.float64), torch.tensor(w, dtype=torch.float64)).numpy()
        assert np.allclose(got, ref, atol=1e-10)
        assert (np.diff(got) >= -1e-12).all()


def test_empty_tracker_is_identity_and_rlcr_reward():
    values = torch.tensor([0.0, 0.1, 0.1, 0.5, 1.0])  # repeats: two spellings of 0.1 share a bin
    iso = OnlineIsotonic(values, half_life=10)
    assert torch.allclose(iso.candidate_values(), values)
    q = torch.tensor([[0.1, 0.2, 0.3, 0.2, 0.1]]).log()
    y = torch.tensor([[1.0]])
    assert torch.allclose(exact_objective(q, iso.candidate_values(), y), exact_objective(q, values, y))


def test_overconfident_policy_is_mapped_down_and_monotone():
    values = torch.linspace(0, 1, 11)
    iso = OnlineIsotonic(values, half_life=1e9, prior=1.0)  # no decay
    # Always says 0.9, right 40% of the time; says 0.2, right 60% of the time (an inversion PAVA must pool).
    q = torch.zeros(1000, 11); q[:500, 9] = 1; q[500:, 2] = 1
    y = torch.cat([(torch.arange(500) < 200).float(), (torch.arange(500) < 300).float()])
    iso.update(q, y)
    t = iso.table
    assert (t[1:] >= t[:-1] - 1e-12).all()
    assert abs(t[9].item() - t[2].item()) < 1e-9 and abs(t[9].item() - 0.5) < 0.01  # pooled: ~0.5
    s = iso.summary()
    assert s["pava_blocks"] < 11 and len(s["pava_table"]) == 11
    # The reward the policy sees for saying 0.9 when wrong is now ~Brier at 0.5, not at 0.9.
    r = rlcr_reward(iso.candidate_values(), torch.tensor(0.0))
    assert abs(r[9].item() - 0.5 * (1 + 0 + 1 - 0.25)) < 0.01


def test_decay_half_life():
    values = torch.linspace(0, 1, 11)
    iso = OnlineIsotonic(values, half_life=2, prior=0.0)
    q = torch.zeros(1, 11); q[0, 5] = 1.0
    iso.update(q, torch.ones(1))
    iso.update(q * 0, torch.ones(1)); iso.update(q * 0, torch.ones(1))
    assert abs(iso.n[5].item() - 0.5) < 1e-12  # two steps = one half-life


def test_soft_counts_and_state_roundtrip():
    values = torch.linspace(0, 1, 11)
    iso = OnlineIsotonic(values, half_life=10, prior=5.0)
    q = torch.full((4, 11), 0.05)  # listed mass 0.55 each (unlisted mass is not counted)
    iso.update(q, torch.tensor([1.0, 0.0, 1.0, 1.0]))
    assert torch.allclose(iso.n, torch.full((11,), 0.2, dtype=torch.float64))
    other = OnlineIsotonic(values, half_life=10, prior=5.0)
    other.load_state_dict(iso.state_dict())
    assert torch.equal(other.table, iso.table)


def test_calibrate_interpolates():
    values = torch.linspace(0, 1, 11)
    iso = OnlineIsotonic(values, half_life=10)
    assert torch.allclose(iso.calibrate(np.array([0.0, 0.33, 0.75, 1.0])), torch.tensor([0.0, 0.33, 0.75, 1.0], dtype=torch.float64))
