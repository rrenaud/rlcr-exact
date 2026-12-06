import numpy as np

from rlcr_exact.quiz import (always_answer, best_cutoff, expected_score, parse_confidence, play, quiz_reward,
                             penalty)


def test_threshold_rule():
    conf = np.array([0.9, 0.5, 0.3, np.nan])
    y = np.array([1, 0, 1, 1])
    # t = 0.5: answer only conf > 0.5 (0.5 itself is IDK, NaN is IDK)
    assert play(conf, y, 0.5).tolist() == [1.0, 0.0, 0.0, 0.0]
    # t = 0.25: answers the first three; the wrong one costs 1/3
    np.testing.assert_allclose(play(conf, y, 0.25), [1.0, -1 / 3, 1.0, 0.0])
    np.testing.assert_allclose(always_answer(y, 0.75), [1, -3, 1, 1])
    np.testing.assert_allclose(penalty(0.9), 9.0)


def test_threshold_optimal_for_calibrated_player():
    rng = np.random.default_rng(0)
    levels = np.linspace(0, 1, 11)
    c = rng.choice(levels, 200_000)
    y = (rng.random(c.size) < c).astype(float)  # calibrated by construction
    for t in (0.25, 0.5, 0.75, 0.9):
        k, best = best_cutoff(c, y, t)
        assert abs(k - t) <= 0.1 + 1e-9, (t, k)
        assert play(c, y, t).mean() >= best - 0.01


def test_brier_identity():
    ts = (np.arange(100_000) + 0.5) / 100_000
    for c in (0.0, 0.3, 0.7, 1.0):
        for y in (0.0, 1.0):
            area = quiz_reward(c, y, ts).mean()
            np.testing.assert_allclose(area, 0.5 * (y - (c - y) ** 2), atol=1e-4)
            # scaled score (1 - t) * points is the same thing
            sub = ts[::100]
            np.testing.assert_allclose(((1 - sub) * np.array([play([c], [y], t)[0] for t in sub])).mean(),
                                       0.5 * (y - (c - y) ** 2), atol=2e-3)


def test_expected_score_exact():
    rng = np.random.default_rng(1)
    c = rng.choice([0.2, 0.6, 0.95], 400_000)
    p = np.clip(c - 0.1, 0, 1)  # overconfident by 0.1
    y = (rng.random(c.size) < p).astype(float)
    for t in (0.5, 0.75):
        np.testing.assert_allclose(play(c, y, t).mean(), expected_score(c, p, t).mean(), atol=0.02)
    assert expected_score([0.5], [0.5], 0.5)[0] == 0.0  # c == t is IDK


def test_parse_confidence():
    assert parse_confidence("<answer>x</answer><confidence>0.8</confidence>") == 0.8
    assert parse_confidence("<confidence>0.2</confidence> then <confidence> 0.9 </confidence>") == 0.9
    assert parse_confidence("<confidence>high</confidence>") is None
    assert parse_confidence("<confidence>1.5</confidence>") is None
    assert parse_confidence("no tag") is None
