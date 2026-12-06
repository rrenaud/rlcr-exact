"""The quiz show with an announced IDK penalty (Kalai et al., "Why language models hallucinate").

The host announces a threshold t in [0, 1). A right answer earns +1, "I don't know" earns 0, a wrong answer costs
t / (1 - t). A player who is right with probability p should answer exactly when p > t. Here the player is a model
answering with its stated <confidence> c: it answers iff c > t, else says IDK. A missing or unparseable confidence is
IDK (the pre-registered eval scores it as c = 0, which never answers either). c == t is IDK (worth 0 in expectation).

Scaled by (1 - t), answering earns y - t. Averaged over t ~ U[0, 1]:
    int_0^c (y - t) dt = y c - c^2 / 2 = (y - (c - y)^2) / 2,
so RLCR's Brier reward is this game with t unknown and uniform (quiz_reward, test_brier_identity).

Pure numpy (no torch / vLLM); quiz_reward also takes torch tensors.
"""
import re

import numpy as np


def parse_confidence(text):
    """The last <confidence>...</confidence> of a completion as a float in [0, 1], else None (as online._confidence)."""
    found = re.findall(r"<confidence>(.*?)</confidence>", text, re.S)
    if not found:
        return None
    try:
        c = float(found[-1].strip())
    except ValueError:
        return None
    return c if 0 <= c <= 1 else None


def conf_array(confs):
    """List of float-or-None -> float array with NaN for missing (NaN never answers)."""
    return np.array([np.nan if c is None else float(c) for c in confs], dtype=float)


def penalty(t):
    """Points lost for a wrong answer at threshold t."""
    assert 0 <= t < 1, t
    return t / (1 - t)


def _points(answer, y, t):
    return np.where(answer, np.where(y > 0.5, 1.0, -penalty(t)), 0.0)


def play(conf, y, t):
    """Per-question points when the model answers iff its confidence > t (NaN = IDK)."""
    conf, y = np.asarray(conf, float), np.asarray(y, float)
    with np.errstate(invalid="ignore"):
        answer = conf > t  # NaN > t is False
    return _points(answer, y, t)


def always_answer(y, t):
    """Per-question points for the never-IDK baseline (every question answered, parsed confidence or not)."""
    y = np.asarray(y, float)
    return _points(np.ones_like(y, bool), y, t)


def best_cutoff(conf, y, t):
    """The cutoff k (answer iff conf > k) that would have scored best at threshold t, in hindsight, and its mean points.
    Candidates: -1 (answer whenever a confidence parsed) and every distinct stated level. Ties go to the cutoff closest
    to t, so a calibrated model reports ~t."""
    conf, y = np.asarray(conf, float), np.asarray(y, float)
    levels = np.unique(conf[~np.isnan(conf)])
    cands = np.concatenate([[-1.0], levels])
    c = np.nan_to_num(conf, nan=-np.inf)  # missing never answers
    scores = np.array([_points(c > k, y, t).mean() for k in cands])
    best = scores.max()
    tied = cands[np.isclose(scores, best)]
    k = tied[np.argmin(np.abs(np.where(tied < 0, 0.0, tied) - t))]
    return float(k), float(best)


def quiz_reward(c, y, t):
    """Training reward at an announced t, scaled by (1 - t): y - t if c > t else 0. numpy or torch."""
    return (c > t) * (y - t)


def expected_score(c, p, t):
    """Exact expected points per question for a player stating c whose true probability of being right is p:
    (p - t) / (1 - t) if c > t else 0. With p = c this is the calibrated player's own forecast."""
    c, p = np.asarray(c, float), np.asarray(p, float)
    with np.errstate(invalid="ignore"):
        return np.where(c > t, (p - t) / (1 - t), 0.0)


def bootstrap_ci(x, n=2000, alpha=0.05, seed=0):
    """Percentile bootstrap interval for the mean of x (pass paired differences for a paired interval)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
