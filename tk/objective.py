"""The rlcr11 objectives as cross-entropy weights, for Tinker's built-in `cross_entropy` loss (L = -sum w * logp).

Training is on-policy (one optimizer step per batch, rollouts from the current weights), and the trainer's logprobs
equal the sampler's bit for bit (tk/probe_score.py), so everything the gradient multiplies is a constant known before
the forward_backward: the gradient of any loss below is linear in the logprobs with these weights.

exact  : maximise sum_c q(c|a) R(c) over the 11 candidates c (off the list earns 0), plus REINFORCE on the answer
         tokens with r(a) = sum_c q R and the group-mean baseline (malformed rollouts earn 0).
         grad sum_c q R = sum_c q R grad log q(c), log q(c) = log p(x) + log p(. | x) + log p(digit | x.) + log t(c).
         One datum per rollout holds one candidate path. The first token (0 / 1) is scored for both branches (2D
         targets) and, on the 0-branch, the digit for all ten values: those terms are exact. The rest of the other
         candidates is estimated: branch b ~ S_b / r, digit d ~ q R(0.d) / S_0, weighted so the expectation is the exact
         gradient (test_unbiased).
         Variant (exact_terms_written, --path written): the path is the value the rollout actually wrote, X ~ q
         on-policy, with weight R(X) on its `.` / `0` of 1.0 / tail tokens and qR(0.d) / Q_0 on the digit when X is on
         the 0-branch (Q_0 = sum_d q(0.d)); X off the list trains the first-token head only. Same expectation
         (test_unbiased_written, by enumeration); the datum is then the rollout's own sequence, so anything written
         after the confidence (rlec_rlcr's decision) rides in the same datum.
sampled: RLCR's k = 1: the rollout's own completion, every token weighted by its advantage; its confidence earns
         R(v) if it spells one of the 11 candidates exactly, else 0.
kl     : W * k3(ref, lp) per answer token, k3 = exp(ref - lp) - (ref - lp) - 1; d k3 / d lp = 1 - exp(ref - lp).
"""
import numpy as np


def rlcr_reward(values, y):
    """RLCR's reward for a well-formed completion stating confidence v with correctness y (0.5 each term)."""
    v = np.asarray(values, dtype=np.float64)
    return 0.5 * (1 + y + 1 - (y - v) ** 2)


def exact_terms(logq, y, rng):
    """For one well-formed rollout: (r, first_w [2], branch, digit_w [10] or None, path_w, d) where
    r = sum_c q R is the rollout's reward, first_w the weights on targets (0, 1) at the first confidence token,
    branch the sampled branch (0 -> `0.d`, 1 -> `1.0`), digit_w the weights on the ten digits (0-branch), path_w the
    weight on every other path token, and d the sampled digit (the path is `0.d` or `1.0`). Candidates 0..9 are 0.d,
    10 is 1.0. Returns None when r = 0 (no listed mass: nothing to weight)."""
    q = np.exp(np.asarray(logq, dtype=np.float64))
    qR = q * rlcr_reward(np.r_[np.arange(10) / 10, 1.0], y)
    S0, S1 = qR[:10].sum(), qR[10]
    r = S0 + S1
    if r <= 0:
        return None
    branch = int(rng.random() >= S0 / r)  # P(branch 0) = S0 / r
    if branch == 0:
        d = int(rng.choice(10, p=qR[:10] / S0))
        return r, np.array([S0, S1]), 0, r * qR[:10] / S0, r, d
    return r, np.array([S0, S1]), 1, None, r, None


def expected_coeffs(logq, y):
    """The exact gradient's coefficient on each (position-kind, candidate) term, for test_unbiased: sum_c q R grad log
    of first token, `.`, digit and tail of c."""
    q = np.exp(np.asarray(logq, dtype=np.float64))
    qR = q * rlcr_reward(np.r_[np.arange(10) / 10, 1.0], y)
    out = {("first", 0): qR[:10].sum(), ("first", 1): qR[10], ("dot", 0): qR[:10].sum(), ("dot", 1): qR[10],
           ("one_zero", 1): qR[10], ("tail", 10): qR[10]}
    for d in range(10):
        out[("digit", d)] = qR[d]
        out[("tail", d)] = qR[d]
    return out


def exact_terms_written(logq, y, written):
    """exact_terms with the path = the candidate the rollout wrote (index into the 11, or None when off the list):
    (r, first_w, branch, digit_w, path_w, d); branch None = head only (no path)."""
    q = np.exp(np.asarray(logq, dtype=np.float64))
    R = rlcr_reward(np.r_[np.arange(10) / 10, 1.0], y)
    qR = q * R
    S0, S1 = qR[:10].sum(), qR[10]
    first_w = np.array([S0, S1])
    if written is None:
        return S0 + S1, first_w, None, None, 0.0, None
    if written < 10:
        return S0 + S1, first_w, 0, qR[:10] / q[:10].sum(), float(R[written]), int(written)
    return S0 + S1, first_w, 1, None, float(R[10]), None


def estimator_coeffs(terms):
    """The same terms as expected_coeffs, from one draw of exact_terms."""
    r, first_w, branch, digit_w, path_w, d = terms
    out = {("first", 0): first_w[0], ("first", 1): first_w[1]}
    if branch is None:
        return out
    out[("dot", branch)] = path_w
    if branch == 0:
        for k in range(10):
            out[("digit", k)] = digit_w[k]
        out[("tail", d)] = path_w
    else:
        out[("one_zero", 1)] = path_w
        out[("tail", 10)] = path_w
    return out


def k3_weight(lp, ref, W):
    """CE weight (L = -w lp) of W * k3 at each token, given the policy's and the reference's logprobs."""
    lp, ref = np.asarray(lp, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    return -W * (1 - np.exp(ref - lp))


def test_unbiased(trials=200000, seed=0):
    rng = np.random.default_rng(seed)
    for y in (0.0, 1.0):
        logq = np.log(rng.dirichlet(np.ones(11) * 0.5) * 0.7)  # 30% off the list
        want = expected_coeffs(logq, y)
        got = {}
        for _ in range(trials):
            for k, v in estimator_coeffs(exact_terms(logq, y, rng)).items():
                got[k] = got.get(k, 0.0) + v / trials
        for k, v in want.items():
            assert abs(got.get(k, 0.0) - v) < 0.01 * max(want.values()), (y, k, got.get(k), v)
    print("unbiased: ok")


def test_unbiased_written(seed=0):
    """Exact expectation over X ~ q (11 listed values) plus off the list w.p. 1 - sum q, by enumeration."""
    rng = np.random.default_rng(seed)
    for trial in range(50):
        for y in (0.0, 1.0):
            logq = np.log(rng.dirichlet(np.ones(11) * 0.5) * rng.uniform(0.3, 1.0))
            q = np.exp(logq)
            want = expected_coeffs(logq, y)
            got = {k: (1 - q.sum()) * v for k, v in estimator_coeffs(exact_terms_written(logq, y, None)).items()}
            for c in range(11):
                for k, v in estimator_coeffs(exact_terms_written(logq, y, c)).items():
                    got[k] = got.get(k, 0.0) + q[c] * v
            for k in set(want) | set(got):
                assert abs(got.get(k, 0.0) - want.get(k, 0.0)) < 1e-12, (trial, y, k, got.get(k), want.get(k))
    print("unbiased (written path): ok")


if __name__ == "__main__":
    test_unbiased_written()
    test_unbiased()
