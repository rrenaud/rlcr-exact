"""Online isotonic calibration of the stated confidence, co-learned with the policy (train_frozen.py --pava-half-life).

The Brier term of RLCR's reward is scored through a monotone map T of the stated confidence instead of the confidence
itself: a well-formed completion stating c with correctness y earns 0.5 * (1 + y + 1 - (y - T(c))^2). One reward,
not a blend of raw and calibrated Brier. T is a table over the candidate set's distinct values (11 for rlcr11), so the
exact objective sum_j q_j R(T(c_j), y) and the sampled arm's draws re-score the candidates through it unchanged; T is
never differentiated.

T is weighted PAVA over decayed per-value statistics: each step, every bin's count N_v and label sum S_v decay by
gamma = 2^(-1/half_life) and gain the step's rollouts' probability on that value, N_v += sum_i q_iv, S_v += sum_i q_iv y_i
(the exact expected counts under confidence sampling; q is the listed probability, not renormalised, as the
objective treats unlisted mass). The fit adds an identity prior of `prior` pseudo-counts at each value, at fit time
only, so a value with no data maps to itself and an empty tracker is the identity (step 1 is RLCR's reward).

Order (the caller's): score the step with the table fitted before it (frozen for the whole step), update the policy,
then add the step's detached q and labels and refit. A rollout's own label never enters the table that scores it.
"""
import math

import torch


def pava(y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted isotonic (non-decreasing) least-squares fit of y with weights w > 0: pool adjacent violators."""
    blocks = []  # [mean, weight, size]
    for yi, wi in zip(y.tolist(), w.tolist()):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, n2 = blocks.pop()
            m1, w1, n1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return torch.tensor([m for m, _, n in blocks for _ in range(n)], dtype=y.dtype)


class OnlineIsotonic:
    """Decayed per-value statistics and their PAVA fit. values: [K] the candidates' stated confidences (repeats allowed:
    spellings of one value share a bin)."""

    def __init__(self, values: torch.Tensor, half_life: float, prior: float = 5.0):
        self.bins, self.index = torch.unique(values.double().cpu(), sorted=True, return_inverse=True)  # [B], [K]
        self.member = torch.zeros(len(self.bins), len(values), dtype=torch.float64)  # [B, K]: candidate k spells bin b
        self.member[self.index, torch.arange(len(values))] = 1.0
        self.gamma, self.prior = 2.0 ** (-1.0 / half_life), prior
        self.n = torch.zeros(len(self.bins), dtype=torch.float64)
        self.s = torch.zeros(len(self.bins), dtype=torch.float64)
        self.updates = 0
        self.table = self.fit()

    def fit(self) -> torch.Tensor:
        """[B] the map at each bin value: PAVA on the decayed means with the identity prior added."""
        n = self.n + self.prior
        return pava((self.s + self.prior * self.bins) / n, n)

    def candidate_values(self, device=None) -> torch.Tensor:
        """[K] T(c_k) for each candidate, from the current (frozen) table: pass in place of the raw values to the reward."""
        return self.table[self.index].float().to(device)

    def calibrate(self, c):
        """T at arbitrary confidences in [0, 1] (parsed text, expected confidence): linear between bin values."""
        x = torch.as_tensor(c, dtype=torch.float64).clamp(0, 1)
        i = torch.searchsorted(self.bins, x).clamp(1, len(self.bins) - 1)
        lo, hi = self.bins[i - 1], self.bins[i]
        t = ((x - lo) / (hi - lo)).clamp(0, 1)
        return self.table[i - 1] * (1 - t) + self.table[i] * t

    def update(self, q: torch.Tensor, y: torch.Tensor):
        """One step's rollouts: q [rows, K] listed candidate probabilities (detached, before the update), y [rows]
        labels. Decays the statistics once, adds the rows, refits."""
        q = q.detach().double().cpu() @ self.member.T  # [rows, B]
        y = y.detach().double().cpu()
        self.n = self.gamma * self.n + q.sum(0)
        self.s = self.gamma * self.s + (q * y[:, None]).sum(0)
        self.updates += 1
        self.table = self.fit()

    def summary(self) -> dict:
        """For the log: the table, effective counts, and the number of PAVA blocks (pooled plateaus)."""
        t = self.table
        return dict(pava_table=[round(v, 4) for v in t.tolist()], pava_n=[round(v, 1) for v in self.n.tolist()],
                    pava_blocks=int(1 + (t[1:] - t[:-1] > 1e-12).sum().item()),
                    pava_gap=round((t - self.bins).abs().mul(self.n).sum().item() / max(self.n.sum().item(), 1e-12), 4))

    def state_dict(self) -> dict:
        return dict(n=self.n, s=self.s, updates=self.updates, gamma=self.gamma, prior=self.prior, bins=self.bins)

    def load_state_dict(self, st: dict):
        assert torch.equal(st["bins"], self.bins) and math.isclose(st["gamma"], self.gamma) and st["prior"] == self.prior, \
            "resume state's PAVA settings differ from this run's"
        self.n, self.s, self.updates = st["n"], st["s"], st["updates"]
        self.table = self.fit()
