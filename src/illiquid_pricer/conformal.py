"""Distribution-free calibration of the model's uncertainty.

Split conformal prediction (Vovk et al.; Lei et al. 2018) with normalised scores
    s_j = |y_j - mu_j| / sigma_j
computed strictly out-of-sample. For n exchangeable calibration scores the interval
    mu +/- q * sigma,   q = the ceil((n+1)(1-alpha))-th smallest score
satisfies  P(y in interval) >= 1 - alpha  in finite samples, *whatever* the true error
distribution and however misspecified mu/sigma are. sigma only shapes the interval
(wide for stale, small, high-yield bonds), the guarantee comes from the ranks.

Mondrian conformal: a separate calibration set per group (IG/HY x liquid/illiquid)
gives the guarantee *within* each group, so illiquid bonds cannot be under-covered while
liquid ones are over-covered and the average still looks fine.

Adaptive conformal inference (Gibbs & Candes 2021): markets are not exchangeable
(regime shifts), so each group/level tracks an effective alpha_t:
    alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
which guarantees long-run average miscoverage -> alpha under arbitrary drift.
"""

from __future__ import annotations

from collections import deque
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-valid quantile; +inf when n is too small for the requested level."""
    n = scores.size
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    if k < 1:
        return 0.0
    return float(np.partition(scores, k - 1)[k - 1])


def gaussian_multiplier(alpha: float) -> float:
    return _N.inv_cdf(1 - min(max(alpha, 1e-12), 1.0) / 2)


class MondrianConformal:
    def __init__(self, levels, n_groups: int, window: int, min_n: int, gamma: float) -> None:
        self.levels = np.asarray(levels, float)
        if np.any(np.diff(self.levels) <= 0):
            raise ValueError("levels must be strictly increasing")
        self.target_alpha = 1 - self.levels
        self.n_groups, self.window, self.min_n, self.gamma = n_groups, window, min_n, gamma
        self.alpha_eff = np.tile(self.target_alpha, (n_groups, 1))
        self._buf: deque[tuple[int, np.ndarray, np.ndarray]] = deque()

    def multipliers(self, day: int) -> np.ndarray:
        """(G, L) interval half-widths in sigma units, nested across levels."""
        while self._buf and self._buf[0][0] < day - self.window:
            self._buf.popleft()
        if self._buf:
            g_all = np.concatenate([b[1] for b in self._buf])
            s_all = np.concatenate([b[2] for b in self._buf])
        else:
            g_all = s_all = np.zeros(0)
        out = np.empty((self.n_groups, self.levels.size))
        for g in range(self.n_groups):
            s = s_all[g_all == g]
            for li, a in enumerate(self.alpha_eff[g]):
                gauss = gaussian_multiplier(a)
                if s.size < self.min_n:
                    out[g, li] = gauss
                else:
                    q = conformal_quantile(s, a)
                    # infinite quantile -> fall back to the larger of the Gaussian value
                    # and the worst score seen (finite, conservative, still nested)
                    out[g, li] = q if np.isfinite(q) else max(gauss, float(s.max()))
            out[g] = np.maximum.accumulate(out[g])  # nested intervals across levels
        return out

    def observe(self, day: int, groups: np.ndarray, scores: np.ndarray, used: np.ndarray) -> None:
        """Record out-of-sample scores of ``day`` and take one ACI step per group.

        ``used`` is the (G, L) multiplier matrix that was quoted for that day.
        """
        if scores.size == 0:
            return
        self._buf.append((day, groups.copy(), scores.copy()))
        for g in np.unique(groups):
            s = scores[groups == g]
            err = (s[:, None] > used[g][None, :]).mean(axis=0)
            self.alpha_eff[g] = np.clip(self.alpha_eff[g] + self.gamma * (self.target_alpha - err),
                                        1e-4, 0.9)
