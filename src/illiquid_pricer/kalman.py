"""Per-bond state-space filter: how much should a stale trade still count?

In normalised residual units (residual / sqrt(v_i)) each bond's excess spread is

    state  u_t = phi * u_{t-1} + eta_t,         Var(u) = rho   (stationary)
    print  e_j = u_{t(j)} + eps_j,               Var(eps) = 1 - rho

so total residual variance is 1, ``rho`` is the share that is persistent bond-specific
signal and ``1 - rho`` is one-off print noise. ``phi`` (via its half-life) says how fast
information in an old print decays. Both are estimated by maximum likelihood on pairs of
consecutive prints of the same bond:  Corr(e_1, e_2) = rho * phi^dt.

Prediction after dt days without a print:
    m <- phi^dt m,      P <- phi^(2dt) P + rho (1 - phi^(2dt))
which converges to the prior (0, rho) as dt -> inf: a bond that has not traded for a
year is priced purely from its comparables, with the full cross-sectional uncertainty.

Robustness: innovations are clipped at ``clip`` standard deviations before the update
(a Huber-type robust Kalman filter). A single off-market print moves the state by a
bounded amount; a genuine repricing (e.g. downgrade) is absorbed over a few prints.
"""

from __future__ import annotations

import numpy as np

HALFLIFE_GRID = np.array([1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 270, 365, 730], float)
RHO_GRID = np.linspace(0.05, 0.95, 19)


def estimate_ar_noise(e1: np.ndarray, e2: np.ndarray, dt: np.ndarray, clip: float = 4.0) -> tuple[float, float]:
    """Gaussian ML over a (half-life, rho) grid. Returns (phi, rho)."""
    if e1.size < 30:
        return 0.5 ** (1 / 30), 0.5  # weakly-informative default
    e1 = np.clip(e1, -clip, clip)
    e2 = np.clip(e2, -clip, clip)
    best, arg = -np.inf, (0.5 ** (1 / 30), 0.5)
    for hl in HALFLIFE_GRID:
        phi = 0.5 ** (1 / hl)
        c = RHO_GRID[:, None] * phi ** dt[None, :]          # (R, n)
        c = np.minimum(c, 0.999)
        q = (e1 ** 2 - 2 * c * e1 * e2 + e2 ** 2) / (1 - c ** 2)
        ll = -0.5 * (np.log(1 - c ** 2) + q).sum(axis=1)
        k = int(np.argmax(ll))
        if ll[k] > best:
            best, arg = ll[k], (phi, float(RHO_GRID[k]))
    return arg


class SpreadFilter:
    def __init__(self, n_bonds: int, phi: float, rho: float, clip: float = 3.0) -> None:
        if not (0 < phi < 1 and 0 < rho < 1):
            raise ValueError("phi and rho must be in (0, 1)")
        self.phi, self.rho, self.clip = phi, rho, clip
        self.m = np.zeros(n_bonds)
        self.P = np.full(n_bonds, rho)
        self.last = np.full(n_bonds, -1, dtype=int)   # -1: never observed

    def grow(self, n_bonds: int) -> None:
        extra = n_bonds - self.m.size
        if extra > 0:
            self.m = np.concatenate([self.m, np.zeros(extra)])
            self.P = np.concatenate([self.P, np.full(extra, self.rho)])
            self.last = np.concatenate([self.last, np.full(extra, -1, dtype=int)])

    def predict(self, idx: np.ndarray, day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """State mean/variance for bonds ``idx`` at ``day``; also days since last print (-1 = never)."""
        last = self.last[idx]
        seen = last >= 0
        if np.any(last >= day):
            raise ValueError("filter state contains information from the prediction day or later")
        dt = np.where(seen, day - last, 0)
        f = np.where(seen, self.phi ** dt, 0.0)
        m = f * self.m[idx]
        P = np.where(seen, f ** 2 * self.P[idx] + self.rho * (1 - f ** 2), self.rho)
        return m, P, np.where(seen, dt, -1)

    def update_day(self, day: int, bonds: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Assimilate all prints on ``day``. Returns per-print boolean 'was clipped'."""
        if bonds.size == 0:
            return np.zeros(0, bool)
        ub, inv = np.unique(bonds, return_inverse=True)
        m_p, P_p, _ = self.predict(ub, day)
        S = P_p[inv] + (1 - self.rho)
        innov = e - m_p[inv]
        lim = self.clip * np.sqrt(S)
        clipped = np.abs(innov) > lim
        e_r = m_p[inv] + np.clip(innov, -lim, lim)
        cnt = np.bincount(inv, minlength=ub.size)
        mean_e = np.bincount(inv, weights=e_r, minlength=ub.size) / cnt
        R = (1 - self.rho) / cnt
        K = P_p / (P_p + R)
        self.m[ub] = m_p + K * (mean_e - m_p)
        self.P[ub] = (1 - K) * P_p
        self.last[ub] = day
        return clipped
