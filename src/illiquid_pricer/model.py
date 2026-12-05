"""Robust heteroskedastic Bayesian linear model for excess log-spreads.

Model
-----
    y_j = x_j' beta + e_j,      e_j ~ N(0, v(z_j)),   v(z) = exp(z' gamma)
    beta ~ N(0, lambda^-1 I)    (intercept unpenalised)

Estimation (iteratively re-weighted least squares):
  1. GLS ridge step with weights w_j = decay_j * huber_j / v_j   -> posterior mean of beta
  2. log-variance regression  log r_j^2 = z_j' gamma + c         -> heteroskedastic v
     (E[log chi2_1] = -1.2704, then a robust median rescale so median(r^2/v) matches
      the chi2_1 median 0.4549 — protects against heavy tails)
  3. Huber weights  min(1, k / |r_j / sqrt(v_j)|)                 -> bounded influence of
     fat-finger prints on the coefficients

Output per bond: mean  x'beta,  epistemic variance  x' Sigma x  (Sigma = posterior
covariance), and aleatoric variance v(z). Everything is closed form: a fit on ~10k
trades x 17 features is a 17x17 solve (sub-millisecond), so no GPU is warranted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LOG_CHI2_MEAN = -1.2703628454614782
CHI2_1_MEDIAN = 0.45493642311957283


def _weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


@dataclass
class CrossSectionModel:
    ridge_lambda: float = 2.0
    huber_k: float = 2.5
    iters: int = 4
    beta: np.ndarray | None = None
    cov: np.ndarray | None = None
    gamma: np.ndarray | None = None

    def fit(self, X: np.ndarray, Z: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> "CrossSectionModel":
        n, p = X.shape
        if n < 2 * p:
            raise ValueError(f"too few observations ({n}) for {p} features")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y)) and np.all(np.isfinite(Z))):
            raise ValueError("non-finite training data")
        w = np.ones(n) if w is None else np.asarray(w, float)
        pen = self.ridge_lambda * np.eye(p)
        pen[0, 0] = 1e-8
        q = Z.shape[1]
        zpen = 1e-3 * np.eye(q)
        log_v = np.zeros(n)
        hub = np.ones(n)
        for _ in range(self.iters):
            W = w * hub * np.exp(-log_v)
            A = X.T @ (X * W[:, None]) + pen
            beta = np.linalg.solve(A, X.T @ (W * y))
            r = y - X @ beta
            wz = w * hub
            gamma = np.linalg.solve(Z.T @ (Z * wz[:, None]) + zpen,
                                    Z.T @ (wz * (np.log(r ** 2 + 1e-12) - LOG_CHI2_MEAN)))
            log_v = Z @ gamma
            scale = _weighted_median(r ** 2 * np.exp(-log_v), w) / CHI2_1_MEDIAN
            gamma[0] += np.log(scale)
            log_v = Z @ gamma
            e = np.abs(r) * np.exp(-0.5 * log_v)
            hub = np.minimum(1.0, self.huber_k / np.maximum(e, 1e-12))
        W = w * hub * np.exp(-log_v)
        A = X.T @ (X * W[:, None]) + pen
        self.beta = np.linalg.solve(A, X.T @ (W * y))
        self.cov = np.linalg.inv(A)
        self.gamma = gamma
        return self

    def predict(self, X: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean, epistemic variance, aleatoric variance)."""
        if self.beta is None:
            raise RuntimeError("model not fitted")
        mean = X @ self.beta
        epi = np.einsum("ij,jk,ik->i", X, self.cov, X)
        ale = np.exp(Z @ self.gamma)
        return mean, epi, ale
