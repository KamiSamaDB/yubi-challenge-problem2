"""Risk-free zero curve bootstrapped from US Treasury constant-maturity par yields.

Conventions
-----------
* CMT yields are bond-equivalent (semi-annual compounding) par yields.
* Tenors <= 1y are bills: treated as semi-annual zero yields, DF = (1 + y/2)^(-2t).
* Tenors > 1y: par yields are linearly interpolated onto a 6-month grid and
  discount factors are bootstrapped sequentially from the par-bond condition
      (c/2) * sum_{k<=n} DF_k + DF_n = 1.
* Interpolation is linear in log-discount-factor (piecewise-flat forwards),
  which guarantees positive forwards whenever the bootstrapped DFs are decreasing,
  and keeps exact parity at every grid node.
"""

from __future__ import annotations

import numpy as np


class ZeroCurve:
    __slots__ = ("times", "log_df")

    def __init__(self, times: np.ndarray, log_df: np.ndarray) -> None:
        times = np.asarray(times, dtype=float)
        log_df = np.asarray(log_df, dtype=float)
        if times.ndim != 1 or times.shape != log_df.shape or times.size < 2:
            raise ValueError("times/log_df must be 1-D arrays of equal length >= 2")
        if times[0] != 0.0 or log_df[0] != 0.0:
            raise ValueError("curve must start at t=0 with DF=1")
        if np.any(np.diff(times) <= 0):
            raise ValueError("curve knots must be strictly increasing")
        if not np.all(np.isfinite(log_df)):
            raise ValueError("non-finite discount factors")
        self.times = times
        self.log_df = log_df

    # ------------------------------------------------------------------
    def log_discount(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        out = np.interp(t, self.times, self.log_df)
        # flat-forward extrapolation beyond the last knot
        last_fwd = -(self.log_df[-1] - self.log_df[-2]) / (self.times[-1] - self.times[-2])
        beyond = t > self.times[-1]
        if np.any(beyond):
            out = np.where(beyond, self.log_df[-1] - last_fwd * (t - self.times[-1]), out)
        return out

    def discount(self, t: np.ndarray) -> np.ndarray:
        return np.exp(self.log_discount(t))

    def zero_rate(self, t: np.ndarray) -> np.ndarray:
        """Continuously-compounded zero rate."""
        t = np.asarray(t, dtype=float)
        safe = np.where(t > 1e-12, t, 1e-12)
        return -self.log_discount(safe) / safe

    # ------------------------------------------------------------------
    @classmethod
    def bootstrap(cls, tenors: np.ndarray, par_yields: np.ndarray) -> "ZeroCurve":
        tenors = np.asarray(tenors, dtype=float)
        y = np.asarray(par_yields, dtype=float)
        ok = np.isfinite(y)
        tenors, y = tenors[ok], y[ok]
        if tenors.size < 3:
            raise ValueError("need at least 3 valid tenors to bootstrap")
        order = np.argsort(tenors)
        tenors, y = tenors[order], y[order]

        bill = tenors <= 1.0 + 1e-12
        if not np.any(bill):
            raise ValueError("need at least one bill tenor (<=1y)")
        t_knots = [0.0] + list(tenors[bill])
        l_knots = [0.0] + list(-2.0 * tenors[bill] * np.log1p(y[bill] / 2.0))

        def ldf_bill(t: float) -> float:
            return float(np.interp(t, t_knots, l_knots)) if t <= t_knots[-1] else \
                l_knots[-1] * t / t_knots[-1]

        if t_knots[-1] < 1.0 - 1e-12:
            # extend bills to 1y with flat zero rate so the coupon grid is anchored
            t_knots.append(1.0)
            l_knots.append(ldf_bill(1.0))

        running = np.exp(ldf_bill(0.5)) + np.exp(ldf_bill(1.0))

        grid = np.arange(1.5, tenors.max() + 1e-9, 0.5)
        par = np.interp(grid, tenors, y)
        for T, c in zip(grid, par):
            df = (1.0 - 0.5 * c * running) / (1.0 + 0.5 * c)
            if not (0.0 < df < 1.5):
                raise ValueError(f"bootstrap failed at {T}y (df={df})")
            t_knots.append(float(T))
            l_knots.append(float(np.log(df)))
            running += df
        return cls(np.array(t_knots), np.array(l_knots))
