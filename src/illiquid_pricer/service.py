"""Quote API: turns raw predictions + conformal multipliers into a priced valuation.

Every quote satisfies (and the tests assert):
  * spread_lo <= spread_mid <= spread_hi, all > 0
  * price_lo <= price_mid <= price_hi
  * price_lo == price(spread_hi) and price_hi == price(spread_lo)   (exact quantile mapping,
    valid because the price is strictly decreasing in the z-spread)
  * intervals are nested: level a < level b  =>  interval_a is inside interval_b
"""

from __future__ import annotations

import numpy as np

from .bond import price_many
from .conformal import MondrianConformal
from .engine import PricingEngine
from .backtest import GROUP_NAMES


def quote(engine: PricingEngine, conf: MondrianConformal, bonds: np.ndarray, day: int) -> list[dict]:
    bonds = np.atleast_1d(np.asarray(bonds, dtype=int))
    p = engine.predict(bonds, day)
    mult = conf.multipliers(day)[p.group]                     # (n, L)
    levels = conf.levels
    days = np.full(bonds.size, day)
    T = engine.book.ttm(bonds, engine.md.dates[days])
    cpn = engine.book.coupon[bonds]
    mid = price_many(engine.md.curves, days, T, cpn, np.exp(p.mu))
    out = []
    # price every interval edge in one vectorised call
    edges_lo = p.mu[:, None] - mult * p.sigma[:, None]
    edges_hi = p.mu[:, None] + mult * p.sigma[:, None]
    rep = lambda a: np.repeat(a, levels.size)
    px_tight = price_many(engine.md.curves, rep(days), rep(T), rep(cpn), np.exp(edges_lo.ravel())).clean.reshape(mult.shape)
    px_wide = price_many(engine.md.curves, rep(days), rep(T), rep(cpn), np.exp(edges_hi.ravel())).clean.reshape(mult.shape)
    for k, b in enumerate(bonds):
        intervals = {}
        for i, lv in enumerate(levels):
            intervals[f"{lv:.2f}"] = {
                "spread_bps": [float(np.exp(edges_lo[k, i]) * 1e4), float(np.exp(edges_hi[k, i]) * 1e4)],
                "clean_price": [float(px_wide[k, i]), float(px_tight[k, i])],
            }
        w95 = intervals.get("0.95", intervals[f"{levels[-1]:.2f}"])["clean_price"]
        out.append({
            "bond_id": str(engine.book.bond_id[b]),
            "valuation_date": str(engine.md.dates[day]),
            "fair_spread_bps": float(np.exp(p.mu[k]) * 1e4),
            "clean_price": float(mid.clean[k]),
            "dirty_price": float(mid.dirty[k]),
            "accrued": float(mid.accrued[k]),
            "spread_duration": float(mid.spread_duration[k]),
            "dv01": float(mid.dv01[k]),
            "log_spread_sd": float(p.sigma[k]),
            "comparables_only_spread_bps": float(np.exp(p.mu_matrix[k]) * 1e4),
            "days_since_last_trade": None if p.staleness[k] < 0 else int(p.staleness[k]),
            "calibration_group": GROUP_NAMES[p.group[k]],
            "price_uncertainty_95_pts": float(w95[1] - w95[0]),
            "intervals": intervals,
        })
    return out
