"""Evaluation metrics: point accuracy, calibration and sharpness, by segment.

Scoring rules used
------------------
* Coverage: share of realised prints inside the interval (should equal the nominal level).
* Width: mean interval width in bps of spread and in price points (sharpness).
* Winkler / interval score (Gneiting & Raftery 2007), a *proper* scoring rule:
      IS_a = (u - l) + (2/a)(l - y)1{y<l} + (2/a)(y - u)1{y>u}
  It rewards narrow intervals but punishes misses, so it cannot be gamed by either
  over- or under-confidence.
* PIT histogram of the raw Gaussian model: flat == calibrated, U-shape == over-confident,
  hump == under-confident.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from .backtest import GROUP_NAMES, BacktestResult, gaussian_mults
from .engine import PricingEngine

STALE_BUCKETS = (("0-1d", 0, 1), ("2-5d", 2, 5), ("6-20d", 6, 20), ("21-60d", 21, 60),
                 ("61d+", 61, 10 ** 9), ("never traded", -1, -1))


def stale_bucket_masks(stale: np.ndarray) -> dict[str, np.ndarray]:
    return {name: (stale == -1) if lo == -1 else ((stale >= lo) & (stale <= hi))
            for name, lo, hi in STALE_BUCKETS}


def interval_score(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def compute_metrics(res: BacktestResult, engine: PricingEngine, stress_windows: dict[str, tuple] | None = None) -> dict:
    md = engine.md
    L = res.levels
    y, mu, sig = res.y, res.mu, res.sigma
    s = np.exp(y) * 1e4
    last = np.where(np.isfinite(res.mu_last), res.mu_last, res.mu_matrix)  # last print, else matrix
    preds = {"engine": mu, "matrix_only": res.mu_matrix, "last_print": last}
    z = np.abs(y - mu) / sig
    gm = gaussian_mults(L)
    gm_matrix_z = np.abs(y - res.mu_matrix) / res.sigma_matrix

    price_obs = engine.to_prices(res.bond, res.day, y)
    out: dict = {"n_predictions": int(y.size),
                 "n_days": int(np.unique(res.day).size),
                 "n_bonds_quoted": int(np.unique(res.bond).size),
                 "test_period": [str(md.dates[res.day.min()]), str(md.dates[res.day.max()])],
                 "share_conformal_fallback": float(res.used_fallback.mean())}

    # ---- point accuracy ------------------------------------------------
    pt = {}
    for name, p in preds.items():
        err_bps = (np.exp(p) - np.exp(y)) * 1e4
        price_p = engine.to_prices(res.bond, res.day, p)
        pt[name] = {"mae_bps": float(np.mean(np.abs(err_bps))),
                    "median_ae_bps": float(np.median(np.abs(err_bps))),
                    "rmse_bps": float(np.sqrt(np.mean(err_bps ** 2))),
                    "mae_rel_pct": float(np.mean(np.abs(np.exp(p - y) - 1)) * 100),
                    "mae_price": float(np.mean(np.abs(price_p - price_obs)))}
        if np.isfinite(res.y_true).any():
            pt[name]["mae_vs_latent_fair_bps"] = float(np.nanmean(np.abs(np.exp(p) - np.exp(res.y_true))) * 1e4)
    out["point_accuracy"] = pt

    # ---- calibration ------------------------------------------------------
    cal = {"levels": L.tolist(),
           "engine_conformal": [float((z <= res.mult[:, i]).mean()) for i in range(L.size)],
           "engine_gaussian": [float((z <= gm[i]).mean()) for i in range(L.size)],
           "matrix_gaussian": [float((gm_matrix_z <= gm[i]).mean()) for i in range(L.size)]}
    widths = {}
    for i, lv in enumerate(L):
        h = res.mult[:, i] * sig
        lo_s, hi_s = np.exp(mu - h), np.exp(mu + h)
        p_hi = engine.to_prices(res.bond, res.day, mu - h)   # tighter spread -> higher price
        p_lo = engine.to_prices(res.bond, res.day, mu + h)
        a = 1 - lv
        widths[f"{lv:.2f}"] = {
            "coverage": cal["engine_conformal"][i],
            "coverage_excl_injected_outliers": float((z <= res.mult[:, i])[~res.outlier].mean()),
            "price_interval_coverage": float(((price_obs >= p_lo - 1e-9) & (price_obs <= p_hi + 1e-9)).mean()),
            "mean_width_bps": float(np.mean(hi_s - lo_s) * 1e4),
            "median_width_bps": float(np.median(hi_s - lo_s) * 1e4),
            "mean_width_price": float(np.mean(p_hi - p_lo)),
            "interval_score_bps": float(np.mean(interval_score(lo_s, hi_s, np.exp(y), a)) * 1e4),
            "gaussian_interval_score_bps": float(np.mean(interval_score(
                np.exp(mu - gm[i] * sig), np.exp(mu + gm[i] * sig), np.exp(y), a)) * 1e4),
        }
    cal["by_level"] = widths
    pit = NormalDist()
    u = np.array([pit.cdf(v) for v in ((y - mu) / sig)[:: max(1, y.size // 20000)]])
    cal["pit_histogram_raw_gaussian"] = np.histogram(u, bins=10, range=(0, 1))[0].tolist()
    if np.isfinite(res.y_true).any():
        i90 = list(L).index(0.9)
        zt = np.abs(res.y_true - mu) / sig
        cal["coverage90_of_latent_fair_value"] = float((zt <= res.mult[:, i90]).mean())
    out["calibration"] = cal

    # ---- segments -------------------------------------------------------
    i90 = list(L).index(0.9)
    cover90 = z <= res.mult[:, i90]
    width90 = (np.exp(mu + res.mult[:, i90] * sig) - np.exp(mu - res.mult[:, i90] * sig)) * 1e4

    def seg(mask):
        if mask.sum() == 0:
            return None
        return {"n": int(mask.sum()),
                "coverage90": float(cover90[mask].mean()),
                "coverage90_gaussian": float((z[mask] <= gm[i90]).mean()),
                "mean_width90_bps": float(width90[mask].mean()),
                "mean_spread_bps": float(s[mask].mean()),
                **{f"mae_bps_{k}": float(np.mean(np.abs(np.exp(p[mask]) - np.exp(y[mask]))) * 1e4)
                   for k, p in preds.items()}}

    out["by_staleness"] = {k: seg(m) for k, m in stale_bucket_masks(res.staleness).items()}
    out["by_group"] = {GROUP_NAMES[g]: seg(res.group == g) for g in range(len(GROUP_NAMES))}
    rating = engine.book.rating[res.bond]
    from .marketdata import RATINGS
    out["by_rating"] = {r: seg(rating == k) for k, r in enumerate(RATINGS)}
    if stress_windows:
        st = {}
        for name, (d0, d1, sector) in stress_windows.items():
            m = (md.dates[res.day] >= np.datetime64(d0)) & (md.dates[res.day] <= np.datetime64(d1))
            if sector is not None:
                m &= engine.book.sector[res.bond] == sector
            st[name] = seg(m) | {"window": [str(d0), str(d1)]} if m.any() else None
        out["stress_windows"] = st
    out["estimated_dynamics"] = {
        "phi_halflife_days_median": float(np.median([np.log(0.5) / np.log(p) for _, p, _ in res.phi_rho])),
        "rho_median": float(np.median([r for _, _, r in res.phi_rho])),
    }
    return out
