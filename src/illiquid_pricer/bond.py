"""Deterministic, vectorised fixed-rate bullet bond math (per 100 face).

Conventions
-----------
* Time is measured in years as ACT/365.25 between settlement and payment dates.
* Coupons are paid ``freq`` times a year on a regular schedule rolled backward from
  maturity; the first (possibly short) period determines accrued interest, so
  accrued = (c/freq) * (fraction of current period elapsed)  in [0, c/freq).
* The credit spread is a continuously-compounded *z-spread* over the risk-free
  zero curve:  dirty(z) = sum_k CF_k * DF(t_k) * exp(-z t_k).
  dirty(z) is strictly decreasing and convex in z, which is the property that lets
  us map any spread quantile to the matching price quantile exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curve import ZeroCurve

DAYS_PER_YEAR = 365.25


def year_frac(d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
    return (np.asarray(d1, "datetime64[D]") - np.asarray(d0, "datetime64[D]")).astype(float) / DAYS_PER_YEAR


@dataclass(frozen=True)
class CashFlows:
    times: np.ndarray    # (N, M) years, padded with 0 where amount is 0
    amounts: np.ndarray  # (N, M) per 100 face
    accrued: np.ndarray  # (N,)


def cashflows(T: np.ndarray, coupon: np.ndarray, freq: int = 2) -> CashFlows:
    """Cash-flow matrix for bullet bonds with ``T`` years to maturity, annual ``coupon`` (decimal)."""
    T = np.atleast_1d(np.asarray(T, dtype=float))
    coupon = np.broadcast_to(np.atleast_1d(np.asarray(coupon, dtype=float)), T.shape)
    if np.any(~np.isfinite(T)) or np.any(T <= 0):
        raise ValueError("bond has matured or has invalid time to maturity")
    if np.any(coupon < 0) or np.any(~np.isfinite(coupon)):
        raise ValueError("coupon must be finite and non-negative")
    n = np.maximum(np.ceil(T * freq - 1e-9).astype(int), 1)
    M = int(n.max())
    k = np.arange(M)[None, :]
    valid = k < n[:, None]
    times = np.where(valid, T[:, None] - (n[:, None] - 1 - k) / freq, 0.0)
    amounts = np.where(valid, 100.0 * coupon[:, None] / freq, 0.0)
    amounts[np.arange(T.size), n - 1] += 100.0
    t_first = T - (n - 1) / freq
    accrued = 100.0 * coupon / freq * np.clip(1.0 - t_first * freq, 0.0, 1.0)
    return CashFlows(times, amounts, accrued)


def _pv(cf: CashFlows, log_df: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    disc = cf.amounts * np.exp(log_df - z[:, None] * cf.times)
    return disc.sum(axis=1), (cf.times * disc).sum(axis=1)


@dataclass(frozen=True)
class PriceResult:
    clean: np.ndarray
    dirty: np.ndarray
    accrued: np.ndarray
    spread_duration: np.ndarray  # -(1/P) dP/dz, years
    dv01: np.ndarray             # price change per +1bp spread, per 100 face (positive number)


def price_from_spread(curve: ZeroCurve, T, coupon, z, freq: int = 2) -> PriceResult:
    cf = cashflows(T, coupon, freq)
    z = np.broadcast_to(np.asarray(z, dtype=float), cf.accrued.shape).astype(float)
    dirty, tw = _pv(cf, curve.log_discount(cf.times), z)
    return PriceResult(dirty - cf.accrued, dirty, cf.accrued, tw / dirty, tw * 1e-4)


def spread_from_price(curve: ZeroCurve, T, coupon, clean, freq: int = 2,
                      lo: float = -0.05, hi: float = 3.0, tol: float = 1e-12,
                      max_iter: int = 100) -> np.ndarray:
    """Invert clean price -> z-spread by safeguarded Newton (bisection fallback).

    Returns NaN where no spread in [lo, hi] reproduces the price.
    """
    cf = cashflows(T, coupon, freq)
    clean = np.broadcast_to(np.asarray(clean, dtype=float), cf.accrued.shape)
    target = clean + cf.accrued
    log_df = curve.log_discount(cf.times)
    n = target.size
    a = np.full(n, lo)
    b = np.full(n, hi)
    pa, _ = _pv(cf, log_df, a)
    pb, _ = _pv(cf, log_df, b)
    solvable = np.isfinite(target) & (target <= pa) & (target >= pb)
    z = np.full(n, 0.02)
    for _ in range(max_iter):
        p, tw = _pv(cf, log_df, z)
        f = p - target
        # maintain bracket: price decreasing in z
        a = np.where(f > 0, z, a)
        b = np.where(f <= 0, z, b)
        step = np.where(tw > 0, f / np.maximum(tw, 1e-300), 0.0)
        z_new = z + step
        out = (z_new <= a) | (z_new >= b) | ~np.isfinite(z_new)
        z_new = np.where(out, 0.5 * (a + b), z_new)
        if np.all(np.abs(z_new - z)[solvable] < tol):
            z = z_new
            break
        z = z_new
    return np.where(solvable, z, np.nan)


def price_many(curves: list[ZeroCurve], day: np.ndarray, T, coupon, z, freq: int = 2) -> PriceResult:
    """Price bonds that each settle on a (possibly different) market day."""
    day = np.asarray(day, dtype=int)
    T = np.broadcast_to(np.asarray(T, float), day.shape)
    coupon = np.broadcast_to(np.asarray(coupon, float), day.shape)
    z = np.broadcast_to(np.asarray(z, float), day.shape)
    outs = {k: np.empty(day.shape) for k in ("clean", "dirty", "accrued", "spread_duration", "dv01")}
    for d in np.unique(day):
        m = day == d
        r = price_from_spread(curves[d], T[m], coupon[m], z[m], freq)
        for k in outs:
            outs[k][m] = getattr(r, k)
    return PriceResult(**outs)


def spread_many(curves: list[ZeroCurve], day: np.ndarray, T, coupon, clean, freq: int = 2) -> np.ndarray:
    day = np.asarray(day, dtype=int)
    T = np.broadcast_to(np.asarray(T, float), day.shape)
    coupon = np.broadcast_to(np.asarray(coupon, float), day.shape)
    clean = np.broadcast_to(np.asarray(clean, float), day.shape)
    out = np.empty(day.shape)
    for d in np.unique(day):
        m = day == d
        out[m] = spread_from_price(curves[d], T[m], coupon[m], clean[m], freq)
    return out
