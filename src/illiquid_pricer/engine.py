"""Inference engine: fits on history strictly before ``day`` and quotes bonds on ``day``.

Look-ahead discipline (tested):
  * model fit uses trades with  fit_day - train_window <= day_j < fit_day
  * the filter is advanced one day at a time *after* that day's quotes are produced
  * the rating index enters with a publication lag (``index_lag`` days)
  * the Treasury curve of the quote day is used only to convert spread -> price
    (Treasuries are liquid and observable intraday)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bond import price_many, spread_many
from .config import EngineConfig
from .data_io import BondBook, TradeTape
from .features import mean_design, var_design
from .kalman import SpreadFilter, estimate_ar_noise
from .marketdata import IS_HY, MarketData
from .model import CrossSectionModel


def prepare_log_spreads(md: MarketData, book: BondBook, tape: TradeTape) -> tuple[TradeTape, np.ndarray]:
    """Invert every clean price to a z-spread; drop prints that cannot be priced."""
    dates = md.dates[tape.day]
    T = book.ttm(tape.bond, dates)
    alive = T > 1e-3
    z = np.full(len(tape), np.nan)
    z[alive] = spread_many(md.curves, tape.day[alive], T[alive], book.coupon[tape.bond[alive]],
                           tape.clean_price[alive])
    ok = np.isfinite(z) & (z > 1e-5)
    return tape.subset(ok), np.log(z[ok])


@dataclass
class RawPrediction:
    mu: np.ndarray          # predictive median of log z-spread of a print on `day`
    sigma: np.ndarray       # predictive sd of that log-spread (model-based, pre-conformal)
    sigma_fair: np.ndarray  # sd of the latent fair log-spread (excludes print noise)
    mu_matrix: np.ndarray   # comparables-only estimate (no bond-specific history)
    sigma_matrix: np.ndarray
    staleness: np.ndarray   # business days since last print, -1 = never traded
    group: np.ndarray       # Mondrian calibration group


class PricingEngine:
    def __init__(self, md: MarketData, book: BondBook, cfg: EngineConfig = EngineConfig()) -> None:
        self.md, self.book, self.cfg = md, book, cfg
        self.model = CrossSectionModel(cfg.ridge_lambda, cfg.huber_k, cfg.irls_iters)
        self.filter: SpreadFilter | None = None
        self.next_day: int | None = None     # filter contains all information before this day
        self._tape: TradeTape | None = None
        self._logs: np.ndarray | None = None

    # ------------------------------------------------------------------ data
    def attach(self, tape: TradeTape, log_spread: np.ndarray) -> None:
        self._tape, self._logs = tape, log_spread
        self._day_start = np.searchsorted(tape.day, np.arange(len(self.md) + 1))

    def _day_slice(self, d0: int, d1: int) -> slice:
        return slice(self._day_start[max(d0, 0)], self._day_start[min(d1, len(self.md))])

    def _features(self, bonds: np.ndarray, day: np.ndarray):
        dates = self.md.dates[day]
        T = self.book.ttm(bonds, dates)
        age = self.book.age(bonds, dates)
        return mean_design(self.book, bonds, T, age), var_design(self.book, bonds, T)

    def _index(self, bonds: np.ndarray, day: np.ndarray) -> np.ndarray:
        d = np.maximum(np.asarray(day) - self.cfg.index_lag, 0)
        return np.log(self.md.oas[d, self.book.rating[bonds]])

    def _residuals(self, bonds: np.ndarray, day: np.ndarray, logs: np.ndarray) -> np.ndarray:
        X, Z = self._features(bonds, day)
        mean, _, ale = self.model.predict(X, Z)
        return (logs - self._index(bonds, day) - mean) / np.sqrt(ale)

    # ------------------------------------------------------------------ fit
    def fit(self, day: int) -> None:
        cfg = self.cfg
        lo = max(day - cfg.train_window, cfg.index_lag)
        sl = self._day_slice(lo, day)
        bonds, tdays, logs = self._tape.bond[sl], self._tape.day[sl], self._logs[sl]
        if np.any(tdays >= day):
            raise AssertionError("look-ahead: training data from the fit day or later")
        X, Z = self._features(bonds, tdays)
        y = logs - self._index(bonds, tdays)
        w = 0.5 ** ((day - tdays) / cfg.time_decay_halflife)
        self.model.fit(X, Z, y, w)

        # bond-specific dynamics from consecutive prints of the same bond
        e = self._residuals(bonds, tdays, logs)
        o = np.lexsort((tdays, bonds))
        b_o, d_o, e_o = bonds[o], tdays[o], e[o]
        same = b_o[1:] == b_o[:-1]
        phi, rho = estimate_ar_noise(e_o[:-1][same], e_o[1:][same], (d_o[1:] - d_o[:-1])[same].astype(float))

        self.filter = SpreadFilter(len(self.book), phi, rho, cfg.innovation_clip)
        for d in range(lo, day):
            s = self._day_slice(d, d + 1)
            if s.stop > s.start:
                self.filter.update_day(d, self._tape.bond[s], e[s.start - sl.start: s.stop - sl.start])
        self.next_day = day

    def advance(self, day: int) -> None:
        """Assimilate prints of ``day`` (call after quoting that day)."""
        if day != self.next_day:
            raise AssertionError(f"filter at day {self.next_day}, cannot assimilate day {day}")
        s = self._day_slice(day, day + 1)
        if s.stop > s.start:
            b, lg = self._tape.bond[s], self._logs[s]
            self.filter.update_day(day, b, self._residuals(b, np.full(b.size, day), lg))
        self.next_day = day + 1

    # ------------------------------------------------------------------ predict
    def predict(self, bonds: np.ndarray, day: int) -> RawPrediction:
        if self.filter is None or day != self.next_day:
            raise AssertionError("engine must be fitted/advanced exactly up to the quote day")
        bonds = np.asarray(bonds, dtype=int)
        self.filter.grow(len(self.book))
        days = np.full(bonds.size, day)
        if np.any(self.book.ttm(bonds, self.md.dates[days]) <= 0):
            raise ValueError("cannot quote a matured bond")
        X, Z = self._features(bonds, days)
        mean, epi, ale = self.model.predict(X, Z)
        base = self._index(bonds, days) + mean
        m, P, stale = self.filter.predict(bonds, day)
        rho = self.filter.rho
        mu = base + np.sqrt(ale) * m
        var_trade = ale * (P + 1 - rho) + epi
        var_fair = ale * P + epi
        tier = np.where((stale < 0) | (stale > self.cfg.stale_threshold), 2, np.where(stale <= 1, 0, 1))
        group = 3 * IS_HY[self.book.rating[bonds]].astype(int) + tier
        return RawPrediction(mu, np.sqrt(var_trade), np.sqrt(var_fair), base,
                             np.sqrt(ale + epi), stale, group)

    # ------------------------------------------------------------------ price mapping
    def to_prices(self, bonds: np.ndarray, day, log_spread: np.ndarray) -> np.ndarray:
        day = np.broadcast_to(np.asarray(day, int), np.shape(bonds))
        T = self.book.ttm(bonds, self.md.dates[day])
        return price_many(self.md.curves, day, T, self.book.coupon[bonds], np.exp(log_spread)).clean
