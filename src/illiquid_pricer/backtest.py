"""Walk-forward (expanding-in-time, rolling-window) evaluation.

For every market day d after warm-up:
    1. (weekly) refit the cross-sectional model on trades in [d - W, d)
    2. quote every bond that prints on day d using information < d only
    3. score those prints, feed the out-of-sample scores to the conformal layer
    4. assimilate day-d prints into the per-bond filters
Every prediction is therefore genuinely out-of-sample, and so is every conformal
calibration score. Baselines are computed on exactly the same prints.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .conformal import MondrianConformal, gaussian_multiplier
from .config import EngineConfig
from .data_io import BondBook, TradeTape
from .engine import PricingEngine, prepare_log_spreads
from .marketdata import MarketData

N_GROUPS = 6
GROUP_NAMES = ("IG-fresh(<=1d)", "IG-recent(2-5d)", "IG-stale(>5d/never)",
               "HY-fresh(<=1d)", "HY-recent(2-5d)", "HY-stale(>5d/never)")


@dataclass
class BacktestResult:
    levels: np.ndarray
    day: np.ndarray
    bond: np.ndarray
    y: np.ndarray                # realised log z-spread of the print
    y_true: np.ndarray           # latent fair log-spread (simulation only, NaN otherwise)
    outlier: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    mu_matrix: np.ndarray
    sigma_matrix: np.ndarray
    mu_last: np.ndarray          # baseline: last print carried forward (NaN if never)
    staleness: np.ndarray
    group: np.ndarray
    mult: np.ndarray             # (n, L) conformal half-widths in sigma units
    used_fallback: np.ndarray    # (n,) calibration set too small -> Gaussian quantile
    phi_rho: list = field(default_factory=list)
    track: dict = field(default_factory=dict)   # bond -> daily (day, mu, sigma, mult) series


def run_backtest(md: MarketData, book: BondBook, tape: TradeTape, cfg: EngineConfig = EngineConfig(),
                 start_day: int | None = None, end_day: int | None = None,
                 log_spread: np.ndarray | None = None, tape_is_prepared: bool = False,
                 track_bonds: np.ndarray | None = None):
    """Returns (BacktestResult, engine, conformal) — the latter two are positioned at ``end_day``."""
    if not tape_is_prepared:
        tape, log_spread = prepare_log_spreads(md, book, tape)
    engine = PricingEngine(md, book, cfg)
    engine.attach(tape, log_spread)
    conf = MondrianConformal(cfg.levels, N_GROUPS, cfg.calib_window, cfg.min_calib, cfg.aci_gamma)

    warm = cfg.train_window + cfg.index_lag
    start = warm if start_day is None else max(start_day, warm)
    end = len(md) if end_day is None else min(end_day, len(md))
    if start >= end:
        raise ValueError("backtest window is empty (not enough history)")

    last_print = np.full(len(book), np.nan)
    hist = engine._day_slice(0, start)
    last_print[tape.bond[hist]] = log_spread[hist]   # chronological -> last write wins

    rec: dict[str, list] = {k: [] for k in (
        "day", "bond", "y", "y_true", "outlier", "mu", "sigma", "mu_matrix", "sigma_matrix",
        "mu_last", "staleness", "group", "mult", "fallback")}
    phi_rho = []
    track_bonds = np.zeros(0, int) if track_bonds is None else np.asarray(track_bonds, int)
    track: dict[int, list] = {int(b): [] for b in track_bonds}
    for d in range(start, end):
        if (d - start) % cfg.refit_every == 0:
            engine.fit(d)
            phi_rho.append((d, engine.filter.phi, engine.filter.rho))
        mult = conf.multipliers(d)
        if track_bonds.size:
            alive = book.ttm(track_bonds, md.dates[np.full(track_bonds.size, d)]) > 1e-3
            alive &= book.age(track_bonds, md.dates[np.full(track_bonds.size, d)]) >= 0
            if alive.any():
                tb = track_bonds[alive]
                tp = engine.predict(tb, d)
                for k, b in enumerate(tb):
                    track[int(b)].append((d, tp.mu[k], tp.sigma[k], *mult[tp.group[k]]))
        s = engine._day_slice(d, d + 1)
        if s.stop > s.start:
            b = tape.bond[s]
            y = log_spread[s]
            p = engine.predict(b, d)
            m = mult[p.group]
            score = np.abs(y - p.mu) / p.sigma
            n_cal = _calib_counts(conf, d)
            rec["day"].append(np.full(b.size, d)); rec["bond"].append(b); rec["y"].append(y)
            rec["y_true"].append(np.log(tape.true_spread[s])); rec["outlier"].append(tape.injected_outlier[s])
            rec["mu"].append(p.mu); rec["sigma"].append(p.sigma)
            rec["mu_matrix"].append(p.mu_matrix); rec["sigma_matrix"].append(p.sigma_matrix)
            rec["mu_last"].append(last_print[b].copy()); rec["staleness"].append(p.staleness)
            rec["group"].append(p.group); rec["mult"].append(m)
            rec["fallback"].append(n_cal[p.group] < cfg.min_calib)
            conf.observe(d, p.group, score, mult)
            last_print[b] = y
        engine.advance(d)

    cat = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in rec.items()}
    res = BacktestResult(np.asarray(cfg.levels), cat["day"].astype(int), cat["bond"].astype(int),
                         cat["y"], cat["y_true"], cat["outlier"].astype(bool), cat["mu"], cat["sigma"],
                         cat["mu_matrix"], cat["sigma_matrix"], cat["mu_last"], cat["staleness"].astype(int),
                         cat["group"].astype(int),
                         cat["mult"].reshape(-1, len(cfg.levels)) if cat["mult"].size else np.zeros((0, len(cfg.levels))),
                         cat["fallback"].astype(bool), phi_rho,
                         {b: np.array(v) for b, v in track.items()})
    return res, engine, conf


def _calib_counts(conf: MondrianConformal, day: int) -> np.ndarray:
    if not conf._buf:
        return np.zeros(N_GROUPS, int)
    g = np.concatenate([b[1] for b in conf._buf if b[0] >= day - conf.window])
    return np.bincount(g.astype(int), minlength=N_GROUPS)


def gaussian_mults(levels: np.ndarray) -> np.ndarray:
    return np.array([gaussian_multiplier(1 - lv) for lv in levels])
