"""Central configuration. Every tunable lives here so runs are reproducible and auditable."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    # --- training window -------------------------------------------------
    train_window: int = 120          # business days of trade history used per fit
    refit_every: int = 5             # refit cross-sectional model weekly
    time_decay_halflife: float = 60.0  # older trades get less weight (days)
    index_lag: int = 1               # credit index known with 1-day publication lag

    # --- cross-sectional model ------------------------------------------
    ridge_lambda: float = 2.0        # Gaussian prior precision on coefficients
    huber_k: float = 2.5             # Huber threshold (in normalised residual units)
    irls_iters: int = 4

    # --- per-bond filter ------------------------------------------------
    innovation_clip: float = 3.0     # robust Kalman: bound influence of any one trade

    # --- conformal calibration ------------------------------------------
    calib_window: int = 60           # business days of out-of-sample scores
    min_calib: int = 150             # below this, fall back to Gaussian quantiles
    aci_gamma: float = 0.02          # adaptive-conformal step size (per day)
    stale_threshold: int = 5         # days since last trade defining "illiquid" group
    levels: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    report_levels: tuple[float, ...] = (0.8, 0.9, 0.95, 0.99)


@dataclass(frozen=True)
class SimConfig:
    """Generator for the market-anchored sample universe (see simulate.py)."""

    n_bonds: int = 600
    seed: int = 20261204
    idio_halflife: float = 30.0      # mean-reversion of bond-specific spread (days)
    idio_sd_ig: float = 0.12         # stationary sd of log-spread idiosyncratic term
    idio_sd_hy: float = 0.22
    jump_prob_per_day: float = 1 / 1000  # downgrade-like widening events
    outlier_prob: float = 0.01       # fat-finger / off-market prints
    zero_coupon_frac: float = 0.03
    new_issue_frac: float = 0.10
    sector_shock_size: float = 0.35  # unmodelled sector stress (log-spread units)
