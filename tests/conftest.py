"""Shared fixtures: real FRED market data, a small simulated universe, and one cached backtest."""

from pathlib import Path

import numpy as np
import pytest

from illiquid_pricer.backtest import run_backtest
from illiquid_pricer.config import EngineConfig, SimConfig
from illiquid_pricer.curve import ZeroCurve
from illiquid_pricer.engine import prepare_log_spreads
from illiquid_pricer.marketdata import load_market_data
from illiquid_pricer.simulate import simulate_universe

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# small, fast universe for integration tests
SMALL_SIM = SimConfig(n_bonds=160, seed=11)
FAST_CFG = EngineConfig(train_window=80, calib_window=40, min_calib=80)

# a stylised par curve for pure unit tests (no file I/O)
TENORS = np.array([1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
PAR = np.array([4.3, 4.3, 4.5, 4.7, 4.9, 4.9, 4.9, 5.0, 5.1, 5.5, 5.4]) / 100


def linear_data(rng, n=4000, outliers=0.0):
    """Heteroskedastic linear data with optional fat-finger outliers."""
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 4))])
    Z = np.column_stack([np.ones(n), X[:, 1]])
    beta = np.array([0.3, 0.5, -0.2, 0.1, 0.0])
    sd = np.exp(0.5 * (np.log(0.04) + 0.6 * X[:, 1]))
    y = X @ beta + sd * rng.standard_normal(n)
    bad = rng.random(n) < outliers
    y[bad] += rng.choice([-1, 1], bad.sum()) * 3.0
    return X, Z, y, beta


@pytest.fixture(scope="session")
def md():
    return load_market_data(RAW)


@pytest.fixture(scope="session")
def universe(md):
    book, tape = simulate_universe(md, SMALL_SIM)
    tape, logs = prepare_log_spreads(md, book, tape)
    return book, tape, logs


@pytest.fixture(scope="session")
def bt(md, universe):
    """Walk-forward backtest over the small universe, positioned at the last market day."""
    book, tape, logs = universe
    return run_backtest(md, book, tape, FAST_CFG, end_day=len(md) - 1, log_spread=logs, tape_is_prepared=True)


@pytest.fixture
def curve():
    return ZeroCurve.bootstrap(TENORS, PAR)


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
