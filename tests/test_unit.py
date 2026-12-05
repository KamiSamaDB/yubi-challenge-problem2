"""Unit tests: each component in isolation (pricing math, estimators, calibration, I/O)."""

import numpy as np
import pytest

from conftest import FAST_CFG, PAR, TENORS, linear_data
from illiquid_pricer.backtest import run_backtest
from illiquid_pricer.bond import cashflows, price_from_spread, price_many, spread_from_price
from illiquid_pricer.conformal import MondrianConformal, conformal_quantile
from illiquid_pricer.curve import ZeroCurve
from illiquid_pricer.data_io import BondBook, TradeTape
from illiquid_pricer.kalman import SpreadFilter, estimate_ar_noise
from illiquid_pricer.model import CrossSectionModel
from illiquid_pricer.service import quote


def test_cashflow_schedule_and_accrued():
    cf = cashflows(np.array([2.0, 0.3, 0.75]), np.array([0.05, 0.06, 0.04]))
    assert cf.amounts[0].sum() == pytest.approx(100 + 4 * 2.5)
    assert cf.times[1][cf.amounts[1] > 0].tolist() == pytest.approx([0.3])
    assert cf.accrued[1] == pytest.approx(3.0 * 0.4)       # 40% of period elapsed
    assert cf.accrued[2] == pytest.approx(2.0 * 0.5)
    assert np.all(cf.accrued >= 0) and np.all(cf.accrued < 100 * np.array([0.05, 0.06, 0.04]) / 2 + 1e-12)


def test_zero_coupon_closed_form(curve):
    T, z = 7.3, 0.0125
    r = price_from_spread(curve, T, 0.0, z)
    assert r.dirty[0] == pytest.approx(100 * curve.discount(T) * np.exp(-z * T), rel=1e-13)
    assert r.spread_duration[0] == pytest.approx(T, rel=1e-12)


def test_dv01_matches_finite_difference(curve):
    T, c, z = 9.4, 0.061, 0.023
    r = price_from_spread(curve, T, c, z)
    fd = price_from_spread(curve, T, c, z - 5e-5).dirty - price_from_spread(curve, T, c, z + 5e-5).dirty
    assert r.dv01[0] == pytest.approx(fd[0], rel=1e-6)


def test_model_recovers_coefficients_and_heteroskedasticity(rng):
    X, Z, y, beta = linear_data(rng)
    m = CrossSectionModel(ridge_lambda=1e-3).fit(X, Z, y)
    assert np.max(np.abs(m.beta - beta)) < 0.02
    assert m.gamma[1] == pytest.approx(0.6, abs=0.12)       # variance slope recovered


def test_huber_is_robust_to_fat_finger_prints(rng):
    X, Z, y, beta = linear_data(rng, outliers=0.05)
    robust = CrossSectionModel(ridge_lambda=1e-3, huber_k=2.5).fit(X, Z, y)
    naive = CrossSectionModel(ridge_lambda=1e-3, huber_k=1e9, iters=1).fit(X, Z, y)
    assert np.abs(robust.beta - beta).max() < 0.5 * np.abs(naive.beta - beta).max()


def test_epistemic_variance_shrinks_with_data(rng):
    X, Z, y, _ = linear_data(rng, n=8000)
    small = CrossSectionModel().fit(X[:200], Z[:200], y[:200])
    big = CrossSectionModel().fit(X, Z, y)
    x0 = X[:50]
    assert big.predict(x0, Z[:50])[1].mean() < small.predict(x0, Z[:50])[1].mean()


def test_ar_noise_mle_recovers_parameters(rng):
    phi_true, rho_true, n = 0.5 ** (1 / 20), 0.7, 30000
    dt = rng.integers(0, 30, n).astype(float)
    u1 = np.sqrt(rho_true) * rng.standard_normal(n)
    f = phi_true ** dt
    u2 = f * u1 + np.sqrt(rho_true * (1 - f ** 2)) * rng.standard_normal(n)
    e1 = u1 + np.sqrt(1 - rho_true) * rng.standard_normal(n)
    e2 = u2 + np.sqrt(1 - rho_true) * rng.standard_normal(n)
    phi, rho = estimate_ar_noise(e1, e2, dt)
    assert rho == pytest.approx(rho_true, abs=0.06)
    assert np.log(0.5) / np.log(phi) == pytest.approx(20, rel=0.35)


def test_split_conformal_finite_sample_coverage(rng):
    """Marginal coverage >= 1 - alpha on exchangeable heavy-tailed data, averaged over trials."""
    alpha, hits = 0.1, []
    for _ in range(400):
        cal = np.abs(rng.standard_t(2, 50))          # tiny calibration set, heavy tails
        test = np.abs(rng.standard_t(2, 200))
        q = conformal_quantile(cal, alpha)
        hits.append((test <= q).mean())
    assert np.mean(hits) >= 1 - alpha - 0.01
    assert np.mean(hits) <= 1 - alpha + 1 / 51 + 0.01   # upper bound 1-a+1/(n+1)


def test_intervals_nested_and_aci_widens_after_regime_shift(rng):
    c = MondrianConformal((0.5, 0.8, 0.9, 0.99), n_groups=1, window=30, min_n=50, gamma=0.05)
    for d in range(60):
        used = c.multipliers(d)
        assert np.all(np.diff(used[0]) >= 0)
        c.observe(d, np.zeros(100, int), np.abs(rng.standard_normal(100)), used)
    before = c.multipliers(60)[0, 2]
    for d in range(60, 70):                       # volatility doubles
        used = c.multipliers(d)
        c.observe(d, np.zeros(100, int), 2 * np.abs(rng.standard_normal(100)), used)
    after = c.multipliers(70)
    assert after[0, 2] > before * 1.4
    assert np.all(np.diff(after[0]) >= 0)


def test_engine_beats_baselines(bt):
    res = bt[0]
    err = lambda p: np.nanmean(np.abs(np.exp(p) - np.exp(res.y)))
    last = np.where(np.isfinite(res.mu_last), res.mu_last, res.mu_matrix)
    assert err(res.mu) < err(res.mu_matrix)
    assert err(res.mu) < err(last)


def test_csv_round_trip(md, universe, tmp_path):
    book, tape, _ = universe
    book.to_csv(tmp_path / "b.csv")
    tape.to_csv(tmp_path / "t.csv", md, book)
    b2 = BondBook.from_csv(tmp_path / "b.csv")
    t2 = TradeTape.from_csv(tmp_path / "t.csv", md, b2)
    assert len(t2) == len(tape)
    np.testing.assert_array_equal(b2.maturity, book.maturity)
    np.testing.assert_allclose(t2.clean_price, tape.clean_price, atol=1e-6)


def test_uncertainty_increases_with_staleness(bt):
    res = bt[0]
    fresh = res.sigma[(res.staleness >= 0) & (res.staleness <= 1)].mean()
    stale = res.sigma[(res.staleness > 20)].mean()
    assert stale > fresh
