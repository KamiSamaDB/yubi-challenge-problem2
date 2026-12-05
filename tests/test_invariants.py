"""System invariants: financial-math identities, calibration guarantees, no look-ahead, determinism."""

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


def test_par_bond_parity_at_every_coupon_tenor(curve):
    """A bond paying the par yield, priced at zero spread, must be worth exactly 100."""
    for T in (2, 3, 5, 7, 10, 20, 30):
        c = np.interp(T, TENORS, PAR)
        r = price_from_spread(curve, T, c, 0.0)
        assert abs(r.dirty[0] - 100) < 1e-9
        assert r.accrued[0] == pytest.approx(0.0, abs=1e-12)


def test_parity_on_real_fred_curves(md):
    for d in (0, len(md) // 2, len(md) - 1):
        for k, T in enumerate(md.tenors):
            if T >= 2:
                assert price_from_spread(md.curves[d], T, md.par_yields[d, k], 0.0).dirty[0] == pytest.approx(100, abs=1e-8)


def test_discount_factors_positive_decreasing(curve, md):
    t = np.linspace(0, 40, 2001)
    for c in [curve] + md.curves[:: max(1, len(md) // 25)]:
        df = c.discount(t)
        assert df[0] == 1.0
        assert np.all(df > 0)
        assert np.all(np.diff(df) < 0)


def test_price_strictly_decreasing_and_convex_in_spread(curve):
    z = np.linspace(-0.01, 1.0, 400)
    p = price_from_spread(curve, np.full(z.size, 12.0), 0.055, z).dirty
    assert np.all(np.diff(p) < 0)
    assert np.all(np.diff(p, 2) > 0)


def test_spread_round_trip(curve, rng):
    n = 5000
    T = rng.uniform(0.02, 30, n)
    c = rng.choice([0.0, 0.02, 0.05, 0.09, 0.14], n)
    z = np.exp(rng.uniform(np.log(1e-4), np.log(0.4), n))
    clean = price_from_spread(curve, T, c, z).clean
    z2 = spread_from_price(curve, T, c, clean)
    assert np.all(np.isfinite(z2))
    assert np.max(np.abs(z2 - z)) < 1e-9


def test_filter_uncertainty_monotone_in_staleness_and_reverts_to_prior():
    f = SpreadFilter(1, phi=0.5 ** (1 / 20), rho=0.6)
    f.update_day(10, np.array([0]), np.array([1.2]))
    P = [f.predict(np.array([0]), d)[1][0] for d in range(11, 2000, 7)]
    m = [abs(f.predict(np.array([0]), d)[0][0]) for d in range(11, 2000, 7)]
    assert np.all(np.diff(P) >= -1e-15) and np.all(np.diff(m) <= 1e-15)
    assert P[-1] == pytest.approx(0.6, abs=1e-6) and m[-1] < 1e-6


def test_filter_refuses_lookahead():
    f = SpreadFilter(1, phi=0.9, rho=0.5)
    f.update_day(5, np.array([0]), np.array([0.1]))
    with pytest.raises(ValueError):
        f.predict(np.array([0]), 5)


def test_out_of_sample_coverage_close_to_nominal(bt):
    res = bt[0]
    z = np.abs(res.y - res.mu) / res.sigma
    for i, lv in enumerate(res.levels):
        cov = (z <= res.mult[:, i]).mean()
        assert abs(cov - lv) < 0.02, (lv, cov)


def test_coverage_per_calibration_group(bt):
    res = bt[0]
    z = np.abs(res.y - res.mu) / res.sigma
    i90 = list(res.levels).index(0.9)
    for g in np.unique(res.group):
        m = res.group == g
        if m.sum() > 500:
            assert abs((z[m] <= res.mult[m, i90]).mean() - 0.9) < 0.03


def test_quote_invariants(md, universe, bt):
    _, engine, conf = bt
    book = universe[0]
    day = len(md) - 1
    live = np.nonzero((book.ttm(np.arange(len(book)), md.dates[np.full(len(book), day)]) > 1e-3)
                      & (book.age(np.arange(len(book)), md.dates[np.full(len(book), day)]) >= 0))[0]
    qs = quote(engine, conf, live, day)
    for q, b in zip(qs, live):
        assert q["fair_spread_bps"] > 0 and np.isfinite(q["clean_price"]) and q["clean_price"] > 0
        prev_s, prev_p = None, None
        for lv, iv in q["intervals"].items():
            (s_lo, s_hi), (p_lo, p_hi) = iv["spread_bps"], iv["clean_price"]
            assert 0 < s_lo <= q["fair_spread_bps"] <= s_hi
            assert p_lo <= q["clean_price"] <= p_hi
            # exact quantile mapping: price bound == price at the opposite spread bound
            T = book.ttm(np.array([b]), md.dates[[day]])
            exact = price_many(md.curves, np.array([day]), T, book.coupon[[b]], s_hi / 1e4).clean[0]
            assert p_lo == pytest.approx(exact, abs=1e-9)
            if prev_s is not None:  # nested intervals across confidence levels
                assert s_lo <= prev_s[0] and s_hi >= prev_s[1]
                assert p_lo <= prev_p[0] and p_hi >= prev_p[1]
            prev_s, prev_p = (s_lo, s_hi), (p_lo, p_hi)


def test_no_lookahead_future_data_cannot_change_past_quotes(md, universe):
    """Quotes for day d must be identical whether or not trades from day >= d exist."""
    book, tape, logs = universe
    d = len(md) - 40
    full = run_backtest(md, book, tape, FAST_CFG, start_day=d - 30, end_day=d, log_spread=logs, tape_is_prepared=True)
    past = tape.day < d
    cut = run_backtest(md, book, tape.subset(past), FAST_CFG, start_day=d - 30, end_day=d,
                       log_spread=logs[past], tape_is_prepared=True)
    bonds = np.arange(30)
    bonds = bonds[book.ttm(bonds, md.dates[np.full(30, d)]) > 0.01]
    q1 = quote(full[1], full[2], bonds, d)
    q2 = quote(cut[1], cut[2], bonds, d)
    for a, b in zip(q1, q2):
        assert a == b


def test_engine_never_reads_simulation_truth(md, universe):
    book, tape, logs = universe
    d = len(md) - 20
    shuffled = TradeTape(tape.day, tape.bond, tape.clean_price, np.random.default_rng(0).permutation(tape.true_spread),
                         ~tape.injected_outlier)
    r1 = run_backtest(md, book, tape, FAST_CFG, start_day=d - 25, end_day=d, log_spread=logs, tape_is_prepared=True)[0]
    r2 = run_backtest(md, book, shuffled, FAST_CFG, start_day=d - 25, end_day=d, log_spread=logs, tape_is_prepared=True)[0]
    np.testing.assert_array_equal(r1.mu, r2.mu)
    np.testing.assert_array_equal(r1.mult, r2.mult)


def test_deterministic(md, universe):
    book, tape, logs = universe
    d = len(md) - 10
    a = run_backtest(md, book, tape, FAST_CFG, start_day=d - 15, end_day=d, log_spread=logs, tape_is_prepared=True)[0]
    b = run_backtest(md, book, tape, FAST_CFG, start_day=d - 15, end_day=d, log_spread=logs, tape_is_prepared=True)[0]
    np.testing.assert_array_equal(a.mu, b.mu)
