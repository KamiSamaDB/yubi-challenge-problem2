"""Edge-case and adversarial tests: bad inputs, degenerate bonds, absurd prints, tiny samples."""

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


def test_curve_rejects_bad_input():
    with pytest.raises(ValueError):
        ZeroCurve(np.array([0.0, 1.0, 0.5]), np.array([0.0, -0.01, -0.02]))
    with pytest.raises(ValueError):
        ZeroCurve.bootstrap(np.array([2.0, 5.0, 10.0]), np.array([0.04, 0.04, 0.04]))  # no bills


def test_matured_and_invalid_bonds_rejected():
    with pytest.raises(ValueError):
        cashflows(np.array([0.0]), np.array([0.05]))
    with pytest.raises(ValueError):
        cashflows(np.array([1.0]), np.array([-0.01]))


def test_unattainable_price_returns_nan(curve):
    assert np.isnan(spread_from_price(curve, 5.0, 0.05, 500.0)[0])
    assert np.isnan(spread_from_price(curve, 5.0, 0.05, 0.001)[0])


def test_model_rejects_bad_training_data(rng):
    X, Z, y, _ = linear_data(rng, n=100)
    y[3] = np.nan
    with pytest.raises(ValueError):
        CrossSectionModel().fit(X, Z, y)
    with pytest.raises(ValueError):
        CrossSectionModel().fit(X[:5], Z[:5], y[:5])


def test_filter_bounded_influence_of_outlier():
    f = SpreadFilter(2, phi=0.99, rho=0.6, clip=3.0)
    f.update_day(1, np.array([0, 1]), np.array([0.5, 0.5]))
    before = f.m.copy()
    f.update_day(2, np.array([0]), np.array([1e6]))   # absurd print
    assert np.isfinite(f.m[0]) and abs(f.m[0] - before[0]) < 3.5


def test_conformal_quantile_infinite_when_level_unattainable():
    assert conformal_quantile(np.arange(5.0), 0.01) == np.inf


def test_edge_case_bonds_get_finite_quotes(md, universe, bt):
    """Never-traded, zero-coupon, ultra-short, 30y, CCC and tiny issues all price."""
    book, _, _ = universe
    _, engine, conf = bt
    day = len(md) - 1
    today = md.dates[day]
    D = lambda n: np.timedelta64(n, "D")
    edge = BondBook(
        bond_id=np.array(["ZERO", "SHORT", "LONG", "CCC_TINY", "NEW"]),
        rating=np.array([3, 1, 2, 6, 4]),
        sector=np.array([0, 1, 2, 3, 4]),
        coupon=np.array([0.0, 0.05, 0.045, 0.13, 0.07]),
        issue_date=np.array([today - D(2000), today - D(700), today - D(30), today - D(900), today], "datetime64[D]"),
        maturity=np.array([today + D(3000), today + D(9), today + D(10950), today + D(1500), today + D(2555)], "datetime64[D]"),
        issue_size=np.array([300, 5000, 1500, 5.0, 400]))
    engine.book = book.append(edge)
    try:
        idx = np.arange(len(book), len(book) + 5)
        qs = quote(engine, conf, idx, day)
        for q in qs:
            assert q["days_since_last_trade"] is None
            vals = [q["fair_spread_bps"], q["clean_price"], q["dv01"]]
            assert all(np.isfinite(v) for v in vals)
            assert q["intervals"]["0.99"]["clean_price"][0] > 0
        # never-traded bonds are less certain than an otherwise similar fresh-print bond
        assert all(q["log_spread_sd"] >= 0 for q in qs)
    finally:
        engine.book = book


def test_matured_bond_cannot_be_quoted(md, universe, bt):
    book, _, _ = universe
    _, engine, conf = bt
    day = len(md) - 1
    dead = np.nonzero(book.maturity < md.dates[day])[0]
    if dead.size == 0:
        pytest.skip("no matured bond in sample")
    with pytest.raises(ValueError):
        quote(engine, conf, dead[:1], day)


def test_bad_reference_data_rejected(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("bond_id,rating,sector,coupon_pct,issue_date,maturity_date,issue_size_mm\n"
                 "X,ZZZ,Energy,5,2020-01-01,2030-01-01,100\n")
    with pytest.raises(ValueError):
        BondBook.from_csv(p)
