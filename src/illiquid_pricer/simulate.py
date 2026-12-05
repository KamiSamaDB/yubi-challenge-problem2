"""Market-anchored synthetic bond universe and trade tape.

Why synthetic bonds?  Bond-level OTC transaction data (FINRA TRACE, CCIL F-TRAC) is
licensed / login-gated, so it cannot ship in a public repo. Instead every simulated
spread is anchored to *real* daily market factors:

    log s_it = log OAS_{rating(i)}(t)         <- real ICE BofA index level (FRED)
             + term-structure slope (IG up-sloping, HY flatter)
             + sector premium + small-issue illiquidity premium
             + on-the-run effect  (nonlinear in age; deliberately NOT in the model)
             + sector stress shock (Energy; deliberately NOT in the model)
             + u_it   (bond-specific AR(1) with rare downgrade-like jumps)

Prices are produced with the real Treasury curve of that day. Trades arrive as a
Poisson process whose intensity scales with issue size (big issues trade daily, small
ones go weeks without a print), are observed with liquidity-dependent noise, and 1%
are off-market "fat-finger" prints. The engine sees only (date, bond, clean price).
"""

from __future__ import annotations

import numpy as np

from .bond import price_many, year_frac
from .config import SimConfig
from .data_io import SECTORS, BondBook, TradeTape
from .marketdata import IS_HY, MarketData

RATING_PROBS = np.array([0.04, 0.10, 0.26, 0.30, 0.14, 0.11, 0.05])
SECTOR_PREMIUM = np.array([0.05, 0.0, -0.08, 0.10, -0.05, 0.06])
ORIG_TERMS = np.array([2, 3, 5, 7, 10, 20, 30])
ORIG_PROBS = np.array([0.10, 0.15, 0.25, 0.15, 0.20, 0.05, 0.10])
ENERGY = SECTORS.index("Energy")


def _shock_profile(D: int) -> np.ndarray:
    """Ramp 10d, plateau 30d, exponential decay (half-life 20d), centred at 60% of sample."""
    t0 = int(0.6 * D)
    t = np.arange(D) - t0
    prof = np.zeros(D)
    ramp = (t >= 0) & (t < 10)
    prof[ramp] = t[ramp] / 10
    plateau = (t >= 10) & (t < 40)
    prof[plateau] = 1.0
    decay = t >= 40
    prof[decay] = 0.5 ** ((t[decay] - 40) / 20)
    return prof


def simulate_bonds(md: MarketData, cfg: SimConfig, rng: np.random.Generator) -> BondBook:
    N = cfg.n_bonds
    start, end = md.dates[0], md.dates[-1]
    span = int((end - start).astype(int))
    rating = rng.choice(7, size=N, p=RATING_PROBS)
    sector = rng.integers(0, len(SECTORS), size=N)
    size = np.exp(rng.uniform(np.log(50), np.log(3000), size=N))
    term = rng.choice(ORIG_TERMS, size=N, p=ORIG_PROBS)
    new_issue = rng.random(N) < cfg.new_issue_frac
    back = (rng.uniform(0, 0.9, N) * term * 365.25).astype(int)
    fwd = rng.integers(0, int(0.7 * span), size=N)
    issue = np.where(new_issue, start + fwd.astype("timedelta64[D]"), start - back.astype("timedelta64[D]"))
    maturity = issue + np.round(term * 365.25).astype(int).astype("timedelta64[D]")

    ref_day = np.clip(np.searchsorted(md.dates, issue), 0, len(md) - 1)
    tsy = np.array([np.interp(term[i], md.tenors, md.par_yields[ref_day[i]]) for i in range(N)])
    cpn = tsy + md.oas[ref_day, rating] + rng.normal(0, 0.004, N)
    cpn = np.clip(np.round(cpn * 800) / 800, 0.0, None)  # 1/8 of a percent
    cpn[rng.random(N) < cfg.zero_coupon_frac] = 0.0
    ids = np.array([f"SIM{i:05d}" for i in range(N)])
    return BondBook(ids, rating, sector, cpn, issue.astype("datetime64[D]"),
                    maturity.astype("datetime64[D]"), size)


def simulate_trades(md: MarketData, book: BondBook, cfg: SimConfig,
                    rng: np.random.Generator) -> TradeTape:
    D, N = len(md), len(book)
    hy = IS_HY[book.rating]
    phi = 0.5 ** (1 / cfg.idio_halflife)
    tau = np.where(hy, cfg.idio_sd_hy, cfg.idio_sd_ig)
    lam = np.clip(0.35 * (book.issue_size / 500) ** 0.9 * np.where(hy, 0.8, 1.0), 0.005, 2.5)
    liq_noise = 0.03 + 0.07 * np.clip((np.log(3000) - np.log(book.issue_size)) / np.log(60), 0, 1)
    shock = _shock_profile(D)

    dates = md.dates[:, None]
    T = year_frac(dates, book.maturity[None, :])        # (D, N)
    age = year_frac(book.issue_date[None, :], dates)
    lnT = np.log(np.clip(T, 0.05, None)) - np.log(7)
    structural = (np.where(hy, -0.06, 0.12) * lnT
                  + SECTOR_PREMIUM[book.sector]
                  + 0.08 * (np.log(500) - np.log(book.issue_size))
                  - 0.12 * np.exp(-np.clip(age, 0, None) / 0.5)          # on-the-run
                  + cfg.sector_shock_size * shock[:, None] * (book.sector == ENERGY))

    u = np.empty((D, N))
    u_prev = tau * rng.standard_normal(N)
    for t in range(D):
        jump = rng.random(N) < cfg.jump_prob_per_day
        u_prev = phi * u_prev + np.sqrt(1 - phi ** 2) * tau * rng.standard_normal(N)
        u_prev = u_prev + jump * rng.normal(0.35, 0.10, N)
        u[t] = u_prev
    log_true = np.log(md.oas[:, book.rating]) + structural + u

    alive = (age >= 0) & (T > 0.05)
    counts = rng.poisson(lam[None, :] * np.ones((D, 1))) * alive
    d_idx, b_idx = np.nonzero(counts)
    reps = counts[d_idx, b_idx]
    d_idx, b_idx = np.repeat(d_idx, reps), np.repeat(b_idx, reps)

    lt = log_true[d_idx, b_idx]
    obs = lt + liq_noise[b_idx] * rng.standard_normal(lt.size)
    outlier = rng.random(lt.size) < cfg.outlier_prob
    obs = obs + outlier * rng.choice([-1.0, 1.0], lt.size) * rng.uniform(0.4, 1.0, lt.size)

    px = price_many(md.curves, d_idx, T[d_idx, b_idx], book.coupon[b_idx], np.exp(obs))
    tape = TradeTape(d_idx.astype(int), b_idx.astype(int), np.round(px.clean, 6),
                     np.exp(lt), outlier)
    return tape.sorted()


def simulate_universe(md: MarketData, cfg: SimConfig = SimConfig()) -> tuple[BondBook, TradeTape]:
    rng = np.random.default_rng(cfg.seed)
    book = simulate_bonds(md, cfg, rng)
    return book, simulate_trades(md, book, cfg, rng)
