"""Command-line entry point.

    python -m illiquid_pricer run      # simulate (if needed) -> backtest -> report   (end-to-end)
    python -m illiquid_pricer price --bond-id SIM00042
    python -m illiquid_pricer fetch-data     # refresh data/raw from FRED (network)
    python -m illiquid_pricer price --rating BBB --sector Energy --coupon 5.25 \
        --maturity 2033-06-15 --issue-date 2023-06-15 --issue-size 250
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .backtest import run_backtest
from .config import EngineConfig, SimConfig
from .data_io import SECTORS, BondBook, TradeTape
from .engine import prepare_log_spreads
from .marketdata import RATINGS, load_market_data
from .metrics import compute_metrics
from .service import quote
from .simulate import _shock_profile, simulate_universe

ROOT = Path(__file__).resolve().parents[2]


def _load_or_simulate(args, md):
    sample = Path(args.sample_dir)
    bonds_csv, trades_csv = sample / "bonds.csv", sample / "trades.csv"
    if args.regenerate or not (bonds_csv.exists() and trades_csv.exists()):
        cfg = SimConfig(n_bonds=args.bonds, seed=args.seed)
        print(f"[sim] generating {cfg.n_bonds} bonds (seed {cfg.seed}) anchored to real FRED market data")
        book, tape = simulate_universe(md, cfg)
        book.to_csv(bonds_csv)
        tape.to_csv(trades_csv, md, book)
    # always re-read from CSV: the engine consumes exactly the public file schema
    book = BondBook.from_csv(bonds_csv)
    tape = TradeTape.from_csv(trades_csv, md, book)
    return book, tape


def _bench(engine, conf, day, n_live_bonds) -> dict:
    book = engine.book
    live = np.nonzero((book.ttm(np.arange(len(book)), engine.md.dates[np.full(len(book), day)]) > 1e-3)
                      & (book.age(np.arange(len(book)), engine.md.dates[np.full(len(book), day)]) >= 0))[0]
    lat = []
    for b in live[:300]:
        t0 = time.perf_counter()
        quote(engine, conf, np.array([b]), day)
        lat.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter()
    quote(engine, conf, live, day)
    batch = time.perf_counter() - t0
    return {"single_quote_ms_p50": float(np.percentile(lat, 50)), "single_quote_ms_p99": float(np.percentile(lat, 99)),
            "batch_bonds": int(live.size), "batch_seconds": batch, "batch_quotes_per_second": live.size / batch}


def cmd_run(args) -> int:
    t_start = time.perf_counter()
    md = load_market_data(args.raw_dir)
    print(f"[data] {len(md)} market days {md.dates[0]} .. {md.dates[-1]} (FRED: Treasury CMT + ICE BofA OAS)")
    book, tape = _load_or_simulate(args, md)
    print(f"[data] {len(book)} bonds, {len(tape):,} prints")
    tape, logs = prepare_log_spreads(md, book, tape)
    rng = np.random.default_rng(0)
    track = rng.choice(np.nonzero(book.issue_size < 150)[0], size=min(5, int((book.issue_size < 150).sum())), replace=False)
    end = len(md) - 1          # keep the last market day as the "live" quote date
    t0 = time.perf_counter()
    res, engine, conf = run_backtest(md, book, tape, EngineConfig(), end_day=end, log_spread=logs,
                                     tape_is_prepared=True, track_bonds=track)
    print(f"[backtest] {res.y.size:,} out-of-sample predictions in {time.perf_counter() - t0:.1f}s")

    prof = _shock_profile(len(md))
    on = np.nonzero(prof > 0.5)[0]
    shock = (str(md.dates[on[0]]), str(md.dates[on[-1]])) if on.size else None
    stress = {"sim_energy_shock (Energy bonds)": (*shock, SECTORS.index("Energy"))} if shock else {}
    stress["real_apr2025_tariff_selloff (all)"] = ("2025-04-02", "2025-04-30", None)
    m = compute_metrics(res, engine, stress)
    bench = _bench(engine, conf, end, len(book))
    sample = quote(engine, conf, track, end)
    from .report import write_report
    out = write_report(Path(args.out), m, res, engine, tape, logs, shock, sample, bench)

    c = m["calibration"]
    print("\n=== calibration (out-of-sample) ===")
    for i, lv in enumerate(c["levels"]):
        print(f"  nominal {lv:4.0%}   conformal {c['engine_conformal'][i]:6.2%}   raw-Gaussian {c['engine_gaussian'][i]:6.2%}")
    print("=== point accuracy (MAE, bps) ===")
    for k, v in m["point_accuracy"].items():
        print(f"  {k:12s} {v['mae_bps']:7.2f} bps   {v['mae_price']:.3f} price pts")
    print(f"=== latency === single quote p50 {bench['single_quote_ms_p50']:.2f} ms, "
          f"batch {bench['batch_quotes_per_second']:.0f} quotes/s")
    print(f"\n[report] {out}  ({time.perf_counter() - t_start:.1f}s total)")
    return 0


def cmd_price(args) -> int:
    md = load_market_data(args.raw_dir)
    sample = Path(args.sample_dir)
    book = BondBook.from_csv(sample / "bonds.csv")
    tape = TradeTape.from_csv(sample / "trades.csv", md, book)
    day = len(md) - 1 if args.date is None else md.day_on_or_before(args.date)
    if args.bond_id:
        idx = book.index_of().get(args.bond_id)
        if idx is None:
            print(f"unknown bond {args.bond_id}", file=sys.stderr)
            return 2
    else:
        need = [args.rating, args.sector, args.coupon, args.maturity, args.issue_date, args.issue_size]
        if any(v is None for v in need):
            print("give --bond-id or all of --rating --sector --coupon --maturity --issue-date --issue-size",
                  file=sys.stderr)
            return 2
        new = BondBook(np.array(["ADHOC"]), np.array([RATINGS.index(args.rating.upper())]),
                       np.array([SECTORS.index(args.sector)]), np.array([args.coupon / 100]),
                       np.array([args.issue_date], "datetime64[D]"), np.array([args.maturity], "datetime64[D]"),
                       np.array([args.issue_size]))
        book = book.append(new)
        idx = len(book) - 1
    cfg = EngineConfig()
    start = max(day - cfg.calib_window - 1, cfg.train_window + cfg.index_lag)
    tape, logs = prepare_log_spreads(md, book, tape)
    _, engine, conf = run_backtest(md, book, tape, cfg, start_day=start, end_day=day,
                                   log_spread=logs, tape_is_prepared=True)
    print(json.dumps(quote(engine, conf, np.array([idx]), day)[0], indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="illiquid_pricer")
    p.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    p.add_argument("--sample-dir", default=str(ROOT / "data" / "sample"))
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="end-to-end: data -> backtest -> report")
    r.add_argument("--out", default=str(ROOT / "reports"))
    r.add_argument("--bonds", type=int, default=SimConfig.n_bonds)
    r.add_argument("--seed", type=int, default=SimConfig.seed)
    r.add_argument("--regenerate", action="store_true", help="re-simulate the sample universe")
    q = sub.add_parser("price", help="value one bond with calibrated intervals")
    q.add_argument("--bond-id")
    q.add_argument("--date", help="valuation date (default: last market day)")
    q.add_argument("--rating", choices=RATINGS)
    q.add_argument("--sector", choices=SECTORS)
    q.add_argument("--coupon", type=float, help="annual coupon in percent")
    q.add_argument("--maturity")
    q.add_argument("--issue-date")
    q.add_argument("--issue-size", type=float, help="USD millions")
    sub.add_parser("fetch-data", help="re-download FRED market data and rewrite checksums")
    args = p.parse_args(argv)
    if args.cmd == "fetch-data":
        from .fetch_data import fetch
        fetch(Path(args.raw_dir).parent)
        return 0
    return cmd_run(args) if args.cmd == "run" else cmd_price(args)


if __name__ == "__main__":
    raise SystemExit(main())
