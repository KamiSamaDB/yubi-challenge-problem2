# Illiquid Bond Valuation & Uncertainty Calibration (Yubi Problem 2)

This engine prices fixed-income instruments that rarely trade. Every valuation comes with prediction intervals whose stated coverage holds up in out-of-sample testing (90% means 90%). It runs on real Treasury and ICE BofA credit-index data from FRED.

## One-command run

```bash
make run
# equivalent, without make:
docker build -t illiquid-pricer . && docker run --rm -v "$(pwd)/reports:/app/reports" illiquid-pricer
```

The container:

1. verifies the vendored data checksums at build time
2. runs the invariant test suite (34 tests, ~10 s)
3. runs a full walk-forward backtest on 125k out-of-sample prints (~40 s)
4. writes `reports/report.html`, `reports/metrics.json` and `reports/sample_quotes.json`

The whole run finishes in about 1 minute. It needs no network.

**Without Docker** (Python 3.12–3.13):

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                  # invariants
PYTHONPATH=src python -m illiquid_pricer run      # Windows PowerShell: $env:PYTHONPATH="src"
```

**Value a single bond:**

```bash
PYTHONPATH=src python -m illiquid_pricer price --bond-id SIM00042 --date 2025-04-09
PYTHONPATH=src python -m illiquid_pricer price --rating BB --sector Energy --coupon 6.5 \
    --maturity 2032-03-15 --issue-date 2025-03-15 --issue-size 120
```

## Execution flow

```
FRED CSVs ──► marketdata.py ──► curve.py (bootstrap zero curve per day)
                                     │
bonds.csv + trades.csv ──► data_io.py ──► engine.prepare_log_spreads (price → z-spread, bond.py)
                                     │
             ┌───────────────────────┴───────────────── walk-forward loop (backtest.py) ─┐
             │  weekly:  model.py   robust heteroskedastic Bayesian ridge (comparables)  │
             │           kalman.py  ML estimate of (φ, ρ) + replay per-bond filters      │
             │  daily:   engine.predict  μ, σ   using information < day only             │
             │           conformal.py  Mondrian split-conformal × adaptive α  → q        │
             │           score prints, feed scores back, assimilate prints into filters  │
             └───────────────────────────────────────────────────────────────────────────┘
                                     │
          service.quote: [μ ± qσ] in log-spread ──(exact monotone map)──► price interval
                                     │
              metrics.py ──► report.py (HTML + JSON)        cli.py (run / price)
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/illiquid_pricer/curve.py` | Treasury zero-curve bootstrap (bills plus par bonds, log-linear DF) |
| `src/illiquid_pricer/bond.py` | Vectorized cash flows, accrued interest, z-spread pricing and inversion, DV01 |
| `src/illiquid_pricer/model.py` | Cross-sectional robust heteroskedastic Bayesian regression |
| `src/illiquid_pricer/kalman.py` | Per-bond AR(1)+noise state-space filter and its ML estimation |
| `src/illiquid_pricer/conformal.py` | Mondrian split-conformal with adaptive conformal inference |
| `src/illiquid_pricer/engine.py` | Ties the components together; enforces no look-ahead |
| `src/illiquid_pricer/backtest.py` | Walk-forward evaluation with baselines |
| `src/illiquid_pricer/service.py` | Quote API (JSON), maps spread intervals to price intervals |
| `src/illiquid_pricer/simulate.py` | Market-anchored synthetic universe (see `data/PROVENANCE.md`) |
| `src/illiquid_pricer/fetch_data.py` | Re-downloads FRED data and rewrites checksums (`python -m illiquid_pricer fetch-data`) |
| `tests/test_unit.py` | Unit tests: pricing math, estimators, conformal guarantee, CSV I/O |
| `tests/test_edge_cases.py` | Edge and adversarial cases: bad inputs, degenerate bonds, absurd prints |
| `tests/test_invariants.py` | System invariants: par parity, monotonicity, calibrated coverage, no look-ahead, determinism |
| `data/raw/` | 18 FRED series, checksummed |
| `data/sample/` | Deterministic sample universe (600 bonds, 190k prints) |

## Bring your own data

Put `bonds.csv` (`bond_id,rating,sector,coupon_pct,issue_date,maturity_date,issue_size_mm`) and `trades.csv` (`trade_date,bond_id,clean_price`) in a folder, then run:

```bash
PYTHONPATH=src python -m illiquid_pricer --sample-dir path/to/folder run
```

Headline results are in [SUBMISSION.md](SUBMISSION.md) §6. The full tables and charts are in `reports/report.html`.
