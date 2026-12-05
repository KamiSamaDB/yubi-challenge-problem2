**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Ashwinder Singh

**Institution:** Vellore Institute of Technology, Vellore

**Roll Identifier:** 23BCE0417

**GitHub Repository Link:** https://github.com/KamiSamaDB/yubi-challenge-problem2.git

**Target Commit Hash:** 297bdd3e1c3827d97506a31d8c753d421a381bf9

## 1. Problem Definition
Most fixed-income instruments trade rarely, yet must be marked daily. The engine infers today's price of a bond whose last print may be weeks old, with sound confidence: a "90% interval" must contain 90% of future prints, for liquid and illiquid bonds, including in stress.

## 2. Solution Approach with usecase
**User flow** (e.g. valuing a 3-week-stale BB bond):
1. Supply bond terms and a trade tape of clean prices. Each print becomes a z-spread over that day's Treasury curve.
2. The engine combines rating-index level × comparables adjustment × the bond's own filtered history.
3. It returns the median price, spread, DV01 and nested 50–99% intervals in both spread and price.

**Decision trade-offs & rationale:**
- **Closed-form statistics over deep learning:** exact posteriors, millisecond fits, explainable to risk.
- **Conformal calibration:** coverage does not depend on the model being correct.
- **Log-spread space:** keeps spreads positive and errors relative.
- **Not modelled:** rating migration.

## 3. User Interface Design wherever applicable
- **CLI:** `python -m illiquid_pricer price` returns a JSON quote.
- **Report:** `reports/report.html` shows a reliability diagram, PIT, coverage over time, error vs staleness and a fan chart.

## 4. System Architecture & Technical Approach
**Formulation:**
- **Curve:** bootstrapped from FRED Treasury CMT par yields; log-linear discount factors; exact par parity.
- **Price:** `P(z)=Σ CF·DF(t)·e^{-zt}`, strictly decreasing in z, so spread quantiles map exactly to price quantiles.
- **Comparables:** `y = log s − log OAS_rating(t−1)` regressed on rating, tenor×HY, sector, size and age. Bayesian ridge, GLS on a log-variance model, Huber IRLS; epistemic variance `xᵀΣx`.
- **Own history:** residuals are AR(1) + print noise, `Corr=ρφ^Δt`, fitted by ML on consecutive prints. A per-bond robust Kalman filter reverts to the comparables prior as staleness grows.
- **Calibration:** split-conformal on out-of-sample scores `|y−μ|/σ`, Mondrian by IG/HY × {≤1d, 2–5d, >5d}, with adaptive conformal `α←α+γ(α−err)` for drift.

**Implementation:** pure NumPy, struct-of-arrays, vectorized cash flows; no GPU needed.

**Data:** 18 real FRED series (Treasury CMT; ICE BofA OAS AAA…CCC). Bonds are synthetic (TRACE is licensed), anchored to that real data, plus effects the model doesn't know: on-the-run premium, sector shock, jumps, 1% fat-finger prints.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants** (34 tests in `test_unit`, `test_edge_cases` and `test_invariants`):
- Par parity to 1e-9 on every real curve; discount factors positive and decreasing.
- Price↔spread round trip to 1e-9; price monotone and convex in spread.
- Every quote has `lo ≤ mid ≤ hi`, exact price/spread bound mapping, and intervals nested across levels.
- **No look-ahead:** removing trades on or after day d leaves day-d quotes bit-identical. A mutation that leaked same-day trades is caught.
- The engine never reads simulation truth; runs are deterministic.

**Concurrency:**
A single writer advances state strictly by day (out-of-order updates are rejected); quotes are pure reads, safe to serve in parallel.

**Edge and adversarial cases:**
Zero-coupon, 9-day, 30-year, CCC, $5mm, never-traded and matured bonds; absurd prints; a volatility doubling; heavy-tailed t(2) noise.

## 6. Empirical Benchmarks & Performance Metrics
Walk-forward test, 2024-05-22 → 2026-12-01: 125,497 out-of-sample prints on 573 bonds.

| nominal | 50% | 80% | 90% | 95% | 99% |
|---|---|---|---|---|---|
| conformal | 50.0 | 80.0 | 90.0 | 95.0 | 99.0 |
| raw Gaussian | 63.0 | 89.2 | 95.0 | 97.2 | 98.5 |

- **Coverage by group:** all six groups at 90.0–90.4%.
- **90% width:** 19bp median, growing from 39bp (fresh) to 142bp (21–60d stale); interval score 85 vs 94 (Gaussian).
- **MAE:** 13.1bp (0.46 pts) vs 14.6bp for the last print and 28.0bp for matrix-only. On bonds 21–60 days stale: 35bp vs 47bp.
- **Stress:** 89.3% in the real April 2025 sell-off. Weak spots: simulated Energy shock 85.2%, first-ever prints 78.7% (n=75).
- **Speed:** 1.5ms per quote (p50), 18k quotes/s batched; end-to-end in ~55s (Docker).

**Environment:** AMD Ryzen 7 5800H, 16GB RAM, single-threaded, `python:3.13.14-slim`, NumPy 2.5.5. Seed 20261204; 600 bonds; 120-day training window, 60-day calibration window. Index used with a 1-day lag.

## 7. Trade-Off Analysis & Scalability Limits
- **Weekly refit vs freshness:** daily filtering absorbs news between refits. **Space vs speed:** the tape is held in memory for vectorized replay.
- **Pseudo-replication:** repeated prints make Σ optimistic; conformal corrects this downstream.
- **At 10× scale (~2M prints):** bottlenecks are the per-refit Python filter replay and daily conformal sorts. Remediation: incremental filter state, streaming quantile buffers, sharding by issuer, quote cache.

## 8. AI Assistance Audit Log (Mandatory)
**Tools:** Claude (Claude Code agent) for coding assistance, test design and documentation.
- **Flaw 1:** the first filter hard-rejected prints >5σ from the state, so a genuine downgrade would be ignored forever. Fix: clipped (Huber) innovations.
- **Flaw 2:** with IG/HY × liquid/illiquid groups, each group read 90%, but 2–5-day-stale prints were at 87.9%; Mondrian guarantees hold only within the groups as defined. Fix: three staleness tiers.
- **Flaw 3:** per-level ACI broke interval nesting. Fix: a running maximum across levels, enforced by a test.
