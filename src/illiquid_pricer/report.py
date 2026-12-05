"""Static HTML report (self-contained, PNG charts embedded as base64) + metrics.json."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .backtest import BacktestResult  # noqa: E402
from .engine import PricingEngine  # noqa: E402
from .metrics import STALE_BUCKETS, stale_bucket_masks  # noqa: E402

# reference categorical palette (first three slots validate all-pairs for colour-vision deficiency)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 110,
})


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_reliability(m: dict) -> str:
    c = m["calibration"]
    L = np.array(c["levels"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0.45, 1], [0.45, 1], color=TEXT2, lw=1, ls="--", label="perfect calibration")
    ax.plot(L, c["engine_conformal"], "-o", color=C1, ms=8, label="engine + conformal")
    ax.plot(L, c["engine_gaussian"], "-s", color=C2, ms=8, label="engine, raw Gaussian")
    ax.plot(L, c["matrix_gaussian"], "-^", color=C3, ms=8, label="comparables only, Gaussian")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage (out-of-sample prints)")
    ax.set_title("Reliability of prediction intervals", color=TEXT, loc="left")
    ax.legend(loc="upper left")
    return _png(fig)


def fig_rolling_coverage(res: BacktestResult, engine: PricingEngine, shock: tuple | None) -> str:
    i90 = list(res.levels).index(0.9)
    z = np.abs(res.y - res.mu) / res.sigma
    days = np.unique(res.day)
    cov_c = np.array([(z[res.day == d] <= res.mult[res.day == d, i90]).mean() for d in days])
    cov_g = np.array([(z[res.day == d] <= 1.6448536).mean() for d in days])
    k = 20
    roll = lambda a: np.convolve(a, np.ones(k) / k, mode="valid")
    dates = engine.md.dates[days][k - 1:]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a1.axhline(0.9, color=TEXT2, lw=1, ls="--")
    a1.plot(dates, roll(cov_c), color=C1, label="engine + adaptive conformal")
    a1.plot(dates, roll(cov_g), color=C2, label="engine, raw Gaussian")
    a1.set_ylabel("90% interval coverage\n(20-day rolling)")
    a1.set_title("Coverage through time", color=TEXT, loc="left")
    a1.legend(loc="lower left")
    a2.plot(engine.md.dates, engine.md.oas[:, 3] * 1e4, color=C1)
    a2.set_ylabel("BBB index OAS (bps)")
    for ax in (a1, a2):
        if shock:
            ax.axvspan(np.datetime64(shock[0]), np.datetime64(shock[1]), color=GRID, alpha=0.7, lw=0)
    if shock:
        a2.text(np.datetime64(shock[0]), a2.get_ylim()[1], " simulated Energy shock", va="top", color=TEXT2, fontsize=8)
    return _png(fig)


def fig_by_staleness(m: dict) -> tuple[str, str]:
    names = [b[0] for b in STALE_BUCKETS if m["by_staleness"].get(b[0])]
    seg = [m["by_staleness"][n] for n in names]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, (key, col, lab) in enumerate((("mae_bps_last_print", C2, "last print carried forward"),
                                         ("mae_bps_matrix_only", C3, "comparables only (matrix)"),
                                         ("mae_bps_engine", C1, "engine (comparables + filtered history)"))):
        ax.bar(x + (j - 1) * w, [s[key] for s in seg], w - 0.02, color=col, label=lab)
    ax.set_xticks(x, names)
    ax.set_xlabel("business days since the bond last traded")
    ax.set_ylabel("mean absolute error (bps)")
    ax.set_title("Point error vs. staleness", color=TEXT, loc="left")
    ax.legend(loc="upper left")
    a = _png(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(x, [s["mean_width90_bps"] for s in seg], 0.55, color=C1)
    for b, s in zip(bars, seg):
        ax.annotate(f"cov {s['coverage90']:.1%}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, names)
    ax.set_xlabel("business days since the bond last traded")
    ax.set_ylabel("mean 90% interval width (bps)")
    ax.set_title("Uncertainty grows with staleness — coverage stays at 90%", color=TEXT, loc="left")
    return a, _png(fig)


def fig_pit(m: dict) -> str:
    h = np.array(m["calibration"]["pit_histogram_raw_gaussian"], float)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(np.arange(10) / 10 + 0.05, h / h.sum() * 10, 0.098, color=C1)
    ax.axhline(1, color=TEXT2, ls="--", lw=1)
    ax.set_xlabel("PIT value")
    ax.set_ylabel("density")
    ax.set_title("PIT of the raw Gaussian (pre-conformal)", color=TEXT, loc="left")
    return _png(fig)


def fig_fan(res: BacktestResult, engine: PricingEngine, tape, logs) -> str | None:
    if not res.track:
        return None
    b = max(res.track, key=lambda k: len(res.track[k]))
    tr = res.track[b]
    if tr.size == 0:
        return None
    i90 = 2 + list(res.levels).index(0.9)
    d = tr[:, 0].astype(int)
    mu, sg, mul = tr[:, 1], tr[:, 2], tr[:, i90]
    dates = engine.md.dates[d]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(dates, np.exp(mu - mul * sg) * 1e4, np.exp(mu + mul * sg) * 1e4, color=C1, alpha=0.18,
                    lw=0, label="90% conformal interval")
    ax.plot(dates, np.exp(mu) * 1e4, color=C1, label="engine median")
    m = (tape.bond == b) & (tape.day >= d.min()) & (tape.day <= d.max())
    ax.plot(engine.md.dates[tape.day[m]], np.exp(logs[m]) * 1e4, "o", ms=8, color=C2,
            markeredgecolor="white", markeredgewidth=1.5, label="actual prints")
    bk = engine.book
    from .marketdata import RATINGS
    from .data_io import SECTORS
    ax.set_title(f"{bk.bond_id[b]}  ({RATINGS[bk.rating[b]]}, {SECTORS[bk.sector[b]]}, "
                 f"${bk.issue_size[b]:.0f}mm issue) — daily valuation between sparse prints",
                 color=TEXT, loc="left", fontsize=10)
    ax.set_ylabel("z-spread (bps)")
    ax.legend(loc="upper left")
    return _png(fig)


def _table(rows: list[list], header: list[str]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def write_report(out_dir: Path, m: dict, res: BacktestResult, engine: PricingEngine, tape, logs,
                 shock: tuple | None, sample_quotes: list[dict], bench: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = dict(m, benchmark=bench)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    (out_dir / "sample_quotes.json").write_text(json.dumps(sample_quotes, indent=2))

    pa = m["point_accuracy"]
    pt_rows = [[k, f"{v['mae_bps']:.1f}", f"{v['median_ae_bps']:.1f}", f"{v['rmse_bps']:.1f}",
                f"{v['mae_rel_pct']:.1f}%", f"{v['mae_price']:.3f}",
                f"{v.get('mae_vs_latent_fair_bps', float('nan')):.1f}"] for k, v in pa.items()]
    lv = m["calibration"]["by_level"]
    cal_rows = [[k, f"{v['coverage']:.2%}", f"{m['calibration']['engine_gaussian'][list(m['calibration']['levels']).index(float(k))]:.2%}",
                 f"{v['price_interval_coverage']:.2%}", f"{v['mean_width_bps']:.1f}", f"{v['mean_width_price']:.2f}",
                 f"{v['interval_score_bps']:.1f}", f"{v['gaussian_interval_score_bps']:.1f}"] for k, v in lv.items()]
    seg_rows = [[k, v["n"], f"{v['coverage90']:.1%}", f"{v['coverage90_gaussian']:.1%}", f"{v['mean_width90_bps']:.0f}",
                 f"{v['mae_bps_engine']:.1f}", f"{v['mae_bps_last_print']:.1f}"]
                for k, v in {**m["by_group"], **m["by_staleness"], **(m.get("stress_windows") or {})}.items() if v]
    a, b = fig_by_staleness(m)
    fan = fig_fan(res, engine, tape, logs)
    img = lambda s: f'<img src="data:image/png;base64,{s}"/>' if s else ""
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Illiquid bond valuation — backtest report</title>
<style>body{{font-family:system-ui,Segoe UI,sans-serif;color:{TEXT};max-width:1100px;margin:24px auto;padding:0 16px}}
table{{border-collapse:collapse;margin:8px 0 20px;font-size:13px}}td,th{{border-bottom:1px solid {GRID};padding:4px 10px;text-align:right}}
th{{color:{TEXT2};font-weight:600}}td:first-child,th:first-child{{text-align:left}}img{{max-width:100%}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.muted{{color:{TEXT2}}}pre{{background:#f6f6f6;padding:10px;overflow:auto;font-size:12px}}</style></head><body>
<h1>Illiquid bond valuation &amp; uncertainty calibration</h1>
<p class="muted">Walk-forward backtest {m['test_period'][0]} → {m['test_period'][1]} · {m['n_predictions']:,} out-of-sample prints ·
{m['n_bonds_quoted']} bonds · every prediction uses information strictly before its trade date.</p>
<h2>Point accuracy</h2>{_table(pt_rows, ["predictor", "MAE bps", "median AE bps", "RMSE bps", "MAE relative", "MAE price pts", "MAE vs latent fair (sim)"])}
<h2>Calibration &amp; sharpness</h2>{_table(cal_rows, ["level", "coverage (conformal)", "coverage (raw Gaussian)", "price-interval coverage", "mean width bps", "mean width price", "interval score", "interval score Gaussian"])}
<div class="grid">{img(fig_reliability(m))}{img(fig_pit(m))}</div>
{img(fig_rolling_coverage(res, engine, shock))}
<h2>By liquidity segment</h2>{_table(seg_rows, ["segment", "n", "cov 90 conformal", "cov 90 Gaussian", "width90 bps", "MAE engine", "MAE last print"])}
{img(a)}{img(b)}{img(fan)}
<h2>Latency</h2><pre>{html.escape(json.dumps(bench, indent=2))}</pre>
<h2>Sample quote</h2><pre>{html.escape(json.dumps(sample_quotes[:1], indent=2))}</pre>
</body></html>"""
    p = out_dir / "report.html"
    p.write_text(doc, encoding="utf-8")
    return p
