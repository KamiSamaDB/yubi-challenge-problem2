"""Loads real market data downloaded from FRED (Federal Reserve Bank of St. Louis).

* US Treasury constant-maturity par yields (H.15): DGS1MO ... DGS30
* ICE BofA US corporate option-adjusted spread indices by rating: AAA ... CCC

All series are aligned on the union of index business days and forward-filled across
holidays where only one source published (the standard "last known value" convention).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .curve import ZeroCurve

TREASURY_SERIES: tuple[tuple[str, float], ...] = (
    ("DGS1MO", 1 / 12), ("DGS3MO", 0.25), ("DGS6MO", 0.5), ("DGS1", 1.0),
    ("DGS2", 2.0), ("DGS3", 3.0), ("DGS5", 5.0), ("DGS7", 7.0),
    ("DGS10", 10.0), ("DGS20", 20.0), ("DGS30", 30.0),
)
RATINGS: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
OAS_SERIES: dict[str, str] = dict(zip(RATINGS, (
    "BAMLC0A1CAAA", "BAMLC0A2CAA", "BAMLC0A3CA", "BAMLC0A4CBBB",
    "BAMLH0A1HYBB", "BAMLH0A2HYB", "BAMLH0A3HYC",
)))
IS_HY = np.array([r in ("BB", "B", "CCC") for r in RATINGS])


def read_fred_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    dates, vals = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if not row or not row[0].strip():
                continue
            dates.append(np.datetime64(row[0].strip(), "D"))
            v = row[1].strip() if len(row) > 1 else ""
            vals.append(float(v) if v not in ("", ".") else np.nan)
    return np.array(dates, dtype="datetime64[D]"), np.array(vals, dtype=float)


def _align(series: list[tuple[np.ndarray, np.ndarray]], axis: np.ndarray) -> np.ndarray:
    out = np.full((axis.size, len(series)), np.nan)
    for j, (d, v) in enumerate(series):
        good = np.isfinite(v)
        d, v = d[good], v[good]
        pos = np.searchsorted(d, axis, side="right") - 1  # last value on/before date
        has = pos >= 0
        out[has, j] = v[pos[has]]
    return out


@dataclass
class MarketData:
    dates: np.ndarray            # (D,) datetime64[D]
    tenors: np.ndarray           # (K,)
    par_yields: np.ndarray       # (D, K) decimal
    oas: np.ndarray              # (D, R) decimal spread
    curves: list[ZeroCurve] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.curves:
            self.curves = [ZeroCurve.bootstrap(self.tenors, y) for y in self.par_yields]

    def __len__(self) -> int:
        return int(self.dates.size)

    def day_on_or_before(self, date) -> int:
        i = int(np.searchsorted(self.dates, np.datetime64(date, "D"), side="right") - 1)
        if i < 0:
            raise ValueError(f"{date} precedes market data start {self.dates[0]}")
        return i

    def slice(self, stop: int) -> "MarketData":
        """Market data truncated to days [0, stop) — used by look-ahead tests."""
        return MarketData(self.dates[:stop], self.tenors, self.par_yields[:stop],
                          self.oas[:stop], self.curves[:stop])


def load_market_data(raw_dir: Path | str) -> MarketData:
    raw_dir = Path(raw_dir)
    oas_raw = [read_fred_csv(raw_dir / f"{OAS_SERIES[r]}.csv") for r in RATINGS]
    tsy_raw = [read_fred_csv(raw_dir / f"{s}.csv") for s, _ in TREASURY_SERIES]

    # axis: days on which at least one OAS index published, within common coverage
    start = max(d[np.isfinite(v)][0] for d, v in oas_raw + tsy_raw)
    end = min(d[np.isfinite(v)][-1] for d, v in oas_raw + tsy_raw)
    axis = np.unique(np.concatenate([d[np.isfinite(v)] for d, v in oas_raw]))
    axis = axis[(axis >= start) & (axis <= end)]

    oas = _align(oas_raw, axis) / 100.0
    par = _align(tsy_raw, axis) / 100.0
    if np.isnan(oas).any() or np.isnan(par).any():
        raise ValueError("market data has gaps that cannot be forward-filled")
    if (oas <= 0).any():
        raise ValueError("non-positive OAS in index data")
    tenors = np.array([t for _, t in TREASURY_SERIES])
    return MarketData(axis, tenors, par, oas)
