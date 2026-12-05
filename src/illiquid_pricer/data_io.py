"""Bond reference data and trade tape: in-memory structure-of-arrays + CSV I/O.

The engine only ever reads these two CSV schemas, so any external universe (e.g. a
TRACE extract, an exchange RFQ log) can be dropped in without code changes:

bonds.csv  : bond_id, rating, sector, coupon_pct, issue_date, maturity_date, issue_size_mm
trades.csv : trade_date, bond_id, clean_price [, true_spread_bps, injected_outlier]

``true_spread_bps`` / ``injected_outlier`` exist only for simulated data and are used
exclusively by evaluation code — never by the engine (enforced by a test).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bond import year_frac
from .marketdata import RATINGS, MarketData

SECTORS: tuple[str, ...] = ("Financials", "Industrials", "Utilities", "Energy", "Technology", "Telecom")


@dataclass
class BondBook:
    bond_id: np.ndarray        # (N,) str
    rating: np.ndarray         # (N,) int index into RATINGS
    sector: np.ndarray         # (N,) int index into SECTORS
    coupon: np.ndarray         # (N,) decimal
    issue_date: np.ndarray     # (N,) datetime64[D]
    maturity: np.ndarray       # (N,) datetime64[D]
    issue_size: np.ndarray     # (N,) USD mm

    def __len__(self) -> int:
        return int(self.bond_id.size)

    def ttm(self, idx: np.ndarray, dates: np.ndarray) -> np.ndarray:
        return year_frac(dates, self.maturity[idx])

    def age(self, idx: np.ndarray, dates: np.ndarray) -> np.ndarray:
        return year_frac(self.issue_date[idx], dates)

    def index_of(self) -> dict[str, int]:
        return {b: i for i, b in enumerate(self.bond_id)}

    def append(self, other: "BondBook") -> "BondBook":
        return BondBook(*(np.concatenate([getattr(self, f), getattr(other, f)])
                          for f in self.__dataclass_fields__))

    def to_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["bond_id", "rating", "sector", "coupon_pct", "issue_date",
                        "maturity_date", "issue_size_mm"])
            for i in range(len(self)):
                w.writerow([self.bond_id[i], RATINGS[self.rating[i]], SECTORS[self.sector[i]],
                            f"{self.coupon[i] * 100:.4f}", str(self.issue_date[i]),
                            str(self.maturity[i]), f"{self.issue_size[i]:.2f}"])

    @classmethod
    def from_csv(cls, path: Path) -> "BondBook":
        rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
        if not rows:
            raise ValueError(f"{path} has no bonds")
        r_idx = {r: i for i, r in enumerate(RATINGS)}
        s_idx = {s: i for i, s in enumerate(SECTORS)}
        ids = [r["bond_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate bond_id in bond reference data")
        try:
            return cls(
                bond_id=np.array(ids),
                rating=np.array([r_idx[r["rating"].strip().upper()] for r in rows]),
                sector=np.array([s_idx[r["sector"].strip()] for r in rows]),
                coupon=np.array([float(r["coupon_pct"]) / 100 for r in rows]),
                issue_date=np.array([r["issue_date"] for r in rows], dtype="datetime64[D]"),
                maturity=np.array([r["maturity_date"] for r in rows], dtype="datetime64[D]"),
                issue_size=np.array([float(r["issue_size_mm"]) for r in rows]),
            )
        except KeyError as e:
            raise ValueError(f"unknown rating/sector/column in {path}: {e}") from e


@dataclass
class TradeTape:
    day: np.ndarray            # (n,) int market-day index, sorted ascending
    bond: np.ndarray           # (n,) int index into BondBook
    clean_price: np.ndarray    # (n,)
    true_spread: np.ndarray    # (n,) decimal, NaN when unknown (real data)
    injected_outlier: np.ndarray  # (n,) bool, False when unknown

    def __len__(self) -> int:
        return int(self.day.size)

    def sorted(self) -> "TradeTape":
        o = np.lexsort((self.bond, self.day))
        return TradeTape(*(getattr(self, f)[o] for f in self.__dataclass_fields__))

    def subset(self, mask: np.ndarray) -> "TradeTape":
        return TradeTape(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))

    def to_csv(self, path: Path, md: MarketData, book: BondBook) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["trade_date", "bond_id", "clean_price", "true_spread_bps", "injected_outlier"])
            for i in range(len(self)):
                w.writerow([str(md.dates[self.day[i]]), book.bond_id[self.bond[i]],
                            f"{self.clean_price[i]:.6f}", f"{self.true_spread[i] * 1e4:.4f}",
                            int(self.injected_outlier[i])])

    @classmethod
    def from_csv(cls, path: Path, md: MarketData, book: BondBook) -> "TradeTape":
        rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
        idx = book.index_of()
        dates = np.array([r["trade_date"] for r in rows], dtype="datetime64[D]")
        day = np.searchsorted(md.dates, dates, side="right") - 1  # weekend prints -> prior day
        missing = [r["bond_id"] for r in rows if r["bond_id"] not in idx]
        if missing:
            raise ValueError(f"trades reference unknown bonds, e.g. {missing[:3]}")
        keep = (day >= 0)
        def col(name, default):
            return np.array([float(r[name]) if r.get(name, "") not in ("", None) else default for r in rows])
        tape = cls(
            day=day.astype(int),
            bond=np.array([idx[r["bond_id"]] for r in rows], dtype=int),
            clean_price=col("clean_price", np.nan),
            true_spread=col("true_spread_bps", np.nan) / 1e4,
            injected_outlier=col("injected_outlier", 0.0).astype(bool),
        )
        return tape.subset(keep).sorted()
