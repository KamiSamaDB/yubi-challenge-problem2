"""Feature maps for the cross-sectional spread model.

Target  y = log(z-spread of trade) - log(rating index OAS, lagged by publication delay)

Working in *excess log-spread over the rating index* has three effects:
  1. Spreads stay positive by construction (exp of anything is > 0).
  2. Market-wide moves are absorbed by the index, so y is close to stationary and a
     model fitted on last quarter's trades transfers to today ("matrix pricing").
  3. Errors become relative (a 10% miss on a 60bp AA bond and a 600bp B bond are
     treated alike), which matches how dealers think about spread uncertainty.
"""

from __future__ import annotations

import numpy as np

from .data_io import SECTORS, BondBook
from .marketdata import IS_HY, RATINGS

MEAN_FEATURES = (["intercept"] + [f"rating_{r}" for r in RATINGS[1:]]
                 + ["log_ttm", "log_ttm_x_hy", "log_ttm_sq"]
                 + [f"sector_{s}" for s in SECTORS[1:]]
                 + ["log_size", "log1p_age"])
VAR_FEATURES = ["intercept", "hy", "ccc", "log_size", "log_ttm"]


def _log_ttm(T: np.ndarray) -> np.ndarray:
    return np.log(np.clip(T, 1 / 52, None)) - np.log(7.0)


def mean_design(book: BondBook, idx: np.ndarray, T: np.ndarray, age: np.ndarray) -> np.ndarray:
    n = idx.size
    r, s = book.rating[idx], book.sector[idx]
    lt = _log_ttm(T)
    hy = IS_HY[r].astype(float)
    cols = [np.ones(n)]
    cols += [(r == k).astype(float) for k in range(1, len(RATINGS))]
    cols += [lt, lt * hy, lt ** 2]
    cols += [(s == k).astype(float) for k in range(1, len(SECTORS))]
    cols += [np.log(book.issue_size[idx] / 500.0), np.log1p(np.clip(age, 0, None))]
    return np.column_stack(cols)


def var_design(book: BondBook, idx: np.ndarray, T: np.ndarray) -> np.ndarray:
    r = book.rating[idx]
    return np.column_stack([
        np.ones(idx.size), IS_HY[r].astype(float), (r == len(RATINGS) - 1).astype(float),
        np.log(book.issue_size[idx] / 500.0), _log_ttm(T),
    ])
