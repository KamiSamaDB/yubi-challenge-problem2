"""Illiquid fixed-income valuation engine with calibrated uncertainty.

Pipeline:  market data (Treasury curve + rating OAS indices)
        -> deterministic pricing core (bootstrapped zero curve, z-spread pricing)
        -> cross-sectional Bayesian/robust spread model   (what *similar* bonds say)
        -> per-bond Kalman filter on stale trades          (what *this* bond last said)
        -> Mondrian split-conformal + adaptive conformal  (distribution-free calibration)
        -> spread interval mapped exactly to price interval (price is monotone in spread)
"""

__version__ = "1.0.0"
