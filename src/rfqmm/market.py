"""Synthetic market: base assets, formula-derived products and their price process.

The universe mirrors the structure of the competition problem:

* ``n_base`` independent base assets follow a Gaussian martingale.
* ``n_derived`` products are public linear formulas over the bases plus a constant.
  Each derived reference price is ``formula(bases) + gap`` where the gap is a mean-reverting
  AR(1) residual (half-life of roughly one interval). Hedging a derived position with the bases
  therefore leaves only the (small, reverting) gap as risk.
* Every product has a position limit, a per-unit breach penalty and exchange costs.

Everything is generated from a seed, so every experiment is reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Universe:
    n_base: int
    n_derived: int
    W: np.ndarray            # (n_derived, n_base) formula weights
    const: np.ndarray        # (n_derived,)
    base0: np.ndarray        # (n_base,) initial base prices
    base_sigma_px: np.ndarray  # (n_base,) per-interval price volatility in price units
    gap_phi: float
    gap_sigma_px: np.ndarray   # (n_derived,) AR(1) innovation sd in price units
    limit: np.ndarray        # (N,) interval position limit (units)
    penalty_per_unit: np.ndarray  # (N,) charged per unit beyond the limit, every interval
    fee_bps: np.ndarray      # (N,) exchange fee, bps of notional
    half_spread_bps: np.ndarray  # (N,) exchange half spread, bps
    tick: float = 0.01
    pre_match_frac: float = 0.5   # share of an informed RFQ's price impact that lands before the match

    @property
    def n_products(self) -> int:
        return self.n_base + self.n_derived

    def is_base(self, p: int) -> bool:
        return p < self.n_base

    def names(self) -> list[str]:
        return [f"B{i + 1:03d}" for i in range(self.n_base)] + [f"D{i + 1:03d}" for i in range(self.n_derived)]

    def formula_price(self, bases: np.ndarray) -> np.ndarray:
        """Formula value of every derived product for the given base prices."""
        return self.W @ bases + self.const

    def exposure_matrix(self) -> np.ndarray:
        """(N, n_base): base-exposure of one unit of each product (identity for bases)."""
        return np.vstack([np.eye(self.n_base), self.W])

    def sigma_px(self, prices: np.ndarray) -> np.ndarray:
        """Per-interval price volatility of each product in price units."""
        formula_sd = np.sqrt((self.W ** 2) @ (self.base_sigma_px ** 2))
        gap_sd = self.gap_sigma_px
        return np.concatenate([self.base_sigma_px, np.sqrt(formula_sd ** 2 + gap_sd ** 2)])


def make_universe(n_base: int = 20, n_derived: int = 80, seed: int = 0) -> Universe:
    rng = np.random.default_rng(seed)
    base0 = rng.uniform(80.0, 4000.0, n_base)
    base_vol_bps = rng.uniform(18.0, 45.0, n_base)
    base_sigma_px = base0 * base_vol_bps / 1e4

    W = np.zeros((n_derived, n_base))
    const = np.zeros(n_derived)
    for d in range(n_derived):
        k = min(int(rng.choice([1, 2, 3, 4, 6], p=[0.2, 0.3, 0.25, 0.15, 0.1])), n_base)
        idx = rng.choice(n_base, size=k, replace=False)
        w = rng.choice([0.25, 0.5, 1.0, 1.5, 2.0], size=k)
        if k > 1 and rng.random() < 0.25:
            w[0] = -w[0]
        W[d, idx] = w
        formula0 = W[d] @ base0
        # constant keeps the product strictly positive and gives it a non-trivial level
        const[d] = max(0.0, 0.3 * np.abs(W[d]) @ base0 - formula0) + rng.uniform(0.0, 0.2) * abs(formula0)
    formula_sd = np.sqrt((W ** 2) @ (base_sigma_px ** 2))
    # stationary gap sd ~ 0.6 x the per-interval formula sd
    gap_phi = 0.93
    gap_sigma_px = 0.6 * formula_sd * np.sqrt(1.0 - gap_phi ** 2)

    n = n_base + n_derived
    limit = np.concatenate([
        rng.choice([50.0, 100.0], n_base),
        rng.choice([5.0, 10.0, 15.0, 25.0], n_derived, p=[0.44, 0.2, 0.16, 0.2]),
    ])
    prices0 = np.concatenate([base0, W @ base0 + const])
    penalty_per_unit = 0.004 * prices0
    fee_bps = np.concatenate([rng.uniform(0.15, 0.4, n_base), rng.uniform(0.3, 0.6, n_derived)])
    half_spread_bps = np.concatenate([rng.uniform(0.6, 1.2, n_base), rng.uniform(2.0, 4.0, n_derived)])
    return Universe(n_base, n_derived, W, const, base0, base_sigma_px, gap_phi, gap_sigma_px,
                    limit, penalty_per_unit, fee_bps, half_spread_bps)


class PriceProcess:
    """Base martingales + AR(1) derived gaps. ``prices`` are the dealer-visible reference prices."""

    def __init__(self, universe: Universe, rng: np.random.Generator):
        self.u = universe
        self.rng = rng
        self.bases = universe.base0.copy()
        self.gaps = np.zeros(universe.n_derived)
        # start the gap at a draw from its stationary distribution
        stat_sd = universe.gap_sigma_px / np.sqrt(1.0 - universe.gap_phi ** 2)
        self.gaps = rng.normal(0.0, stat_sd)

    @property
    def prices(self) -> np.ndarray:
        derived = self.u.formula_price(self.bases) + self.gaps
        return np.concatenate([self.bases, derived])

    def apply_shock(self, base_shock: np.ndarray) -> None:
        """Immediate (pre-match) impact of customer information on the base assets."""
        self.bases = np.maximum(self.bases + base_shock, 1.0)

    def step(self, base_shock: np.ndarray | None = None) -> np.ndarray:
        """Advance one interval; ``base_shock`` is the customer-information price impact on the bases."""
        z = self.rng.standard_normal(self.u.n_base)
        self.bases = np.maximum(self.bases + self.u.base_sigma_px * z + (0.0 if base_shock is None else base_shock), 1.0)
        zg = self.rng.standard_normal(self.u.n_derived)
        self.gaps = self.u.gap_phi * self.gaps + self.u.gap_sigma_px * zg
        return self.prices
