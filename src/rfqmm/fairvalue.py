"""Fair value of every product.

Bases are martingales, so their fair value is the reference price. A derived product trades at
``formula(bases) + gap`` and the gap is an AR(1) that reverts at rate ``1 - phi`` per interval, so

    E[next reference price] = formula(bases) + phi * gap

The dealer can read the gap directly because the formulas are public.
"""
from __future__ import annotations

import numpy as np

from .market import Universe


class FairValue:
    def __init__(self, universe: Universe, use_gap: bool = True):
        self.u = universe
        self.use_gap = use_gap

    def gap(self, prices: np.ndarray) -> np.ndarray:
        """Observed gap of each derived product (reference price minus its formula value)."""
        u = self.u
        return prices[u.n_base:] - u.formula_price(prices[:u.n_base])

    def fair(self, prices: np.ndarray) -> np.ndarray:
        if not self.use_gap:
            return prices.copy()
        u = self.u
        fair = prices.copy()
        g = self.gap(prices)
        fair[u.n_base:] = prices[u.n_base:] - (1.0 - u.gap_phi) * g
        return fair
