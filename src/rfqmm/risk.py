"""Risk controls: limit-aware quoting (governor) and base-netting hedger."""
from __future__ import annotations

import numpy as np

from .market import Universe


class Governor:
    """Refuse quotes that could push a product past its limit.

    Quotes made in the same interval are not independent: several can be hit at once. ``reserved``
    tracks the worst-case (own fill probability = 1) position change of all quotes already sent, so a
    burst of RFQs on the same product cannot overshoot the limit.
    """

    def __init__(self, universe: Universe, soft: float = 0.92, reserve_prob: float = 0.6):
        self.u = universe
        self.soft = soft
        self.reserve_prob = reserve_prob

    def new_interval(self) -> np.ndarray:
        return np.zeros(self.u.n_products)

    def allow(self, positions: np.ndarray, reserved: np.ndarray, p: int, side: int, qty: float) -> bool:
        lim = self.soft * self.u.limit[p]
        cur = positions[p] + reserved[p]
        after = cur - side * qty
        return abs(after) <= lim or abs(after) < abs(cur)

    def reserve(self, reserved: np.ndarray, p: int, side: int, qty: float) -> None:
        reserved[p] -= self.reserve_prob * side * qty


def base_hedge(universe: Universe, positions: np.ndarray, ratio: float = 1.0, deadband: float = 0.5) -> list:
    """Trade each base so that the net base exposure of the whole book is (close to) zero."""
    expo = universe.exposure_matrix().T @ positions
    trades = []
    for b in range(universe.n_base):
        if abs(expo[b]) > deadband:
            q = -round(float(expo[b]) * ratio)
            if q:
                trades.append((b, float(q)))
    return trades


def trim_to_limit(universe: Universe, positions: np.ndarray, target_frac: float = 0.85,
                  trigger_frac: float = 0.97) -> list:
    """Sell/buy back derived products that are about to breach, straight on the exchange."""
    trades = []
    for p in range(universe.n_base, universe.n_products):
        lim = universe.limit[p]
        if abs(positions[p]) > trigger_frac * lim:
            tgt = np.sign(positions[p]) * target_frac * lim
            q = float(np.floor(abs(positions[p] - tgt))) * (-np.sign(positions[p]))
            if q:
                trades.append((p, q))
    return trades
