"""Quote optimisation: choose the edge that maximises expected profit on a learned win curve."""
from __future__ import annotations

import numpy as np


class WinCurve:
    """P(win | edge_bps) = sigmoid(a - b * edge), fitted online by SGD on all quote outcomes.

    ``edge_bps`` is measured from the *reference* price, which is what the customer's hidden limit
    is compared against.
    """

    def __init__(self, a: float = 1.5, b: float = 0.15, lr: float = 0.02, learn: bool = True):
        self.a, self.b, self.lr, self.learn = a, b, lr, learn

    def prob(self, edge_bps):
        return 1.0 / (1.0 + np.exp(-(self.a - self.b * np.asarray(edge_bps, dtype=float))))

    def update(self, edge_bps: float, won: bool) -> None:
        if not self.learn:
            return
        err = float(won) - float(self.prob(edge_bps))
        self.a += self.lr * err
        self.b = float(np.clip(self.b - self.lr * err * edge_bps / 10.0, 0.03, 0.6))


def choose_edge(win: WinCurve, offset_bps: float, cost_bps: float, risk_cost_bps: float,
                grid: np.ndarray) -> tuple[float, float]:
    """Best edge over ``grid`` (edge vs fair value, bps). Returns (edge_vs_fair, expected_value_bps).

    * ``offset_bps``  fair-vs-reference shift in the customer's direction (reference edge = grid + offset)
    * ``cost_bps``    expected cost of unwinding the position (hedge half-spread + fees)
    * ``risk_cost_bps`` inventory-risk charge of the position change (negative if it reduces risk)
    """
    p = win.prob(grid + offset_bps)
    ev = p * (grid - cost_bps - risk_cost_bps)
    i = int(np.argmax(ev))
    return float(grid[i]), float(ev[i])
