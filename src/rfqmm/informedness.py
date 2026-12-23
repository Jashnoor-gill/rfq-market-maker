"""Online inference of customer informedness (adverse selection).

For an RFQ of side ``s`` and quantity ``q`` the next-interval move of the product, in units of its
own volatility and signed by ``s``, has mean ``m_c * sqrt(q)`` where ``m_c`` is a customer constant:
positive for informed customers, negative for "dumb" ones, ~0 otherwise.

``m_c`` is estimated by a shrunk regression through the origin,

    m_c = sum(a_i sqrt(q_i)) / (sum(q_i) + prior_n),      a_i = s_i * move_i / sigma_i

Every RFQ is informative (not only the ones the dealer won), because all dealers see the whole flow
and the price move is public.
"""
from __future__ import annotations

import numpy as np


class CustomerModel:
    def __init__(self, n_customers: int, prior_n: float = 40.0, label_threshold: float = 0.07):
        self.sa = np.zeros(n_customers)
        self.sq = np.zeros(n_customers)
        self.prior_n = prior_n
        self.label_threshold = label_threshold
        self._prev_orders: list = []
        self._prev_prices: np.ndarray | None = None

    def observe(self, universe, prices: np.ndarray) -> None:
        """Call once per interval with the *new* prices; it scores the previous interval's RFQs."""
        if self._prev_prices is not None and self._prev_orders:
            sig = universe.sigma_px(self._prev_prices)
            move = (prices - self._prev_prices) / sig
            for o in self._prev_orders:
                self.sa[o.customer] += o.side * move[o.product] * np.sqrt(o.qty)
                self.sq[o.customer] += o.qty

    def remember(self, orders: list, prices: np.ndarray) -> None:
        self._prev_orders = list(orders)
        self._prev_prices = prices.copy()

    def slope(self, customer: int) -> float:
        return float(self.sa[customer] / (self.sq[customer] + self.prior_n))

    def slopes(self) -> np.ndarray:
        return self.sa / (self.sq + self.prior_n)

    def labels(self) -> np.ndarray:
        """+1 informed, -1 dumb, 0 normal (for diagnostics)."""
        m = self.slopes()
        return np.where(m > self.label_threshold, 1, np.where(m < -self.label_threshold, -1, 0))
