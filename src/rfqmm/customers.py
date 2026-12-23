"""Customers and the request-for-quote (RFQ) flow.

Customer types (hidden from the dealers, who have to infer them):

* ``informed`` - the market moves *with* the customer's side after the RFQ (adverse selection).
* ``dumb``     - the market moves *against* the customer's side (free money for a dealer who knows).
* ``normal``   - no information.

The price impact scales with the square root of the quantity, as observed in the competition data.
An RFQ also carries a hidden limit: the furthest (in bps of the reference price) that the customer
accepts a quote from the reference price.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import Universe

INFORMED, DUMB, NORMAL = 1, -1, 0


@dataclass(frozen=True)
class Order:
    oid: int
    customer: int
    product: int
    side: int          # +1: customer buys (dealer quotes an ask), -1: customer sells (dealer quotes a bid)
    qty: float
    limit_bps: float   # hidden to dealers; used by the matcher only

    def public(self) -> "PublicOrder":
        return PublicOrder(self.oid, self.customer, self.product, self.side, self.qty)


@dataclass(frozen=True)
class PublicOrder:
    oid: int
    customer: int
    product: int
    side: int
    qty: float


class CustomerPool:
    def __init__(self, rng: np.random.Generator, n_informed: int = 3, n_dumb: int = 3, n_normal: int = 6,
                 impact_k: float = 0.15, limit_bps: tuple[float, float] = (3.0, 26.0),
                 derived_share: float = 0.7):
        self.rng = rng
        self.types = np.array([INFORMED] * n_informed + [DUMB] * n_dumb + [NORMAL] * n_normal)
        rng.shuffle(self.types)            # the dealers do not get to see this
        self.impact_k = impact_k
        self.limit_bps = limit_bps
        self.derived_share = derived_share
        self._oid = 0

    @property
    def n_customers(self) -> int:
        return len(self.types)

    def generate(self, universe: Universe, n_rfq: int) -> list[Order]:
        rng = self.rng
        orders = []
        derived = rng.random(n_rfq) < self.derived_share
        for i in range(n_rfq):
            if derived[i]:
                p = universe.n_base + int(rng.integers(universe.n_derived))
            else:
                p = int(rng.integers(universe.n_base))
            qty = float(rng.choice([1, 2, 3, 5], p=[0.4, 0.3, 0.2, 0.1]))
            self._oid += 1
            orders.append(Order(self._oid, int(rng.integers(self.n_customers)), p,
                                int(rng.choice([-1, 1])), qty, float(rng.uniform(*self.limit_bps))))
        return orders

    def base_shock(self, universe: Universe, orders: list[Order], prices: np.ndarray) -> np.ndarray:
        """Permanent price impact of this interval's RFQs, delivered through the base assets.

        A shock of ``s`` price units on product ``p`` is spread over the bases it depends on with the
        minimum-variance split, so the product's own price moves by exactly ``s``.
        """
        sig = universe.sigma_px(prices)
        shock = np.zeros(universe.n_base)
        base_var = universe.base_sigma_px ** 2
        for o in orders:
            t = self.types[o.customer]
            if t == NORMAL:
                continue
            s = t * o.side * self.impact_k * sig[o.product] * np.sqrt(o.qty)
            if o.product < universe.n_base:
                shock[o.product] += s
            else:
                w = universe.W[o.product - universe.n_base]
                denom = float((w ** 2) @ base_var)
                if denom > 0:
                    shock += s * w * base_var / denom
        return shock
