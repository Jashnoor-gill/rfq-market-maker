"""Dealer interface and simple rival dealers used as the competition in tournaments."""
from __future__ import annotations

import numpy as np

from ..market import Universe


class Dealer:
    """A dealer answers every RFQ with a price (or ``None`` to decline) and may hedge afterwards."""

    name = "dealer"

    def start(self, universe: Universe, n_intervals: int) -> None:
        self.u = universe
        self.n_intervals = n_intervals

    def quote(self, obs) -> dict:                      # {oid: price | None}
        raise NotImplementedError

    def hedge(self, obs, my_fills: dict) -> list:      # [(product_index, signed_qty)]
        return []


class FixedSpreadDealer(Dealer):
    """Quote ``edge_bps`` away from the reference price. Optionally respect limits / hedge the bases."""

    def __init__(self, name: str, edge_bps: float, respect_limits: bool = True, hedge: bool = False,
                 jitter: float = 0.5, seed: int = 0):
        self.name = name
        self.edge_bps = edge_bps
        self.respect_limits = respect_limits
        self.do_hedge = hedge
        self.jitter = jitter                       # per-quote relative noise on the edge
        self._seed = seed

    def start(self, universe, n_intervals):
        super().start(universe, n_intervals)
        self._rng = np.random.default_rng(self._seed)

    def quote(self, obs) -> dict:
        u = self.u
        out = {}
        reserved = np.zeros(u.n_products)
        for o in obs.orders:
            p = o.product
            if self.respect_limits:
                after = obs.positions[p] + reserved[p] - o.side * o.qty
                cur = obs.positions[p] + reserved[p]
                if abs(after) > u.limit[p] and abs(after) > abs(cur):
                    out[o.oid] = None
                    continue
                reserved[p] -= 0.5 * o.side * o.qty          # assume ~50% of quotes get hit
            edge = self.edge_bps * (1.0 + self.jitter * (2.0 * self._rng.random() - 1.0))
            out[o.oid] = obs.prices[p] * (1.0 + o.side * edge / 1e4)
        return out

    def hedge(self, obs, my_fills):
        if not self.do_hedge:
            return []
        expo = self.u.exposure_matrix().T @ obs.positions
        trades = [(b, -round(float(expo[b]))) for b in range(self.u.n_base) if abs(expo[b]) >= 1.0]
        return [(b, q) for b, q in trades if q]
