"""The full dealer: fair value + customer informedness + win-curve pricing + risk governor + hedger.

Every component can be switched off with a flag, which is how the ablation study is run.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..fairvalue import FairValue
from ..informedness import CustomerModel
from ..pricing import WinCurve, choose_edge
from ..risk import Governor, base_hedge, trim_to_limit
from .base import Dealer


@dataclass(frozen=True)
class MMConfig:
    use_gap_fair: bool = True       # fair value includes the expected gap reversion
    use_informedness: bool = True   # adjust fair value by the customer's learned adverse-selection slope
    learn_win_curve: bool = True    # fit the win curve online (else keep the prior)
    inventory_skew: bool = True     # charge inventory risk in the objective (skews quotes toward flat)
    use_governor: bool = True       # limit-aware quoting and trim-to-limit
    use_hedge: bool = True          # net exposures through the bases
    risk_bps: float = 8.0           # inventory-risk charge at 100% of the limit (quadratic)
    hedge_ratio: float = 1.0
    info_weight: float | None = None   # share of the learned impact charged to the quote (None = derived)
    edge_min_bps: float = -6.0
    edge_max_bps: float = 40.0


class MarketMaker(Dealer):
    def __init__(self, name: str = "mm", config: MMConfig | None = None, **overrides):
        self.name = name
        self.cfg = replace(config or MMConfig(), **overrides)

    # ------------------------------------------------------------------ lifecycle
    def start(self, universe, n_intervals):
        super().start(universe, n_intervals)
        self.fv = FairValue(universe, use_gap=self.cfg.use_gap_fair)
        self.customers = CustomerModel(n_customers=64)       # sized generously; unseen ids stay at the prior
        self.win = WinCurve(learn=self.cfg.learn_win_curve)
        self.gov = Governor(universe)
        self.grid = np.arange(self.cfg.edge_min_bps, self.cfg.edge_max_bps + 0.25, 0.5)
        self._quoted: dict[int, float] = {}                   # oid -> reference edge (bps) of the quote we sent
        self._base_cost = (universe.half_spread_bps + universe.fee_bps)[:universe.n_base]
        self._abs_w = np.abs(universe.W)
        # Hedged inventory only suffers the part of the impact that lands before the match; unhedged
        # inventory also carries the part that arrives afterwards.
        pre = universe.pre_match_frac
        self._info_w = self.cfg.info_weight if self.cfg.info_weight is not None else (
            pre if self.cfg.use_hedge else 1.0)

    # ------------------------------------------------------------------ costs
    def _unwind_cost_bps(self, prices: np.ndarray) -> np.ndarray:
        """Expected bps cost of hedging one unit of each product (derived products via their bases)."""
        u = self.u
        cost = np.empty(u.n_products)
        cost[:u.n_base] = self._base_cost
        if self.cfg.use_hedge:
            leg_cost = (self._abs_w * prices[:u.n_base]) @ self._base_cost    # price units
            cost[u.n_base:] = leg_cost / prices[u.n_base:]
        else:
            cost[u.n_base:] = 0.0
        return cost

    # ------------------------------------------------------------------ quoting
    def quote(self, obs) -> dict:
        u, cfg = self.u, self.cfg
        prices = obs.prices
        self.customers.observe(u, prices)
        fair = self.fv.fair(prices)
        sig = u.sigma_px(prices)
        cost = self._unwind_cost_bps(prices)
        reserved = self.gov.new_interval()
        out: dict = {}
        for o in obs.orders:
            p, s, q = o.product, o.side, o.qty
            if cfg.use_governor and not self.gov.allow(obs.positions, reserved, p, s, q):
                out[o.oid] = None
                continue
            f = fair[p]
            if cfg.use_informedness:
                f += self._info_w * s * self.customers.slope(o.customer) * sig[p] * np.sqrt(q)
            offset = s * (f - prices[p]) / prices[p] * 1e4         # fair-vs-reference, customer direction
            risk = 0.0
            if cfg.inventory_skew:
                pos = obs.positions[p] + reserved[p]
                lim = u.limit[p]
                risk = cfg.risk_bps * (((pos - s * q) / lim) ** 2 - (pos / lim) ** 2)
            edge, ev = choose_edge(self.win, offset, cost[p], risk, self.grid)
            if ev <= 0.0:
                out[o.oid] = None
                continue
            out[o.oid] = f + s * edge * prices[p] / 1e4
            self._quoted[o.oid] = edge + offset
            if cfg.use_governor:
                self.gov.reserve(reserved, p, s, q)
        self.customers.remember(obs.orders, prices)
        return out

    # ------------------------------------------------------------------ hedging + learning
    def hedge(self, obs, my_fills) -> list:
        for oid, ref_edge in self._quoted.items():
            self.win.update(ref_edge, oid in my_fills)
        self._quoted.clear()
        trades: list = []
        if self.cfg.use_governor:
            trades += trim_to_limit(self.u, obs.positions)
        if self.cfg.use_hedge:
            pos = obs.positions.copy()
            for p, q in trades:
                pos[p] += q
            trades += base_hedge(self.u, pos, ratio=self.cfg.hedge_ratio)
        return trades
