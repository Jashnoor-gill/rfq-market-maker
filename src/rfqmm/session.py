"""Session simulator: one trading session with several dealers competing for the same RFQ flow.

Per interval:
  1. customers send RFQs (all dealers see them, the hidden customer type and limit are not shown)
  2. every dealer returns a quote (price or ``None``) for each RFQ
  3. the best quote inside the customer's hidden limit wins (ties broken at random)
  4. dealers may hedge on the exchange (pay half-spread + fee, size is clipped to the position limit)
  5. breach penalties are charged for every unit beyond a product's limit
  6. prices advance; informed/dumb customers' RFQs move the bases (the adverse-selection effect)

At the end everything is marked to the final reference prices.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .customers import CustomerPool, Order, PublicOrder
from .market import PriceProcess, Universe, make_universe


@dataclass
class Observation:
    """What a dealer sees at the start of an interval."""
    t: int
    prices: np.ndarray
    orders: list[PublicOrder]
    positions: np.ndarray
    cash: float
    universe: Universe
    n_intervals: int


@dataclass
class DealerAccount:
    name: str
    positions: np.ndarray
    cash: float = 0.0
    fees: float = 0.0
    penalties: float = 0.0
    fills: int = 0
    volume_notional: float = 0.0
    hedge_notional: float = 0.0
    breach_units: float = 0.0
    equity_curve: list = field(default_factory=list)


@dataclass
class SessionResult:
    seed: int
    accounts: dict[str, DealerAccount]
    final_prices: np.ndarray

    def pnl(self, name: str) -> float:
        a = self.accounts[name]
        return float(a.cash + a.positions @ self.final_prices - a.fees - a.penalties)

    def table(self) -> list[dict]:
        rows = []
        for name, a in self.accounts.items():
            eq = np.array(a.equity_curve) if a.equity_curve else np.zeros(1)
            dd = float(np.max(np.maximum.accumulate(eq) - eq)) if len(eq) else 0.0
            rows.append({"seed": self.seed, "dealer": name, "pnl": self.pnl(name), "fills": a.fills,
                         "volume": a.volume_notional, "hedge_notional": a.hedge_notional,
                         "fees": a.fees, "penalties": a.penalties, "breach_units": a.breach_units,
                         "max_drawdown": dd})
        return rows


def _round_quote(price: float, side: int, tick: float) -> float:
    """Asks round up, bids round down (same convention as a real exchange tick grid)."""
    q = price / tick
    return (np.ceil(q - 1e-9) if side == 1 else np.floor(q + 1e-9)) * tick


class Session:
    def __init__(self, dealers: list, seed: int = 0, n_intervals: int = 60, rfq_per_interval: int = 60,
                 universe: Universe | None = None, **customer_kwargs):
        self.seed = seed
        self.n_intervals = n_intervals
        self.rfq_per_interval = rfq_per_interval
        self.universe = universe or make_universe(seed=seed)
        self.dealers = dealers
        self.rng = np.random.default_rng(10_000 + seed)
        self.price_process = PriceProcess(self.universe, np.random.default_rng(20_000 + seed))
        self.customers = CustomerPool(np.random.default_rng(30_000 + seed), **customer_kwargs)
        names = [d.name for d in dealers]
        if len(set(names)) != len(names):
            raise ValueError("dealer names must be unique")

    # ------------------------------------------------------------------ helpers
    def _execute_hedge(self, acc: DealerAccount, trades, prices: np.ndarray) -> None:
        u = self.universe
        for p, qty in trades:
            qty = float(qty)
            if qty == 0.0:
                continue
            pos = acc.positions[p]
            lim = u.limit[p]
            new = pos + qty
            if abs(new) > abs(pos):
                # exposure-increasing trade: the exchange caps it at the limit (or rejects it outright
                # if the account is already beyond the limit)
                new = float(np.clip(new, -lim, lim)) if abs(pos) <= lim else pos
                qty = new - pos
            if qty == 0.0:
                continue
            sign = 1.0 if qty > 0 else -1.0
            px = prices[p] * (1.0 + sign * u.half_spread_bps[p] / 1e4)
            notional = abs(qty) * px
            acc.cash -= qty * px
            acc.fees += notional * u.fee_bps[p] / 1e4
            acc.positions[p] += qty
            acc.hedge_notional += notional

    def run(self) -> SessionResult:
        u = self.universe
        accounts = {d.name: DealerAccount(d.name, np.zeros(u.n_products)) for d in self.dealers}
        for d in self.dealers:
            d.start(u, self.n_intervals)
        prices = self.price_process.prices
        for t in range(self.n_intervals):
            orders = self.customers.generate(u, self.rfq_per_interval)
            public = [o.public() for o in orders]
            shock = self.customers.base_shock(u, orders, prices)

            # 1-2. quoting
            all_quotes: dict[str, dict] = {}
            for d in self.dealers:
                a = accounts[d.name]
                obs = Observation(t, prices.copy(), public, a.positions.copy(), a.cash, u, self.n_intervals)
                q = d.quote(obs) or {}
                all_quotes[d.name] = q

            # 3. matching. A fraction of the informed customers' impact lands *before* the match, so the
            # reference price at matching time (and the price the dealer hedges at) has already moved.
            self.price_process.apply_shock(u.pre_match_frac * shock)
            match_prices = self.price_process.prices
            fills_by_dealer: dict[str, dict[int, float]] = {d.name: {} for d in self.dealers}
            for o in orders:
                ref = match_prices[o.product]
                best, winners = None, []
                for d in self.dealers:
                    px = all_quotes[d.name].get(o.oid)
                    if px is None or not np.isfinite(px):
                        continue
                    px = _round_quote(float(px), o.side, u.tick)
                    ok = px <= ref * (1 + o.limit_bps / 1e4) if o.side == 1 else px >= ref * (1 - o.limit_bps / 1e4)
                    if not ok:
                        continue
                    score = -px if o.side == 1 else px          # higher is better for the customer
                    if best is None or score > best + 1e-12:
                        best, winners = score, [(d.name, px)]
                    elif abs(score - best) <= 1e-12:
                        winners.append((d.name, px))
                if winners:
                    name, px = winners[int(self.rng.integers(len(winners)))]
                    a = accounts[name]
                    a.positions[o.product] -= o.side * o.qty
                    a.cash += o.side * o.qty * px
                    a.fills += 1
                    a.volume_notional += o.qty * px
                    fills_by_dealer[name][o.oid] = px

            # 4. hedging
            for d in self.dealers:
                a = accounts[d.name]
                obs = Observation(t, match_prices.copy(), public, a.positions.copy(), a.cash, u, self.n_intervals)
                self._execute_hedge(a, d.hedge(obs, fills_by_dealer[d.name]) or [], match_prices)

            # 5. penalties + equity
            for a in accounts.values():
                excess = np.maximum(np.abs(a.positions) - u.limit, 0.0)
                a.breach_units += float(excess.sum())
                a.penalties += float(excess @ u.penalty_per_unit)
                a.equity_curve.append(a.cash + a.positions @ match_prices - a.fees - a.penalties)

            # 6. price move: the rest of the information impact arrives with the usual random walk
            prices = self.price_process.step((1.0 - u.pre_match_frac) * shock)

        return SessionResult(self.seed, accounts, prices)
