"""Bounded auction participation with settlement-neutral inventory recycling.

Customer execution is fee-free; exchange liquidation is not. Public losing
auction prices identify a counterfactual winning threshold. Own wins censor it.
No information or state is shared across Dealer instances or sessions.
"""
import math
from rfq.sdk import round_lot, round_quote

PRODUCTS = ("A", "B", "C")


class Dealer:
    def __init__(self, seed_budget=1.6, profit_share=0.10, basket_size=24,
                 order_value=0.5, notional_value=0.0005, participation=True,
                 learning=True):
        self.config = (seed_budget, profit_share, basket_size, order_value,
                       notional_value, participation, learning)
        self.seed_budget = float(seed_budget)
        self.profit_share = float(profit_share)
        self.basket_size = int(basket_size)
        self.order_value = float(order_value)
        self.notional_value = float(notional_value)
        self.participation = bool(participation)
        self.learning = bool(learning)
        self.interval = None
        self.version = None
        self.basket = 0
        self.spent = 0.0
        self.pending = {}
        self.samples = {}
        self.last_prices = {}
        self.decisions = {}

    @staticmethod
    def num(x):
        y = float(x or 0)
        return y if math.isfinite(y) else 0.0

    def observe(self, market):
        iid, ver = market["interval_id"], market["price_version"]
        if self.interval is not None and (iid < self.interval or ver < self.version):
            self.__init__(*self.config)
        self.interval, self.version = iid, ver

    def target(self, market):
        px, specs = market["prices"], market["products"]
        gap = px["C"] - px["A"] - px["B"]
        fees = sum(self.num(specs[p].get("fee_per_unit")) +
                   self.num(specs[p].get("fee_rate")) * px[p] for p in PRODUCTS)
        if self.basket == 0 and abs(gap) >= 2 * fees + 0.04:
            cap = min(self.basket_size, *(int(specs[p]["max_long"]) for p in PRODUCTS),
                      *(int(specs[p]["max_short"]) for p in PRODUCTS))
            self.basket = -cap if gap > 0 else cap
        elif self.basket and abs(gap) <= fees and not market.get("closing"):
            self.basket = 0
        return {"A": -self.basket, "B": -self.basket, "C": self.basket}

    def probability(self, key, edge, tick):
        values = self.samples.get(key, []) if self.learning else []
        # Weak size-sensitive prior, updated only by public rival wins.
        prior_threshold = -0.02 - 0.25 / key[2]
        prior = 1 / (1 + math.exp(max(-40, min(40, (edge - prior_threshold) / 0.025))))
        if not values:
            return prior
        wins = sum(1 if edge < x - tick * 0.1 else 0.5 if abs(edge - x) < tick * 0.1 else 0 for x in values)
        return (2 * prior + wins) / (2 + len(values))

    def quote(self, orders, market, portfolio):
        self.observe(market)
        out = {o["order_id"]: None for o in orders}
        self.decisions = {o["order_id"]: "missing" for o in orders}
        if market.get("closing"):
            return out
        prices, specs = market["prices"], market["products"]
        positions = {p: self.num(portfolio.get("positions", {}).get(p)) for p in PRODUCTS}
        target = self.target(market)
        # Positive mark-to-market is haircut, reserved profit is never spent twice.
        pnl = self.num(portfolio.get("pnl"))
        budget = max(0.0, self.seed_budget + min(2.0, self.profit_share * max(0.0, pnl - 2.0)) - self.spent)
        if not self.participation:
            budget = 0.0
        candidates = []
        for o in orders:
            oid, p, side = o["order_id"], o["product_id"], o["side"]
            qty = self.num(o["quantity"])
            if p not in specs or qty <= 0 or side not in ("BUY", "SELL"):
                self.decisions[oid] = "invalid"
                continue
            sign = 1 if side == "BUY" else -1
            delta = -sign * qty
            spec, ref = specs[p], prices[p]
            tick = float(spec["tick_size"])
            fee = self.num(spec.get("fee_per_unit")) + ref * self.num(spec.get("fee_rate"))
            # C fair is exact terminal fair; current basis is a separate hedge cost.
            fair = ref if p != "C" else prices["A"] + prices["B"]
            basis_cost = sign * (ref - fair)
            key = (p, side, qty)
            best = None
            for k in range(-40, 11):
                price = float(round_quote(ref + sign * k * tick, tick, side))
                edge = sign * (price - ref)
                # Liquidation/rebalancing at the public exchange, including fee.
                margin = edge - fee
                if p == "C":
                    margin = min(margin, edge + basis_cost)
                cost = qty * max(0.0, -margin)
                if cost > budget + 1e-9:
                    continue
                prob = self.probability(key, edge, tick)
                benefit = self.order_value + self.notional_value * qty * ref
                value = prob * (qty * margin + benefit)
                if best is None or value > best[0]:
                    best = (value, price, cost, prob)
            self.pending[oid] = (key, ref, sign, qty, fee, None)
            if best and best[0] > 0:
                candidates.append((best[0] / max(best[2], 0.05), str(oid), o, delta, best))
            else:
                self.decisions[oid] = "budget_or_value"
        planned = {p: 0.0 for p in PRODUCTS}
        # Greedy marginal score per worst-case subsidy; deterministic tie-break.
        for _, _, o, delta, best in sorted(candidates, key=lambda c: (-c[0], c[1])):
            oid, p = o["order_id"], o["product_id"]
            value, price, cost, prob = best
            projected = positions[p] + planned[p] + delta
            spec = specs[p]
            if not -self.num(spec["interval_max_short"]) <= projected <= self.num(spec["interval_max_long"]):
                self.decisions[oid] = "capacity"
                continue
            if cost > budget + 1e-9:
                self.decisions[oid] = "budget"
                continue
            out[oid] = float(price)
            self.decisions[oid] = "quoted"
            planned[p] += delta
            budget -= cost
            key, ref, sign, qty, fee, _ = self.pending[oid]
            self.pending[oid] = (key, ref, sign, qty, fee, cost)
        return out

    def on_customer_result(self, result):
        info = self.pending.pop(result.get("order_id"), None)
        if not info or result.get("status") != "filled" or result.get("price") is None:
            return
        key, ref, sign, qty, fee, cost = info
        edge = sign * (self.num(result["price"]) - ref)
        if result.get("traded"):
            self.spent += max(0.0, fee - edge) * min(qty, self.num(result.get("quantity")))
        elif self.learning:
            values = self.samples.setdefault(key, [])
            values.append(edge)
            del values[:-40]

    def hedge(self, market, portfolio):
        self.observe(market)
        target = self.target(market)
        trades = []
        for p in PRODUCTS:
            spec = market["products"][p]
            pos = self.num(portfolio.get("positions", {}).get(p))
            change = target[p] - pos
            qty = round_lot(abs(change), spec["lot_size"])
            if qty:
                trades.append((p, "BUY" if change > 0 else "SELL", int(qty)))
        return trades
