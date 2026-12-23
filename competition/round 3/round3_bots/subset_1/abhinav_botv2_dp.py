"""Bot V2: finite-horizon quadratic dynamic-programming market maker.

The scalar Riccati recursion solves the inventory-control subproblem offline in
the constructor. Runtime quoting uses the resulting marginal inventory value;
hedging applies the corresponding closed-form feedback control.
"""
import math

from rfq.sdk import round_lot, round_quote


FEES = {"A": 0.01, "B": 0.01, "C": 0.02}
RISK = {"A": 0.0032, "B": 0.0010, "C": 0.0042}
BASIS_MEAN = -0.0131


def limits(product, closing):
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    def __init__(self, base_edge=0.085, execution_cost=0.00025, terminal_cost=0.60):
        self.base_edge = float(base_edge)
        self.execution_cost = float(execution_cost)
        self.terminal_cost = float(terminal_cost)
        self.value = {}
        for product in ("A", "B", "C"):
            table = [self.terminal_cost]
            for _ in range(300):
                nxt = table[-1]
                table.append(RISK[product] + self.execution_cost * nxt / (self.execution_cost + nxt))
            self.value[product] = table
        self.expected = {}
        self.stopped = False
        self.closing_target = None

    def _pnl(self, portfolio, market=None):
        pnl = float(portfolio.get("pnl", 0.0))
        stale = (market is not None and portfolio.get("interval_id") is not None
                 and int(portfolio["interval_id"]) < int(market.get("interval_id", 0)))
        if not stale and pnl < -1e-9:
            self.stopped = True
        return pnl

    def _coefficient(self, product, market):
        remaining = max(0, min(300, 300 - int(market.get("interval_id", 1))))
        return self.value[product][remaining]

    def quote(self, orders, market, portfolio):
        try:
            pnl = self._pnl(portfolio, market)
            positions = portfolio.get("positions", {})
            interval = int(market.get("interval_id", 0))
            expected = {"A": 0.0, "B": 0.0, "C": 0.0}
            quotes = {}
            for order in orders:
                oid, product = str(order["order_id"]), str(order["product_id"])
                if self.stopped or pnl < 0:
                    quotes[oid] = None
                    continue
                quantity = float(order["quantity"])
                position = float(positions.get(product, 0.0))
                signed = -quantity if order["side"] == "BUY" else quantity
                after = position + signed
                marginal = (0.02 * self._coefficient(product, market)
                            * (after * after - position * position) / quantity)
                fee = float(market["products"][product].get("fee_per_unit", FEES[product]))
                edge = max(fee + 0.01, min(0.095, self.base_edge + marginal))
                fair = float(market["prices"][product])
                raw = fair + edge if order["side"] == "BUY" else fair - edge
                quote = round_quote(raw, market["products"][product]["tick_size"], order["side"])
                quotes[oid] = quote
                realised = quote - fair if order["side"] == "BUY" else fair - quote
                probability = max(0.0, min(1.0, (0.25 - realised) / 0.20))
                expected[product] += signed * probability
            self.expected[interval] = expected
            self.expected = {k: v for k, v in self.expected.items() if k >= interval - 1}
            return quotes
        except Exception:
            self.stopped = True
            return {str(o.get("order_id", "")): None for o in orders}

    def _desired(self, market):
        prices = market["prices"]
        deviation = float(prices["C"]) - float(prices["A"]) - float(prices["B"]) - BASIS_MEAN
        c = max(-25, min(25, int(round(-80.0 * deviation))))
        return {"A": -c, "B": -c, "C": c}

    def _closing(self, market):
        if self.closing_target is not None:
            return self.closing_target
        p = market["prices"]
        basis = float(p["C"]) - float(p["A"]) - float(p["B"])
        if abs(basis) <= 0.05:
            return {"A": 0, "B": 0, "C": 0}
        c = 25 if basis < 0 else -25
        self.closing_target = {"A": -c, "B": -c, "C": c}
        return self.closing_target

    def hedge(self, market, portfolio):
        try:
            pnl = self._pnl(portfolio, market)
            positions = portfolio.get("positions", {})
            closing = bool(market.get("closing"))
            if closing and not self.stopped:
                targets = self._closing(market)
            elif self.stopped or pnl < 0:
                targets = {p: 0.0 for p in positions}
            else:
                desired = self._desired(market) if pnl > 5.0 else {p: 0.0 for p in positions}
                phase = (int(market.get("price_version", 1)) - 1) % 10
                expected = self.expected.get(int(market.get("interval_id", 0)), {}) if phase == 9 else {}
                targets = {}
                for product, current_raw in positions.items():
                    current = float(current_raw)
                    coefficient = self._coefficient(product, market)
                    gain = coefficient / (self.execution_cost + coefficient)
                    aim = float(desired.get(product, 0.0)) - float(expected.get(product, 0.0))
                    # Imminent quoted fills are already committed risk: hedge
                    # their expectation fully. Otherwise use DP feedback.
                    targets[product] = aim if phase == 9 else current + gain * (aim - current)
            trades = []
            for product, current_raw in positions.items():
                spec = market["products"][product]
                if not spec.get("tradable_against_exchange", True):
                    continue
                target = float(targets.get(product, 0.0))
                long_, short = limits(spec, closing)
                if long_ is not None:
                    target = min(target, float(long_))
                if short is not None:
                    target = max(target, -float(short))
                current = float(current_raw)
                quantity = round_lot(abs(current - target), spec["lot_size"])
                if quantity:
                    trades.append((product, "SELL" if current > target else "BUY", quantity))
            return trades
        except Exception:
            self.stopped = True
            return []
