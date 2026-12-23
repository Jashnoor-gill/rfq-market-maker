"""Direct rival to Bot V1: tighter quotes with fill-aware neutralisation."""
import math

from rfq.sdk import round_lot, round_quote


FEES = {"A": 0.01, "B": 0.01, "C": 0.02}
TOXIC = {"FK5S", "H3VN", "MR8Y"}


def limits(product, closing):
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    def __init__(self, edge=0.08, toxic_edge=0.09):
        self.edge = float(edge)
        self.toxic_edge = float(toxic_edge)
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

    def quote(self, orders, market, portfolio):
        try:
            pnl = self._pnl(portfolio, market)
            interval = int(market.get("interval_id", 0))
            expected = {"A": 0.0, "B": 0.0, "C": 0.0}
            quotes = {}
            for order in orders:
                oid, product = str(order["order_id"]), str(order["product_id"])
                if self.stopped or pnl < 0:
                    quotes[oid] = None
                    continue
                spec = market["products"][product]
                fee = float(spec.get("fee_per_unit", FEES[product]))
                chosen = self.toxic_edge if order.get("customer_id") in TOXIC else self.edge
                chosen = max(fee + 0.015, chosen)
                fair = float(market["prices"][product])
                raw = fair + chosen if order["side"] == "BUY" else fair - chosen
                quote = round_quote(raw, spec["tick_size"], order["side"])
                quotes[oid] = quote
                realised = quote - fair if order["side"] == "BUY" else fair - quote
                probability = max(0.0, min(1.0, (0.25 - realised) / 0.20))
                dealer_sign = -1.0 if order["side"] == "BUY" else 1.0
                expected[product] += dealer_sign * float(order["quantity"]) * probability
            self.expected[interval] = expected
            self.expected = {k: v for k, v in self.expected.items() if k >= interval - 1}
            return quotes
        except Exception:
            self.stopped = True
            return {str(o.get("order_id", "")): None for o in orders}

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
            else:
                targets = {p: 0.0 for p in positions}
                phase = (int(market.get("price_version", 1)) - 1) % 10
                if phase == 9 and not self.stopped and pnl >= 0:
                    expected = self.expected.get(int(market.get("interval_id", 0)), {})
                    targets.update({p: -float(expected.get(p, 0.0)) for p in targets})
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
