"""Direct rival to Bot V2: undercuts its DP inventory quotes and flattens fast."""
from rfq.sdk import round_lot, round_quote


FEES = {"A": 0.01, "B": 0.01, "C": 0.02}


def limits(product, closing):
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    def __init__(self, neutral_edge=0.07, reducing_edge=0.055, worsening_edge=0.075):
        self.neutral_edge = float(neutral_edge)
        self.reducing_edge = float(reducing_edge)
        self.worsening_edge = float(worsening_edge)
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
            positions = portfolio.get("positions", {})
            interval = int(market.get("interval_id", 0))
            expected = {"A": 0.0, "B": 0.0, "C": 0.0}
            quotes = {}
            for order in orders:
                oid, product = str(order["order_id"]), str(order["product_id"])
                if self.stopped or pnl < 0:
                    quotes[oid] = None
                    continue
                q = float(order["quantity"])
                signed = -q if order["side"] == "BUY" else q
                position = float(positions.get(product, 0.0))
                if abs(position + signed) < abs(position):
                    edge = self.reducing_edge
                elif abs(position + signed) > abs(position):
                    edge = self.worsening_edge
                else:
                    edge = self.neutral_edge
                fee = float(market["products"][product].get("fee_per_unit", FEES[product]))
                edge = max(fee + 0.01, edge)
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
            targets = self._closing(market) if closing and not self.stopped else {p: 0.0 for p in positions}
            phase = (int(market.get("price_version", 1)) - 1) % 10
            if not closing and phase == 9 and not self.stopped and pnl >= 0:
                expected = self.expected.get(int(market.get("interval_id", 0)), {})
                targets = {p: -float(expected.get(p, 0.0)) for p in positions}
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
