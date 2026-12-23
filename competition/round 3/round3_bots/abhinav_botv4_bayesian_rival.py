"""Direct rival to Bot V4: selectively undercuts safe flow and avoids toxicity."""
from rfq.sdk import round_lot, round_quote


TOXIC = {"FK5S", "H3VN", "MR8Y", "VG2P"}
CONTRARIAN = {"CN1W", "SA4L", "B7TR"}
FEES = {"A": 0.01, "B": 0.01, "C": 0.02}


def limits(product, closing):
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    def __init__(self, contrarian_edge=0.05, noise_edge=0.065, toxic_edge=0.09):
        self.contrarian_edge = float(contrarian_edge)
        self.noise_edge = float(noise_edge)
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
                customer = str(order.get("customer_id", ""))
                if customer in CONTRARIAN:
                    edge = self.contrarian_edge
                elif customer in TOXIC:
                    edge = self.toxic_edge
                else:
                    edge = self.noise_edge
                edge = max(FEES[product] + 0.008, edge)
                fair = float(market["prices"][product])
                raw = fair + edge if order["side"] == "BUY" else fair - edge
                quote = round_quote(raw, market["products"][product]["tick_size"], order["side"])
                quotes[oid] = quote
                realised = quote - fair if order["side"] == "BUY" else fair - quote
                probability = max(0.0, min(1.0, (0.25 - realised) / 0.20))
                signed = -float(order["quantity"]) if order["side"] == "BUY" else float(order["quantity"])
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
            if (not closing and not self.stopped and pnl >= 0
                    and (int(market.get("price_version", 1)) - 1) % 10 == 9):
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
