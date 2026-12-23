"""Bot V3: OU basis-arbitrage specialist with RFQ inventory netting."""
from rfq.sdk import round_lot, round_quote


FEES = {"A": 0.01, "B": 0.01, "C": 0.02}
BASIS_MEAN = -0.0131


def limits(product, closing):
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    def __init__(self, ab_edge=0.09, c_edge=0.075, entry=0.15, exit=0.045):
        self.ab_edge = float(ab_edge)
        self.c_edge = float(c_edge)
        self.entry = float(entry)
        self.exit = float(exit)
        self.basis_position = 0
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
                edge = self.c_edge if product == "C" else self.ab_edge
                fee = float(market["products"][product].get("fee_per_unit", FEES[product]))
                edge = max(fee + 0.01, edge)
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

    def _basis_units(self, market, pnl):
        if pnl <= 5.0 or self.stopped:
            self.basis_position = 0
            return 0
        p = market["prices"]
        deviation = float(p["C"]) - float(p["A"]) - float(p["B"]) - BASIS_MEAN
        magnitude = abs(deviation)
        sign = -1 if deviation > 0 else 1
        if self.basis_position and (magnitude <= self.exit or sign * self.basis_position < 0):
            self.basis_position = 0
        if magnitude >= self.entry:
            size = min(45, max(5, int(round(200.0 * (magnitude - self.entry)))))
            size = min(size, max(0, int(pnl / 0.50)))
            if size and (not self.basis_position or size > abs(self.basis_position)):
                self.basis_position = sign * size
        return self.basis_position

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
                c = self._basis_units(market, pnl)
                targets = {"A": -c, "B": -c, "C": c}
                phase = (int(market.get("price_version", 1)) - 1) % 10
                if phase == 9:
                    expected = self.expected.get(int(market.get("interval_id", 0)), {})
                    for product in targets:
                        targets[product] -= float(expected.get(product, 0.0))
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
