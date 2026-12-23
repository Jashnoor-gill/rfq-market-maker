"""Bot V4: Bayesian customer-toxicity learner with posterior-driven quoting."""
import math

from rfq.sdk import round_lot, round_quote


PRIOR = {
    "B7TR": -0.001, "CN1W": -0.049, "FK5S": 0.097, "H3VN": 0.062,
    "LW2K": 0.003, "MR8Y": 0.078, "QX4M": -0.001, "SA4L": -0.036,
    "TJ6D": -0.002, "VG2P": 0.044, "YD7H": 0.002, "ZP9C": -0.005,
}
FEES = {"A": 0.01, "B": 0.01, "C": 0.02}


def limits(product, closing):
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    def __init__(self, prior_strength=16.0, base_edge=0.08, flow_scale=12.0, flow_cap=4):
        self.prior_strength = float(prior_strength)
        self.base_edge = float(base_edge)
        self.flow_scale = float(flow_scale)
        self.flow_cap = int(flow_cap)
        self.posterior = {customer: [self.prior_strength, mean] for customer, mean in PRIOR.items()}
        self.pending = {}
        self.seen = set()
        self.flow = {}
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

    def _learn(self, market):
        version = int(market.get("price_version", 1))
        prices = market["prices"]
        keep = {}
        for oid, event in self.pending.items():
            age = version - event["version"]
            if age < 10:
                keep[oid] = event
                continue
            observation = event["side"] * (float(prices[event["product"]]) - event["price"])
            n, mean = self.posterior.setdefault(event["customer"], [self.prior_strength, 0.0])
            # Cap effective memory so the learner can adapt to regime changes.
            if n >= 80.0:
                n, mean = 64.0, mean
            self.posterior[event["customer"]] = [n + 1.0, (n * mean + observation) / (n + 1.0)]
        self.pending = keep

    def _register(self, orders, market):
        interval = int(market.get("interval_id", 0))
        if interval not in self.flow:
            factor_a = factor_b = 0.0
            for order in orders:
                customer, product = str(order.get("customer_id", "")), str(order["product_id"])
                mean = self.posterior.get(customer, [self.prior_strength, 0.0])[1]
                side = 1.0 if order["side"] == "BUY" else -1.0
                score = side * mean * math.sqrt(float(order["quantity"]) / 4.0)
                if product == "A":
                    factor_a += score
                elif product == "B":
                    factor_b += score
                else:
                    factor_a += 0.65 * score
                    factor_b += 0.35 * score
            self.flow[interval] = (factor_a, factor_b)
            self.flow = {k: v for k, v in self.flow.items() if k >= interval - 4}
        for order in orders:
            oid = str(order["order_id"])
            if oid in self.seen:
                continue
            self.seen.add(oid)
            product = str(order["product_id"])
            self.pending[oid] = {
                "version": int(market.get("price_version", 1)),
                "customer": str(order.get("customer_id", "")),
                "product": product,
                "side": 1.0 if order["side"] == "BUY" else -1.0,
                "price": float(market["prices"][product]),
            }

    def quote(self, orders, market, portfolio):
        try:
            self._learn(market)
            self._register(orders, market)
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
                posterior_mean = self.posterior.get(customer, [self.prior_strength, 0.0])[1]
                fee = float(market["products"][product].get("fee_per_unit", FEES[product]))
                edge = max(fee + 0.008, min(0.095, self.base_edge + 0.25 * posterior_mean))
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

    def _flow_target(self, market, pnl):
        if pnl <= 6.0 or self.stopped:
            return 0, 0
        interval = int(market.get("interval_id", 0))
        score_a = score_b = 0.0
        for lag, weight in ((1, 1.0), (2, 0.6), (3, 0.25)):
            a, b = self.flow.get(interval - lag, (0.0, 0.0))
            score_a += weight * a
            score_b += weight * b
        cap = min(self.flow_cap, max(0, int(pnl / 10.0)))
        return (max(-cap, min(cap, int(round(self.flow_scale * score_a)))),
                max(-cap, min(cap, int(round(self.flow_scale * score_b)))))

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
                a, b = self._flow_target(market, pnl)
                targets = {"A": a, "B": b, "C": 0.0}
                if (int(market.get("price_version", 1)) - 1) % 10 == 9:
                    expected = self.expected.get(int(market.get("interval_id", 0)), {})
                    targets = {p: targets[p] - float(expected.get(p, 0.0)) for p in targets}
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
