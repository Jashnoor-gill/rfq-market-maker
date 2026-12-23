"""Bot V1: aggressive flow-and-basis dealer for products A, B, and C.

The bot is self-contained: it uses no files or network access at runtime. It
quotes one tick inside the public example dealer, learns tighter competing
quotes from RFQ results, models A/B factor exposure separately from the
C-(A+B) basis, and stops taking new orders if marked PnL becomes negative.
"""
import math

from rfq.sdk import round_lot, round_quote


# Train-only signed markouts. Positive values mean that the customer's side
# tends to predict the next exchange move. Weak cells are shrunk to zero.
CUSTOMER_MARKOUT_1T = {
    ("B7TR", "A"): 0.0078,
    ("FK5S", "A"): 0.0117, ("FK5S", "B"): 0.0068, ("FK5S", "C"): 0.0125,
    ("H3VN", "A"): 0.0134, ("H3VN", "B"): 0.0084, ("H3VN", "C"): 0.0088,
    ("MR8Y", "A"): 0.0131, ("MR8Y", "B"): 0.0104, ("MR8Y", "C"): 0.0070,
    ("QX4M", "C"): 0.0094,
    ("VG2P", "A"): 0.0069,
}

# Fifteen-second flow scores estimated only from training data. C scores
# are projected onto the A/B factors below.
CUSTOMER_FLOW_SCORE = {
    ("B7TR", "A"): 0.162, ("B7TR", "B"): -0.215,
    ("CN1W", "A"): -0.144, ("CN1W", "B"): -0.130, ("CN1W", "C"): -0.145,
    ("FK5S", "A"): 0.357, ("FK5S", "B"): 0.176, ("FK5S", "C"): 0.318,
    ("H3VN", "A"): 0.214, ("H3VN", "B"): 0.198, ("H3VN", "C"): 0.208,
    ("MR8Y", "A"): 0.293, ("MR8Y", "B"): 0.183, ("MR8Y", "C"): 0.217,
    ("SA4L", "B"): -0.171, ("SA4L", "C"): -0.124,
    ("VG2P", "A"): 0.229, ("VG2P", "C"): 0.156,
}

EXCHANGE_FEES = {"A": 0.01, "B": 0.01, "C": 0.02}
BASIS_MEAN = -0.0131


def limit_pair(product, closing):
    """Return the limits applying at the next checkpoint."""
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    """Aggressive market maker with customer-flow and C-basis overlays."""

    def __init__(self, base_edge=0.09, competitor_edge=0.10, flow_scale=3.0,
                 flow_cap=6, basis_entry=0.18, basis_exit=0.05,
                 basis_budget_per_unit=0.50, speculation_pnl=5.0):
        self.base_edge = float(base_edge)
        self.initial_competitor_edge = float(competitor_edge)
        self.flow_scale = float(flow_scale)
        self.flow_cap = int(flow_cap)
        self.basis_entry = float(basis_entry)
        self.basis_exit = float(basis_exit)
        self.basis_budget_per_unit = float(basis_budget_per_unit)
        self.speculation_pnl = float(speculation_pnl)

        self.orders = {}
        self.flow_by_interval = {}
        self.expected_fills = {}
        self.competitor_edges = {}
        self.basis_units = 0
        self.closing_target = None
        self.high_watermark = 0.0
        self.stopped = False
        self.wins = self.losses = self.expired = 0

    def _pnl(self, portfolio, allow_stop=True):
        try:
            pnl = float(portfolio.get("pnl", 0.0))
        except (TypeError, ValueError):
            pnl = 0.0
        if not math.isfinite(pnl):
            self.stopped = True
            return -1.0
        self.high_watermark = max(self.high_watermark, pnl)
        if allow_stop and pnl < -1e-9:
            self.stopped = True
        return pnl

    def fair_value(self, product_id, market, portfolio):
        # Replacement cost is the live exchange price. Moving a C quote all the
        # way to A+B would lose the basis when that fill is hedged at exchange C.
        return float(market["prices"][product_id])

    def _remember_flow(self, orders, interval_id):
        if interval_id in self.flow_by_interval:
            return
        factor_a = factor_b = 0.0
        for order in orders:
            customer = str(order.get("customer_id", ""))
            product = str(order.get("product_id", ""))
            side = 1.0 if order.get("side") == "BUY" else -1.0
            quantity = max(float(order.get("quantity", 0.0)), 0.0)
            score = CUSTOMER_FLOW_SCORE.get((customer, product), 0.0)
            weighted = side * score * math.sqrt(quantity / 4.0) if quantity else 0.0
            if product == "A":
                factor_a += weighted
            elif product == "B":
                factor_b += weighted
            elif product == "C":
                factor_a += 0.65 * weighted
                factor_b += 0.35 * weighted
        self.flow_by_interval[interval_id] = (factor_a, factor_b)
        cutoff = interval_id - 6
        self.flow_by_interval = {k: v for k, v in self.flow_by_interval.items() if k >= cutoff}

    def _flow_targets(self, market, pnl):
        if pnl <= self.speculation_pnl or self.stopped:
            return 0, 0
        interval_id = int(market.get("interval_id", 0))
        phase = (int(market.get("price_version", 1)) - 1) % 10
        weights = {0: 0.25 if phase >= 8 else 0.0, 1: 1.0, 2: 0.70, 3: 0.40, 4: 0.20}
        score_a = score_b = 0.0
        for lag, weight in weights.items():
            a, b = self.flow_by_interval.get(interval_id - lag, (0.0, 0.0))
            score_a += weight * a
            score_b += weight * b
        pnl_cap = max(0, min(self.flow_cap, int(pnl / 8.0)))
        target_a = max(-pnl_cap, min(pnl_cap, int(round(self.flow_scale * score_a))))
        target_b = max(-pnl_cap, min(pnl_cap, int(round(self.flow_scale * score_b))))
        return target_a, target_b

    def quote_price(self, order, fair, market, portfolio):
        product_id = str(order["product_id"])
        customer = str(order.get("customer_id", ""))
        product = market["products"][product_id]
        tick = float(product["tick_size"])
        fee = float(product.get("fee_per_unit", EXCHANGE_FEES.get(product_id, 0.0)))
        adverse = max(0.0, CUSTOMER_MARKOUT_1T.get((customer, product_id), 0.0))
        economic_floor = fee + adverse + 0.005
        key = (product_id, str(order["side"]))
        competitor = self.competitor_edges.get(key, self.initial_competitor_edge)
        edge = max(economic_floor, min(self.base_edge, competitor - tick))
        if edge >= competitor - 1e-9:
            return None
        return fair + edge if order["side"] == "BUY" else fair - edge

    def quote(self, orders, market, portfolio):
        """Quote every positive-expectancy RFQ until the PnL stop fires."""
        try:
            interval_id = int(market.get("interval_id", 0))
            portfolio_interval = portfolio.get("interval_id")
            # After a match the new market is published before its fills and
            # updated portfolio. Do not stop on that deliberately stale view.
            stale_after_match = (portfolio_interval is not None
                                 and int(portfolio_interval) < interval_id)
            pnl = self._pnl(portfolio, allow_stop=not stale_after_match)
            # The live engine publishes the next market before the preceding
            # customer results. Retain one completed interval for attribution.
            self.orders = {k: v for k, v in self.orders.items()
                           if int(v.get("interval_id", interval_id)) >= interval_id - 1}
            self._remember_flow(orders, interval_id)
            quotes = {}
            expected = {"A": 0.0, "B": 0.0, "C": 0.0}
            for order in orders:
                oid = str(order["order_id"])
                product_id = str(order["product_id"])
                self.orders[oid] = {
                    "interval_id": interval_id,
                    "product_id": product_id,
                    "side": str(order["side"]),
                    "reference": float(market["prices"][product_id]),
                }
                if self.stopped or pnl < 0:
                    quotes[oid] = None
                    continue
                fair = self.fair_value(product_id, market, portfolio)
                price = self.quote_price(order, fair, market, portfolio)
                if price is None or not math.isfinite(price) or price <= 0:
                    quotes[oid] = None
                    continue
                tick = market["products"][product_id]["tick_size"]
                quote = round_quote(price, tick, order["side"])
                quotes[oid] = quote
                reference = float(market["prices"][product_id])
                edge = quote - reference if order["side"] == "BUY" else reference - quote
                probability = max(0.0, min(1.0, (0.25 - edge) / 0.20))
                dealer_side = -1.0 if order["side"] == "BUY" else 1.0
                expected[product_id] += dealer_side * float(order["quantity"]) * probability
            self.expected_fills[interval_id] = expected
            self.expected_fills = {k: v for k, v in self.expected_fills.items()
                                   if k >= interval_id - 1}
            return quotes
        except Exception:
            self.stopped = True
            return {str(order.get("order_id", "")): None for order in orders}

    def _basis_target(self, market, pnl):
        if self.stopped or pnl <= self.speculation_pnl:
            self.basis_units = 0
            return 0
        prices = market["prices"]
        deviation = float(prices["C"]) - float(prices["A"]) - float(prices["B"]) - BASIS_MEAN
        magnitude = abs(deviation)
        desired_sign = -1 if deviation > 0 else 1
        if self.basis_units and (magnitude <= self.basis_exit or self.basis_units * desired_sign < 0):
            self.basis_units = 0
        if magnitude >= self.basis_entry:
            size = 10 if magnitude < 0.22 else 25 if magnitude < 0.30 else 40
            risk_cap = max(0, min(45, int(pnl / self.basis_budget_per_unit)))
            size = min(size, risk_cap)
            if size and (not self.basis_units or abs(self.basis_units) < size):
                self.basis_units = desired_sign * size
        return self.basis_units

    def _closing_targets(self, market):
        if self.closing_target is not None:
            return self.closing_target
        prices = market["prices"]
        basis = float(prices["C"]) - float(prices["A"]) - float(prices["B"])
        if abs(basis) <= 0.05:
            return {"A": 0, "B": 0, "C": 0}
        units = 25 if basis < 0 else -25
        # Once entered, the factor-neutral basket locks the observed basis at
        # settlement. Reversing it on later price updates only adds fees.
        self.closing_target = {"A": -units, "B": -units, "C": units}
        return self.closing_target

    def hedge(self, market, portfolio):
        """Trade inventory to factor, basis, or closing-settlement targets."""
        try:
            pnl = self._pnl(portfolio)
            positions = portfolio.get("positions", {})
            closing = bool(market.get("closing"))
            if closing and not self.stopped:
                targets = self._closing_targets(market)
            elif self.stopped or pnl < 0:
                targets = {product_id: 0 for product_id in positions}
            else:
                flow_a, flow_b = self._flow_targets(market, pnl)
                basis_units = self._basis_target(market, pnl)
                targets = {"A": flow_a - basis_units,
                           "B": flow_b - basis_units,
                           "C": basis_units}
                # At the final visible tick, offset the inventory expected from
                # the imminent customer batch. This hedges the otherwise naked
                # boundary move without reducing RFQ aggressiveness.
                phase = (int(market.get("price_version", 1)) - 1) % 10
                if phase == 9:
                    expected = self.expected_fills.get(int(market.get("interval_id", 0)), {})
                    for product_id in targets:
                        targets[product_id] -= float(expected.get(product_id, 0.0))

            trades = []
            for product_id, position_raw in positions.items():
                product = market["products"][product_id]
                if not product.get("tradable_against_exchange", True):
                    continue
                position = float(position_raw)
                target = float(targets.get(product_id, 0.0))
                long_, short = limit_pair(product, closing)
                if long_ is not None:
                    target = min(target, float(long_))
                if short is not None:
                    target = max(target, -float(short))
                quantity = round_lot(abs(position - target), product["lot_size"])
                if quantity:
                    trades.append((product_id, "SELL" if position > target else "BUY", quantity))
            return trades
        except Exception:
            self.stopped = True
            return []

    def on_customer_result(self, result):
        """Learn a conservative rival edge from orders won by another dealer."""
        try:
            oid = str(result.get("order_id", ""))
            if result.get("status") == "expired":
                self.expired += 1
                return
            if result.get("traded"):
                self.wins += 1
                return
            self.losses += 1
            info = self.orders.get(oid)
            price = result.get("price")
            if not info or price is None:
                return
            price = float(price)
            reference = float(info["reference"])
            edge = price - reference if info["side"] == "BUY" else reference - price
            if not math.isfinite(edge) or not 0.0 < edge < 0.30:
                return
            key = (info["product_id"], info["side"])
            old = self.competitor_edges.get(key, self.initial_competitor_edge)
            self.competitor_edges[key] = 0.80 * old + 0.20 * edge
        except Exception:
            return
