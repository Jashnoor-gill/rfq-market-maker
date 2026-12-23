import math
import time
import numpy as np
from rfq.sdk import round_lot, round_quote

SETTLEMENT_RULES_TEXT = """product,settlement
A,LAST_PRICE
B,LAST_PRICE
C,A + B
"""
SPREAD_PHI = 0.931
SPREAD_SIGMA = 0.036
SIGMA_PER_UPDATE = {"A": 0.380, "B": 0.202, "C": 0.434}

DEFAULT_SPECS = {
    "A": {"max": 50, "imax": 100, "pen": 1.0, "fee": 0.01},
    "B": {"max": 50, "imax": 100, "pen": 0.5, "fee": 0.01},
    "C": {"max": 25, "imax": 50, "pen": 1.5, "fee": 0.02},
}

STRONG_INFORMED = {"H3VN": 1.15, "FK5S": 0.85}
WRONG_WAY       = {"SA4L": -0.3, "CN1W": -0.3, "YD7H": -0.3, "TJ6D": -0.3, "QX4M": -0.3}

_INF = float("inf")

class Dealer:
    def __init__(self, edge=0.025, min_margin=0.005, max_markup=1.0, **kwargs):
        self.edge = float(edge)
        self.min_margin = float(min_margin)
        self.max_markup = float(max_markup)
        self.live = {}
        self.prev_live = {}
        self.price_hist = {}

    def _fair_price(self, product, prices):
        if product == "C" and "A" in prices and "B" in prices:
            return prices["A"] + prices["B"]
        return prices.get(product, 0.0)

    def quote(self, orders, market, portfolio):
        if not orders or market.get("closing"): return {}
        prices = market.get("prices", {})
        products = market.get("products", DEFAULT_SPECS)
        positions = (portfolio or {}).get("positions", {})

        quotes = {}
        for o in orders:
            oid = o.get("order_id")
            prod = o.get("product_id")
            side = o.get("side")
            qty = float(o.get("quantity", 0))
            cust = o.get("customer_id", "")

            if prod not in prices or side not in ("BUY", "SELL"):
                quotes[oid] = None
                continue

            ref = prices[prod]
            fair = self._fair_price(prod, prices)
            
            # 1. Base Cost Breakeven Calculation
            s = 1.0 if side == "BUY" else -1.0
            mispricing = s * (ref - fair)
            breakeven = -mispricing

            # 2. Customer ID Skew
            cust_skew = 0.0
            if cust in STRONG_INFORMED:
                cust_skew = s * 0.05 * STRONG_INFORMED[cust]
            elif cust in WRONG_WAY:
                cust_skew = -s * 0.03

            # 3. Final Markup Formulation
            markup = max(breakeven + self.min_margin, self.edge + cust_skew)
            
            price = round_quote(ref + markup if side == "BUY" else ref - markup, 0.01, side)
            quotes[oid] = float(price)
            self.live[oid] = (prod, side, qty, markup, breakeven)

        return quotes

    def hedge(self, market, portfolio):
        # Auto-cure position breaches
        trades = []
        positions = (portfolio or {}).get("positions", {})
        products = market.get("products", DEFAULT_SPECS)
        
        for p, pos in positions.items():
            spec = products.get(p, DEFAULT_SPECS.get(p, {}))
            max_pos = spec.get("max", 50)
            if abs(pos) > max_pos:
                excess = abs(pos) - max_pos
                side = "SELL" if pos > 0 else "BUY"
                trades.append((p, side, float(excess)))
        return trades

    def on_fill(self, fill, portfolio=None, exchange=None): pass
    def on_customer_result(self, res): pass