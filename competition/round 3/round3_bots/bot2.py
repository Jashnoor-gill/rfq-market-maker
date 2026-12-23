import math
import numpy as np
from rfq.sdk import round_lot, round_quote

SETTLEMENT_RULES_TEXT = """product,settlement
A,LAST_PRICE
B,LAST_PRICE
C,A + B
"""
SPREAD_PHI = 0.931
SPREAD_SIGMA = 0.036

class Dealer:
    def __init__(self, edge=0.015, spread_threshold=0.12, **kwargs):
        self.edge = float(edge)
        self.threshold = float(spread_threshold)
        self.live = {}

    def _get_gap(self, prices):
        if all(k in prices for k in ("A", "B", "C")):
            return prices["C"] - (prices["A"] + prices["B"])
        return 0.0

    def quote(self, orders, market, portfolio):
        if not orders or market.get("closing"): return {}
        prices = market.get("prices", {})
        positions = (portfolio or {}).get("positions", {})
        gap = self._get_gap(prices)
        
        quotes = {}
        for o in orders:
            oid = o.get("order_id")
            prod = o.get("product_id")
            side = o.get("side")
            ref = prices.get(prod)

            if not ref or side not in ("BUY", "SELL"):
                quotes[oid] = None
                continue

            markup = self.edge
            
            # Stat-Arb adjustments based on C - (A+B) gap
            if gap > self.threshold: # C is overpriced relative to A+B
                if prod == "C" and side == "SELL": markup -= 0.03   # Encourage selling C
                elif prod in ("A", "B") and side == "BUY": markup -= 0.03 # Encourage buying A/B
            elif gap < -self.threshold: # C is underpriced
                if prod == "C" and side == "BUY": markup -= 0.03    # Encourage buying C
                elif prod in ("A", "B") and side == "SELL": markup -= 0.03 # Encourage selling A/B

            price = round_quote(ref + markup if side == "BUY" else ref - markup, 0.01, side)
            quotes[oid] = float(price)
        return quotes

    def hedge(self, market, portfolio):
        # Execute Stat-Arb hedges when gap expands
        prices = market.get("prices", {})
        positions = (portfolio or {}).get("positions", {})
        gap = self._get_gap(prices)
        trades = []

        if abs(gap) > self.threshold * 1.5:
            if gap > 0: # Short C, Long A & B
                if positions.get("C", 0) > -25: trades.append(("C", "SELL", 2.0))
                if positions.get("A", 0) < 50: trades.append(("A", "BUY", 2.0))
                if positions.get("B", 0) < 50: trades.append(("B", "BUY", 2.0))
            else: # Long C, Short A & B
                if positions.get("C", 0) < 25: trades.append(("C", "BUY", 2.0))
                if positions.get("A", 0) > -50: trades.append(("A", "SELL", 2.0))
                if positions.get("B", 0) > -50: trades.append(("B", "SELL", 2.0))
        return trades

    def on_fill(self, fill, portfolio=None, exchange=None): pass
    def on_customer_result(self, res): pass