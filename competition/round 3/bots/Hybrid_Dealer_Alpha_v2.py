import copy
import math
import random
import time
import numpy as np

from rfq.sdk import round_lot, round_quote

# -----------------------------------------------------------------------------
# Bot Alpha - Hybrid Arbitrage & Flow Predictor (Fixed Math)
# -----------------------------------------------------------------------------
# This variant balances explicit flow-toxicity premiums and a hybrid pricing model
# that integrates the C = A + B spread constraint with momentum-aware adjustments.

BOT_VERSION = "Hybrid_Dealer_Alpha_v2.0"

DEFAULT_SPECS = {
    "A": {"max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "fee_per_unit": 0.01},
    "B": {"max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "fee_per_unit": 0.01},
    "C": {"max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "fee_per_unit": 0.02},
}

# Empirically-derived customer classifications from dataset
STRONG_INFORMED = {"H3VN": 1.15, "FK5S": 0.95}
MODERATE_INFORMED = {"MR8Y": 0.3, "ZP9C": 0.2, "VG2P": 0.2, "B7TR": 0.15}
WRONG_WAY = {"CN1W": -0.3, "SA4L": -0.25, "YD7H": -0.2, "TJ6D": -0.15, "QX4M": -0.1}

class Dealer:
    def __init__(self, edge=0.015, min_margin=0.005, inventory_penalty=0.001, spread_threshold=0.08):
        self.edge = float(edge)
        self.min_margin = float(min_margin)
        self.inventory_penalty = float(inventory_penalty)
        self.spread_threshold = float(spread_threshold)
        
        # Internal state
        self.inventory = {"A": 0.0, "B": 0.0, "C": 0.0}
        self.live = {}
        
    def _fair_c(self, prices):
        if "A" in prices and "B" in prices:
            return prices["A"] + prices["B"]
        return prices.get("C", 0.0)

    def quote(self, orders, market, portfolio):
        if not orders or market.get("closing"):
            return {}
            
        prices = market.get("prices", {})
        positions = (portfolio or {}).get("positions", {})
        self.inventory.update(positions)
        
        quotes = {}
        
        current_spread = 0.0
        if all(k in prices for k in ("A", "B", "C")):
            current_spread = prices["C"] - (prices["A"] + prices["B"])

        for o in orders:
            oid = o.get("order_id")
            prod = o.get("product_id")
            side = o.get("side")
            qty = float(o.get("quantity", 0.0))
            cid = o.get("customer_id", "")
            
            if prod not in prices or side not in ("BUY", "SELL"):
                quotes[oid] = None
                continue

            ref = prices[prod]
            
            # Correct sign for DEALER inventory logic: 
            # If customer BUYS, dealer SELLS, inventory changes by -1
            dealer_sgn = -1.0 if side == "BUY" else 1.0
            
            # 1. Base Spread Arbitrage Midpoint Shift
            arb_shift = 0.0
            if abs(current_spread) > self.spread_threshold:
                if current_spread > 0: # C is expensive relative to A+B
                    arb_shift = -0.05 if prod == "C" else 0.05
                else: # C is cheap relative to A+B
                    arb_shift = 0.05 if prod == "C" else -0.05

            # 2. Inventory Constraints Midpoint Shift
            inv = self.inventory.get(prod, 0.0)
            inv_shift = -self.inventory_penalty * inv
            
            # Convert midpoint shifts into a markup adjustment
            # A negative midpoint shift lowers the ask (good for selling) and lowers the bid (good for avoiding buying)
            total_shift = arb_shift + inv_shift
            directional_markup_adj = -dealer_sgn * total_shift

            # 3. Customer Alpha (Always absolute spread adjustments)
            cust_markup_adj = 0.0
            if cid in STRONG_INFORMED:
                cust_markup_adj = 0.04 * abs(STRONG_INFORMED[cid])
            elif cid in MODERATE_INFORMED:
                cust_markup_adj = 0.02 * abs(MODERATE_INFORMED[cid])
            elif cid in WRONG_WAY:
                cust_markup_adj = -0.02 * abs(WRONG_WAY[cid]) # Tighten spread to win volume

            # Combine pricing logic
            markup = self.edge + directional_markup_adj + cust_markup_adj
            markup = max(self.min_margin, markup)
            
            # Correct Limit Check: uses dealer_sgn tracking real inventory change
            imax = DEFAULT_SPECS[prod]["interval_max_long"]
            if abs(inv + (dealer_sgn * qty)) > (imax * 0.85):
                markup += 5.0 # Spike price to avoid limit breach
                
            quote_px = round_quote(ref + markup if side == "BUY" else ref - markup, 0.01, side)
            quotes[oid] = float(quote_px)
            
        return quotes

    def hedge(self, market, portfolio):
        trades = []
        prices = market.get("prices", {})
        positions = (portfolio or {}).get("positions", {})
        
        current_spread = 0.0
        if all(k in prices for k in ("A", "B", "C")):
            current_spread = prices["C"] - (prices["A"] + prices["B"])

        # Arbitrage hedge execution
        if abs(current_spread) > self.spread_threshold * 1.5:
            if current_spread > 0: # Short C, Long A/B
                if positions.get("C", 0) > -20: trades.append(("C", "SELL", 2.0))
                if positions.get("A", 0) < 40: trades.append(("A", "BUY", 2.0))
                if positions.get("B", 0) < 40: trades.append(("B", "BUY", 2.0))
            else:
                if positions.get("C", 0) < 20: trades.append(("C", "BUY", 2.0))
                if positions.get("A", 0) > -40: trades.append(("A", "SELL", 2.0))
                if positions.get("B", 0) > -40: trades.append(("B", "SELL", 2.0))

        # Hard limit cure
        for p, pos in positions.items():
            max_pos = DEFAULT_SPECS[p]["max_long"]
            if abs(pos) > max_pos:
                excess = abs(pos) - max_pos
                side = "SELL" if pos > 0 else "BUY"
                trades.append((p, side, float(excess)))
                
        return trades

    def on_fill(self, fill, portfolio=None, exchange=None): pass
    def on_customer_result(self, res): pass
