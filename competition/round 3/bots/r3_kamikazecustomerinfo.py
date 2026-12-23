import math

# Use your exact SDK imports here
try:
    from rfq.sdk import round_quote
except ImportError:
    # Fallback if testing outside SDK
    def round_quote(price, tick_size=0.01, side="BUY"):
        return round(price, 2)

# --- CONFIGURATION & LIMITS ---
DEFAULT_SPECS = {
    "A": {"max": 50, "imax": 100, "pen": 1.0, "fee": 0.01},
    "B": {"max": 50, "imax": 100, "pen": 0.5, "fee": 0.01},
    "C": {"max": 25, "imax": 50, "pen": 1.5, "fee": 0.02},
}

# Base absolute skews for 100% intensity
BASE_TOXIC_SKEW = 0.06  # Premium required to take toxic flow
BASE_FADE_SKEW = 0.04   # Discount offered to capture wrong-way flow

class Dealer:
    def __init__(self, pos_confidence=3.5, neg_confidence=3.5, edge=0.02, min_margin=0.001, **kwargs):
        self.name = "Exact_100"
        
        # Intensity Parameters (Change these to create the other 4 bots)
        self.pos_confidence = float(pos_confidence) 
        self.neg_confidence = float(neg_confidence) 
        
        self.edge = float(edge)
        self.min_margin = float(min_margin)
        
        # Customer classifications and their relative weights
        self.strong_informed = {"H3VN": 1.15, "FK5S": 0.85, "VG2P": 0.60}
        self.wrong_way = {"CN1W": 1.0, "YD7H": 0.8, "SA4L": 0.6, "TJ6D": 0.5}
        
        # State tracking
        self.live = {}

    def _fair_price(self, product, prices):
        """Calculates the theoretical fair price using the C = A + B relationship."""
        if product == "C" and "A" in prices and "B" in prices:
            return prices["A"] + prices["B"]
        return prices.get(product, 0.0)

    def quote(self, orders, market, portfolio):
        if not orders or market.get("closing"): 
            return {}
            
        prices = market.get("prices", {})
        positions = (portfolio or {}).get("positions", {})
        quotes = {}
        
        # Check if C is mispriced relative to A + B
        gap = 0.0
        if all(k in prices for k in ("A", "B", "C")):
            gap = prices["C"] - (prices["A"] + prices["B"])

        for o in orders:
            oid = o.get("order_id")
            prod = o.get("product_id")
            side = o.get("side") # Dealer's side
            cust = o.get("customer_id", "")
            qty = float(o.get("quantity", 0))
            
            if prod not in prices or side not in ("BUY", "SELL"):
                quotes[oid] = None
                continue

            ref_price = prices[prod]
            fair_price = self._fair_price(prod, prices)
            
            # Dealer direction indicator
            s = 1.0 if side == "BUY" else -1.0 
            
            # 1. Base Stat-Arb Pricing (Correcting for the Gap)
            mispricing = s * (ref_price - fair_price)
            breakeven = -mispricing
            
            # 2. Customer Flow Skewing
            flow_skew = 0.0
            if cust in self.strong_informed:
                # Toxic flow: Shift quote unfavorably (widen) to protect ourselves
                flow_skew = s * BASE_TOXIC_SKEW * self.strong_informed[cust] * self.pos_confidence
            elif cust in self.wrong_way:
                # Wrong-way flow: Shift quote favorably (tighten) to win the volume
                flow_skew = -s * BASE_FADE_SKEW * self.wrong_way[cust] * self.neg_confidence

            # 3. Inventory Risk Management
            current_pos = positions.get(prod, 0)
            inv_skew = -0.002 * current_pos
            
            # Combine all skews
            markup = breakeven + self.edge + flow_skew + inv_skew
            
            # Ensure we never quote below our minimum allowed margin
            markup = max(self.min_margin, markup)

            # 4. Hard Limit Safeguards (Interval limits are 2x Session limits)
            imax = DEFAULT_SPECS[prod]["imax"]
            projected_pos = current_pos + (qty * s)
            if abs(projected_pos) > (imax * 0.9):
                # Massive penalty to prevent limit breach
                markup += 10.0 

            # Final Price Calculation
            quote_px = round_quote(ref_price + markup if side == "BUY" else ref_price - markup, 0.01, side)
            quotes[oid] = float(quote_px)
            
            self.live[oid] = (prod, side, qty, markup)

        return quotes

    def hedge(self, market, portfolio):
        """Auto-cures any inventory breaches to avoid end-of-session penalties."""
        trades = []
        positions = (portfolio or {}).get("positions", {})
        
        for p, pos in positions.items():
            max_pos = DEFAULT_SPECS[p]["max"]
            if abs(pos) > max_pos:
                excess = abs(pos) - max_pos
                # If we are long, we need to SELL. If short, BUY.
                side = "SELL" if pos > 0 else "BUY"
                trades.append((p, side, float(excess)))
                
        return trades

    def on_fill(self, fill, portfolio=None, exchange=None):
        pass

    def on_customer_result(self, res):
        pass