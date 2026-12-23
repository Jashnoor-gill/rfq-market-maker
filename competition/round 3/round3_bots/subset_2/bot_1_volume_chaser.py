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
SPREAD_MEAN = 0.0
SIGMA_PER_UPDATE = {"A": 0.380, "B": 0.202, "C": 0.434}

DEFAULT_SPECS = {
    "A": {"max": 50, "imax": 100, "pen": 1.0, "fee": 0.01},
    "B": {"max": 50, "imax": 100, "pen": 0.5, "fee": 0.01},
    "C": {"max": 25, "imax": 50, "pen": 1.5, "fee": 0.02},
}

# Customer ID Informedness Mapping
STRONG_INFORMED = {"H3VN": 1.15, "FK5S": 0.85}       # Strong toxic drift (Follow/Shield)
WEAK_POSITIVE   = {"B7TR": 0.5, "VG2P": 0.5, "ZP9C": 0.5, "MR8Y": 0.5} 
WRONG_WAY       = {"SA4L": -0.3, "CN1W": -0.3, "YD7H": -0.3, "TJ6D": -0.3, "QX4M": -0.3} # Reverse/Fade

_INF = float("inf")
_DP_CACHE = {}

def parse_rules(text):
    rules = {}
    for line in [l.strip() for l in text.strip().splitlines() if l.strip()][1:]:
        product, formula = (part.strip() for part in line.split(",", 1))
        if formula.upper() == "LAST_PRICE":
            rules[product] = None
            continue
        weights, const = {}, 0.0
        for term in formula.replace(" ", "").replace("-", "+-").split("+"):
            if not term: continue
            sign = 1.0
            while term.startswith("-"):
                sign, term = -sign, term[1:]
            coef, name = sign, None
            for factor in term.split("*"):
                try: coef *= float(factor)
                except ValueError: name = factor
            if name is None: const += coef
            else: weights[name] = weights.get(name, 0.0) + coef
        rules[product] = ({k: v for k, v in weights.items() if v != 0.0}, const)
    return rules

def expand_rules(rules):
    out = {}
    for product, rule in rules.items():
        if rule is None:
            out[product] = None
            continue
        weights, const = rule
        base, c = {}, const
        for ref, w in weights.items():
            sub = out.get(ref)
            if sub is None:
                base[ref] = base.get(ref, 0.0) + w
            else:
                for b, wb in sub[0].items():
                    base[b] = base.get(b, 0.0) + w * wb
                c += w * sub[1]
        out[product] = (base, c)
    return out

class _Instrument:
    def __init__(self, product, legs, const):
        self.k = product
        self.legs = dict(legs)
        self.const = float(const)
        self.vec = {product: 1.0}
        for ref, w in legs.items():
            self.vec[ref] = self.vec.get(ref, 0.0) - w

class Dealer:
    def __init__(self, edge=0.02, min_margin=0.005, max_markup=1.0, **kwargs):
        self.edge = float(edge)
        self.min_margin = float(min_margin)
        self.max_markup = float(max_markup)
        self.rules = parse_rules(SETTLEMENT_RULES_TEXT)
        self.expanded = expand_rules(self.rules)
        self.live = {}
        self.prev_live = {}
        self.price_hist = {}
        self.cust_skews = {"A": 0.0, "B": 0.0, "C": 0.0}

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

            ref_price = prices[prod]
            
            # 1. Customer Flow Adjustment
            flow_skew = 0.0
            s = 1.0 if side == "BUY" else -1.0
            
            if cust in STRONG_INFORMED:
                # Protect against toxic flow by pushing quote wide in direction of customer
                flow_skew = s * 0.06 * STRONG_INFORMED[cust]
            elif cust in WRONG_WAY:
                # Fade wrong-way customer to win volume easily
                flow_skew = -s * 0.04

            # 2. Inventory Skewing
            current_pos = positions.get(prod, 0)
            inv_skew = -0.002 * current_pos
            
            # Base Markup
            markup = self.edge + flow_skew + inv_skew
            markup = max(self.min_margin, markup)

            quote_px = round_quote(ref_price + markup if side == "BUY" else ref_price - markup, 0.01, side)
            quotes[oid] = float(quote_px)
            self.live[oid] = (prod, side, qty, markup, ref_price)

        return quotes

    def hedge(self, market, portfolio):
        # Base inventory limit curing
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

    def on_fill(self, fill, portfolio=None, exchange=None):
        pass

    def on_customer_result(self, res):
        pass