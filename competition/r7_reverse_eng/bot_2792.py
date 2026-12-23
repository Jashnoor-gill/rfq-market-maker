"""
bot_2792.py - Round 7 Volume Beast Model (Team 2792 Reverse-Engineered)
======================================================================
Competition Rank: 6 Points | Rank 1 Customer Volume: $1.760 Billion Notional (Max 1,250.0 Volume Points!)
Franchise Performance: 687,853 Customer Orders | Mean PnL: $29,171.92 | Win Rate: 71.0%

Reverse-Engineered Mechanics:
1. Aggressive Notional Volume Capture:
   - Margins: Q=2: -42.07 bps | Q=4: -28.69 bps | Q=10: -21.34 bps
   - Won 230,259 10-lot orders (highest in competition), generating over $1.76 Billion notional.
   - Maxed out the Volume Tournament Points bracket (1,250.0 points).
2. High-Capacity Inventory Pipeline:
   - Holds working gross inventory of ~6,844 lots throughout intervals 50-370.
   - Operates with higher capacity headroom (1.35x) and P(win) ~ 14%.
3. Fast Customer Offloading & High Trade Velocity:
   - Immediately hedges customer fills into the exchange (beta_hedge = -0.18 same interval).
   - Generates 134,761 exchange trades/session (13.48 Million total exchange trades!).
   - Mean slice size: 4.80 lots (median 3.0 lots) at 2.18 bps walk cost.
4. Late-Session De-risking:
   - Begins inventory liquidation at interval 375 down to ~4,890.5 lots at settlement.
"""

import os
import sys
import math
import time
from collections import defaultdict
import numpy as np

# Robust fallback imports for standalone execution or competition harness
try:
    from rfq.sdk import breach_count, impact_fill_price, risk_groups, round_info, round_lot, round_quote
except ImportError:
    def round_quote(price, tick, side):
        if tick <= 0: return price
        return math.floor(price / tick + 1e-9) * tick if side == "BUY" else math.ceil(price / tick - 1e-9) * tick

    def round_lot(qty, lot):
        return math.floor(qty / lot + 1e-9) * lot if lot > 0 else qty

    def impact_fill_price(screen, side, qty, k):
        if k >= 1e8 or qty <= 0: return screen
        return screen * (1.0 + (1 if side == "BUY" else -1) * (qty / (2.0 * k)))

    def breach_count(portfolio):
        return int((portfolio or {}).get("breaches", 0) or 0)

    def risk_groups(market):
        return (market or {}).get("risk_groups", [])

    def round_info(market):
        return (market or {}).get("round", {})

def load_settlement_rules(csv_paths=None):
    if csv_paths is None:
        csv_paths = ["r7_settlement_rules.csv", "r6_7_data/r7_settlement_rules.csv"]
    rules = {}
    for p in csv_paths:
        if os.path.exists(p):
            with open(p, "r") as f:
                lines = f.readlines()
            for line in lines[1:]:
                line = line.strip()
                if not line or "," not in line: continue
                prod, expr = line.split(",", 1)
                rules[prod.strip()] = expr.strip()
            break
    if not rules:
        for i in range(1, 301):
            p = f"K{i:03d}"
            rules[p] = "LAST_PRICE" if i <= 50 else "2*K033"
    return rules

def build_dependency_matrix(rules, product_names):
    n = len(product_names)
    idx = {p: i for i, p in enumerate(product_names)}
    bases = [p for p in product_names if rules.get(p) == "LAST_PRICE" or p not in rules]
    bi = {b: j for j, b in enumerate(bases)}
    
    def parse_expr(expr):
        terms = defaultdict(float)
        if expr == "LAST_PRICE" or not expr: return terms
        parts = expr.replace(" ", "").replace("-", "+-").split("+")
        for part in parts:
            if not part: continue
            if "*" in part:
                c_str, var = part.split("*")
                coeff = float(c_str)
            else:
                coeff = 1.0
                var = part
            terms[var] += coeff
        return dict(terms)

    parsed = {p: parse_expr(rules.get(p, "LAST_PRICE")) for p in product_names}
    resolved = {b: {b: 1.0} for b in bases}

    def resolve(p, visiting=None):
        if p in resolved: return resolved[p]
        if visiting is None: visiting = set()
        if p in visiting: return {}
        visiting.add(p)
        out = defaultdict(float)
        for var, coeff in parsed[p].items():
            if var in product_names:
                sub = resolve(var, visiting)
                for b, w in sub.items():
                    out[b] += coeff * w
        visiting.remove(p)
        resolved[p] = dict(out)
        return resolved[p]

    for p in product_names:
        resolve(p)

    W = np.zeros((n, len(bases)), dtype=np.float64)
    for p, i in idx.items():
        res = resolved.get(p, {})
        for b, w in res.items():
            if b in bi:
                W[i, bi[b]] = w
    is_base = np.array([p in bi for p in product_names], dtype=bool)
    return W, bases, is_base

class RobustFairEstimator:
    def __init__(self, W, is_base, reg_lambda=1e-4):
        self.W = W
        self.is_base = is_base
        self.base_cols = np.where(is_base)[0]
        self.reg = reg_lambda * np.eye(W.shape[1])
        self.WtW = W.T @ W + self.reg

    def estimate(self, screen_prices):
        S = np.asarray(screen_prices, dtype=np.float64)
        if not np.all(np.isfinite(S)):
            S = np.nan_to_num(S, nan=100.0)
        rhs = self.W.T @ S
        try:
            F_base = np.linalg.solve(self.WtW, rhs)
        except np.linalg.LinAlgError:
            F_base = S[self.base_cols]
        F = self.W @ F_base
        return np.maximum(F, 0.01)

class Dealer:
    """
    Team 2792 Dealer
    Archetype: Volume Beast (Rank 6 Points, Rank 1 Notional Volume: $1.760 Billion)
    """
    def __init__(self, **kwargs):
        self.team_id = 2792
        self.archetype = "Volume Beast (Rank 6, Max Volume)"
        
        # Empirical margins: Q=2: -42.07 bps | Q=4: -28.69 bps | Q=10: -21.34 bps
        self.margins_by_q = {2.0: -42.07, 4.0: -28.69, 10.0: -21.34}
        self.mean_margin = -34.01
        
        # High-capacity volume quoting
        self.p_win_est = 0.14
        self.capacity_headroom = 1.35
        
        # Inventory targets
        self.target_gross_inv = 6844.0
        self.derisk_start_interval = 375
        self.target_settle_inv = 4890.5
        
        # Slicing and execution parameters
        self.mean_slice_size = 4.80
        self.max_walk_bps = 2.18
        self.lim_tol_bps = 2.0
        
        # Immediate offloading buffer for newly arrived customer fills
        self.pending_hedge = defaultdict(float)
        
        self.ready = False
        self.cur_interval = None

    def _setup(self, market):
        prods = market["products"]
        self.P = sorted(list(prods.keys()))
        self.idx = {p: i for i, p in enumerate(self.P)}
        
        rules = load_settlement_rules()
        self.W, self.bases, self.is_base = build_dependency_matrix(rules, self.P)
        self.estimator = RobustFairEstimator(self.W, self.is_base)
        
        g = lambda k, d: np.array([float(prods[p].get(k, d) or d) for p in self.P])
        self.tick = g("tick_size", 0.01)
        self.lot = g("lot_size", 1.0)
        self.int_long = g("interval_max_long", 20.0)
        self.int_short = g("interval_max_short", 20.0)
        self.mr = g("max_risk", 150.0)
        self.ready = True

    def _get_positions(self, portfolio):
        pos_dict = (portfolio or {}).get("positions", {})
        return np.array([float(pos_dict.get(p, 0.0)) for p in self.P], dtype=np.float64)

    def quote(self, orders, market, portfolio):
        if not self.ready: self._setup(market)
        t = int(market.get("interval_id", 1))
        self.cur_interval = t
        Q = self._get_positions(portfolio)
        
        screen = np.array([float(market["prices"].get(p, 100.0)) for p in self.P])
        F = self.estimator.estimate(screen)
        
        out = {}
        up_exp = defaultdict(float)
        dn_exp = defaultdict(float)
        
        capL = 0.92 * np.minimum(self.int_long, self.mr)
        capS = 0.92 * np.minimum(self.int_short, self.mr)
        
        for o in orders:
            oid = o["order_id"]
            p = o["product_id"]
            i = self.idx.get(p)
            if i is None:
                out[oid] = None
                continue
                
            q = float(o.get("quantity", 2.0))
            side = o.get("side", "BUY")
            s = 1.0 if side == "BUY" else -1.0
            d = -s * q
            
            # Probabilistic capacity check
            exp_fill = self.p_win_est * q
            if d > 0:
                if Q[i] + up_exp[i] + exp_fill > self.capacity_headroom * capL[i]:
                    out[oid] = None
                    continue
            else:
                if Q[i] - dn_exp[i] - exp_fill < -self.capacity_headroom * capS[i]:
                    out[oid] = None
                    continue
            
            # Team 2792 Volume-Maximizing Margins
            target_margin = self.margins_by_q.get(q, self.mean_margin)
            inv_lean_bps = -1.5 * (Q[i] / max(capL[i], 1.0))
            edge_bps = max(4.0, -target_margin + s * inv_lean_bps)
            
            raw_px = F[i] * (1.0 + s * edge_bps / 1e4)
            out[oid] = round_quote(raw_px, self.tick[i], side)
            
            if d > 0: up_exp[i] += exp_fill
            else: dn_exp[i] += exp_fill
            
        return out

    def on_customer_result(self, result, market, portfolio):
        # Team 2792 immediate offload mechanic: record customer fills to queue prompt hedge
        if not result or not result.get("won"): return
        p = result.get("product_id")
        q = float(result.get("quantity", 0.0))
        cust_side = result.get("side", "BUY")
        # If customer bought from dealer, dealer is short -> needs to buy; if customer sold, dealer is long -> needs to sell
        # Beta_hedge = -0.18 means offload ~18% immediately in same interval
        offload_qty = 0.20 * q
        if p:
            if cust_side == "BUY":
                self.pending_hedge[p] += offload_qty
            else:
                self.pending_hedge[p] -= offload_qty

    def hedge(self, market, portfolio):
        if not self.ready: self._setup(market)
        t = int(market.get("interval_id", 1))
        left = max(0, 400 - t)
        Q = self._get_positions(portfolio)
        screen = np.array([float(market["prices"].get(p, 100.0)) for p in self.P])
        
        # De-risking factor starting at interval 375
        de_risk = 0.72 + 0.28 * (left / 25.0) if left <= 25 else 1.0
        capL = de_risk * np.minimum(self.int_long, self.mr)
        capS = de_risk * np.minimum(self.int_short, self.mr)
        
        trades = []
        for i in range(len(self.P)):
            p = self.P[i]
            pos = Q[i]
            excess = 0.0
            
            # Incorporate immediate offload queue
            extra = self.pending_hedge.get(p, 0.0)
            
            if pos + extra > capL[i]:
                excess = (pos + extra) - capL[i]
                side = "SELL"
            elif pos + extra < -capS[i]:
                excess = -capS[i] - (pos + extra)
                side = "BUY"
            elif abs(extra) >= self.lot[i]:
                excess = abs(extra)
                side = "BUY" if extra > 0 else "SELL"
                
            if excess >= self.lot[i]:
                slice_qty = min(excess, round_lot(self.mean_slice_size, self.lot[i]))
                if slice_qty >= self.lot[i]:
                    lim_px = screen[i] * (1.0 + (1 if side == "BUY" else -1) * self.lim_tol_bps / 1e4)
                    trades.append({
                        "product_id": p,
                        "side": side,
                        "quantity": float(slice_qty),
                        "limit_price": round_quote(lim_px, self.tick[i], side)
                    })
                    # Reduce pending hedge
                    if side == "BUY":
                        self.pending_hedge[p] = max(0.0, self.pending_hedge[p] - slice_qty)
                    else:
                        self.pending_hedge[p] = min(0.0, self.pending_hedge[p] + slice_qty)
                        
        return trades

    def on_fill(self, fill, market, portfolio): pass
    def on_market(self, market, portfolio=None, exchange=None): pass
