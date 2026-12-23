"""
bot_2477.py - Round 7 Retail Order King (Team 2477 Reverse-Engineered)
=====================================================================
Competition Rank: 4 Points | Rank 1 Orders: 717,308 Orders (Max 1,250.0 Order Points!)
Franchise Performance: $1.402 Billion Notional Volume | Mean PnL: $40,624.30

Reverse-Engineered Mechanics:
1. Massive Retail Subsidies (Sweeping Order Points):
   - Q=2: -64.79 bps! | Q=4: -43.98 bps | Q=10: -27.03 bps
   - Subsidizes 2-lot customer orders aggressively to win 311,161 orders on Q=2 alone.
2. Continuous High Working Inventory:
   - Holds ~7,800 to 7,998 lots throughout intervals 50-390, acting as an ultra-absorbent shock absorber.
   - Unwinds smoothly to ~4,746 lots at settlement.
3. Micro-Slicing & Dynamic Hedging:
   - 182,771 exchange trades/session; 49.15% 1-lot slices; mean slice 2.43 lots; walk cost 1.51 bps.
"""

import os
import sys
import math
import time
from collections import defaultdict
import numpy as np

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
    Team 2477 Retail Order King Dealer
    Archetype: Maximum Order Capture (Rank 1 Orders: 717k orders, 1,250 pts)
    """
    def __init__(self, **kwargs):
        self.team_id = 2477
        self.archetype = "Retail Order King (Rank 4, Max Orders)"
        
        # Aggressive retail subsidies: Q=2: -64.79 bps | Q=4: -43.98 bps | Q=10: -27.03 bps
        self.margins_by_q = {2.0: -64.79, 4.0: -43.98, 10.0: -27.03}
        self.p_win_est = 0.14
        self.capacity_headroom = 1.45
        
        self.target_gross_inv = 7800.0
        self.derisk_start_interval = 390
        self.target_settle_inv = 4746.0
        
        self.mean_slice_size = 2.43
        self.max_walk_bps = 1.51
        self.lim_tol_bps = 1.8
        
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
        
        capL = 0.95 * np.minimum(self.int_long, self.mr)
        capS = 0.95 * np.minimum(self.int_short, self.mr)
        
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
            
            exp_fill = self.p_win_est * q
            if d > 0:
                if Q[i] + up_exp[i] + exp_fill > self.capacity_headroom * capL[i]:
                    out[oid] = None
                    continue
            else:
                if Q[i] - dn_exp[i] - exp_fill < -self.capacity_headroom * capS[i]:
                    out[oid] = None
                    continue
            
            # Team 2477 Heavy Retail Subsidy
            target_margin = self.margins_by_q.get(q, -40.0)
            inv_lean_bps = -1.2 * (Q[i] / max(capL[i], 1.0))
            edge_bps = max(3.0, -target_margin + s * inv_lean_bps)
            
            raw_px = F[i] * (1.0 + s * edge_bps / 1e4)
            out[oid] = round_quote(raw_px, self.tick[i], side)
            
            if d > 0: up_exp[i] += exp_fill
            else: dn_exp[i] += exp_fill
            
        return out

    def hedge(self, market, portfolio):
        if not self.ready: self._setup(market)
        t = int(market.get("interval_id", 1))
        left = max(0, 400 - t)
        Q = self._get_positions(portfolio)
        screen = np.array([float(market["prices"].get(p, 100.0)) for p in self.P])
        
        de_risk = 0.70 + 0.30 * (left / 10.0) if left <= 10 else 1.0
        capL = de_risk * np.minimum(self.int_long, self.mr)
        capS = de_risk * np.minimum(self.int_short, self.mr)
        
        trades = []
        for i in range(len(self.P)):
            pos = Q[i]
            excess = 0.0
            if pos > capL[i]:
                excess = pos - capL[i]
                side = "SELL"
            elif pos < -capS[i]:
                excess = -capS[i] - pos
                side = "BUY"
                
            if excess >= self.lot[i]:
                slice_qty = min(excess, round_lot(2.0 if excess <= 5.0 else 3.0, self.lot[i]))
                if slice_qty >= self.lot[i]:
                    lim_px = screen[i] * (1.0 + (1 if side == "BUY" else -1) * self.lim_tol_bps / 1e4)
                    trades.append({
                        "product_id": self.P[i],
                        "side": side,
                        "quantity": float(slice_qty),
                        "limit_price": round_quote(lim_px, self.tick[i], side)
                    })
        return trades

    def on_customer_result(self, result, market, portfolio): pass
    def on_fill(self, fill, market, portfolio): pass
    def on_market(self, market, portfolio=None, exchange=None): pass
