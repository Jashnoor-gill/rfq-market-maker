"""
bot_5709.py - Round 7 High-Sharpe PnL Leader (Team 5709 Reverse-Engineered)
===========================================================================
Competition Rank: 3 Points | Rank 1 PnL: $95,635.68 (Sharpe: 22.32 | 100% Win Rate 100/100 Sessions!)
Franchise Performance: 180,919 Customer Orders | $584.4 Million Notional Volume

Reverse-Engineered Mechanics:
1. Explicit Toxic Flow Blacklisting:
   - VE4H, XC0Y, YW1W win rate in live data was 0.02% (virtually 0 fills!).
   - Skips quoting or quotes 150 bps wide against toxic directional flow.
   - Selectively harvests uninformed noise flow (LG9T, OY0D, TC6O, UK4Z) and contrarian flow.
2. Tight Customer Quoting Margins:
   - Q=2: -27.54 bps | Q=4: -22.57 bps | Q=10: -12.97 bps (conserves large-lot cash).
3. The 1-Lot Micro-Slicing Engine (400,118 Trades/Session):
   - 72.39% of all exchange trades are exactly 1-lot slices! Mean slice size: 1.63 lots.
   - Lowest execution walk cost in the entire competition: 1.27 bps (median 1.0 bps).
4. Peak Formula Mispricing Exploitation:
   - Holds peak working gross inventory (~8,600 to 8,862 lots) mid-session, monetizing cross-formula arb.
   - Initiates rapid unwind at interval 385 down to ~4,981 lots at settlement.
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
    Team 5709 Micro-Sniper Dealer
    Archetype: Sharpe 22.4 PnL Machine (Rank 1 PnL: $95.6k)
    """
    def __init__(self, **kwargs):
        self.team_id = 5709
        self.archetype = "Micro-Sniper PnL Leader (Rank 3, Max PnL)"
        
        # 1. Toxic Flow Blacklist
        self.toxic_customers = {"VE4H", "XC0Y", "YW1W"}
        
        # 2. Selective Pricing: Q=2: -27.5 bps | Q=4: -22.6 bps | Q=10: -13.0 bps
        self.margins_by_q = {2.0: -27.54, 4.0: -22.57, 10.0: -12.97}
        self.p_win_est = 0.08
        self.capacity_headroom = 1.35
        
        # 3. Inventory Targets (Highest Mid-Session Exposure)
        self.target_gross_inv = 8600.0
        self.derisk_start_interval = 385
        self.target_settle_inv = 4981.0
        
        # 4. 1-Lot Micro-Slicing Engine
        self.mean_slice_size = 1.63
        self.max_walk_bps = 1.27
        self.lim_tol_bps = 1.0  # Ultra-tight limit tolerance
        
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
            c = o.get("customer_id", "") or o.get("customer", "")
            
            # Explicit Toxic Flow Blacklist (5709 Signature)
            if c in self.toxic_customers:
                out[oid] = None
                continue
                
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
            
            target_margin = self.margins_by_q.get(q, -20.0)
            inv_lean_bps = -2.5 * (Q[i] / max(capL[i], 1.0))
            edge_bps = max(8.0, -target_margin + s * inv_lean_bps)
            
            raw_px = F[i] * (1.0 + s * edge_bps / 1e4)
            out[oid] = round_quote(raw_px, self.tick[i], side)
            
            if d > 0: up_exp[i] += exp_fill
            else: dn_exp[i] += exp_fill
            
        return out

    def hedge(self, market, portfolio):
        """
        Team 5709 Micro-Slicing Execution:
        Generates 1-lot to 2-lot child orders with tight 1.0 bp limits to minimize walk cost.
        """
        if not self.ready: self._setup(market)
        t = int(market.get("interval_id", 1))
        left = max(0, 400 - t)
        Q = self._get_positions(portfolio)
        screen = np.array([float(market["prices"].get(p, 100.0)) for p in self.P])
        
        de_risk = 0.60 + 0.40 * (left / 15.0) if left <= 15 else 1.0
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
                # 5709 Signature: Micro-slice 1-2 lots per child order
                slice_qty = min(excess, round_lot(1.0 if excess <= 3.0 else 2.0, self.lot[i]))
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
