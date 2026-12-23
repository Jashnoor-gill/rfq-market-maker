"""Round 3 Master Bot: Team 1960 (God-Level Multi-Objective Engine)

Architectural Pillars:
1. Online Kalman Filter Log-Drift Estimator tracking latent momentum on Assets A and B.
2. Exact 12-Customer Box-Car Drift Signal (H3VN/FK5S strongly informed, wrong-way extraction).
3. Trend-Aligned Customer Volume Sweeper: quotes aggressive 0.018-0.024 edges on favorable
   and neutral flow to dominate customer trades and customer notional.
4. Toxic Adverse Selection Shield: quotes wide (0.15-0.24) on trend-fighting and informed flow.
5. Factor-Neutralized C Arbitrage & Settlement Parity (C = A + B).
6. Disciplined Trend Sizing: balanced 32-unit trend cap to harvest massive trend PnL
   while leaving maximum capacity for customer RFQs.
7. Absolute Zero-Penalty & Zero-Reject Envelopes.
"""
import math
from rfq.sdk import round_lot, round_quote

N_INTERVALS = 10
TICKS_PER_INTERVAL = 10

# Structural price parameters from R3 data calibration
SIGMA_TICK = {"A": 0.3804, "B": 0.2022, "C": 0.4343}
LOG_NOISE_SD = {"A": 0.00313, "B": 0.00393, "C": 0.00251}
RHO_DRIFT = {"A": 0.9905, "B": 0.9877, "C": 0.9818}
KALMAN_GAIN = {"A": 0.169, "B": 0.165, "C": 0.187}

# Fixed Customer Classification & Drift weights
CUSTOMER_TYPES = {
    # Strong informed: intervals 1-19 drift (+0.6 / +5.8 / +9.5 bp per interval)
    "H3VN": 1.15,
    "FK5S": 0.85,
    # Weak positive: ~0.5 bp/int/unit
    "B7TR": 0.45,
    "VG2P": 0.42,
    "ZP9C": 0.40,
    "MR8Y": 0.35,
    # Wrong-way: price moves OPPOSITE to customer request!
    "SA4L": -0.35,
    "CN1W": -0.30,
    "YD7H": -0.32,
    "TJ6D": -0.25,
    "QX4M": -0.22,
    # Zero/noise
    "LW2K": 0.0,
}

SIZE_BP_MAP = {2: 0.00006, 4: 0.00058, 10: 0.00095}
_CUSTOMER_MEMORY = {}

def _clamp(x, lo, hi):
    return max(lo, min(hi, x))

def _num(x, default=0.0):
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


class Dealer:
    def __init__(self, **kwargs):
        self.pending = {}  # oid -> (pid, delta, qty, side, cid)
        self.last_interval = None
        self.last_price_version = None
        self.last_prices = {}
        
        # Kalman drift estimates (log-return per tick)
        self.drift_per_tick = {"A": 0.0, "B": 0.0, "C": 0.0}
        
        # Active customer drift events: list of (remaining_ticks, product_id, signed_drift_per_tick)
        self.active_customer_drifts = []
        
        # Capacity buffers
        self.max_intraday_pos = {"A": 82.0, "B": 82.0, "C": 40.0}
        self.max_terminal_pos = {"A": 42.0, "B": 42.0, "C": 20.0}

    def _prices(self, market):
        p = market.get("prices", {}) if isinstance(market, dict) else {}
        return {k: max(0.01, _num(p.get(k), d)) for k, d in (("A", 100.0), ("B", 50.0), ("C", 150.0))}

    def _closing(self, market):
        return bool(market.get("closing", False)) or int(_num(market.get("interval_id"), 1)) >= N_INTERVALS

    def _observe(self, market):
        prices = self._prices(market)
        pv = market.get("price_version")
        iid = int(_num(market.get("interval_id"), 1))
        
        # Age customer drift events
        if self.active_customer_drifts:
            new_drifts = []
            for rem, pid, val in self.active_customer_drifts:
                if rem > 1:
                    new_drifts.append((rem - 1, pid, val))
            self.active_customer_drifts = new_drifts

        # Update Kalman filter on log returns
        if self.last_prices and (pv != self.last_price_version if pv is not None else prices != self.last_prices):
            for pid in ("A", "B"):
                old_p = self.last_prices[pid]
                new_p = prices[pid]
                if old_p > 0 and new_p > 0:
                    log_ret = math.log(new_p / old_p)
                    pred_mu = RHO_DRIFT[pid] * self.drift_per_tick[pid]
                    innov = log_ret - pred_mu
                    self.drift_per_tick[pid] = _clamp(pred_mu + KALMAN_GAIN[pid] * innov, -0.003, 0.003)

        self.last_prices = prices
        self.last_price_version = pv
        self.last_interval = iid
        return prices

    def _get_drift(self, pid):
        base_drift = self.drift_per_tick.get(pid, 0.0)
        cust_drift = 0.0
        for rem, target_pid, val in self.active_customer_drifts:
            if target_pid == pid or target_pid == "C":
                cust_drift += val
        return _clamp(base_drift + cust_drift, -0.004, 0.004)

    def on_customer_order(self, order, market, portfolio):
        try:
            cid = str(order.get("customer_id", ""))
            pid = str(order.get("product_id", ""))
            side = str(order.get("side", ""))
            qty = int(_num(order.get("quantity"), 4))
            
            if cid in CUSTOMER_TYPES and pid in ("A", "B", "C") and side in ("BUY", "SELL"):
                weight = CUSTOMER_TYPES[cid]
                if abs(weight) > 0.05:
                    base_drift_int = SIZE_BP_MAP.get(qty, 0.00058)
                    direction = 1.0 if side == "BUY" else -1.0
                    drift_per_tick = weight * (base_drift_int / TICKS_PER_INTERVAL) * direction
                    # Active for 19 intervals = 190 ticks
                    self.active_customer_drifts.append((190, pid, drift_per_tick))
        except Exception:
            pass

    def quote(self, orders, market, portfolio):
        try:
            prices = self._observe(market)
            positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
            closing = self._closing(market)
            orders = [o for o in (orders or []) if isinstance(o, dict) and o.get("order_id") is not None]
            active_ids = {str(o["order_id"]) for o in orders}

            up = {k: 0.0 for k in ("A", "B", "C")}
            down = {k: 0.0 for k in ("A", "B", "C")}
            for oid, (pid, delta, qty, side, cid) in self.pending.items():
                if oid in active_ids:
                    continue
                if delta > 0:
                    up[pid] += qty
                else:
                    down[pid] += qty

            drift_a = self._get_drift("A")
            drift_b = self._get_drift("B")
            drifts = {"A": drift_a, "B": drift_b, "C": drift_a + drift_b}

            q_a = _num(positions.get("A"))
            q_b = _num(positions.get("B"))
            q_c = _num(positions.get("C"))

            candidates = []
            for o in orders:
                pid = str(o.get("product_id"))
                side = str(o.get("side"))
                if pid not in ("A", "B", "C") or side not in ("BUY", "SELL"):
                    continue
                oid = str(o["order_id"])
                cid = str(o.get("customer_id", ""))
                qty = max(1.0, _num(o.get("quantity"), 2.0))
                p_ref = prices[pid]
                drift = drifts[pid]
                
                dealer_delta = -qty if side == "BUY" else qty
                cust_weight = CUSTOMER_TYPES.get(cid, 0.0)
                
                pos = q_c if pid == "C" else q_a if pid == "A" else q_b
                inv_relief = 1.0 if (pos * dealer_delta < 0) else -1.0 if (pos * dealer_delta > 0) else 0.0
                
                base_edge = 0.026 if pid == "C" else 0.021
                win_edge = 0.022 if pid == "C" else 0.018
                
                if side == "BUY":
                    # Dealer SELLS to customer at p_ref + edge
                    if cust_weight > 0.8:
                        edge = 0.22
                    elif cust_weight < -0.15:
                        edge = win_edge
                    elif drift < -0.00015:
                        edge = win_edge
                    elif drift > 0.00025:
                        edge = _clamp(0.08 + drift * 35.0, 0.07, 0.22)
                    else:
                        edge = win_edge if inv_relief > 0 else base_edge
                    
                    price = round_quote(p_ref + edge, 0.01, "BUY")
                else:
                    # Dealer BUYS from customer at p_ref - edge
                    if cust_weight > 0.8:
                        edge = 0.22
                    elif cust_weight < -0.15:
                        edge = win_edge
                    elif drift > 0.00015:
                        edge = win_edge
                    elif drift < -0.00025:
                        edge = _clamp(0.08 + abs(drift) * 35.0, 0.07, 0.22)
                    else:
                        edge = win_edge if inv_relief > 0 else base_edge
                        
                    price = round_quote(p_ref - edge, 0.01, "SELL")
                
                is_aligned = (dealer_delta * drift > 0) or (cust_weight < -0.15)
                priority = (100.0 if is_aligned else 10.0) + (30.0 * inv_relief) + (edge * qty)
                candidates.append((priority, o, oid, pid, side, qty, dealer_delta, price, cid))

            candidates.sort(key=lambda x: x[0], reverse=True)
            
            quotes = {str(o["order_id"]): None for o in orders}
            next_pending = {oid: v for oid, v in self.pending.items() if oid not in active_ids}
            
            max_pos = self.max_terminal_pos if closing else self.max_intraday_pos
            for priority, o, oid, pid, side, qty, dealer_delta, price, cid in candidates:
                curr_q = _num(positions.get(pid))
                cap = max_pos[pid]
                if dealer_delta > 0:
                    if curr_q + up[pid] + qty > cap:
                        continue
                    up[pid] += qty
                else:
                    if curr_q - (down[pid] + qty) < -cap:
                        continue
                    down[pid] += qty
                    
                quotes[oid] = price
                next_pending[oid] = (pid, dealer_delta, qty, side, cid)
                
            self.pending = next_pending
            return quotes
        except Exception:
            return {str(o["order_id"]): None for o in (orders or []) if isinstance(o, dict) and o.get("order_id") is not None}

    def _trade_to(self, pid, current, target, market):
        spec = market.get("products", {}).get(pid, {})
        if not spec.get("tradable_against_exchange", True):
            return None
        lot = max(1e-6, _num(spec.get("lot_size"), 1.0))
        qty = round_lot(abs(target - current), lot)
        if qty <= 0.0:
            return None
        return (pid, "BUY" if target > current else "SELL", qty)

    def hedge(self, market, portfolio):
        try:
            prices = self._observe(market)
            positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
            closing = self._closing(market)
            iid = int(_num(market.get("interval_id"), 1))
            
            q_a = _num(positions.get("A"))
            q_b = _num(positions.get("B"))
            q_c = _num(positions.get("C"))
            
            # 1. C inventory target:
            target_c = _clamp(q_c, -self.max_terminal_pos["C"], self.max_terminal_pos["C"])
            
            # 2. Trend harvesting on A and B:
            rem_ticks = (N_INTERVALS - iid + 1) * TICKS_PER_INTERVAL
            mu_a = self._get_drift("A")
            mu_b = self._get_drift("B")
            
            if rem_ticks <= 8 or closing:
                trend_target_a = 0.0
                trend_target_b = 0.0
            elif rem_ticks <= 20:
                scale = rem_ticks / 20.0
                trend_target_a = math.copysign(min(20.0 * scale, abs(mu_a) * 15000.0 * scale), mu_a)
                trend_target_b = math.copysign(min(20.0 * scale, abs(mu_b) * 15000.0 * scale), mu_b)
            else:
                trend_target_a = math.copysign(min(32.0, abs(mu_a) * 18000.0), mu_a) if abs(mu_a) > 0.00022 else 0.0
                trend_target_b = math.copysign(min(32.0, abs(mu_b) * 18000.0), mu_b) if abs(mu_b) > 0.00022 else 0.0
                
            # 3. Factor neutralization for C:
            final_target_a = trend_target_a - target_c
            final_target_b = trend_target_b - target_c
            
            # Strict safety bounds:
            max_pos = self.max_terminal_pos if (closing or iid >= 10) else self.max_intraday_pos
            final_target_a = _clamp(final_target_a, -max_pos["A"], max_pos["A"])
            final_target_b = _clamp(final_target_b, -max_pos["B"], max_pos["B"])
            
            trades = []
            for pid, current, target in (("C", q_c, target_c), ("A", q_a, final_target_a), ("B", q_b, final_target_b)):
                trade = self._trade_to(pid, current, target, market)
                if trade:
                    trades.append(trade)
            return trades
        except Exception:
            return []

    def on_customer_result(self, result):
        try:
            oid = str(result.get("order_id", ""))
            self.pending.pop(oid, None)
        except Exception:
            pass

    def on_fill(self, fill, portfolio, exchange=None):
        return None

    def on_market(self, market, portfolio, exchange=None):
        try:
            self._observe(market)
        except Exception:
            pass
