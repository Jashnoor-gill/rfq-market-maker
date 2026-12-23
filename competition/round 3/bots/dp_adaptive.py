"""Round 3 OU-DP with outcome-adaptive RFQ quoting and inventory skew.

Uses the observed C-A-B Ornstein-Uhlenbeck basis and a finite-horizon Bellman
controller for settlement-neutral package inventory. The DP is deliberately
small and uses only the standard library plus rfq.sdk.
"""
import math
from rfq.sdk import round_lot, round_quote

N_INTERVALS = 10
TICKS_PER_INTERVAL = 10
# Calibrated from the supplied 3,000-tick R3 tape; re-fit if the tape changes.
OU_PHI = 0.9308820533
OU_MU = -0.0131413529
OU_INNOVATION_SD = 0.0360952934
SIGMA_LOG = {"A": 0.00317510, "B": 0.00398826, "C": 0.00255173}
DP_FEE_PER_PACKAGE = 0.04   # exchange fees: C + A + B
DP_RISK_GAMMA = 0.08
DP_Q_CAP = 25
DP_S_MIN, DP_S_MAX, DP_S_STEP = -0.35, 0.35, 0.01
DP_ACTIONS = (-5, -3, -1, 0, 1, 3, 5)
CUSTOMER_PRIOR_STRENGTH = 24.0
_CUSTOMER_MEMORY = {}
_FILL_MEMORY = {}
FILL_TARGET = 0.40
FILL_EWMA_ALPHA = 0.06
FILL_EDGE_GAIN = 0.06
_DP_VALUES = None
_DP_POLICY = None


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _num(x, default=0.0):
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


def _build_dp():
    """Backward DP over (remaining intervals, package inventory, C-A-B spread)."""
    global _DP_VALUES, _DP_POLICY
    if _DP_VALUES is not None:
        return
    q_grid = list(range(-DP_Q_CAP, DP_Q_CAP + 1))
    s_count = int(round((DP_S_MAX - DP_S_MIN) / DP_S_STEP)) + 1
    s_grid = [DP_S_MIN + i * DP_S_STEP for i in range(s_count)]
    q_count = len(q_grid)
    phi10 = OU_PHI ** TICKS_PER_INTERVAL
    var10 = OU_INNOVATION_SD ** 2 * (1.0 - OU_PHI ** (2 * TICKS_PER_INTERVAL)) / (1.0 - OU_PHI ** 2)
    sd10 = math.sqrt(max(1e-12, var10))
    # Five-point Gauss-Hermite quadrature for a standard normal expectation.
    gh_x = (-2.8569700139, -1.3556261799, 0.0, 1.3556261799, 2.8569700139)
    gh_w = (0.0112574113, 0.2220759220, 0.5333333333, 0.2220759220, 0.0112574113)
    transitions = []
    for s in s_grid:
        mean_next = OU_MU + phi10 * (s - OU_MU)
        points = []
        for x, w in zip(gh_x, gh_w):
            target = _clamp((mean_next + sd10 * x - DP_S_MIN) / DP_S_STEP, 0.0, s_count - 1.0)
            lo = int(target)
            hi = min(s_count - 1, lo + 1)
            points.append((w, lo, hi, target - lo, mean_next + sd10 * x))
        transitions.append(points)

    values = [[[-q * s for s in s_grid] for q in q_grid]]
    policies = [None]
    for h in range(1, N_INTERVALS + 1):
        prev = values[h - 1]
        cur = [[0.0] * s_count for _ in q_grid]
        policy = [[0] * s_count for _ in q_grid]
        for qi, q in enumerate(q_grid):
            for si, s in enumerate(s_grid):
                best, best_delta = -1e100, 0
                for delta in DP_ACTIONS:
                    q2 = q + delta
                    if abs(q2) > DP_Q_CAP:
                        continue
                    q2i = q2 + DP_Q_CAP
                    expected = 0.0
                    for w, lo, hi, frac, s_next in transitions[si]:
                        v0, v1 = prev[q2i][lo], prev[q2i][hi]
                        next_value = v0 + frac * (v1 - v0)
                        expected += w * (q2 * (s_next - s) + next_value)
                    fee = DP_FEE_PER_PACKAGE * abs(delta)
                    # Penalize interim basis risk; terminal settlement itself fixes S to zero.
                    risk = 0.5 * DP_RISK_GAMMA * (q2 * q2) * var10
                    value = expected - fee - risk
                    if value > best:
                        best, best_delta = value, delta
                cur[qi][si] = best
                policy[qi][si] = best_delta
        values.append(cur)
        policies.append(policy)
    _DP_VALUES, _DP_POLICY = values, policies


def _grid_index(v, low, step, count):
    x = _clamp((v - low) / step, 0.0, count - 1.0)
    lo = int(x)
    return lo, min(count - 1, lo + 1), x - lo


def _dp_value(h, q, spread):
    _build_dp()
    h = int(_clamp(h, 0, N_INTERVALS))
    q = _clamp(q, -DP_Q_CAP, DP_Q_CAP)
    q0 = int(math.floor(q)) + DP_Q_CAP
    q1 = min(2 * DP_Q_CAP, q0 + 1)
    qf = q - math.floor(q)
    s_count = len(_DP_VALUES[0][0])
    s0, s1, sf = _grid_index(spread, DP_S_MIN, DP_S_STEP, s_count)
    mat = _DP_VALUES[h]
    v00 = mat[q0][s0] + sf * (mat[q0][s1] - mat[q0][s0])
    v10 = mat[q1][s0] + sf * (mat[q1][s1] - mat[q1][s0])
    return v00 + qf * (v10 - v00)


def _dp_action(h, q, spread):
    _build_dp()
    h = int(_clamp(h, 0, N_INTERVALS))
    if h <= 0:
        return 0
    qi = int(round(_clamp(q, -DP_Q_CAP, DP_Q_CAP))) + DP_Q_CAP
    s_count = len(_DP_POLICY[h][0])
    si = int(round(_clamp((spread - DP_S_MIN) / DP_S_STEP, 0, s_count - 1)))
    return _DP_POLICY[h][qi][si]


class Dealer:
    def __init__(self, **kwargs):
        _build_dp()
        self.pending = {}  # order_id -> (product_id, signed dealer inventory change, customer side)
        self.fill_ewma = dict(_FILL_MEMORY)
        self.last_interval = None
        self.last_price_version = None
        self.last_prices = {}
        self.order_window = {}
        self.customer_stats = {k: dict(v) for k, v in _CUSTOMER_MEMORY.items()}
        self.last_package_interval = None

    def _prices(self, market):
        p = market.get("prices", {}) if isinstance(market, dict) else {}
        return {k: max(0.01, _num(p.get(k), d)) for k, d in (("A", 100.0), ("B", 50.0), ("C", 150.0))}

    def _closing(self, market):
        return bool(market.get("closing", False)) or int(_num(market.get("interval_id"), 1)) >= N_INTERVALS + 1

    def _horizon(self, market):
        if self._closing(market):
            return 0
        iid = int(_num(market.get("interval_id"), 1))
        return int(_clamp(N_INTERVALS - iid + 1, 0, N_INTERVALS))

    def _limits(self, market, pid):
        spec = market.get("products", {}).get(pid, {})
        end_default = 25.0 if pid == "C" else 50.0
        long_ = max(0.0, _num(spec.get("max_long"), end_default))
        short = max(0.0, _num(spec.get("max_short"), end_default))
        return long_, short

    def _observe(self, market):
        prices = self._prices(market)
        iid = int(_num(market.get("interval_id"), 1))
        version = market.get("price_version")
        if self.order_window and (iid != self.last_interval or bool(market.get("closing", False))):
            grouped = {}
            for (cid, pid, side), base in self.order_window.items():
                sigma = max(0.05, base * SIGMA_LOG.get(pid, SIGMA_LOG["A"]) * math.sqrt(TICKS_PER_INTERVAL))
                sign = 1.0 if side == "BUY" else -1.0
                z = _clamp(sign * (prices[pid] - base) / sigma, -3.0, 3.0)
                grouped.setdefault((cid, pid, side), []).append(z)
            for key, vals in grouped.items():
                rec = dict(self.customer_stats.get(key, {"sum_z": 0.0, "n": 0.0}))
                # One clustered markout per ID/product/side/interval, not one per RFQ.
                rec["sum_z"] += statistics_mean(vals)
                rec["n"] += 1.0
                self.customer_stats[key] = rec
                _CUSTOMER_MEMORY[key] = dict(rec)
            self.order_window.clear()
        self.last_prices = prices
        self.last_interval = iid
        self.last_price_version = version
        return prices

    def on_market(self, market, portfolio, exchange=None):
        try:
            self._observe(market)
        except Exception:
            return None

    def on_customer_order(self, order, market, portfolio):
        try:
            prices = self._observe(market)
            cid = str(order.get("customer_id", ""))
            pid = str(order.get("product_id", ""))
            side = str(order.get("side", ""))
            if cid and pid in ("A", "B", "C") and side in ("BUY", "SELL"):
                self.order_window.setdefault((cid, pid, side), prices[pid])
        except Exception:
            return None

    def _toxicity(self, order, prices):
        cid = str(order.get("customer_id", ""))
        pid = str(order.get("product_id", ""))
        side = str(order.get("side", "BUY"))
        rec = self.customer_stats.get((cid, pid, side), {"sum_z": 0.0, "n": 0.0})
        n = max(0.0, _num(rec.get("n")))
        mean_z = _num(rec.get("sum_z")) / (CUSTOMER_PRIOR_STRENGTH + n)
        sigma = prices[pid] * SIGMA_LOG.get(pid, SIGMA_LOG["A"]) * math.sqrt(TICKS_PER_INTERVAL)
        # Shrunk signed markout estimate in dollars per contract.
        return _clamp(mean_z * sigma, -0.02, 0.15)

    def _reserve_ok(self, pid, delta, qty, positions, reserved_up, reserved_down, market):
        long_lim, short_lim = self._limits(market, pid)
        # Reserve only 82% of terminal limits to keep a session-end cushion.
        cap_up, cap_down = 0.88 * long_lim, 0.88 * short_lim
        q = _num(positions.get(pid))
        if delta > 0:
            return q + reserved_up[pid] + qty <= cap_up + 1e-9
        return q - reserved_down[pid] - qty >= -cap_down - 1e-9

    def _quote_price(self, order, prices, portfolio, market):
        pid = order["product_id"]
        side = order["side"]
        side_sign = 1.0 if side == "BUY" else -1.0
        qty = max(0.0, _num(order.get("quantity")))
        if qty <= 0:
            return None, 0.0, 0.0
        tox = self._toxicity(order, prices)
        positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
        if pid == "C":
            spread = prices["C"] - prices["A"] - prices["B"]
            q_c = _num(positions.get("C"))
            h = self._horizon(market)
            dealer_delta = -qty if side == "BUY" else qty
            if abs(q_c + dealer_delta) > DP_Q_CAP:
                return None, dealer_delta, -1e9
            dv = _dp_value(h, q_c + dealer_delta, spread) - _dp_value(h, q_c, spread)
            hedge_fee = qty * 0.02  # exchange hedges in A and B after an actual C fill
            min_profit = qty * 0.01
            # p = C + edge; value of an executed customer fill is -delta*edge + DP gain.
            edge_limit = (dv - hedge_fee - min_profit - qty * tox) / dealer_delta
            buffer = 0.006 + min(0.010, 0.003 * math.sqrt(max(0.0, h)))
            edge = edge_limit - math.copysign(buffer, dealer_delta)
            edge = _clamp(edge, -0.24, 0.24)
            price = prices["C"] + edge
            utility = (-dealer_delta * edge + dv - hedge_fee - qty * tox) / qty
        else:
            fee = _num(market.get("products", {}).get(pid, {}).get("fee_per_unit"), 0.01)
            sigma_interval = prices[pid] * SIGMA_LOG.get(pid, SIGMA_LOG["A"]) * math.sqrt(TICKS_PER_INTERVAL)
            # Feedback widens after easy fills and tightens when the bot is being skipped.
            # A small inventory skew makes risk-reducing quotes more competitive.
            key = (pid, side)
            observed_fill = _clamp(_num(self.fill_ewma.get(key, FILL_TARGET), FILL_TARGET), 0.0, 1.0)
            fill_adjust = _clamp(FILL_EDGE_GAIN * (observed_fill - FILL_TARGET), -0.012, 0.024)
            dealer_delta = -qty if side == "BUY" else qty
            position = _num(positions.get(pid))
            long_lim, short_lim = self._limits(market, pid)
            cap = max(1.0, 0.88 * (long_lim if position >= 0 else short_lim))
            inv_adjust = 0.012 * _clamp(position / cap, -1.0, 1.0) * (1.0 if dealer_delta * position > 0 else -1.0 if dealer_delta * position < 0 else 0.0)
            edge = max(fee + 0.006, 0.014 + 0.004 * sigma_interval) + tox + fill_adjust + inv_adjust
            edge = _clamp(edge, fee + 0.006, 0.20)
            price = prices[pid] + side_sign * edge
            utility = edge - fee - tox

        tick = max(1e-6, _num(market.get("products", {}).get(pid, {}).get("tick_size"), 0.01))
        return round_quote(price, tick, side), dealer_delta, utility

    def quote(self, orders, market, portfolio):
        try:
            prices = self._observe(market)
            positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
            orders = [o for o in (orders or []) if isinstance(o, dict) and o.get("order_id") is not None]
            active = {str(o["order_id"]) for o in orders}
            up = {k: 0.0 for k in ("A", "B", "C")}
            down = {k: 0.0 for k in ("A", "B", "C")}
            for oid, (pid, delta, _side) in self.pending.items():
                if oid in active:
                    continue
                if delta > 0:
                    up[pid] += delta
                else:
                    down[pid] += -delta
            quotes = {str(o["order_id"]): None for o in orders}
            candidates = []
            for order in orders:
                pid, side = order.get("product_id"), order.get("side")
                if pid not in ("A", "B", "C") or side not in ("BUY", "SELL"):
                    continue
                oid = str(order["order_id"])
                qty = max(0.0, _num(order.get("quantity")))
                if qty <= 0.0:
                    continue
                price, delta, utility = self._quote_price(order, prices, portfolio, market)
                if price is None or not math.isfinite(price) or price <= 0.0:
                    continue
                candidates.append((utility * qty, order, oid, pid, delta, qty, price))
            candidates.sort(key=lambda x: x[0], reverse=True)
            next_pending = {oid: value for oid, value in self.pending.items() if oid not in active}
            for _, order, oid, pid, delta, qty, price in candidates:
                reserved_up, reserved_down = (up, down)
                if not self._reserve_ok(pid, delta, qty, positions, reserved_up, reserved_down, market):
                    continue
                quotes[oid] = price
                next_pending[oid] = (pid, delta, str(order.get("side", "BUY")))
                if delta > 0:
                    up[pid] += qty
                else:
                    down[pid] += qty
                self.order_window.setdefault((str(order.get("customer_id", "")), pid, str(order.get("side", "BUY"))), prices[pid])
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
            q_c = _num(positions.get("C"))
            spread = prices["C"] - prices["A"] - prices["B"]
            closing = self._closing(market)
            h = self._horizon(market)
            target_c = q_c
            iid = int(_num(market.get("interval_id"), 1))
            if not closing and iid != self.last_package_interval:
                delta = _dp_action(h, q_c, spread)
                target_c = _clamp(q_c + delta, -0.88 * DP_Q_CAP, 0.88 * DP_Q_CAP)
                self.last_package_interval = iid
            # Keep the portfolio's terminal A and B exposures near zero: qA+qC=qB+qC=0.
            target_a = -target_c
            target_b = -target_c
            trades = []
            for pid, target in (("A", target_a), ("B", target_b), ("C", target_c)):
                long_lim, short_lim = self._limits(market, pid)
                target = _clamp(target, -0.82 * short_lim, 0.82 * long_lim)
                trade = self._trade_to(pid, _num(positions.get(pid)), target, market)
                if trade:
                    trades.append(trade)
            return trades
        except Exception:
            return []

    def on_customer_result(self, result):
        try:
            item = self.pending.pop(str(result.get("order_id", "")), None)
            # The benchmark supplies this per-dealer outcome bit. If the live API omits it,
            # inventory control and DP remain fully functional; only edge learning is skipped.
            if item is not None and isinstance(result.get("traded"), bool):
                pid, _delta, side = item
                key = (pid, side)
                prior = _clamp(_num(self.fill_ewma.get(key, FILL_TARGET), FILL_TARGET), 0.0, 1.0)
                value = 1.0 if result["traded"] else 0.0
                updated = (1.0 - FILL_EWMA_ALPHA) * prior + FILL_EWMA_ALPHA * value
                self.fill_ewma[key] = updated
                _FILL_MEMORY[key] = updated
        except Exception:
            return None

    def on_fill(self, fill, portfolio, exchange=None):
        # Exchange hedges are sent only after the actual portfolio fill is reported.
        return None


def statistics_mean(xs):
    return sum(xs) / max(1, len(xs))
