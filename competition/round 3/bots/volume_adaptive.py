"""Standalone Round 3 RFQ dealer. Generated for the 10-interval / 50-RFQ setting.
No runtime files, network, or non-standard imports are used."""
import math
from rfq.sdk import round_lot, round_quote

BOT_MODE = "volume"
N_INTERVALS = 10
TICKS_PER_INTERVAL = 10
PHI_SPREAD = 0.931
SIGMA_TICK = {"A": 0.3804, "B": 0.2022, "C": 0.4343}
SIGMA2_TICK = {k: v * v for k, v in SIGMA_TICK.items()}
_CUSTOMER_MEMORY = {}  # In-process memory only; no file persistence.

_CFG = {
    "hybrid": {"edge": 0.043, "capacity": 0.82, "gamma": 0.00010, "vol_edge": 0.025,
               "package_keep": 0.55, "tox": 0.018, "trend": 0.0},
    "arb": {"edge": 0.105, "capacity": 0.78, "gamma": 0.00007, "vol_edge": 0.020,
            "package_keep": 0.80, "tox": 0.0, "trend": 0.0},
    "bayes": {"edge": 0.038, "capacity": 0.80, "gamma": 0.00010, "vol_edge": 0.025,
              "package_keep": 0.45, "tox": 0.065, "trend": 0.0},
    "volume": {"edge": 0.025, "capacity": 0.90, "gamma": 0.00007, "vol_edge": 0.018,
               "package_keep": 0.18, "tox": 0.032, "trend": 0.0},
    "fortress": {"edge": 0.075, "capacity": 0.60, "gamma": 0.00016, "vol_edge": 0.055,
                 "package_keep": 0.0, "tox": 0.050, "trend": 0.65},
}


def _num(x, default=0.0):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class Dealer:
    def __init__(self, base_edge=None, capacity_fraction=None, risk_aversion=None,
                 package_keep=None, customer_sensitivity=None, target_fill=0.55,
                 n_intervals=10, ticks_per_interval=10, **kwargs):
        cfg = _CFG[BOT_MODE]
        self.base_edge = _num(base_edge, cfg["edge"])
        self.capacity_fraction = _clamp(_num(capacity_fraction, cfg["capacity"]), 0.25, 1.0)
        self.risk_aversion = max(0.0, _num(risk_aversion, cfg["gamma"]))
        self.package_keep = _clamp(_num(package_keep, cfg["package_keep"]), 0.0, 1.0)
        self.customer_sensitivity = max(0.0, _num(customer_sensitivity, cfg["tox"]))
        self.target_fill = _clamp(_num(target_fill, 0.55), 0.10, 0.95)
        self.n_intervals = max(1, int(_num(n_intervals, 10)))
        self.ticks_per_interval = max(1, int(_num(ticks_per_interval, 10)))
        self.vol_edge = cfg["vol_edge"]
        self.trend_weight = cfg["trend"]
        self.pending_quotes = {}  # order_id -> (product, signed dealer position change)
        self.last_prices = {}
        self.last_price_version = None
        self.last_interval = None
        self.var_tick = dict(SIGMA2_TICK)
        self.long_var_tick = dict(SIGMA2_TICK)
        self.momentum = {"A": 0.0, "B": 0.0, "C": 0.0}
        self.jump_score = 0.0
        self.last_market = {}
        self.last_fair = {}
        self.customer_window = {}  # one observation per customer/product/side/interval
        self.customer_logodds = dict(_CUSTOMER_MEMORY)
        self.customer_observations = {}
        self.fill_rate = {}
        self.fill_count = {}
        self.package_target = 0.0
        self._last_spread = 0.0

    def _closing(self, market):
        iid = int(_num(market.get("interval_id"), 1))
        return bool(market.get("closing", False)) or iid >= self.n_intervals

    def _remaining_ticks(self, market):
        if self._closing(market):
            return 0
        iid = int(_num(market.get("interval_id"), 1))
        return max(0, (self.n_intervals - max(1, iid) + 1) * self.ticks_per_interval)

    def _prices(self, market):
        src = market.get("prices", {}) if isinstance(market, dict) else {}
        return {k: max(0.01, _num(src.get(k), 100.0 if k == "A" else 50.0 if k == "B" else 150.0))
                for k in ("A", "B", "C")}

    def _underlying(self, product_id, prices):
        return prices["A"] + prices["B"] if product_id == "C" else prices[product_id]

    def _finalize_customer_window(self, prices):
        if not self.customer_window:
            return
        by_customer = {}
        for (customer_id, product_id, side), baseline in self.customer_window.items():
            current = self._underlying(product_id, prices)
            if product_id == "C":
                scale = math.sqrt(max(0.04, (self.var_tick["A"] + self.var_tick["B"]) * self.ticks_per_interval))
            else:
                scale = math.sqrt(max(0.04, self.var_tick[product_id] * self.ticks_per_interval))
            direction = 1.0 if side == "BUY" else -1.0
            z = _clamp(direction * (current - baseline) / max(scale, 0.20), -4.0, 4.0)
            by_customer.setdefault(customer_id, []).append(z)
        # Cluster at customer x interval: repeated RFQs do not count as independent price moves.
        mu = 0.35  # informed-flow signed-return shift, in one-interval volatility units
        for customer_id, values in by_customer.items():
            score = sum(values) / max(1, len(values))
            prior = self.customer_logodds.get(customer_id, math.log(0.33 / 0.67))
            self.customer_logodds[customer_id] = _clamp(prior + mu * score - 0.5 * mu * mu, -5.0, 5.0)
            _CUSTOMER_MEMORY[customer_id] = self.customer_logodds[customer_id]
            self.customer_observations[customer_id] = self.customer_observations.get(customer_id, 0) + 1
        self.customer_window = {}

    def _observe(self, market):
        prices = self._prices(market)
        iid = int(_num(market.get("interval_id"), 1))
        pv = market.get("price_version")
        if self.last_interval is not None and (iid != self.last_interval or bool(market.get("closing", False))):
            self._finalize_customer_window(prices)
        changed = (pv != self.last_price_version) if pv is not None else (prices != self.last_prices)
        if changed and self.last_prices:
            worst_jump = 0.0
            for pid in ("A", "B", "C"):
                delta = prices[pid] - self.last_prices.get(pid, prices[pid])
                old_var = max(self.var_tick[pid], 1e-8)
                z = abs(delta) / math.sqrt(old_var)
                worst_jump = max(worst_jump, z)
                self.var_tick[pid] = max(1e-8, 0.92 * self.var_tick[pid] + 0.08 * delta * delta)
                self.long_var_tick[pid] = max(1e-8, 0.995 * self.long_var_tick[pid] + 0.005 * delta * delta)
                self.momentum[pid] = 0.78 * self.momentum[pid] + 0.22 * delta
            self.jump_score = max(0.0, 0.72 * self.jump_score + worst_jump - 2.5)
        self.last_prices = prices
        self.last_price_version = pv
        self.last_interval = iid
        self.last_market = market
        return prices

    def on_market(self, market, portfolio, exchange=None):
        try:
            self._observe(market)
        except Exception:
            pass

    def on_customer_order(self, order, market, portfolio):
        try:
            self._observe(market)
            cid = str(order.get("customer_id", ""))
            pid = str(order.get("product_id", ""))
            side = str(order.get("side", ""))
            if cid and pid in ("A", "B", "C") and side in ("BUY", "SELL"):
                key = (cid, pid, side)
                self.customer_window.setdefault(key, self._underlying(pid, self._prices(market)))
        except Exception:
            pass

    def _customer_toxicity(self, customer_id):
        if BOT_MODE not in ("bayes", "volume", "hybrid", "fortress"):
            return 0.0
        logodds = self.customer_logodds.get(str(customer_id), math.log(0.33 / 0.67))
        prob = 1.0 / (1.0 + math.exp(-_clamp(logodds, -5.0, 5.0)))
        return _clamp((prob - 0.33) / 0.67, 0.0, 1.0)

    def _limits(self, spec, closing):
        if closing:
            long_ = spec.get("max_long", 50.0 if spec.get("product_id") != "C" else 25.0)
            short = spec.get("max_short", 50.0 if spec.get("product_id") != "C" else 25.0)
        else:
            long_ = spec.get("interval_max_long", spec.get("max_long", 100.0))
            short = spec.get("interval_max_short", spec.get("max_short", 100.0))
        return max(0.0, _num(long_, 100.0)), max(0.0, _num(short, 100.0))

    def _fair(self, product_id, market, portfolio):
        prices = self._prices(market)
        remaining = self._remaining_ticks(market)
        trend_a = self.trend_weight * self.momentum["A"] * min(3, remaining)
        trend_b = self.trend_weight * self.momentum["B"] * min(3, remaining)
        trend_a = _clamp(trend_a, -0.50 * SIGMA_TICK["A"], 0.50 * SIGMA_TICK["A"])
        trend_b = _clamp(trend_b, -0.50 * SIGMA_TICK["B"], 0.50 * SIGMA_TICK["B"])
        if product_id == "A":
            raw = prices["A"] + trend_a
        elif product_id == "B":
            raw = prices["B"] + trend_b
        else:
            spread = prices["C"] - prices["A"] - prices["B"]
            if self._closing(market):
                # The settlement rule is exact in the closing window: C pays A+B.
                raw = prices["A"] + prices["B"] + trend_a + trend_b
            else:
                decay = PHI_SPREAD ** min(500, remaining)
                raw = prices["A"] + prices["B"] + decay * spread + trend_a + trend_b
        positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
        q_a = _num(positions.get("A"))
        q_b = _num(positions.get("B"))
        q_c = _num(positions.get("C"))
        delta_a = q_a + q_c
        delta_b = q_b + q_c
        gamma = self.risk_aversion
        var_a = self.var_tick.get("A", SIGMA2_TICK["A"])
        var_b = self.var_tick.get("B", SIGMA2_TICK["B"])
        if BOT_MODE == "fortress":
            stress = max(1.0, self._vol_ratio("A"), self._vol_ratio("B"))
            gamma *= stress
        risk_a = _clamp(gamma * var_a * remaining * delta_a, -0.30, 0.30)
        risk_b = _clamp(gamma * var_b * remaining * delta_b, -0.30, 0.30)
        if product_id == "A":
            return max(0.01, raw - risk_a)
        if product_id == "B":
            return max(0.01, raw - risk_b)
        return max(0.01, raw - risk_a - risk_b)

    def _vol_ratio(self, product_id):
        return math.sqrt(max(1e-8, self.var_tick.get(product_id, SIGMA2_TICK[product_id])) /
                         max(1e-8, self.long_var_tick.get(product_id, SIGMA2_TICK[product_id])))

    def _risk_push(self, product_id, customer_side, portfolio, market):
        positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
        d_a = _num(positions.get("A")) + _num(positions.get("C"))
        d_b = _num(positions.get("B")) + _num(positions.get("C"))
        specs = market.get("products", {})
        la = max(1.0, self._limits(specs.get("A", {}), self._closing(market))[0])
        lb = max(1.0, self._limits(specs.get("B", {}), self._closing(market))[0])
        trade_sign = -1.0 if customer_side == "BUY" else 1.0
        if product_id == "A":
            return trade_sign * d_a / la
        if product_id == "B":
            return trade_sign * d_b / lb
        return 0.5 * trade_sign * (d_a / la + d_b / lb)

    def _edge(self, order, market, portfolio):
        pid = order["product_id"]
        spec = market.get("products", {}).get(pid, {})
        fallback_fee = 0.02 if pid == "C" else 0.01
        fee = max(0.0, _num(spec.get("fee_per_unit"), fallback_fee))
        # Hedges cost exchange fees; do not quote at an edge that vanishes after a basic hedge.
        min_edge = fee + (0.012 if BOT_MODE == "volume" else 0.008)
        sigma = math.sqrt(max(1e-8, self.var_tick.get(pid, SIGMA2_TICK[pid])))
        edge = max(self.base_edge, min_edge) + self.vol_edge * sigma
        toxicity = self._customer_toxicity(order.get("customer_id", ""))
        edge += self.customer_sensitivity * toxicity
        push = self._risk_push(pid, order.get("side", "BUY"), portfolio, market)
        edge += _clamp(0.025 * push, -0.015, 0.030)
        if BOT_MODE == "volume":
            key = (pid, order.get("side", "BUY"))
            observed = self.fill_rate.get(key, self.target_fill)
            edge += _clamp(0.075 * (observed - self.target_fill), -0.025, 0.045)
        if BOT_MODE == "fortress":
            edge += min(0.10, 0.025 * self.jump_score)
            ratio = max(self._vol_ratio("A"), self._vol_ratio("B"), self._vol_ratio("C"))
            edge += min(0.08, 0.035 * max(0.0, ratio - 1.0))
        return _clamp(edge, min_edge, 0.25)

    def _batch_allowed(self, order, reserved_up, reserved_down, positions, market):
        pid = order["product_id"]
        spec = market.get("products", {}).get(pid, {})
        long_lim, short_lim = self._limits(spec, self._closing(market))
        cap_fraction = self.capacity_fraction
        if BOT_MODE == "fortress" and self.jump_score > 1.0:
            cap_fraction *= 0.65
        if BOT_MODE == "fortress":
            ratio = max(self._vol_ratio("A"), self._vol_ratio("B"), self._vol_ratio("C"))
            cap_fraction *= _clamp(1.0 / max(1.0, ratio), 0.55, 1.0)
        long_cap = long_lim * cap_fraction
        short_cap = short_lim * cap_fraction
        q = _num(positions.get(pid))
        qty = max(0.0, _num(order.get("quantity")))
        # Customer BUY means our position falls; customer SELL means it rises.
        if order.get("side") == "BUY":
            return q - reserved_down[pid] - qty >= -short_cap - 1e-9
        return q + reserved_up[pid] + qty <= long_cap + 1e-9

    def quote(self, orders, market, portfolio):
        try:
            prices = self._observe(market)
            positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
            orders = [o for o in (orders or []) if isinstance(o, dict) and o.get("order_id") is not None]
            active = {str(o["order_id"]) for o in orders}
            # Keep unresolved previous-interval quotes reserved until the result event arrives.
            up = {k: 0.0 for k in ("A", "B", "C")}
            down = {k: 0.0 for k in ("A", "B", "C")}
            for oid, item in self.pending_quotes.items():
                if oid in active:
                    continue
                pid, delta = item[0], item[1]
                if delta > 0:
                    up[pid] += delta
                else:
                    down[pid] += -delta
            candidates = []
            for order in orders:
                pid = order.get("product_id")
                if pid not in ("A", "B", "C") or order.get("side") not in ("BUY", "SELL"):
                    continue
                oid = str(order["order_id"])
                fair = self._fair(pid, market, portfolio)
                edge = self._edge(order, market, portfolio)
                raw = fair + edge if order["side"] == "BUY" else fair - edge
                if raw <= 0.0 or not math.isfinite(raw):
                    continue
                tick = max(1e-6, _num(market.get("products", {}).get(pid, {}).get("tick_size"), 0.01))
                price = round_quote(raw, tick, order["side"])
                quantity = _num(order.get("quantity"))
                delta = -quantity if order["side"] == "BUY" else quantity
                tox = self._customer_toxicity(order.get("customer_id", ""))
                # Favor safer/profitable quotes when inventory capacity is scarce.
                priority = (0.08 * self._risk_push(pid, order.get("side", "BUY"), portfolio, market)
                            - self.customer_sensitivity * tox + 0.0005 * quantity)
                if BOT_MODE == "volume":
                    priority += 0.001 * quantity
                candidates.append((priority, order, oid, pid, delta, price, edge, fair))
            candidates.sort(key=lambda x: x[0], reverse=True)
            quotes = {str(o["order_id"]): None for o in orders}
            next_pending = {oid: v for oid, v in self.pending_quotes.items() if oid not in active}
            for _, order, oid, pid, delta, price, edge, fair in candidates:
                if not self._batch_allowed(order, up, down, positions, market):
                    continue
                quotes[oid] = price
                next_pending[oid] = (pid, delta, edge, fair, str(order.get("customer_id", "")), order.get("side"))
                if delta > 0:
                    up[pid] += delta
                else:
                    down[pid] += -delta
            self.pending_quotes = next_pending
            self.last_fair = {pid: self._fair(pid, market, portfolio) for pid in ("A", "B", "C")}
            return quotes
        except Exception:
            try:
                return {str(o["order_id"]): None for o in (orders or []) if isinstance(o, dict) and o.get("order_id") is not None}
            except Exception:
                return {}

    def _clamp_position(self, value, cap):
        return _clamp(value, -max(0.0, cap), max(0.0, cap))

    def _make_trade(self, pid, current, target, market):
        spec = market.get("products", {}).get(pid, {})
        if not spec.get("tradable_against_exchange", True):
            return None
        lot = max(1e-6, _num(spec.get("lot_size"), 1.0))
        qty = round_lot(abs(target - current), lot)
        if qty <= 0.0:
            return None
        return (pid, "BUY" if target > current else "SELL", qty)

    def _hedge_targets(self, market, portfolio):
        prices = self._prices(market)
        positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
        specs = market.get("products", {})
        closing = self._closing(market)
        c_long, c_short = self._limits(specs.get("C", {}), closing)
        c_cap = min(c_long, c_short)
        q_c = _num(positions.get("C"))
        if BOT_MODE == "arb":
            spread = prices["C"] - prices["A"] - prices["B"]
            fee_sum = sum(max(0.0, _num(specs.get(k, {}).get("fee_per_unit"), 0.02 if k == "C" else 0.01))
                          for k in ("A", "B", "C"))
            enter = max(0.09, fee_sum + 0.045)
            exit_ = max(0.05, fee_sum + 0.005)
            if closing:
                target_c = self._clamp_position(q_c, 0.95 * c_cap)
            elif abs(spread) >= enter:
                qty = min(0.80 * c_cap, max(0.0, (abs(spread) - enter) * 90.0))
                target_c = -math.copysign(qty, spread)
                self.package_target = target_c
            elif abs(spread) <= exit_:
                target_c = 0.0
                self.package_target = 0.0
            else:
                target_c = self._clamp_position(q_c, 0.80 * c_cap)
        else:
            keep = 0.0 if BOT_MODE == "fortress" else self.package_keep
            cap = c_cap * keep
            target_c = self._clamp_position(q_c, cap)
        # C pays A+B at settlement. Pair C with -1 A and -1 B to remove the two random-walk deltas.
        a_long, a_short = self._limits(specs.get("A", {}), closing)
        b_long, b_short = self._limits(specs.get("B", {}), closing)
        target_a = _clamp(-target_c, -a_short, a_long)
        target_b = _clamp(-target_c, -b_short, b_long)
        return {"A": target_a, "B": target_b, "C": target_c}

    def hedge(self, market, portfolio):
        try:
            self._observe(market)
            positions = portfolio.get("positions", {}) if isinstance(portfolio, dict) else {}
            targets = self._hedge_targets(market, portfolio)
            # Reduce C first, then align its A/B settlement hedge. Each trade stays within the live cap.
            order = ("C", "A", "B")
            trades = []
            closing = self._closing(market)
            for pid in order:
                spec = market.get("products", {}).get(pid, {})
                long_lim, short_lim = self._limits(spec, closing)
                target = _clamp(targets[pid], -short_lim, long_lim)
                current = _num(positions.get(pid))
                trade = self._make_trade(pid, current, target, market)
                if trade:
                    trades.append(trade)
            return trades
        except Exception:
            return []

    def on_customer_result(self, result):
        try:
            oid = str(result.get("order_id", ""))
            quote = self.pending_quotes.pop(oid, None)
            if quote and BOT_MODE == "volume":
                pid, _, _, _, _, side = quote
                key = (pid, side)
                old = self.fill_rate.get(key, self.target_fill)
                self.fill_rate[key] = 0.94 * old + 0.06 * (1.0 if result.get("traded") else 0.0)
                self.fill_count[key] = self.fill_count.get(key, 0) + 1
        except Exception:
            pass

    def on_fill(self, fill, portfolio, exchange=None):
        # Intentionally no pre-hedge: only actual fills enter the inventory controller.
        return None
