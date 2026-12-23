"""r3_hybrid.py - Round 3 dealer (products A, B, C = A + B), built on our Round 2 submission v_hybrid.py.

Kept from v_hybrid: the two-tier spread Bellman DP (solve_spread_dp) used for the C - A - B package, the public-RFQ
win model (_WinModel), the score = P(win | edge) * (bonus + qty * margin) quote loop with expected-fill updates of
the planned position, batch delta caps, limit helpers, and the "never raise" wrappers with a cure-only fallback.
Dropped: the coupled 5-leg DP, the D/E books and band plans, and the pooled 1-tick toxicity guard (Round 3's
informed customers show nothing at one tick, so it would never fire).

New for Round 3:
1. Informed-customer follower. FK5S, H3VN, VG2P and B7TR (joint fit on r3_rfqs.csv, t 3.5-5.3; the other eight
   customers are noise) push the price their way: side * qty * kappa * price per interval for exactly 20 intervals
   from the interval they ask in (a C RFQ: half to each of A and B), kappa ~0.85 bp (r3gen/README.md). The bot sums
   the live pushes into an expected drift per base and holds net delta in its direction, at full size (`follow_cap`
   during the session, `end_follow_cap` in the last interval) once the drift exceeds `full_at` of the price per
   interval. kernel="exp" keeps the earlier decayed-signal follower for comparison. `anti` takes per-customer weights
   with the opposite sign (empty by default).
2. Package: C - A - B is traded with v_hybrid's DP (phi .932, shock sd .036 per tick, fitted on r3_data.csv), its
   hedge legs sharing the A/B limits with the follower.
3. Customer pricing: each RFQ is valued at the change of plan value it causes (the fill's price against fair, plus
   the exchange trades and gap position it saves or adds), so fills that the plan wants anyway are cheap to win.
   The subsidy floor is per order (`sub_per_order`, not per unit), so size-2 orders are bought for order count and
   size-10 for notional at about the same cost per order; the budget per session is `sub_base` plus `sub_share`
   of positive PnL so far, and is never switched off by a drawdown (eligibility is the round average).
4. Win model keyed on (product, side, size): competing subsidies differ by size (R2: -0.10/-0.06/-0.03 per unit).

Allowed imports: Python standard library, numpy, rfq.sdk. Every parameter has a default.
"""
import math
import time
import zlib

import numpy as np

from rfq.sdk import round_lot, round_quote

BASES = ("A", "B")
FORMULA = {"C": {"A": 1.0, "B": 1.0}}          # r3_settlement_rules.csv: C settles at A + B
SIGMA_PER_TICK = {"A": 0.38, "B": 0.20, "C": 0.43}
GAP_PHI = 0.932
GAP_SIGMA = 0.036
CUSTOMER_LIMIT = (0.05, 0.25)                    # r3_exchange.py: ReplayCustomers(limit_offset=(0.05, 0.25))
INFORMED = {"FK5S": 1.0, "H3VN": 1.0, "VG2P": 1.0, "B7TR": 1.0}
DEFAULT_SPECS = {
    "A": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100,
          "interval_max_short": 100, "breach_penalty_per_unit": 1.0, "fee_per_unit": 0.01, "fee_rate": 0.0},
    "B": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100,
          "interval_max_short": 100, "breach_penalty_per_unit": 0.5, "fee_per_unit": 0.01, "fee_rate": 0.0},
    "C": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50,
          "interval_max_short": 50, "breach_penalty_per_unit": 1.5, "fee_per_unit": 0.02, "fee_rate": 0.0},
}
_INF = float("inf")
_DP_CACHE = {}


def solve_spread_dp(qgrid, sgrid, trans, cost, cost_last, horizon, n_close, end_long=None, end_short=None, penalty=0.0):
    """Backward induction for a two-tier hedged spread book (from v_hybrid)."""
    n = len(qgrid)
    step = float(qgrid[1] - qgrid[0]) if n > 1 else 1.0
    qs = qgrid[:, None] * sgrid[None, :]

    def bellman(cont, c):
        f = cont - qs
        drop = c * step
        for i in range(1, n):
            np.maximum(f[i], f[i - 1] - drop, out=f[i])
        for i in range(n - 2, -1, -1):
            np.maximum(f[i], f[i + 1] - drop, out=f[i])
        return qs + f

    term = np.zeros((n, len(sgrid)))
    if penalty > 0.0 and end_long is not None and end_short is not None:
        over = np.maximum(0.0, np.maximum(qgrid - end_long, -end_short - qgrid))[:, None]
        term = -penalty * over
    value = bellman(term, cost_last)
    cont = value @ trans.T
    closes = [cont]
    for k in range(1, horizon):
        value = bellman(cont, cost)
        cont = value @ trans.T
        if k < n_close:
            closes.append(cont)
    return closes, cont


_WM_GRID = np.round(np.arange(-0.40, 0.4001, 0.005), 4)


class _WinModel:
    """P(win | edge vs exchange price) per key, cross-learned from public RFQ outcomes (from v_hybrid)."""

    def __init__(self, scale=0.04, n0=4.0, forget=0.985):
        sl = np.clip((CUSTOMER_LIMIT[1] - _WM_GRID) / (CUSTOMER_LIMIT[1] - CUSTOMER_LIMIT[0]), 0.0, 1.0)
        self.prior = np.clip(sl * np.exp(-np.maximum(_WM_GRID, 0.0) / scale), 1e-4, 1.0 - 1e-4)
        self.n0, self.forget = float(n0), float(forget)
        self.w, self.n = {}, {}

    def curve(self, k):
        if k not in self.w:
            return self.prior
        return (self.n0 * self.prior + self.w[k]) / (self.n0 + self.n[k])

    def observe(self, k, status, win_edge=None, our_edge=None, we_won=False):
        g = _WM_GRID
        cur = self.curve(k)
        if status == "filled" and win_edge is not None and not we_won:
            v = (g < win_edge - 1e-9) + 0.5 * (np.abs(g - win_edge) <= 1e-9)
        elif status == "filled" and we_won and our_edge is not None:
            j = max(int(np.searchsorted(g, our_edge + 1e-12)) - 1, 0)
            v = np.where(g <= our_edge + 1e-12, 1.0, np.clip(cur / max(cur[j], 1e-6), 0.0, 1.0))
        elif status == "expired":
            v = cur if our_edge is None else np.where(g >= our_edge - 1e-12, 0.0, cur)
        else:
            return
        self.w[k] = self.forget * self.w.get(k, 0.0) + v
        self.n[k] = self.forget * self.n.get(k, 0.0) + 1.0


class _Dealer:
    def __init__(self, follow=True, informed=None, anti=None, kernel="box", kappa_bp=0.85, kernel_len=20,
                 full_at=2e-4, follow_k=2.0, follow_half=20.0, follow_cap=75.0,
                 end_follow_cap=40.0, follow_step=40.0, package=True, phi=GAP_PHI, gap_sigma=GAP_SIGMA,
                 s_points=81, dp_horizon=90, n_close=12, max_q_points=101, n_intervals=10, final_updates=3,
                 min_margin=0.0, order_bonus=0.30, notional_bonus=0.0003, sub_per_order=0.30, max_sub_unit=0.12,
                 sub_base=30.0, sub_share=0.30, max_batch_delta=90.0, quote_time_budget=0.12, probe=0.10,
                 quoter="value", fix_a=-0.017, fix_b=-0.18, fix_sizes=None, other_edge=None,
                 pace_eta=0.5, pace_mu_max=20.0, late_cut=False):
        self.follow = bool(follow)
        self.informed = dict(INFORMED if informed is None else informed)
        self.anti = dict(anti or {})
        self.follow_k = float(follow_k)
        self.lam = 0.5 ** (1.0 / max(float(follow_half), 1e-9))
        self.follow_cap = float(follow_cap)
        self.end_follow_cap = float(end_follow_cap)
        self.follow_step = float(follow_step)
        self.package = bool(package)
        self.phi, self.gap_sigma = float(phi), float(gap_sigma)
        self.s_points, self.dp_horizon, self.n_close = int(s_points), int(dp_horizon), int(n_close)
        self.max_q_points = int(max_q_points)
        self.n_intervals, self.final_updates = int(n_intervals), int(final_updates)
        self.min_margin = float(min_margin)
        self.order_bonus, self.notional_bonus = float(order_bonus), float(notional_bonus)
        self.sub_per_order, self.max_sub_unit = float(sub_per_order), float(max_sub_unit)
        self.sub_base, self.sub_share = float(sub_base), float(sub_share)
        self.max_batch_delta = float(max_batch_delta)
        self.quote_time_budget = float(quote_time_budget)
        # Share of RFQs quoted at the plain best-EV price (no order bonus, no subsidy). Without them the win
        # model never learns that a higher edge would also have won, and the bonus buys orders it already had.
        self.probe = float(probe)
        # quoter: "value" = the score loop above; "fixed" = R2 archetype rule, markup per unit fix_a + fix_b / qty on
        # sizes in fix_sizes (all if None), other sizes at other_edge (None: not quoted); "pace" = budget pacing
        # (dual gradient, Balseiro & Gur 2019): bid maximises P(win) * (order_bonus + notional_bonus * notional
        # + qty * margin - mu * subsidy) and mu rises when spend runs ahead of the budget (sub_base + sub_share * PnL)
        # prorated over the session, falls when behind.
        self.quoter = str(quoter)
        self.fix_a, self.fix_b = float(fix_a), float(fix_b)
        self.fix_sizes = None if fix_sizes is None else {float(x) for x in fix_sizes}
        self.other_edge = None if other_edge is None else float(other_edge)
        self.pace_eta, self.pace_mu_max = float(pace_eta), float(pace_mu_max)
        self.mu = 0.0
        # late_cut: keep the 2x during-session limits through the last interval and cut to the end limits only in the
        # closing window (the kit checks end limits at settlement only; reducing trades are allowed while closing)
        self.late_cut = bool(late_cut)
        self.mu_iid = None

        self.signal = {b: 0.0 for b in BASES}                 # kernel="exp": decayed signed quantity
        # kernel="box" (fitted on r3_rfqs.csv): an informed RFQ pushes its product by side*qty*kappa*price per interval
        # for kernel_len intervals from the interval it is asked in (a C RFQ: half of it to each of A and B).
        # push[b][interval_id] = sum of side*qty*price*weight of that interval's informed RFQs on base b.
        self.kernel = str(kernel)
        self.kappa = float(kappa_bp) * 1e-4
        self.kernel_len = int(kernel_len)
        self.full_at = float(full_at)                            # relative drift per interval that gets a full position
        self.push = {b: {} for b in BASES}
        self.seen = set()
        self.interval_id = None
        self.close_pv0 = None
        self.win_model = _WinModel()
        self.wm_ctx = {}
        self.sub_spent = 0.0
        self.wins = self.losses = self.expired = 0
        self.book = None
        try:
            self.book = self._book(DEFAULT_SPECS)          # solve the DP tables now, not inside a timed call
        except Exception:
            self.book = None

    # ---------------------------------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------------------------------
    @staticmethod
    def _num(x, default=0.0):
        try:
            x = float(x)
            return x if math.isfinite(x) else default
        except Exception:
            return default

    @staticmethod
    def _limits(spec, end=False):
        if end:
            ml, ms = spec.get("max_long"), spec.get("max_short")
        else:
            ml = spec.get("interval_max_long", spec.get("max_long"))
            ms = spec.get("interval_max_short", spec.get("max_short"))
        return (_INF if ml is None else abs(float(ml))), (_INF if ms is None else abs(float(ms)))

    def _fee(self, spec, price):
        return self._num(spec.get("fee_per_unit")) + abs(price) * self._num(spec.get("fee_rate"))

    @staticmethod
    def _lot(spec):
        try:
            lot = float(spec.get("lot_size", 1))
        except Exception:
            lot = 1.0
        return lot if lot > 0 and math.isfinite(lot) else 1.0

    @staticmethod
    def _fair(product, prices):
        f = FORMULA.get(product)
        return prices[product] if f is None else sum(w * prices[b] for b, w in f.items())

    def _end_tier(self, market):
        if market.get("closing"):
            return True
        iid = market.get("interval_id")
        return not self.late_cut and isinstance(iid, int) and iid >= self.n_intervals

    # ---------------------------------------------------------------------------------------------
    # C - A - B package book (v_hybrid's multi-base book, one book)
    # ---------------------------------------------------------------------------------------------
    def _book(self, products):
        if not all(p in products for p in ("A", "B", "C")):
            return None
        sc, sa, sb = products["C"], products["A"], products["B"]
        cap = min(min(self._limits(sc)), min(self._limits(sa)), min(self._limits(sb)))
        end_cap = min(min(self._limits(sc, True)), min(self._limits(sa, True)), min(self._limits(sb, True)))
        cap = 50.0 if not math.isfinite(cap) else cap
        end_cap = cap if not math.isfinite(end_cap) else end_cap
        lot = self._lot(sc)
        fee_c = round(self._fee(sc, 150.0), 4)
        cost = round(fee_c + self._fee(sa, 100.0) + self._fee(sb, 50.0), 4)
        pen = self._num(sc.get("breach_penalty_per_unit"))
        key = (cap, end_cap, lot, fee_c, cost, pen, self.phi, self.gap_sigma, self.s_points, self.dp_horizon,
               self.n_close, self.max_q_points)
        if self.book is not None and self.book["key"] == key:
            return self.book
        if key not in _DP_CACHE:
            n_lots = int(round(2 * cap / lot))
            step = lot * max(1, int(math.ceil(n_lots / max(self.max_q_points - 1, 1))))
            qgrid = -cap + step * np.arange(int(2 * cap / step + 1e-9) + 1, dtype=float)
            sd = self.gap_sigma / math.sqrt(max(1.0 - self.phi ** 2, 1e-6))
            sgrid = np.linspace(-5.0 * sd, 5.0 * sd, self.s_points)
            z = (sgrid[None, :] - self.phi * sgrid[:, None]) / max(self.gap_sigma, 1e-9)
            trans = np.exp(-0.5 * z * z)
            trans /= trans.sum(axis=1, keepdims=True)
            closes, inf = solve_spread_dp(qgrid, sgrid, trans, cost, fee_c, self.dp_horizon, self.n_close,
                                          end_long=end_cap, end_short=end_cap, penalty=pen)
            _DP_CACHE[key] = (qgrid, sgrid, closes, inf)
        qgrid, sgrid, closes, inf = _DP_CACHE[key]
        return {"key": key, "qgrid": qgrid, "sgrid": sgrid, "closes": closes, "inf": inf}

    def _cont(self, table, spread):
        b = self.book
        sg = b["sgrid"]
        x = (min(max(spread, sg[0]), sg[-1]) - sg[0]) / (sg[1] - sg[0])
        i0 = min(int(x), len(sg) - 2)
        t = x - i0
        col = table[:, i0] * (1.0 - t) + table[:, i0 + 1] * t
        if spread > sg[-1]:
            col = col + b["qgrid"] * self.phi * (spread - sg[-1])
        elif spread < sg[0]:
            col = col + b["qgrid"] * self.phi * (spread - sg[0])
        return col

    # ---------------------------------------------------------------------------------------------
    # Informed-customer signal
    # ---------------------------------------------------------------------------------------------
    def _observe(self, market):
        iid = market.get("interval_id")
        if market.get("closing"):
            if self.close_pv0 is None and isinstance(market.get("price_version"), int):
                self.close_pv0 = market["price_version"]
            return
        if iid != self.interval_id:
            gap = iid - self.interval_id if isinstance(iid, int) and isinstance(self.interval_id, int) else 1
            decay = self.lam ** max(gap, 1)
            for b in BASES:
                self.signal[b] *= decay
            self.interval_id = iid
            self.seen = set()

    def _absorb(self, orders, prices=None):
        prices = prices or {}
        iid = self.interval_id
        for o in orders or ():
            oid = o.get("order_id")
            if oid in self.seen:
                continue
            self.seen.add(oid)
            w = self.informed.get(o.get("customer_id"), 0.0) + self.anti.get(o.get("customer_id"), 0.0)
            if not w:
                continue
            s = 1.0 if o.get("side") == "BUY" else -1.0
            qty = self._num(o.get("quantity"))
            prod = o.get("product_id")
            legs = FORMULA.get(prod, {prod: 1.0})
            px = self._num(prices.get(prod), 0.0)
            for b in legs:
                if b in self.signal:
                    self.signal[b] += w * s * qty
                if b in self.push and px > 0 and isinstance(iid, int):
                    share = 0.5 if len(legs) > 1 else 1.0
                    self.push[b][iid] = self.push[b].get(iid, 0.0) + w * s * qty * px * share

    def _direction(self, market):
        if not self.follow:
            return {b: 0.0 for b in BASES}
        cap = self.end_follow_cap if self._end_tier(market) else self.follow_cap
        if self.kernel != "box":
            return {b: float(np.clip(round(self.follow_k * self.signal[b]), -cap, cap)) for b in BASES}
        out = {}
        iid = self.interval_id
        prices = market.get("prices") or {}
        for b in BASES:
            book = self.push[b]
            if isinstance(iid, int):
                for j in [j for j in book if j <= iid - self.kernel_len]:
                    del book[j]                                 # pushes older than the kernel have expired
            drift = self.kappa * sum(book.values())             # expected price move per interval
            px = self._num(prices.get(b), 0.0)
            rel = drift / px if px > 0 else 0.0
            out[b] = float(round(cap * np.clip(rel / self.full_at, -1.0, 1.0)))
        return out

    # ---------------------------------------------------------------------------------------------
    # Plan: choose the C package and A/B legs; value relative to fair (positions marked at fair)
    # ---------------------------------------------------------------------------------------------
    def _plan(self, pos, prices, products, market, direction):
        """Returns (value, targets). value = -fees and gap costs of planned trades + DP continuation."""
        end = self._end_tier(market)
        closing = bool(market.get("closing"))
        rem = self.final_updates
        if closing and self.close_pv0 is not None and isinstance(market.get("price_version"), int):
            rem = self.final_updates - (market["price_version"] - self.close_pv0)
        last = closing and rem <= 0
        la = min(self._limits(products["A"], end))
        lb = min(self._limits(products["B"], end))
        lc = min(self._limits(products["C"], end))
        qa0, qb0, qc0 = (pos.get(p, 0.0) for p in ("A", "B", "C"))
        spread = prices["C"] - prices["A"] - prices["B"]
        fa, fb, fc = (self._fee(products[p], prices[p]) for p in ("A", "B", "C"))
        # Delta target, moving at most follow_step per call toward the follower direction.
        tgt = {}
        for b, q0 in (("A", qa0), ("B", qb0)):
            now = q0 + qc0
            tgt[b] = now + float(np.clip(direction[b] - now, -self.follow_step, self.follow_step))
        if self.package and self.book is not None:
            cand = self.book["qgrid"]
        else:
            cand = np.array([0.0])
        cand = cand[np.abs(cand) <= lc + 1e-9]
        # Follower first: a package size whose A/B legs would not fit next to the delta target is not offered
        # (clipping the leg would silently cut the follower's exposure).
        fit = cand[(np.abs(tgt["A"] - cand) <= la + 1e-9) & (np.abs(tgt["B"] - cand) <= lb + 1e-9)]
        cand = fit if len(fit) else cand[[int(np.argmin(np.abs(cand - qc0)))]] if len(cand) else np.array([0.0])
        lot_a, lot_b = self._lot(products["A"]), self._lot(products["B"])
        qa = np.clip(np.round((tgt["A"] - cand) / lot_a) * lot_a, -la, la)
        qb = np.clip(np.round((tgt["B"] - cand) / lot_b) * lot_b, -lb, lb)
        dq = cand - qc0
        value = -dq * spread - fc * np.abs(dq) - fa * np.abs(qa - qa0) - fb * np.abs(qb - qb0)
        if self.package and self.book is not None and not last:
            table = self.book["closes"][min(max(rem - 1, 0), len(self.book["closes"]) - 1)] if closing else self.book["inf"]
            value = value + np.interp(cand, self.book["qgrid"], self._cont(table, spread))
        i = int(np.argmax(value))
        return float(value[i]), {"A": float(qa[i]), "B": float(qb[i]), "C": float(cand[i])}

    def _context(self, market, portfolio):
        products = market.get("products") or {}
        prices = {}
        for p, v in (market.get("prices") or {}).items():
            v = self._num(v, None)
            if v is not None and v > 0 and p in products:
                prices[p] = v
        positions = {p: self._num(q) for p, q in ((portfolio or {}).get("positions") or {}).items()}
        if all(p in products for p in ("A", "B", "C")):
            self.book = self._book(products)
        return prices, products, positions

    # ---------------------------------------------------------------------------------------------
    # 1. QUOTING
    # ---------------------------------------------------------------------------------------------
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            try:
                return {o["order_id"]: None for o in orders or [] if isinstance(o, dict) and "order_id" in o}
            except Exception:
                return {}

    def _quote(self, orders, market, portfolio):
        started = time.perf_counter()
        self._observe(market)
        self._absorb(orders, market.get("prices"))
        if not orders or market.get("closing"):
            return {}
        prices, products, positions = self._context(market, portfolio)
        quotes = {o["order_id"]: None for o in orders}
        if not all(p in prices for p in ("A", "B", "C")):
            return quotes
        direction = self._direction(market)
        plan_pos = dict(positions)
        v0, _ = self._plan(plan_pos, prices, products, market, direction)
        pnl_now = self._num((portfolio or {}).get("pnl"))
        budget_left = self.sub_base + self.sub_share * max(pnl_now, 0.0) - self.sub_spent
        iid = self.interval_id
        if self.quoter == "pace" and isinstance(iid, int) and iid != self.mu_iid:
            self.mu_iid = iid                           # one dual step per interval: spend vs the prorated budget
            allowed = (self.sub_base + self.sub_share * max(pnl_now, 0.0)) * (iid - 1) / max(self.n_intervals, 1)
            if iid > 1:
                self.mu = float(np.clip(self.mu + self.pace_eta * (self.sub_spent - allowed) / max(allowed, 1.0),
                                        0.0, self.pace_mu_max))
        batch = {(b, s): 0.0 for b in BASES for s in (1, -1)}
        memo = {}
        for o in orders:
            oid = o["order_id"]
            try:
                if time.perf_counter() - started > self.quote_time_budget:
                    continue
                product, side = o["product_id"], o["side"]
                qty = self._num(o.get("quantity"))
                spec = products.get(product)
                if product not in prices or not spec or side not in ("BUY", "SELL") or not qty > 0:
                    continue
                buy = side == "BUY"
                d = -qty if buy else qty                        # our position change if we win
                expo = FORMULA.get(product, {product: 1.0})
                if any(abs(batch[(b, 1 if d * w > 0 else -1)]) + abs(d * w) > self.max_batch_delta
                       for b, w in expo.items() if b in BASES):
                    continue
                ref, fair = prices[product], self._fair(product, prices)
                key = (product, side, qty)
                if key not in memo:
                    new = dict(plan_pos)
                    new[product] = new.get(product, 0.0) + d
                    v1, _ = self._plan(new, prices, products, market, direction)
                    sgn = 1.0 if buy else -1.0
                    memo[key] = -sgn * (ref - fair) - (v1 - v0) / qty     # breakeven edge per unit vs ref
                be = memo[key]
                spend = budget_left > 0 and zlib.crc32(str(oid).encode()) % 1000 >= self.probe * 1000
                sub_unit = min(self.sub_per_order / qty, self.max_sub_unit) if spend else 0.0
                floor = self.min_margin - sub_unit
                bonus = (self.order_bonus + self.notional_bonus * qty * ref) if spend else 0.0
                tick = self._num(spec.get("tick_size"), 0.01) or 0.01
                n0 = math.ceil(ref / tick - 1e-9) if buy else math.floor(ref / tick + 1e-9)
                ks = np.arange(-40, 41)
                cand_prices = (n0 + ks if buy else n0 - ks) * tick
                cand_edges = (cand_prices - ref) if buy else (ref - cand_prices)
                margins = cand_edges - be
                ok = (margins >= floor - 1e-12) & (cand_prices > 0)
                if not ok.any():
                    self.wm_ctx[oid] = (key, buy, ref, None, be)
                    continue
                pi = np.interp(cand_edges, _WM_GRID, self.win_model.curve(key))
                if self.quoter == "fixed":
                    want = self.fix_a + self.fix_b / qty if self.fix_sizes is None or qty in self.fix_sizes else self.other_edge
                    if want is None:
                        continue
                    ok = cand_edges >= want - 1e-12
                    score = np.where(ok, 1.0 - 1e-6 * np.arange(len(ok)), -_INF)     # the tightest price at or above want
                elif self.quoter == "pace":
                    val = self.order_bonus + self.notional_bonus * qty * ref
                    score = np.where(cand_prices > 0, pi * (val + qty * margins - self.mu * qty * np.maximum(-margins, 0.0)), -_INF)
                else:
                    score = np.where(ok, pi * (bonus + qty * margins), -_INF)
                j = int(np.argmax(score))
                if not score[j] > 0:
                    self.wm_ctx[oid] = (key, buy, ref, None, be)
                    continue
                price = round_quote(float(cand_prices[j]), tick, side)
                if not (math.isfinite(price) and price > 0):
                    continue
                edge = (price - ref) if buy else (ref - price)
                p_win = float(pi[j])
                plan_pos[product] = plan_pos.get(product, 0.0) + d * p_win
                v0, _ = self._plan(plan_pos, prices, products, market, direction)
                memo.clear()
                for b, w in expo.items():
                    if b in BASES:
                        batch[(b, 1 if d * w > 0 else -1)] += abs(d * w) * p_win
                budget_left -= p_win * max(be - edge, 0.0) * qty
                quotes[oid] = float(price)
                self.wm_ctx[oid] = (key, buy, ref, edge, be)
            except Exception:
                quotes[oid] = None
        if len(self.wm_ctx) > 3000:
            for k in list(self.wm_ctx)[:1500]:
                self.wm_ctx.pop(k, None)
        return quotes

    # ---------------------------------------------------------------------------------------------
    # 2. HEDGING
    # ---------------------------------------------------------------------------------------------
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            try:
                return self._cure_only(market, portfolio)
            except Exception:
                return []

    def _hedge(self, market, portfolio):
        self._observe(market)
        prices, products, positions = self._context(market, portfolio)
        if not all(p in prices for p in ("A", "B", "C")):
            return self._cure_only(market, portfolio)
        _, targets = self._plan(positions, prices, products, market, self._direction(market))
        trades = []
        for product, target in targets.items():
            spec = products.get(product)
            if not spec or spec.get("tradable_against_exchange", True) is False:
                continue
            delta = target - positions.get(product, 0.0)
            qty = round_lot(abs(delta), self._lot(spec))
            if qty > 0:
                trades.append((product, "BUY" if delta > 0 else "SELL", float(qty)))
        # Position-reducing trades first, so a limit check never sees a temporary breach.
        trades.sort(key=lambda t: 0 if (positions.get(t[0], 0.0) > 0) == (t[1] == "SELL") else 1)
        return trades

    def _cure_only(self, market, portfolio):
        trades = []
        end = bool(market.get("closing"))
        products = market.get("products") or {}
        for product, pos in ((portfolio or {}).get("positions") or {}).items():
            spec = products.get(product)
            if not spec or spec.get("tradable_against_exchange", True) is False:
                continue
            pos = self._num(pos)
            long_lim, short_lim = self._limits(spec, end)
            if pos > long_lim:
                trades.append((product, "SELL", float(round_lot(pos - long_lim, self._lot(spec)))))
            elif pos < -short_lim:
                trades.append((product, "BUY", float(round_lot(-short_lim - pos, self._lot(spec)))))
        return [t for t in trades if t[2] > 0]

    # ---------------------------------------------------------------------------------------------
    # 3. RESULTS
    # ---------------------------------------------------------------------------------------------
    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            if fill.get("source") != "customer":
                return
            info = self.wm_ctx.get(fill.get("order_id"))
            if info is None:
                return
            _, buy, ref, _, be = info
            px = self._num(fill.get("price"))
            edge = (px - ref) if buy else (ref - px)
            if edge < be:
                self.sub_spent += (be - edge) * self._num(fill.get("quantity"))
        except Exception:
            pass

    def on_customer_result(self, result):
        try:
            info = self.wm_ctx.pop(result.get("order_id"), None)
            status = result.get("status")
            traded = bool(result.get("traded"))
            if info is not None:
                key, buy, ref, our_edge, _ = info
                win_p = result.get("price")
                w_edge = None
                if status == "filled" and win_p is not None:
                    w_edge = (float(win_p) - ref) if buy else (ref - float(win_p))
                self.win_model.observe(key, status, win_edge=w_edge, our_edge=our_edge, we_won=traded)
            if status == "expired":
                self.expired += 1
            elif traded:
                self.wins += 1
            else:
                self.losses += 1
        except Exception:
            pass


# Presets: each submission file is this source with one PRESET line changed (r3bots/make_presets.sh). "max" = the
# follower at full exposure (150 = 2x A/B limit + C, end 75 = A/B end + C end, end limits only in the closing window;
# real-history windows +179 vs the default, synthetic +120..+360, kappa 0 about -28), subsidy paid from profit only.
MAX = {"follow_cap": 150.0, "end_follow_cap": 75.0, "late_cut": True, "sub_base": 0.0}
PRESETS = {
    "hybrid": {},                                                         # the original r3_hybrid defaults
    # spend levels from results/r3/spend*.log (strong field: best worst-case points; clears R2's scaled top eligible
    # teams, ~69 orders / 43k notional per session, at kappa .85 and .34)
    "max_value": {**MAX, "order_bonus": 0.6, "sub_per_order": 0.5, "sub_share": 0.5, "max_sub_unit": 0.2},   # value_hi
    "max_pace": {**MAX, "quoter": "pace", "order_bonus": 0.6, "sub_share": 0.6},                              # pace_hi
    "max_fixed": {**MAX, "quoter": "fixed", "fix_a": -0.017, "fix_b": -0.18},   # R2 archetype rule
    "max_pnl": {**MAX, "sub_per_order": 0.0, "order_bonus": 0.0, "notional_bonus": 0.0},   # PnL rank only
    # direct rival to max_value: full follower that buys orders hard with a fixed per-order subsidy (~330 orders)
    "rival_fixed_hi": {**MAX, "quoter": "fixed", "fix_a": -0.02, "fix_b": -0.25},
}
PRESET = "rival_fixed_hi"


class Dealer(_Dealer):
    def __init__(self, **kw):
        super().__init__(**{**PRESETS[PRESET], **kw})
