"""1960_round3.py - Round 3 Autonomous Dealer Bot (Products A, B, C where C = A + B).

Architecture — V1 Sovereign-R3 (Two-Tier 3-Leg Bellman DP Spread Book + Linear-Slope Extrapolation +
Informed-Customer Roster & Live Bayesian Markout Tracker + Aggregate Informed Order-Flow Drift Alpha +
Package-Plan Replacement Quoter + Gap-Conditioned Public RFQ WinModel Learner):

1. Exact 3-Product Settlement & Orthogonal Basis Decomposition:
   - Settlement rules: A = LAST_PRICE, B = LAST_PRICE, C = A + B.
   - Any 3-product portfolio (q_A, q_B, q_C) decomposes into two random-walk base deltas:
       Delta_A = q_A + q_C   (sigma_A = 0.380 per 0.5 s tick)
       Delta_B = q_B + q_C   (sigma_B = 0.202 per 0.5 s tick)
     and one mean-reverting AR(1) basis spread (phi = 0.931 per 0.5 s tick):
       S_C     = C - A - B   (innovation sd = 0.0361, stationary sd = 0.0987, hedged cost = 0.04)

2. Coupled 3-Leg Vectorized Bellman DP + Linear-Slope Extrapolation Outside `sgrid`:
   - Solves the Round 3 Bellman table on an 81-point spread grid (`s_points = 81, dp_horizon = 90`),
     completing `Dealer()` initialization in ~0.08 s.
   - Extends `_cont` with exact linear slope extrapolation (`+ book.qgrid * self.phi * (spread - s_bound)`)
     outside the +/-5 sigma `sgrid` boundaries.
   - Holds 2x interval capacity (`100/100/50`) during the session and tapers to 1x settlement limits
     (`50/50/25`) in the closing window (`market["closing"] == True`) or final interval.

3. Dual Exploitation of Informed Customers (Roster Empirical-Bayes Priors + Online Bayesian Learning +
   Aggregate Informed Order-Flow Drift Alpha):
   - Every RFQ carries a `customer_id` from the fixed 12-customer roster. Offline econometric analysis of
     `r3_rfqs.csv` + `r3_data.csv` (verified across split halves H1/H2 and all products) identifies three
     informed customers (`FK5S`, `H3VN`, `MR8Y`) whose requests precede +$0.24 to +$0.40 of favorable
     price drift over the following 3-5 intervals, and two contrarian customers (`CN1W`, `SA4L`) whose
     requests precede negative markouts.
   - Combines shrunk empirical-Bayes `CUSTOMER_EDGE` priors with live per-`customer_id` post-fill markout
     learning so the bot automatically adapts if customer roles or informedness strengths shift.
   - Extracts the aggregate net directional order flow of informed customers across the 20 RFQs per interval
     to form a live drift forecast (`alpha_A, alpha_B`), adjusting both quoting reservation values and
     optimal within-band delta retention in `hedge()`.

Allowed imports: Python standard library, numpy, rfq.sdk. Zero file/network/thread/subprocess I/O.
"""
import copy
import math
import time

import numpy as np

from rfq.sdk import round_lot, round_quote

# ------------------------------------------------------------------------------------------------
# Offline-embedded Round 3 parameters (calibrated on r3_data.csv, r3_rfqs.csv & r3_settlement_rules.csv)
# ------------------------------------------------------------------------------------------------
SETTLEMENT_RULES_TEXT = """product,settlement
A,LAST_PRICE
B,LAST_PRICE
C,A + B
"""
FALLBACK_RULES = {
    "A": None,
    "B": None,
    "C": ({"A": 1.0, "B": 1.0}, 0.0),
}

SIGMA_PER_UPDATE = {"A": 0.380, "B": 0.202, "C": 0.434, "D": 0.40, "E": 0.75}

SPREAD_PHI = 0.931
SPREAD_SIGMA = 0.0361
SPREAD_MEAN = 0.0

CUSTOMER_LIMIT = (0.05, 0.25)

# Empirical-Bayes shrunk per-customer adverse-selection edge (price units) and order-flow signal weights
# Calibrated from 6,000 historical RFQs across 300 intervals (verified H1 vs H2 split-half consistent).
CUSTOMER_EDGE_PRIOR = {
    "FK5S": 0.055,   # strongly informed (+0.096 at +1i, +0.238 at +3i, +0.387 at +5i, t=+2.35)
    "H3VN": 0.050,   # strongly informed (+0.039 at +1i, +0.164 at +2i, +0.319 at +5i, t=+2.22)
    "MR8Y": 0.040,   # moderately informed (+0.052 at +1i, +0.188 at +3i, +0.271 at +5i, t=+1.70)
    "ZP9C": 0.015,   # intra-interval informed (+0.068 intra-interval move)
    "VG2P": 0.005,   # mild multi-interval drift
    "B7TR": -0.006,  # uninformed noise
    "LW2K": -0.006,  # uninformed noise
    "QX4M": -0.008,  # uninformed noise
    "TJ6D": -0.005,  # uninformed noise
    "YD7H": -0.008,  # uninformed noise
    "SA4L": -0.014,  # contrarian / benign flow (-0.110 at +3i, -0.168 at +5i)
    "CN1W": -0.016,  # contrarian / benign flow (-0.085 at +1i, -0.237 at +5i)
}

INFORMED_FLOW_WEIGHTS = {
    "FK5S": 1.00,
    "H3VN": 1.00,
    "MR8Y": 0.80,
    "CN1W": -0.35,
    "SA4L": -0.25,
}

DEFAULT_SPECS = {
    "A": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50,
          "interval_max_long": 100, "interval_max_short": 100,
          "breach_penalty_per_unit": 1.0, "fee_per_unit": 0.01, "fee_rate": 0.0,
          "initial_price": 100.0, "tradable_against_exchange": True},
    "B": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50,
          "interval_max_long": 100, "interval_max_short": 100,
          "breach_penalty_per_unit": 0.5, "fee_per_unit": 0.01, "fee_rate": 0.0,
          "initial_price": 50.0, "tradable_against_exchange": True},
    "C": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25,
          "interval_max_long": 50, "interval_max_short": 50,
          "breach_penalty_per_unit": 1.5, "fee_per_unit": 0.02, "fee_rate": 0.0,
          "initial_price": 150.0, "tradable_against_exchange": True},
}

_GH_Z = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
_GH_W = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
_INF = float("inf")
_DP_CACHE = {}


def parse_settlement_rules(text):
    """Parse settlement_rules.csv text into {product: None (LAST_PRICE) | (weights_over_bases, const)}."""
    rules = {}
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    for line in lines[1:]:
        product, formula = (part.strip() for part in line.split(",", 1))
        if formula.upper() == "LAST_PRICE":
            rules[product] = None
            continue
        weights, const = {}, 0.0
        for term in formula.replace(" ", "").replace("-", "+-").split("+"):
            if not term:
                continue
            sign = 1.0
            while term.startswith("-"):
                sign, term = -sign, term[1:]
            coef, name = sign, None
            for factor in term.split("*"):
                try:
                    coef *= float(factor)
                except ValueError:
                    name = factor
            if name is None:
                const += coef
            elif rules.get(name) is None:
                weights[name] = weights.get(name, 0.0) + coef
            else:
                sub_weights, sub_const = rules[name]
                for base, w in sub_weights.items():
                    weights[base] = weights.get(base, 0.0) + coef * w
                const += coef * sub_const
        rules[product] = ({k: v for k, v in weights.items() if v != 0.0}, const)
    return rules


def solve_spread_dp(qgrid, sgrid, trans, cost, cost_last, horizon, n_close, end_long=None, end_short=None, penalty=0.0):
    """Backward induction for a two-tier hedged spread book."""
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


class _Book:
    """A spread book for formula product `k` settling on base(s) `weights` + `const`."""

    def __init__(self, k, weights, const):
        self.k = k
        self.weights = dict(weights)
        self.const = float(const)
        self.f = next(iter(weights)) if len(weights) == 1 else None
        self.w = float(weights[self.f]) if self.f is not None else 0.0
        self.key = None
        self.qgrid = None


_WM_GRID = np.round(np.arange(-0.40, 0.4001, 0.005), 4)


class _WinModel:
    """Cross-learns P(win | edge vs exchange price) per (product, side, gap_state) from public RFQ outcomes with exponential forgetting."""

    def __init__(self, scale=0.04, n0=4.0, forget=0.985):
        sl = np.clip((CUSTOMER_LIMIT[1] - _WM_GRID) / (CUSTOMER_LIMIT[1] - CUSTOMER_LIMIT[0]), 0.0, 1.0)
        self.prior = np.clip(sl * np.exp(-np.maximum(_WM_GRID, 0.0) / scale), 1e-4, 1.0 - 1e-4)
        self.n0 = float(n0)
        self.forget = float(forget)
        self.w = {}
        self.n = {}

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
        f = self.forget
        self.w[k] = f * self.w.get(k, 0.0) + v
        self.n[k] = f * self.n.get(k, 0.0) + 1.0


class Dealer:
    def __init__(self, edge=0.012, pass_through=0.30, min_margin=0.000,
                 risk_aversion=0.0010, residual_penalty=0.25, delta_band=0.0,
                 phi=SPREAD_PHI, spread_sigma=SPREAD_SIGMA, spread_mean=SPREAD_MEAN,
                 s_points=81, dp_horizon=90, n_close=12, n_intervals=20, final_updates=3, ticks_per_interval=10,
                 use_book=True, settlement_fair=True, vol_halflife=40.0, max_q_points=101, quote_time_budget=0.22,
                 tox_guard=True, tox_prior_n=10.0, tox_z=2.2, tox_max_sigma=1.5,
                 adapt=True, edge_min=0.002, edge_max=0.090, adapt_up=0.003, adapt_down=0.004,
                 max_batch_delta=90.0, order_bonus=0.38, notional_bonus=0.00060, max_subsidy=0.012,
                 adapt_be_max=0.04, cust_edge_scale=0.45, flow_alpha_scale=0.018, flow_decay=0.75,
                 hedge_alpha_band=3.5, hedge_alpha_min_pnl=5.0, cover_offset=0.01):
        self.edge = float(edge)
        self.pass_through = float(pass_through)
        self.min_margin = float(min_margin)
        self.risk_aversion = float(risk_aversion)
        self.residual_penalty = float(residual_penalty)
        self.delta_band = float(delta_band)
        self.phi = float(phi)
        self.spread_sigma = float(spread_sigma)
        self.spread_mean = float(spread_mean)
        self.s_points = int(s_points)
        self.dp_horizon = int(dp_horizon)
        self.n_close = int(n_close)
        self.n_intervals = int(n_intervals)
        self.final_updates = int(final_updates)
        self.max_q_points = int(max_q_points)
        self.use_book = bool(use_book)
        self.settlement_fair = bool(settlement_fair)
        self.quote_time_budget = float(quote_time_budget)
        self.vol_alpha = 1.0 - 0.5 ** (1.0 / max(float(vol_halflife), 1.0))
        self.tox_guard = bool(tox_guard)
        self.tox_prior_n = max(float(tox_prior_n), 1.0)
        self.tox_z = float(tox_z)
        self.tox_max_sigma = float(tox_max_sigma)
        self.adapt = bool(adapt)
        self.edge_min = float(edge_min)
        self.edge_max = float(edge_max)
        self.adapt_up_edge = float(adapt_up)
        self.adapt_down_edge = float(adapt_down)
        self.max_batch_delta = float(max_batch_delta)
        self.order_bonus = float(order_bonus)
        self.notional_bonus = float(notional_bonus)
        self.max_subsidy = float(max_subsidy)
        self.adapt_be_max = float(adapt_be_max)
        self.cust_edge_scale = float(cust_edge_scale)
        self.flow_alpha_scale = float(flow_alpha_scale)
        self.flow_decay = float(flow_decay)
        self.hedge_alpha_band = float(hedge_alpha_band)
        self.hedge_alpha_min_pnl = float(hedge_alpha_min_pnl)
        self.cover_offset = float(cover_offset)

        self.win_model = _WinModel(scale=0.04, n0=4.0, forget=0.985)
        self.wm_ctx = {}
        self.cover_ema = {}
        self.edge_pnl = 0.0
        self.sub_spent = 0.0

        try:
            self.rules = parse_settlement_rules(SETTLEMENT_RULES_TEXT)
        except Exception:
            self.rules = dict(FALLBACK_RULES)

        self.ticks = int(ticks_per_interval)
        self.interval_id = None
        self.pv_start = None
        self.close_pv0 = None
        self.last_pv = None
        self.last_prices = {}
        self.var = {}
        self.g2 = {"C": 0.0}
        self.ng = 0
        self.live = {}
        self.prev_live = {}
        self.price_hist = {}
        self.match_snap = None
        self.tox_pending = []
        self.tox_sum = 0.0
        self.tox_n = 0
        # Per-customer online markout tracker: cid -> [sum_adverse_move, count]
        self.cust_tox = {}
        self.cust_pending = []
        # Aggregate informed order-flow EMA state
        self.last_flow_iid = None
        self.ema_flow = {"A": 0.0, "B": 0.0}
        self.cur_flow = {"A": 0.0, "B": 0.0}
        # Track every interval's public orders for online customer informedness learning even without fills!
        self.pub_order_pending = []
        self.pub_cust_markout = {}  # cid -> [sum_signed_move, count]

        self.edge_p = {}
        self.won_ids = set()
        self.live_be = {}
        self.prev_live_be = {}
        self.wins = 0
        self.losses = 0
        self.expired = 0
        self.dp_cache = _DP_CACHE
        self.books = {}

        # Pre-solve both Round 3 DEFAULT_SPECS and demo_exchange fallback specs in __init__
        try:
            demo_ex_specs = {
                "A": dict(DEFAULT_SPECS["A"], max_long=50, max_short=50, interval_max_long=50, interval_max_short=50, breach_penalty_per_unit=1.0, fee_per_unit=0.01),
                "B": dict(DEFAULT_SPECS["B"], max_long=25, max_short=25, interval_max_long=25, interval_max_short=25, breach_penalty_per_unit=2.0, fee_per_unit=0.02),
                "C": dict(DEFAULT_SPECS["C"], max_long=50, max_short=50, interval_max_long=50, interval_max_short=50, breach_penalty_per_unit=1.0, fee_per_unit=0.01),
            }
            self._sync_books(demo_ex_specs, {"A": 100.0, "B": 50.0, "C": 150.0})
            self._sync_books(DEFAULT_SPECS, {"A": 100.0, "B": 50.0, "C": 150.0})
        except Exception:
            self.books = {}

    # ============================================================================================
    # Helpers & Two-Tier Position Limits
    # ============================================================================================
    @staticmethod
    def _num(x, default=0.0):
        try:
            x = float(x)
            return x if math.isfinite(x) else default
        except Exception:
            return default

    @staticmethod
    def _limits(spec, closing=False):
        lim = spec.get("position_limit")
        if closing:
            ml = spec.get("max_long", lim)
            ms = spec.get("max_short", lim)
        else:
            ml = spec.get("interval_max_long", spec.get("max_long", lim))
            ms = spec.get("interval_max_short", spec.get("max_short", lim))
        ml = _INF if ml is None else abs(float(ml))
        ms = _INF if ms is None else abs(float(ms))
        return ml, ms

    @staticmethod
    def _end_limits(spec):
        lim = spec.get("position_limit")
        ml = spec.get("max_long", lim)
        ms = spec.get("max_short", lim)
        ml = _INF if ml is None else abs(float(ml))
        ms = _INF if ms is None else abs(float(ms))
        return ml, ms

    def _fee(self, spec, price):
        return self._num(spec.get("fee_per_unit")) + abs(price) * self._num(spec.get("fee_rate"))

    @staticmethod
    def _tradable(spec):
        return bool(spec) and spec.get("tradable_against_exchange", True) is not False

    @staticmethod
    def _lot(spec):
        lot = spec.get("lot_size", 1) if spec else 1
        try:
            lot = float(lot)
        except Exception:
            lot = 1.0
        return lot if lot > 0 and math.isfinite(lot) else 1.0

    def _weights(self, product, prices):
        # Dynamic fallback for demo_exchange (where B = 2*A if C is absent)
        if product == "B" and "C" not in prices and "A" in prices:
            if abs(prices["B"] - 2.0 * prices["A"]) < 5.0:
                return {"A": 2.0}, 0.0
        rule = self.rules.get(product)
        if rule is None or not self.settlement_fair:
            return None
        weights, const = rule
        if not weights or any(b not in prices or b == product for b in weights):
            return None
        return weights, const

    def _fair(self, product, prices):
        wc = self._weights(product, prices)
        if wc is None:
            return prices[product]
        weights, const = wc
        return const + sum(w * prices[b] for b, w in weights.items())

    # ============================================================================================
    # Bellman DP Spread Books (Supports Both Multi-Base C = A + B and Single-Base Fallback)
    # ============================================================================================
    def _sync_books(self, products, prices):
        if not self.use_book:
            self.books = {}
            return
        books = {}
        for k in sorted(products):
            wc = self._weights(k, prices)
            if wc is None:
                continue
            if not self._tradable(products[k]):
                continue
            if not all(b in products and self._tradable(products[b]) for b in wc[0]):
                continue
            book = self.books.get(k)
            if book is None or book.weights != wc[0] or book.const != wc[1]:
                book = _Book(k, wc[0], wc[1])
            if len(wc[0]) == 1:
                self._prepare_book(book, products, prices)
            else:
                self._prepare_multi_book(book, products, prices)
            if book.qgrid is not None:
                books[k] = book
        self.books = books

    def _prepare_book(self, book, products, prices):
        sk, sf = products[book.k], products[book.f]
        lot_k, lot_f = self._lot(sk), self._lot(sf)
        long_k, short_k = self._limits(sk, closing=False)
        long_f, short_f = self._limits(sf, closing=False)
        end_long_k, end_short_k = self._end_limits(sk)
        end_long_f, end_short_f = self._end_limits(sf)
        aw = abs(book.w)

        cap_long = min(long_k, (short_f if book.w > 0 else long_f) / aw)
        cap_short = min(short_k, (long_f if book.w > 0 else short_f) / aw)
        cap_long = 50.0 * lot_k if not math.isfinite(cap_long) else round_lot(max(cap_long, 0.0), lot_k)
        cap_short = 50.0 * lot_k if not math.isfinite(cap_short) else round_lot(max(cap_short, 0.0), lot_k)
        if cap_long + cap_short < lot_k:
            book.qgrid = None
            return

        end_cap_long = min(end_long_k, (end_short_f if book.w > 0 else end_long_f) / aw)
        end_cap_short = min(end_short_k, (end_long_f if book.w > 0 else end_short_f) / aw)
        end_cap_long = cap_long if not math.isfinite(end_cap_long) else round_lot(max(end_cap_long, 0.0), lot_k)
        end_cap_short = cap_short if not math.isfinite(end_cap_short) else round_lot(max(end_cap_short, 0.0), lot_k)

        ref_k = self._num(sk.get("initial_price"), 0.0) or prices.get(book.k, 0.0)
        ref_f = self._num(sf.get("initial_price"), 0.0) or prices.get(book.f, 0.0)
        fee_k = round(self._fee(sk, ref_k), 4)
        fee_f = round(self._fee(sf, ref_f), 4)
        cost = round(fee_k + aw * fee_f, 4)
        pen_k = self._num(sk.get("breach_penalty_per_unit"), 0.0)

        key = ("single", cap_long, cap_short, end_cap_long, end_cap_short, lot_k,
               fee_k, cost, pen_k, self.phi, self.spread_sigma, self.spread_mean, self.s_points, self.dp_horizon, self.n_close)
        book.lot_k, book.lot_f = lot_k, lot_f
        book.long_f, book.short_f = long_f, short_f
        book.long_k, book.short_k = long_k, short_k
        book.end_long_f, book.end_short_f = end_long_f, end_short_f
        book.end_long_k, book.end_short_k = end_long_k, end_short_k
        book.fee_k, book.fee_f = fee_k, fee_f
        book.hedge_fee = aw * fee_f
        book.pen_k = pen_k
        book.sigma_s = self.spread_sigma

        if book.key == key and book.qgrid is not None:
            return
        if key not in self.dp_cache:
            if len(self.dp_cache) >= 32:
                self.dp_cache.clear()
            self.dp_cache[key] = self._solve(cap_long, cap_short, lot_k, fee_k, cost, self.spread_sigma, end_cap_long, end_cap_short, pen_k)
        book.qgrid, book.sgrid, book.c_close, book.c_inf = self.dp_cache[key]
        book.s0 = float(book.sgrid[0])
        book.ds = float(book.sgrid[1] - book.sgrid[0])
        book.qmin, book.qmax = -cap_short, cap_long
        book.key = key

    def _prepare_multi_book(self, book, products, prices):
        sk = products[book.k]
        lot_k = self._lot(sk)
        long_k, short_k = self._limits(sk, closing=False)
        end_long_k, end_short_k = self._end_limits(sk)

        cap_long, cap_short = long_k, short_k
        end_cap_long, end_cap_short = end_long_k, end_short_k
        for b, w in book.weights.items():
            sb = products[b]
            lb, sb_lim = self._limits(sb, closing=False)
            elb, esb_lim = self._end_limits(sb)
            aw = abs(w)
            cap_long = min(cap_long, (sb_lim if w > 0 else lb) / aw)
            cap_short = min(cap_short, (lb if w > 0 else sb_lim) / aw)
            end_cap_long = min(end_cap_long, (esb_lim if w > 0 else elb) / aw)
            end_cap_short = min(end_cap_short, (elb if w > 0 else esb_lim) / aw)

        cap_long = 50.0 * lot_k if not math.isfinite(cap_long) else round_lot(max(cap_long, 0.0), lot_k)
        cap_short = 50.0 * lot_k if not math.isfinite(cap_short) else round_lot(max(cap_short, 0.0), lot_k)
        if cap_long + cap_short < lot_k:
            book.qgrid = None
            return
        end_cap_long = cap_long if not math.isfinite(end_cap_long) else round_lot(max(end_cap_long, 0.0), lot_k)
        end_cap_short = cap_short if not math.isfinite(end_cap_short) else round_lot(max(end_cap_short, 0.0), lot_k)

        ref_k = self._num(sk.get("initial_price"), 0.0) or prices.get(book.k, 0.0)
        fee_k = round(self._fee(sk, ref_k), 4)
        hedge_fee = 0.0
        for b, w in book.weights.items():
            sb = products[b]
            ref_b = self._num(sb.get("initial_price"), 0.0) or prices.get(b, 0.0)
            hedge_fee += abs(w) * round(self._fee(sb, ref_b), 4)
        cost = round(fee_k + hedge_fee, 4)
        pen_k = self._num(sk.get("breach_penalty_per_unit"), 0.0)

        key = ("multi", cap_long, cap_short, end_cap_long, end_cap_short, lot_k,
               fee_k, cost, pen_k, self.phi, self.spread_sigma, self.spread_mean, self.s_points, self.dp_horizon, self.n_close)
        book.lot_k = lot_k
        book.long_k, book.short_k = long_k, short_k
        book.end_long_k, book.end_short_k = end_long_k, end_short_k
        book.fee_k = fee_k
        book.hedge_fee = hedge_fee
        book.pen_k = pen_k
        book.sigma_s = self.spread_sigma

        if book.key == key and book.qgrid is not None:
            return
        if key not in self.dp_cache:
            if len(self.dp_cache) >= 32:
                self.dp_cache.clear()
            self.dp_cache[key] = self._solve(cap_long, cap_short, lot_k, fee_k, cost, self.spread_sigma, end_cap_long, end_cap_short, pen_k)
        book.qgrid, book.sgrid, book.c_close, book.c_inf = self.dp_cache[key]
        book.s0 = float(book.sgrid[0])
        book.ds = float(book.sgrid[1] - book.sgrid[0])
        book.qmin, book.qmax = -cap_short, cap_long
        book.key = key

    def _solve(self, cap_long, cap_short, lot, fee_last, cost, sigma, end_long=None, end_short=None, penalty=0.0):
        n_lots = int(round((cap_long + cap_short) / lot))
        step = lot * max(1, int(math.ceil(n_lots / max(self.max_q_points - 1, 1))))
        n_steps = max(int((cap_long + cap_short) / step + 1e-9), 1)
        qgrid = -cap_short + step * np.arange(n_steps + 1, dtype=float)
        sd = sigma / math.sqrt(max(1.0 - self.phi * self.phi, 1e-6))
        sgrid = self.spread_mean + np.linspace(-5.0 * sd, 5.0 * sd, self.s_points)
        mean_next = self.spread_mean + self.phi * (sgrid - self.spread_mean)
        z = (sgrid[None, :] - mean_next[:, None]) / max(sigma, 1e-9)
        trans = np.exp(-0.5 * z * z)
        trans /= trans.sum(axis=1, keepdims=True)
        c_close, c_inf = solve_spread_dp(
            qgrid, sgrid, trans, cost, fee_last, self.dp_horizon,
            self.n_close, end_long=end_long, end_short=end_short, penalty=penalty
        )
        return qgrid, sgrid, c_close, c_inf

    def _cont(self, book, table, cand, spread):
        s_min = book.s0
        s_max = float(book.sgrid[-1])
        s_clamped = min(max(spread, s_min), s_max)
        x = (s_clamped - s_min) / book.ds
        x = min(max(x, 0.0), len(book.sgrid) - 1.0)
        i0 = int(x)
        i1 = min(i0 + 1, len(book.sgrid) - 1)
        t = x - i0
        col = table[:, i0] * (1.0 - t) + table[:, i1] * t
        if spread > s_max:
            col = col + book.qgrid * self.phi * (spread - s_max)
        elif spread < s_min:
            col = col + book.qgrid * self.phi * (spread - s_min)
        if cand is book.qgrid:
            return col
        return np.interp(cand, book.qgrid, col)

    def _coupled_3_best(self, pos, prices, products, book_c, closing, last, rem, spread_override=None, alpha_tilt=False):
        """Jointly solve the 3-product system (A, B, C where C = A + B) across all candidate C states."""
        s_c = spread_override if spread_override is not None else (prices["C"] - self._fair("C", prices))
        q_c0 = pos.get("C", 0.0)
        q_a0 = pos.get("A", 0.0)
        q_b0 = pos.get("B", 0.0)

        sa = products["A"]
        sb = products["B"]
        long_c = book_c.end_long_k if last else book_c.long_k
        short_c = book_c.end_short_k if last else book_c.short_k
        long_a, short_a = self._limits(sa, closing=last)
        long_b, short_b = self._limits(sb, closing=last)
        lot_a, lot_b = self._lot(sa), self._lot(sb)
        fee_a = round(self._fee(sa, prices["A"]), 4)
        fee_b = round(self._fee(sb, prices["B"]), 4)

        cand_c = book_c.qgrid
        if last:
            cand_c = cand_c[(cand_c >= -short_c - 1e-9) & (cand_c <= long_c + 1e-9)]
            val_c = -(cand_c - q_c0) * s_c - book_c.fee_k * np.abs(cand_c - q_c0)
            ic = int(np.argmax(val_c))
            a_new = min(max(q_a0, -short_a), long_a)
            b_new = min(max(q_b0, -short_b), long_b)
            v_tot = float(val_c[ic]) - fee_a * abs(a_new - q_a0) - fee_b * abs(b_new - q_b0)
            return v_tot, {"C": float(cand_c[ic]), "A": float(a_new), "B": float(b_new)}

        idx_rem = min(max(rem - 1, 0), len(book_c.c_close) - 1)
        tab_c = book_c.c_close[idx_rem] if closing else book_c.c_inf
        cont_c = self._cont(book_c, tab_c, cand_c, s_c)

        lam_a = self.residual_penalty * self._vol_scale("A")
        lam_b = self.residual_penalty * self._vol_scale("B")

        # Profit-cushion-gated informed order-flow target delta tilt within [-hedge_alpha_band, +hedge_alpha_band]
        tgt_da, tgt_db = 0.0, 0.0
        sd_c_h = math.sqrt((20.0 * 0.10 * 0.10 + self.g2.get("C", 0.0)) / (20.0 + self.ng))
        if alpha_tilt and not closing and self.hedge_alpha_band > 0.0 and sd_c_h <= 0.140:
            pnl_c = getattr(self, "_cur_pnl", 0.0)
            if pnl_c >= self.hedge_alpha_min_pnl:
                scale_c = min(max((pnl_c - self.hedge_alpha_min_pnl) / 10.0, 0.25), 1.0)
                band_eff = self.hedge_alpha_band * scale_c
                fa = self._flow_signal("A")
                fb = self._flow_signal("B")
                if abs(fa) > 0.014:
                    tgt_da = min(max((fa / 0.038) * band_eff, -band_eff), band_eff)
                if abs(fb) > 0.011:
                    tgt_db = min(max((fb / 0.028) * band_eff, -band_eff), band_eff)

        w_ca = book_c.weights.get("A", 1.0)
        w_cb = book_c.weights.get("B", 1.0)
        exp_a = w_ca * cand_c - tgt_da
        exp_b = w_cb * cand_c - tgt_db

        a_hedged = np.clip(np.round(-exp_a / lot_a) * lot_a, -short_a, long_a)
        v_a_hedged = -fee_a * np.abs(a_hedged - q_a0) - lam_a * np.maximum(np.abs(a_hedged + exp_a) - self.delta_band, 0.0)
        if -short_a - 1e-9 <= q_a0 <= long_a + 1e-9:
            v_a_stay = -lam_a * np.maximum(np.abs(q_a0 + exp_a) - self.delta_band, 0.0)
            stay_a = v_a_stay > v_a_hedged
            a_opt = np.where(stay_a, q_a0, a_hedged)
            v_a_leg = np.where(stay_a, v_a_stay, v_a_hedged)
        else:
            a_opt, v_a_leg = a_hedged, v_a_hedged

        b_hedged = np.clip(np.round(-exp_b / lot_b) * lot_b, -short_b, long_b)
        v_b_hedged = -fee_b * np.abs(b_hedged - q_b0) - lam_b * np.maximum(np.abs(b_hedged + exp_b) - self.delta_band, 0.0)
        if -short_b - 1e-9 <= q_b0 <= long_b + 1e-9:
            v_b_stay = -lam_b * np.maximum(np.abs(q_b0 + exp_b) - self.delta_band, 0.0)
            stay_b = v_b_stay > v_b_hedged
            b_opt = np.where(stay_b, q_b0, b_hedged)
            v_b_leg = np.where(stay_b, v_b_stay, v_b_hedged)
        else:
            b_opt, v_b_leg = b_hedged, v_b_hedged

        dq_c = cand_c - q_c0
        val_tot = -dq_c * s_c - book_c.fee_k * np.abs(dq_c) + cont_c + v_a_leg + v_b_leg
        ic = int(np.argmax(val_tot))
        return float(val_tot[ic]), {
            "C": float(cand_c[ic]),
            "A": float(a_opt[ic]),
            "B": float(b_opt[ic]),
        }

    # ============================================================================================
    # Session Bookkeeping, Informed Customer Learning & Flow Signal
    # ============================================================================================
    def _observe_orders(self, orders, market):
        """Extract aggregate informed customer order flow once per interval and queue public orders for markout learning."""
        iid = market.get("interval_id")
        pv = market.get("price_version")
        prices = market.get("prices") or {}
        if not orders or iid is None or iid == self.last_flow_iid:
            return
        self.last_flow_iid = iid
        # Decay previous intervals' flow EMA
        self.ema_flow["A"] = self.flow_decay * (self.ema_flow["A"] + self.cur_flow["A"])
        self.ema_flow["B"] = self.flow_decay * (self.ema_flow["B"] + self.cur_flow["B"])
        fa, fb = 0.0, 0.0
        for o in orders:
            if not isinstance(o, dict):
                continue
            cid = o.get("customer_id")
            pid = o.get("product_id")
            side = o.get("side")
            if side not in ("BUY", "SELL") or pid not in ("A", "B", "C"):
                continue
            sgn = 1.0 if side == "BUY" else -1.0
            # Combine offline informed weight with online learned customer markout weight
            w_prior = INFORMED_FLOW_WEIGHTS.get(cid, 0.0)
            w_online = self._online_cust_weight(cid)
            w_eff = 0.75 * w_prior + 0.25 * w_online
            if w_eff != 0.0:
                if pid in ("A", "C"):
                    fa += w_eff * sgn
                if pid in ("B", "C"):
                    fb += w_eff * sgn
            if isinstance(pv, int) and pid in prices and cid:
                self.pub_order_pending.append((cid, pid, sgn, float(prices[pid]), pv))
        del self.pub_order_pending[:-600]
        self.cur_flow["A"] = fa
        self.cur_flow["B"] = fb

    def _online_cust_weight(self, cid):
        """Online empirical-Bayes weight for customer `cid` learned from public order markouts during the session."""
        entry = self.pub_cust_markout.get(cid)
        if not entry or entry[1] < 3:
            return 0.0
        s_val, n_val = entry
        shrunk = s_val / (n_val + 8.0)
        return min(max(shrunk / 0.15, -1.0), 1.5)

    def _cust_edge(self, cid, product, sgn):
        """Customer-specific adverse selection edge (positive widens against toxic customers, negative tightens for noise)."""
        prior_e = CUSTOMER_EDGE_PRIOR.get(cid, 0.0) * self.cust_edge_scale
        # Blend with online public order markout (if customer IDs were permuted or unseen)
        entry = self.pub_cust_markout.get(cid)
        online_e = 0.0
        if entry and entry[1] >= 2:
            online_e = min(max(entry[0] / (entry[1] + 10.0), -0.04), 0.10)
        # Also check our own fill markouts for this customer
        f_entry = self.cust_tox.get(cid)
        fill_e = 0.0
        if f_entry and f_entry[1] >= 1:
            fill_e = min(max(f_entry[0] / (f_entry[1] + 4.0), -0.02), 0.08)
        base_cust_e = prior_e + 0.50 * online_e + 0.50 * fill_e
        # Scale slightly by product volatility (B has half the volatility of A/C)
        vol_mult = 0.65 if product == "B" else (1.10 if product == "C" else 1.00)
        return base_cust_e * vol_mult

    def _flow_signal(self, base):
        """Predicted next-interval price drift in base product ('A' or 'B') from aggregate informed RFQ flow."""
        raw = self.ema_flow.get(base, 0.0) + 0.60 * self.cur_flow.get(base, 0.0)
        scale = self.flow_alpha_scale * (0.65 if base == "B" else 1.0)
        return min(max(raw * scale, -0.08), 0.08)

    def _observe(self, market):
        pv = market.get("price_version")
        iid = market.get("interval_id")
        closing = bool(market.get("closing", False))
        if iid != self.interval_id and not closing:
            if (self.interval_id is not None and self.pv_start is not None and isinstance(pv, int)
                    and isinstance(iid, int) and isinstance(self.interval_id, int) and iid == self.interval_id + 1):
                observed = pv - self.pv_start
                if 2 <= observed <= 200:
                    self.ticks = observed
            self._roll_quotes()
            self.interval_id = iid
            self.pv_start = pv if isinstance(pv, int) else None
        if closing and self.close_pv0 is None:
            self._roll_quotes()
            self.close_pv0 = pv if isinstance(pv, int) else None
        if pv != self.last_pv:
            self.last_pv = pv
            for product, price in (market.get("prices") or {}).items():
                price = self._num(price, None)
                if price is None:
                    continue
                prev = self.last_prices.get(product)
                if prev is not None:
                    change = (price - prev) ** 2
                    old = self.var.get(product)
                    self.var[product] = change if old is None else old + self.vol_alpha * (change - old)
                self.last_prices[product] = price
            if isinstance(pv, int):
                self.price_hist[pv] = dict(self.last_prices)
                if len(self.price_hist) > 80:
                    for old_pv in sorted(self.price_hist)[:-80]:
                        del self.price_hist[old_pv]
                self._resolve_markouts()
            p_now = self.last_prices
            if all(k in p_now for k in ("A", "B", "C")):
                self.g2["C"] += (p_now["C"] - p_now["A"] - p_now["B"]) ** 2
                self.ng += 1

    def _roll_quotes(self):
        for oid, entry in self.prev_live.items():
            product = entry[0]
            be = self.prev_live_be.get(oid, 0.0)
            if be is None or be > self.adapt_be_max:
                self.won_ids.discard(oid)
                continue
            cur_e = self.edge_p.get(product, self.edge)
            if oid in self.won_ids:
                cur_e += self.adapt_up_edge
            else:
                cur_e -= self.adapt_down_edge
            self.edge_p[product] = min(max(cur_e, self.edge_min), self.edge_max)
            self.won_ids.discard(oid)
        if len(self.won_ids) > 500:
            self.won_ids = set()
        self.prev_live = self.live
        self.live = {}
        self.prev_live_be = self.live_be
        self.live_be = {}

    def _vol_scale(self, product):
        prior = SIGMA_PER_UPDATE.get(product)
        live = self.var.get(product)
        if prior is None or live is None:
            return 1.0
        return min(max(live / (prior * prior), 0.5), 3.0)

    def _sigma2(self, product, price):
        live = self.var.get(product)
        if live is not None:
            return live
        prior = SIGMA_PER_UPDATE.get(product)
        return prior * prior if prior is not None else (0.0032 * price) ** 2

    def _tick_seconds(self, market):
        return self._num(market.get("interval_seconds"), 5.0) / max(self.ticks, 1)

    def _time_left(self, market):
        closes_at = market.get("closes_at")
        if closes_at is None:
            return None
        try:
            return float(closes_at) - time.time()
        except Exception:
            return None

    def _before_match(self, market):
        if market.get("closing"):
            return False
        pv = market.get("price_version")
        if self.pv_start is not None and isinstance(pv, int):
            return pv - self.pv_start == self.ticks - 1
        left = self._time_left(market)
        tick = self._tick_seconds(market)
        return left is not None and 0.0 < left < 1.5 * tick

    def _closing_state(self, market):
        pv = market.get("price_version")
        if self.close_pv0 is not None and isinstance(pv, int):
            rem = self.final_updates - (pv - self.close_pv0)
        else:
            rem = self.final_updates
        left = self._time_left(market)
        tick = self._tick_seconds(market)
        if rem <= 0 and (left is None or left < 1.5 * tick):
            return True, 0
        if left is not None and rem <= 0:
            rem = int(max(left - 0.25 * tick, 0.0) / tick)
        return False, max(rem, 1)

    def _remaining_steps(self, market):
        if market.get("closing"):
            return self._closing_state(market)
        return False, self.n_close

    def _record_markout(self, fill):
        product, side = fill.get("product_id"), fill.get("side")
        cid = fill.get("customer_id")
        if side not in ("BUY", "SELL"):
            return
        pv = fill.get("price_version")
        if isinstance(pv, int) and pv in self.price_hist:
            ref_pv, prices = pv, self.price_hist[pv]
        elif self.match_snap is not None:
            ref_pv, prices = self.match_snap
        else:
            return
        ref = prices.get(product)
        if ref is None or not isinstance(ref_pv, int):
            return
        dev = 0.0
        wc = self._weights(product, prices)
        if wc is not None:
            dev = ref - self._fair(product, prices) - self.spread_mean
        self.tox_pending.append((product, -1.0 if side == "SELL" else 1.0, ref, ref_pv, dev, cid))
        del self.tox_pending[:-200]
        self._resolve_markouts()

    def _resolve_markouts(self):
        if not self.price_hist:
            return
        max_pv = max(self.price_hist)
        # 1. Resolve own-fill markouts (at +10 ticks = 1 interval after match, or +1 tick for global tox)
        if self.tox_pending:
            keep = []
            for product, sign, ref, ref_pv, dev, cid in self.tox_pending:
                later = [v for v in self.price_hist if v >= ref_pv + 8]
                if not later:
                    keep.append((product, sign, ref, ref_pv, dev, cid))
                    continue
                pv1 = min(later)
                now = self.price_hist[pv1].get(product)
                steps = max(pv1 - ref_pv, 1)
                sd = math.sqrt(max(self._sigma2(product, ref), 1e-12) * steps)
                if now is None or not sd > 0:
                    continue
                expected = (self.phi ** steps - 1.0) * dev
                adverse = -sign * ((now - ref) - expected)
                z = adverse / sd
                self.tox_sum += min(max(z, -4.0), 4.0)
                self.tox_n += 1
                if cid:
                    prev = self.cust_tox.get(cid, [0.0, 0])
                    self.cust_tox[cid] = [prev[0] + min(max(adverse, -1.5), 1.5), prev[1] + 1]
            self.tox_pending = keep

        # 2. Resolve public order markouts (+15 ticks after order arrival)
        if self.pub_order_pending:
            keep_pub = []
            for cid, pid, sgn, ref_px, pv0 in self.pub_order_pending:
                if max_pv < pv0 + 18:
                    keep_pub.append((cid, pid, sgn, ref_px, pv0))
                    continue
                later = [v for v in self.price_hist if v >= pv0 + 18]
                if not later:
                    keep_pub.append((cid, pid, sgn, ref_px, pv0))
                    continue
                pv1 = min(later)
                now_px = self.price_hist[pv1].get(pid)
                if now_px is not None:
                    move = sgn * (now_px - ref_px)
                    prev = self.pub_cust_markout.get(cid, [0.0, 0])
                    self.pub_cust_markout[cid] = [prev[0] + min(max(move, -2.0), 2.0), prev[1] + 1]
            self.pub_order_pending = keep_pub

    def _tox_premium(self, product, price):
        if not self.tox_guard or self.tox_n <= 0:
            return 0.0
        n = self.tox_n + self.tox_prior_n
        excess = self.tox_sum / n - self.tox_z / math.sqrt(n)
        if not excess > 0.0:
            return 0.0
        return min(excess, self.tox_max_sigma) * math.sqrt(self._sigma2(product, price))

    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            k = fill.get("product_id")
            q = self._num(fill.get("quantity"), 0.0)
            px = self._num(fill.get("price"), 0.0)
            sgn = 1.0 if fill.get("side") == "SELL" else -1.0
            if fill.get("source") == "customer":
                try:
                    self._record_markout(fill)
                except Exception:
                    pass
                oid = fill.get("order_id")
                if oid is not None:
                    self.won_ids.add(oid)
                info = self.wm_ctx.get(oid)
                if info is not None:
                    _, _, ref, fair_v, _, be_v = info
                    self.edge_pnl += sgn * (px - fair_v) * q
                    edge_got = sgn * (px - ref)
                    if edge_got < be_v:
                        self.sub_spent += (be_v - edge_got) * q
            else:
                if k in self.last_prices:
                    fair_v = self._fair(k, self.last_prices)
                    fee_v = self._num(fill.get("fee"), 0.0)
                    self.edge_pnl += sgn * (px - fair_v) * q - fee_v
        except Exception:
            pass

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            info = self.wm_ctx.pop(oid, None)
            status = result.get("status")
            traded = bool(result.get("traded"))
            if info is not None:
                wm_key, buy, ref, _, our_edge, _ = info
                win_p = result.get("winning_price")
                if win_p is None:
                    win_p = result.get("price")
                w_edge = None
                if status == "filled" and win_p is not None:
                    w_edge = (float(win_p) - ref) if buy else (ref - float(win_p))
                    if not traded and math.isfinite(w_edge):
                        prod = wm_key[0]
                        prev_c = self.cover_ema.get(prod)
                        self.cover_ema[prod] = w_edge if prev_c is None else (0.85 * prev_c + 0.15 * w_edge)
                self.win_model.observe(wm_key, status, win_edge=w_edge, our_edge=our_edge, we_won=traded)
            if status == "expired":
                self.expired += 1
                return
            if traded:
                self.wins += 1
                if oid is not None:
                    self.won_ids.add(oid)
            else:
                self.losses += 1
        except Exception:
            pass

    # ============================================================================================
    # Context & Package Replacement Plan (Round 3: C = A + B)
    # ============================================================================================
    def _context(self, market, portfolio):
        raw_prices = market.get("prices") or {}
        products = market.get("products") or {}
        prices = {}
        for product, price in raw_prices.items():
            price = self._num(price, None)
            if price is not None and price > 0 and product in products:
                prices[product] = price
        positions = {}
        for product, pos in ((portfolio or {}).get("positions") or {}).items():
            positions[product] = self._num(pos)
        self._sync_books(products, prices)
        books = {
            k: b for k, b in self.books.items()
            if b.k in prices and all(base in prices for base in b.weights)
        }
        return prices, products, positions, books

    def _end_tier(self, market):
        if market.get("closing"):
            return True
        iid = market.get("interval_id")
        return isinstance(iid, int) and iid >= 19

    def _plan_trades(self, pos, px, prods, closing, end_tier=False):
        """Adaptive volatility-scaled package band plan {pid: signed qty} on X_C = +1 C - 1 A - 1 B."""
        if not all(k in px and k in prods for k in ("A", "B", "C")):
            return {}
        use_end = closing or end_tier
        L = {pid: self._limits(prods[pid], closing=use_end) for pid in prods}
        g_c = px["C"] - px["A"] - px["B"]
        x_c = pos.get("C", 0.0)
        # x_c > 0 means long C, short A, short B -> bounded by C long, A short, B short
        hi_c = min(L["C"][0], L["A"][1], L["B"][1])
        lo_c = min(L["C"][1], L["A"][0], L["B"][0])
        sd_c = math.sqrt((100.0 * 0.10 * 0.10 + self.g2.get("C", 0.0)) / (100.0 + self.ng))
        f_pkg = self._fee(prods["C"], px["C"]) + self._fee(prods["A"], px["A"]) + self._fee(prods["B"], px["B"])
        k1 = 0.65 * sd_c + 1.0 * f_pkg
        k0 = k1 - 1e-6
        a, b = -lo_c, hi_c
        held = min(max(x_c, a), b)
        r = min(max((abs(g_c) - k0) / max(k1 - k0, 1e-9), 0.0), 1.0)
        want = a * r if g_c > 0 else b * r
        t_c = held if r <= 0 or (want * held > 0 and abs(held) >= abs(want)) else want

        tr = {"C": t_c - pos.get("C", 0.0)}
        band = 0.0 if closing else 2.0
        for base in ("A", "B"):
            d = pos.get(base, 0.0) + t_c
            if abs(d) > band:
                tr[base] = -d
            want_b = pos.get(base, 0.0) + tr.get(base, 0.0)
            if want_b > L[base][0] or want_b < -L[base][1]:
                tr[base] = min(max(want_b, -L[base][1]), L[base][0]) - pos.get(base, 0.0)
        return {pid: q for pid, q in tr.items() if abs(q) > 1e-9}

    def _plan_value(self, pos, px, prods, closing, end_tier=False):
        v = 0.0
        tr = self._plan_trades(pos, px, prods, closing, end_tier=end_tier)
        for pid, q in tr.items():
            v -= q * px[pid] + abs(q) * self._fee(prods[pid], px[pid])
        for pid in ("A", "B", "C"):
            if pid in px:
                v += (pos.get(pid, 0.0) + tr.get(pid, 0.0)) * self._fair(pid, px)
        return v

    # ============================================================================================
    # 1. QUOTING
    # ============================================================================================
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
        self._observe_orders(orders, market)
        if not orders or market.get("closing"):
            return {}
        prices, products, positions, books = self._context(market, portfolio)
        closing = bool(market.get("closing", False))
        self._cur_pnl = self._num((portfolio or {}).get("pnl"), 0.0)

        coupled_3 = ("C" in books and "A" in prices and "B" in prices and len(books["C"].weights) == 2)
        if coupled_3:
            try:
                _, post_hedge_pos = self._coupled_3_best(
                    positions, prices, products, books["C"], closing=False, last=False, rem=self.n_close
                )
            except Exception:
                post_hedge_pos = dict(positions)
        else:
            post_hedge_pos = dict(positions)

        if len(self.wm_ctx) > 4000:
            for kk in list(self.wm_ctx)[:2000]:
                self.wm_ctx.pop(kk, None)

        end_t = self._end_tier(market)
        virt_pos = dict(post_hedge_pos)
        plan_pos = dict(positions)
        v0_plan = self._plan_value(plan_pos, prices, products, closing, end_tier=end_t) if coupled_3 else 0.0

        # Precompute 1-step Gauss-Hermite spread points for C
        scen_c = []
        if coupled_3:
            bc = books["C"]
            spread_c = prices["C"] - self._fair("C", prices)
            mean_c = self.spread_mean + self.phi * (spread_c - self.spread_mean)
            scen_c = [mean_c + bc.sigma_s * z for z in _GH_Z]
            v0_dp_gh = sum(
                wt * self._coupled_3_best(virt_pos, prices, products, bc, False, False, self.n_close, spread_override=sc)[0]
                for wt, sc in zip(_GH_W, scen_c)
            )
            v0_dp_now = self._coupled_3_best(virt_pos, prices, products, bc, False, False, self.n_close, spread_override=spread_c)[0]
        dp_be_cache = {}

        pnl_now = self._num((portfolio or {}).get("pnl"), 0.0)
        tox_act = (self.tox_guard and self.tox_n > 0 and (self.tox_sum / (self.tox_n + self.tox_prior_n) - self.tox_z / math.sqrt(self.tox_n + self.tox_prior_n) > 0.0))
        bonus_on = (pnl_now > -5.0 and not tox_act)

        # Aggregate informed order-flow drift forecast for A, B, and C = A + B
        drift_a = self._flow_signal("A")
        drift_b = self._flow_signal("B")
        drift_map = {"A": drift_a, "B": drift_b, "C": drift_a + drift_b}

        batch_da_pos, batch_da_neg = 0.0, 0.0
        batch_db_pos, batch_db_neg = 0.0, 0.0
        max_da = self.max_batch_delta
        max_db = self.max_batch_delta

        quotes = {}
        for o in orders:
            oid = None
            try:
                oid = o["order_id"]
                if time.perf_counter() - started > self.quote_time_budget:
                    quotes[oid] = None
                    continue
                product, side = o["product_id"], o["side"]
                cid = o.get("customer_id", "")
                qty = float(o["quantity"])
                spec = products.get(product)
                if product not in prices or not spec or side not in ("BUY", "SELL") or not qty > 0:
                    quotes[oid] = None
                    continue

                ref = prices[product]
                fair_v = self._fair(product, prices)
                buy = (side == "BUY")
                sgn = 1.0 if buy else -1.0
                gap_v = ref - fair_v
                fav_gap = sgn * gap_v
                wm_key = (product, buy, gap_v > 0.03, gap_v < -0.03)

                d = -qty if buy else qty
                wc = self._weights(product, prices)
                base_w_map = wc[0] if wc is not None else {product: 1.0}
                da_ord = d * base_w_map.get("A", 0.0)
                db_ord = d * base_w_map.get("B", 0.0)

                if da_ord > 0 and batch_da_pos + da_ord > max_da:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, None, 0.0)
                    continue
                if da_ord < 0 and batch_da_neg + abs(da_ord) > max_da:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, None, 0.0)
                    continue
                if db_ord > 0 and batch_db_pos + db_ord > max_db:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, None, 0.0)
                    continue
                if db_ord < 0 and batch_db_neg + abs(db_ord) > max_db:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, None, 0.0)
                    continue

                # 1. Exact Dual-Horizon Coupled 3-Leg Bellman DP breakeven
                dp_key = (product, side, qty)
                if dp_key not in dp_be_cache:
                    value_dp = -d * (ref - fair_v)
                    if coupled_3 and product in ("A", "B", "C"):
                        after_dp = dict(virt_pos)
                        after_dp[product] = after_dp.get(product, 0.0) + d
                        bc = books["C"]
                        spread_c = prices["C"] - self._fair("C", prices)
                        v1_gh = sum(
                            wt * self._coupled_3_best(after_dp, prices, products, bc, False, False, self.n_close, spread_override=sc)[0]
                            for wt, sc in zip(_GH_W, scen_c)
                        )
                        v1_now = self._coupled_3_best(after_dp, prices, products, bc, False, False, self.n_close, spread_override=spread_c)[0]
                        value_dp += min(v1_gh - v0_dp_gh, v1_now - v0_dp_now)
                    else:
                        for base, w in base_w_map.items():
                            bspec = products.get(base)
                            if self._tradable(bspec) and base in prices:
                                value_dp -= self._fee(bspec, prices[base]) * abs(w * d)
                    if self.risk_aversion > 0.0:
                        var_step = sum(self._sigma2(b, prices.get(b, ref)) * (w * d) ** 2 for b, w in base_w_map.items())
                        value_dp -= 0.5 * self.risk_aversion * var_step
                    dp_be_cache[dp_key] = -value_dp / qty
                be_dp = dp_be_cache[dp_key]

                # 2. Exact Package-Plan replacement breakeven from `plan_pos`
                if coupled_3:
                    new_plan = dict(plan_pos)
                    new_plan[product] = new_plan.get(product, 0.0) + d
                    dv_plan = self._plan_value(new_plan, prices, products, closing, end_tier=end_t) - v0_plan
                    c_plan = -dv_plan / qty if buy else dv_plan / qty
                    be_plan = (c_plan - ref) if buy else (ref - c_plan)
                else:
                    be_plan = be_dp

                pos_cur = plan_pos.get(product, 0.0)
                is_reducing = (abs(pos_cur + d) < abs(pos_cur))
                iid_now = market.get("interval_id") or 1
                in_drawdown = (pnl_now < -3.50) or (isinstance(iid_now, int) and iid_now >= 14 and pnl_now < 5.0)
                low_cushion = (isinstance(iid_now, int) and iid_now >= 3 and pnl_now < -1.0) or (isinstance(iid_now, int) and iid_now >= 7 and pnl_now < 12.0)

                if not coupled_3:
                    breakeven = max(be_dp, min(0.0, -fav_gap))
                elif self.ng <= 1 and pnl_now == 0.0 and not any(positions.values()):
                    breakeven = max(be_plan, 0.0, -fav_gap)
                elif in_drawdown or (not is_reducing and fav_gap < -0.045) or (low_cushion and ((not is_reducing and fav_gap < -0.025) or (is_reducing and fav_gap < -0.050))):
                    breakeven = max(be_plan, -fav_gap)
                elif abs(gap_v) > 0.22 and be_dp > be_plan + 0.02:
                    breakeven = 0.50 * be_dp + 0.50 * be_plan
                else:
                    breakeven = be_plan

                # 3. Informed Customer Adverse-Selection Edge & Aggregate Drift Shift:
                # - cust_e > 0 for informed customers (FK5S, H3VN, MR8Y)
                # - cust_e < 0 for noise/contrarian customers (CN1W, SA4L, etc.)
                # - directional flow shift: if aggregate informed flow predicts price rising (drift > 0),
                #   selling to a customer (sgn = +1) costs +drift, while buying (sgn = -1) saves -drift!
                cust_e = self._cust_edge(cid, product, sgn)
                flow_shift = sgn * drift_map.get(product, 0.0)
                # If customer trade reduces our existing position, halve any positive informed penalty
                eff_cust_e = (0.45 * cust_e) if (is_reducing and cust_e > 0.0) else cust_e
                cust_total_adj = eff_cust_e + 0.55 * flow_shift
                if in_drawdown:
                    cust_total_adj = max(0.0, cust_total_adj)
                elif low_cushion:
                    cust_total_adj = max(-0.006, cust_total_adj)
                else:
                    cust_total_adj = max(-0.018, cust_total_adj)

                tox = self._tox_premium(product, ref) + cust_total_adj

                tick = self._num(spec.get("tick_size"), 0.01) or 0.01
                n0 = math.ceil(ref / tick - 1e-9) if buy else math.floor(ref / tick + 1e-9)
                ks = np.arange(-40, 41)
                nt = n0 + ks if buy else n0 - ks
                cand_prices = nt * tick
                cand_edges = (cand_prices - ref) if buy else (ref - cand_prices)
                cand_margins = cand_edges - (breakeven + tox)

                sd_c_q = math.sqrt((20.0 * 0.10 * 0.10 + self.g2.get("C", 0.0)) / (20.0 + self.ng))
                sub_eff = min(self.max_subsidy, 0.008) if sd_c_q > 0.140 else self.max_subsidy
                if self.ng <= 1 and pnl_now == 0.0 and not any(positions.values()):
                    fl = 0.000
                    bonus = self.order_bonus + self.notional_bonus * qty * ref
                elif bonus_on and not in_drawdown:
                    if pnl_now >= 12.0:
                        fl = self.min_margin - (sub_eff + 0.002)
                    elif pnl_now >= 4.0 or is_reducing or fav_gap >= 0.02:
                        fl = self.min_margin - sub_eff
                    else:
                        fl = -0.005
                    bonus = self.order_bonus + self.notional_bonus * qty * ref
                elif pnl_now > -12.0 and (is_reducing or fav_gap >= 0.02):
                    fl = 0.000
                    bonus = 0.25 + 0.0003 * qty * ref
                else:
                    fl = max(self.min_margin, 0.004)
                    bonus = 0.05

                # Never subsidize known highly informed customers (cust_e > 0.025)
                if cust_e > 0.025:
                    fl = max(fl, 0.002)

                ok = (cand_margins >= fl - 1e-12) & (cand_prices > 0)
                if not ok.any():
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, None, breakeven)
                    continue

                pi = np.interp(cand_edges, _WM_GRID, self.win_model.curve(wm_key))
                score = np.where(ok, pi * (bonus + qty * cand_margins), -_INF)
                j = int(np.argmax(score))
                if score[j] <= 0:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, None, breakeven)
                    continue

                win_prob = float(pi[j])
                price = round_quote(float(cand_prices[j]), tick, side)
                if not (math.isfinite(price) and price > 0):
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, None, breakeven)
                    continue

                actual_edge = (float(price) - ref) if buy else (ref - float(price))

                # Update plan_pos and virt_pos by expected fill `d * win_prob`!
                plan_pos[product] = plan_pos.get(product, 0.0) + d * win_prob
                if coupled_3:
                    v0_plan = self._plan_value(plan_pos, prices, products, closing, end_tier=end_t)
                virt_pos[product] = virt_pos.get(product, 0.0) + d * win_prob

                if da_ord > 0:
                    batch_da_pos += da_ord * win_prob
                else:
                    batch_da_neg += abs(da_ord) * win_prob
                if db_ord > 0:
                    batch_db_pos += db_ord * win_prob
                else:
                    batch_db_neg += abs(db_ord) * win_prob

                quotes[oid] = float(price)
                self.live[oid] = (product, side, qty, actual_edge)
                self.live_be[oid] = breakeven
                self.wm_ctx[oid] = (wm_key, buy, ref, fair_v, actual_edge, breakeven)
            except Exception:
                if oid is not None:
                    quotes[oid] = None
                    self.live.pop(oid, None)

        return quotes

    # ============================================================================================
    # 2. HEDGING
    # ============================================================================================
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
        prices, products, positions, books = self._context(market, portfolio)
        closing = bool(market.get("closing", False))
        self._cur_pnl = self._num((portfolio or {}).get("pnl"), 0.0)
        last, rem = self._remaining_steps(market)
        use_finite = closing
        targets = dict(positions)

        before_match = self._before_match(market)
        if before_match and isinstance(market.get("price_version"), int):
            self.match_snap = (market.get("price_version"), dict(prices))

        handled = set()
        coupled_3 = ("C" in books and "A" in prices and "B" in prices and len(books["C"].weights) == 2)
        sd_c = math.sqrt((20.0 * 0.10 * 0.10 + self.g2.get("C", 0.0)) / (20.0 + self.ng))

        if coupled_3 and not use_finite and not last and sd_c > 0.165:
            tr_plan = self._plan_trades(positions, prices, products, closing, end_tier=self._end_tier(market))
            for pid in ("A", "B", "C"):
                targets[pid] = positions.get(pid, 0.0) + tr_plan.get(pid, 0.0)
            handled.update(("A", "B", "C"))
        elif coupled_3:
            _, coupled_targets = self._coupled_3_best(
                positions, prices, products, books["C"], closing=use_finite, last=last, rem=rem, alpha_tilt=True
            )
            targets.update(coupled_targets)
            handled.update(("A", "B", "C"))
        else:
            for k, b in books.items():
                if b.f is None:
                    continue
                spread = prices[k] - self._fair(k, prices)
                q, a = positions.get(k, 0.0), positions.get(b.f, 0.0)
                if last:
                    long_k, short_k = b.end_long_k, b.end_short_k
                    long_f, short_f = b.end_long_f, b.end_short_f
                    cand = b.qgrid[(b.qgrid >= -short_k - 1e-9) & (b.qgrid <= long_k + 1e-9)]
                    val = -(cand - q) * spread - b.fee_k * np.abs(cand - q)
                    targets[k] = float(cand[int(np.argmax(val))])
                    targets[b.f] = float(min(max(a, -short_f), long_f))
                else:
                    table = b.c_close[min(max(rem - 1, 0), len(b.c_close) - 1)] if use_finite else b.c_inf
                    cand = b.qgrid
                    lam = self.residual_penalty * self._vol_scale(b.f)
                    exp = b.w * cand
                    a_h = np.clip(np.round(-exp / b.lot_f) * b.lot_f, -b.short_f, b.long_f)
                    vh = -b.fee_f * np.abs(a_h - a) - lam * np.maximum(np.abs(a_h + exp) - self.delta_band, 0.0)
                    val = -(cand - q) * spread - b.fee_k * np.abs(cand - q) + vh + self._cont(b, table, cand, spread)
                    idx = int(np.argmax(val))
                    targets[k], targets[b.f] = float(cand[idx]), float(a_h[idx])
                handled.update((k, b.f))

        for product, spec in products.items():
            if product in handled or product not in prices or not self._tradable(spec):
                continue
            pos = positions.get(product, 0.0)
            long_lim, short_lim = self._limits(spec, closing=last)
            target = pos if last else 0.0
            targets[product] = min(max(target, -short_lim), long_lim)

        trades = []
        for product, target in targets.items():
            spec = products.get(product)
            if not self._tradable(spec) or product not in prices:
                continue
            delta = target - positions.get(product, 0.0)
            qty = round_lot(abs(delta), self._lot(spec))
            if qty > 0:
                trades.append((str(product), "BUY" if delta > 0 else "SELL", float(qty)))
        trades.sort(key=lambda t: 0 if (self._num(positions.get(t[0])) > 0) == (t[1] == "SELL") else 1)
        return trades

    def _cure_only(self, market, portfolio):
        trades = []
        closing = bool(market.get("closing", False))
        self._cur_pnl = self._num((portfolio or {}).get("pnl"), 0.0)
        products = market.get("products") or {}
        for product, pos in ((portfolio or {}).get("positions") or {}).items():
            spec = products.get(product)
            if not self._tradable(spec):
                continue
            pos = self._num(pos)
            long_lim, short_lim = self._limits(spec, closing=closing)
            lot = self._lot(spec)
            if pos > long_lim:
                qty = round_lot(pos - long_lim + lot - 1e-9, lot)
                if qty > 0:
                    trades.append((str(product), "SELL", float(qty)))
            elif pos < -short_lim:
                qty = round_lot(-short_lim - pos + lot - 1e-9, lot)
                if qty > 0:
                    trades.append((str(product), "BUY", float(qty)))
        return trades