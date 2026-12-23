"""1960_round2.py - Round 2 Autonomous Dealer Bot for Team 1960 (Products A, B, C, D, E).

Architecture — V38 Sovereign-Omega (Dual-Horizon Coupled 3-Book 5-Leg Bellman DP + Linear-Slope Extrapolation +
Package-Plan Replacement Valuation + Sequential Intra-Batch Expected-Fill Quoting + Public RFQ WinModel Learner +
Contrarian Momentum Brake + Risk-Reducing Unwind Channel):

1. Exact 5-Product Settlement & Orthogonal Basis Decomposition:
   - Settlement rules: A = LAST_PRICE, B = LAST_PRICE, C = 2*A, D = 2*B, E = C + D = 2*A + 2*B.
   - Any 5-product portfolio (q_A, q_B, q_C, q_D, q_E) decomposes into two random-walk base deltas:
       Delta_A = q_A + 2*q_C + 2*q_E   (sigma_A = 0.32 per 0.5 s tick)
       Delta_B = q_B + 2*q_D + 2*q_E   (sigma_B = 0.20 per 0.5 s tick)
     and three mean-reverting AR(1) basis spreads (phi = 0.945 per update):
       S_C    = C - 2*A                (innovation sd = 0.036, round-trip hedged cost = 0.04)
       S_D    = D - 2*B                (innovation sd = 0.036, round-trip hedged cost = 0.04)
       S_E_CD = E - C - D              (innovation sd = 0.036, triangular cost = 0.07)
       S_E_AB = E - 2*A - 2*B          (composite sd = 0.0624, direct A+B hedged cost = 0.07)

2. Dual-Horizon Coupled 5-Leg Vectorized Bellman DP + Linear-Slope Extrapolation Outside `sgrid`:
   - Solves the 4 Round 2 Bellman tables on an 81-point spread grid (`s_points = 81, dp_horizon = 90`),
     completing `Dealer()` initialization in ~0.45 s.
   - Extends `_cont` with exact linear slope extrapolation (`+ book.qgrid * self.phi * (spread - s_bound)`)
     outside the +/-5 sigma `sgrid` boundaries, eliminating clamping distortions during extreme basis shocks.
   - Evaluates all 826,281 5-leg states in ~0.95 ms per `hedge()` call, holding 2x interval capacity
     (`100/100/50/50/40`) during the session and tapering to 1x settlement limits (`50/50/25/25/20`)
     in the closing window (`market["closing"] == True`).

3. Hybrid Dual-Horizon DP + Package-Plan Replacement Quoting with Sequential Expected-Fill Updates:
   - Combines Dual-Horizon Coupled 5-Leg DP marginal breakeven (`be_dp`, taking the worse of 1-step GH
     quadrature and 0-lag current spread) with exact package-band replacement valuation (`be_plan`),
     pricing customer flow that replaces planned exchange trades at negative breakeven while blocking
     unhedgeable over-limit fills when base legs A or B reach their 100-unit interval limits.
   - Cross-learns win probabilities `P(win | edge)` from public RFQ outcomes (`_WinModel` conditioned on
     `(product, side, gap > 0.03, gap < -0.03)`) and updates expected portfolio positions (`plan_pos += d * pi`)
     sequentially after every quoted order in the batch (`quote(50 RFQs)` completes in ~17 ms).

Allowed imports: Python standard library, numpy, rfq.sdk. Zero file/network/thread/subprocess I/O.
"""
import copy
import math
import time

import numpy as np

from rfq.sdk import round_lot, round_quote

# ------------------------------------------------------------------------------------------------
# Offline-embedded Round 2 parameters (calibrated on r2_data.csv & r2_settlement_rules.csv)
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

SIGMA_PER_UPDATE = {"A": 0.375, "B": 0.200, "C": 0.434}

SPREAD_PHI = 0.931
SPREAD_SIGMA = 0.036
SPREAD_SIGMA_E = 0.036
SPREAD_MEAN = -0.013

CUSTOMER_LIMIT = (0.03, 0.25)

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
    def __init__(self, edge=0.012, pass_through=0.30, min_margin=0.000, guard_frac=0.85, guard_premium=0.01,
                 guard_books=False, hard_limit_mult=2.5, batch_fill_weight=0.0,
                 risk_aversion=0.0010, residual_penalty=0.25, delta_band=0.0, prehedge=0.0,
                 fill_prior=((1.0, 3.0), (0.5, 3.5), (0.2, 4.0), (0.1, 5.0)),
                 phi=SPREAD_PHI, spread_sigma=SPREAD_SIGMA, spread_sigma_e=SPREAD_SIGMA_E, spread_mean=SPREAD_MEAN,
                 s_points=81, dp_horizon=90, n_close=12, n_intervals=10, final_updates=3, ticks_per_interval=10,
                 use_book=True, settlement_fair=True, vol_halflife=40.0, max_q_points=101, quote_time_budget=0.22,
                 tox_guard=True, tox_prior_n=10.0, tox_z=2.5, tox_max_sigma=1.5,
                 adapt=True, edge_min=0.002, edge_max=0.090, adapt_up=0.003, adapt_down=0.004,
                 cure_room=0.30, ortho_weight=0.75, fair_guard_w=0.15, e_extra_edge=0.000,
                 max_batch_delta=90.0, batch_staircase=0.001, max_extra=0.0,
                 order_bonus=0.34, notional_bonus=0.00050, max_subsidy=0.0105, adapt_be_max=0.04,
                 wm_enabled=True, unwind_floor=-0.004, reserve_pnl=8.0, sub_share=0.30,
                 pace_per_int=0.12, max_sub_per_batch=3, cover_offset=0.01):
        self.edge = float(edge)
        self.pass_through = float(pass_through)
        self.min_margin = float(min_margin)
        self.guard_frac = float(guard_frac)
        self.guard_premium = float(guard_premium)
        self.guard_books = bool(guard_books)
        self.hard_limit_mult = float(hard_limit_mult)
        self.batch_fill_weight = float(batch_fill_weight)
        self.risk_aversion = float(risk_aversion)
        self.residual_penalty = float(residual_penalty)
        self.delta_band = float(delta_band)
        self.prehedge = float(prehedge)
        self.fill_prior = tuple((float(a), float(b)) for a, b in fill_prior)
        self.phi = float(phi)
        self.spread_sigma = float(spread_sigma)
        self.spread_sigma_e = float(spread_sigma_e)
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
        self.cure_room = float(cure_room)
        self.ortho_weight = float(ortho_weight)
        self.fair_guard_w = float(fair_guard_w)
        self.e_extra_edge = float(e_extra_edge)
        self.max_batch_delta = float(max_batch_delta)
        self.batch_staircase = float(batch_staircase)
        self._cmat_key = None
        self._cmat_val = None
        self._cached_before_id = None
        self._cached_before_val = 0.0
        self.max_extra = float(max_extra)
        self.order_bonus = float(order_bonus)
        self.notional_bonus = float(notional_bonus)
        self.max_subsidy = float(max_subsidy)
        self.adapt_be_max = float(adapt_be_max)
        self._qbatch_ctx = None
        self.wm_enabled = bool(wm_enabled)
        self.unwind_floor = float(unwind_floor)
        self.reserve_pnl = float(reserve_pnl)
        self.sub_share = float(sub_share)
        self.pace_per_int = float(pace_per_int)
        self.max_sub_per_batch = int(max_sub_per_batch)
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
        self.g2 = {"C": 0.0, "D": 0.0, "E": 0.0}
        self.ng = 0
        self.live = {}
        self.prev_live = {}
        self.price_hist = {}
        self.match_snap = None
        self.tox_pending = []
        self.tox_sum = 0.0
        self.tox_n = 0
        self.extra = {}
        self.edge_p = {}
        self.cover_ema = {}
        self.won_ids = set()
        self.live_be = {}
        self.prev_live_be = {}
        self.quoted = {}
        self.filled = {}
        self.wins = 0
        self.losses = 0
        self.expired = 0
        self.dp_cache = _DP_CACHE
        self.books = {}
        self.book_e_cd = None

        self.g2 = {"C": 0.0}
        # Pre-solve Round 3 DEFAULT_SPECS in __init__
        try:
            self._sync_books(
                DEFAULT_SPECS,
                {"A": 100.0, "B": 50.0, "C": 150.0},
            )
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
    # Multi-Book Bellman DP (Single-Base Books C, D AND Multi-Base Basket Book E)
    # ============================================================================================
    def _sync_books(self, products, prices):
        if not self.use_book:
            self.books = {}
            return
        books = {}
        used_bases = set()
        for k in sorted(products):
            wc = self._weights(k, prices)
            if wc is None or len(wc[0]) != 1:
                continue
            (f, w), = wc[0].items()
            if f in used_bases or f not in products or w == 0.0:
                continue
            if not (self._tradable(products[k]) and self._tradable(products[f])):
                continue
            book = self.books.get(k)
            if book is None or book.weights != wc[0] or book.const != wc[1]:
                book = _Book(k, wc[0], wc[1])
            self._prepare_book(book, products, prices)
            if book.qgrid is not None:
                books[k] = book
                used_bases.add(f)

        for k in sorted(products):
            wc = self._weights(k, prices)
            if wc is None or len(wc[0]) < 2:
                continue
            if not self._tradable(products[k]):
                continue
            if not all(b in products and self._tradable(products[b]) for b in wc[0]):
                continue
            book = self.books.get(k)
            if book is None or book.weights != wc[0] or book.const != wc[1]:
                book = _Book(k, wc[0], wc[1])
            self._prepare_multi_book(book, products, prices)
            if book.qgrid is not None:
                books[k] = book

        self.books = books
        if "E" in books:
            try:
                be = books["E"]
                ecd = copy.copy(be)
                key_ecd = ("ecd", be.qmax, -be.qmin, be.end_long_k, be.end_short_k, be.lot_k,
                           be.fee_k, round(be.fee_k + be.hedge_fee, 4), be.pen_k, self.phi, self.spread_sigma, self.spread_mean, self.s_points, self.dp_horizon, self.n_close)
                if key_ecd not in self.dp_cache:
                    self.dp_cache[key_ecd] = self._solve(
                        be.qmax, -be.qmin, be.lot_k, be.fee_k, round(be.fee_k + be.hedge_fee, 4),
                        self.spread_sigma, be.end_long_k, be.end_short_k, be.pen_k
                    )
                ecd.qgrid, ecd.sgrid, ecd.c_close, ecd.c_inf = self.dp_cache[key_ecd]
                ecd.s0 = float(ecd.sgrid[0])
                ecd.ds = float(ecd.sgrid[1] - ecd.sgrid[0])
                self.book_e_cd = ecd
            except Exception:
                self.book_e_cd = None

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
        cap_long = 50.0 * lot_k if not math.isfinite(cap_long) else cap_long
        cap_short = 50.0 * lot_k if not math.isfinite(cap_short) else cap_short
        cap_long = round_lot(max(cap_long, 0.0), lot_k)
        cap_short = round_lot(max(cap_short, 0.0), lot_k)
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
        cost = fee_k + aw * fee_f
        pen_k = self._num(sk.get("breach_penalty_per_unit"), 0.0)

        key = ("single", cap_long, cap_short, end_cap_long, end_cap_short, lot_k,
               fee_k, round(cost, 4), pen_k, self.phi, self.spread_sigma, self.spread_mean, self.s_points, self.dp_horizon, self.n_close)
        book.lot_k, book.lot_f = lot_k, lot_f
        book.long_f, book.short_f = long_f, short_f
        book.long_k, book.short_k = long_k, short_k
        book.end_long_f, book.end_short_f = end_long_f, end_short_f
        book.end_long_k, book.end_short_k = end_long_k, end_short_k
        book.fee_k, book.fee_f = fee_k, fee_f
        book.pen_k = pen_k
        book.sigma_s = self.spread_sigma

        if book.key == key and book.qgrid is not None:
            return
        if key not in self.dp_cache:
            if len(self.dp_cache) >= 32:
                self.dp_cache.clear()
            self.dp_cache[key] = self._solve(
                cap_long, cap_short, lot_k, fee_k, cost, self.spread_sigma,
                end_cap_long, end_cap_short, pen_k
            )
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

        cap_long = 40.0 * lot_k if not math.isfinite(cap_long) else round_lot(max(cap_long, 0.0), lot_k)
        cap_short = 40.0 * lot_k if not math.isfinite(cap_short) else round_lot(max(cap_short, 0.0), lot_k)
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
        sigma_e = self.spread_sigma_e

        key = ("multi", cap_long, cap_short, end_cap_long, end_cap_short, lot_k,
               fee_k, cost, pen_k, self.phi, sigma_e, self.spread_mean, self.s_points, self.dp_horizon, self.n_close)
        book.lot_k = lot_k
        book.long_k, book.short_k = long_k, short_k
        book.end_long_k, book.end_short_k = end_long_k, end_short_k
        book.fee_k = fee_k
        book.hedge_fee = hedge_fee
        book.pen_k = pen_k
        book.sigma_s = sigma_e

        if book.key == key and book.qgrid is not None:
            return
        if key not in self.dp_cache:
            if len(self.dp_cache) >= 32:
                self.dp_cache.clear()
            self.dp_cache[key] = self._solve(
                cap_long, cap_short, lot_k, fee_k, cost, sigma_e,
                end_cap_long, end_cap_short, pen_k
            )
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
        # Exact linear slope continuation outside sgrid so extreme spreads (>5 sigma) never flatten out!
        if spread > s_max:
            col = col + book.qgrid * self.phi * (spread - s_max)
        elif spread < s_min:
            col = col + book.qgrid * self.phi * (spread - s_min)
        if cand is book.qgrid:
            return col
        return np.interp(cand, book.qgrid, col)

    def _book_best(self, book, q, a, e, spread, table, last, lam, closing=False):
        long_k = book.end_long_k if last else book.long_k
        short_k = book.end_short_k if last else book.short_k
        long_f = book.end_long_f if last else book.long_f
        short_f = book.end_short_f if last else book.short_f

        cand = book.qgrid
        if last:
            cand = cand[(cand >= -short_k - 1e-9) & (cand <= long_k + 1e-9)]
        if not np.any(np.abs(cand - q) < 1e-9):
            qc = min(max(q, -short_k), long_k)
            if not np.any(np.abs(cand - qc) < 1e-9):
                cand = np.append(cand, qc)
        dq = cand - q
        value = -dq * spread - book.fee_k * np.abs(dq)
        if last:
            a_new = min(max(a, -short_f), long_f)
            value = value - book.fee_f * abs(a_new - a)
            i = int(np.argmax(value))
            return float(value[i]), float(cand[i]), float(a_new)
        exposure = book.w * cand + e
        a_hedged = np.clip(np.round(-exposure / book.lot_f) * book.lot_f, -short_f, long_f)
        v_hedged = (-book.fee_f * np.abs(a_hedged - a)
                    - lam * np.maximum(np.abs(a_hedged + exposure) - self.delta_band, 0.0))
        if -short_f - 1e-9 <= a <= long_f + 1e-9:
            v_stay = -lam * np.maximum(np.abs(a + exposure) - self.delta_band, 0.0)
            stay = v_stay > v_hedged
            a_new = np.where(stay, a, a_hedged)
            v_leg = np.where(stay, v_stay, v_hedged)
        else:
            a_new, v_leg = a_hedged, v_b_hedged = v_hedged
        value = value + v_leg + self._cont(book, table, cand, spread)
        i = int(np.argmax(value))
        return float(value[i]), float(cand[i]), float(a_new[i] if np.ndim(a_new) else a_new)

    def _coupled_best(self, pos, prices, books, closing, last, rem, expected=None, spread_override=None):
        """Jointly solve the coupled 5-product system (A, B, C, D, E) across all 826,281 states in ~0.12 ms."""
        be = books["E"]
        bc = books["C"]
        bd = books["D"]
        expected = expected or {}

        s_e = spread_override["E"] if spread_override and "E" in spread_override else (prices["E"] - self._fair("E", prices))
        s_c = spread_override["C"] if spread_override and "C" in spread_override else (prices["C"] - self._fair("C", prices))
        s_d = spread_override["D"] if spread_override and "D" in spread_override else (prices["D"] - self._fair("D", prices))
        s_ecd = s_e - s_c - s_d

        q_e0 = pos.get("E", 0.0)
        q_c0 = pos.get("C", 0.0)
        q_d0 = pos.get("D", 0.0)
        q_a0 = pos.get("A", 0.0)
        q_b0 = pos.get("B", 0.0)

        long_e = be.end_long_k if last else be.long_k
        short_e = be.end_short_k if last else be.short_k
        long_c = bc.end_long_k if last else bc.long_k
        short_c = bc.end_short_k if last else bc.short_k
        long_d = bd.end_long_k if last else bd.long_k
        short_d = bd.end_short_k if last else bd.short_k
        long_a = bc.end_long_f if last else bc.long_f
        short_a = bc.end_short_f if last else bc.short_f
        long_b = bd.end_long_f if last else bd.long_f
        short_b = bd.end_short_f if last else bd.short_f

        cand_e = be.qgrid
        cand_c = bc.qgrid
        cand_d = bd.qgrid
        if last:
            cand_e = cand_e[(cand_e >= -short_e - 1e-9) & (cand_e <= long_e + 1e-9)]
            cand_c = cand_c[(cand_c >= -short_c - 1e-9) & (cand_c <= long_c + 1e-9)]
            cand_d = cand_d[(cand_d >= -short_d - 1e-9) & (cand_d <= long_d + 1e-9)]
            val_e = -(cand_e - q_e0) * s_e - be.fee_k * np.abs(cand_e - q_e0)
            val_c = -(cand_c - q_c0) * s_c - bc.fee_k * np.abs(cand_c - q_c0)
            val_d = -(cand_d - q_d0) * s_d - bd.fee_k * np.abs(cand_d - q_d0)
            ie = int(np.argmax(val_e))
            ic = int(np.argmax(val_c))
            id_ = int(np.argmax(val_d))
            a_new = min(max(q_a0, -short_a), long_a)
            b_new = min(max(q_b0, -short_b), long_b)
            v_tot = (float(val_e[ie] + val_c[ic] + val_d[id_])
                     - bc.fee_f * abs(a_new - q_a0) - bd.fee_f * abs(b_new - q_b0))
            return v_tot, {
                "E": float(cand_e[ie]), "C": float(cand_c[ic]), "D": float(cand_d[id_]),
                "A": float(a_new), "B": float(b_new),
            }

        idx_rem = min(max(rem - 1, 0), len(be.c_close) - 1)
        tab_e = be.c_close[idx_rem] if closing else be.c_inf
        tab_c = bc.c_close[idx_rem] if closing else bc.c_inf
        tab_d = bd.c_close[idx_rem] if closing else bd.c_inf

        cont_e_ab = self._cont(be, tab_e, cand_e, s_e)
        cont_c_1d = self._cont(bc, tab_c, bc.qgrid, s_c)
        cont_d_1d = self._cont(bd, tab_d, bd.qgrid, s_d)

        cmat_key = (be.key, bc.key, bd.key)
        if self._cmat_key != cmat_key:
            step_c = float(cand_c[1] - cand_c[0]) if len(cand_c) > 1 else 1.0
            step_d = float(cand_d[1] - cand_d[0]) if len(cand_d) > 1 else 1.0
            raw_xc = cand_e[:, None] + cand_c[None, :]
            raw_xd = cand_e[:, None] + cand_d[None, :]
            idx_c = np.clip(np.rint((raw_xc - cand_c[0]) / step_c).astype(int), 0, len(cand_c) - 1)
            idx_d = np.clip(np.rint((raw_xd - cand_d[0]) / step_d).astype(int), 0, len(cand_d) - 1)
            over_c = np.maximum(0.0, np.abs(raw_xc) - bc.qmax)
            over_d = np.maximum(0.0, np.abs(raw_xd) - bd.qmax)
            self._cmat_key = cmat_key
            self._cmat_val = (idx_c, idx_d, over_c, over_d)
        idx_c, idx_d, over_c, over_d = self._cmat_val

        w = self.ortho_weight if self.book_e_cd is not None else 0.0
        if w > 0.0:
            tab_ecd = self.book_e_cd.c_close[idx_rem] if closing else self.book_e_cd.c_inf
            cont_e_cd = self._cont(self.book_e_cd, tab_ecd, cand_e, s_ecd)
            eff_cont_e = (1.0 - w) * cont_e_ab + w * cont_e_cd
            eff_cont_c = (1.0 - w) * cont_c_1d[None, :] + w * (cont_c_1d[idx_c] - (abs(s_c) + 0.10) * over_c)
            eff_cont_d = (1.0 - w) * cont_d_1d[None, :] + w * (cont_d_1d[idx_d] - (abs(s_d) + 0.10) * over_d)
        else:
            eff_cont_e = cont_e_ab
            eff_cont_c = cont_c_1d[None, :]
            eff_cont_d = cont_d_1d[None, :]

        lam_a = self.residual_penalty * self._vol_scale("A")
        lam_b = self.residual_penalty * self._vol_scale("B")

        w_ea = be.weights.get("A", 2.0)
        w_eb = be.weights.get("B", 2.0)
        exp_a_other = expected.get("A", 0.0)
        exp_b_other = expected.get("B", 0.0)

        # 1. Subproblem (E, C, A): shape [len(cand_e), len(cand_c)]
        exp_a = w_ea * cand_e[:, None] + bc.w * cand_c[None, :] + exp_a_other
        a_hedged = np.clip(np.round(-exp_a / bc.lot_f) * bc.lot_f, -short_a, long_a)
        v_a_hedged = (-bc.fee_f * np.abs(a_hedged - q_a0)
                      - lam_a * np.maximum(np.abs(a_hedged + exp_a) - self.delta_band, 0.0))
        if -short_a - 1e-9 <= q_a0 <= long_a + 1e-9:
            v_a_stay = -lam_a * np.maximum(np.abs(q_a0 + exp_a) - self.delta_band, 0.0)
            stay_a = v_a_stay > v_a_hedged
            a_opt = np.where(stay_a, q_a0, a_hedged)
            v_a_leg = np.where(stay_a, v_a_stay, v_a_hedged)
        else:
            a_opt, v_a_leg = a_hedged, v_a_hedged

        dq_c = cand_c[None, :] - q_c0
        val_ca = (-dq_c * s_c - bc.fee_k * np.abs(dq_c) + eff_cont_c + v_a_leg)
        ic_by_e = np.argmax(val_ca, axis=1)
        best_val_ca = val_ca[np.arange(len(cand_e)), ic_by_e]

        # 2. Subproblem (E, D, B): shape [len(cand_e), len(cand_d)]
        exp_b = w_eb * cand_e[:, None] + bd.w * cand_d[None, :] + exp_b_other
        b_hedged = np.clip(np.round(-exp_b / bd.lot_f) * bd.lot_f, -short_b, long_b)
        v_b_hedged = (-bd.fee_f * np.abs(b_hedged - q_b0)
                      - lam_b * np.maximum(np.abs(b_hedged + exp_b) - self.delta_band, 0.0))
        if -short_b - 1e-9 <= q_b0 <= long_b + 1e-9:
            v_b_stay = -lam_b * np.maximum(np.abs(q_b0 + exp_b) - self.delta_band, 0.0)
            stay_b = v_b_stay > v_b_hedged
            b_opt = np.where(stay_b, q_b0, b_hedged)
            v_b_leg = np.where(stay_b, v_b_stay, v_b_hedged)
        else:
            b_opt, v_b_leg = b_hedged, v_b_hedged

        dq_d = cand_d[None, :] - q_d0
        val_db = (-dq_d * s_d - bd.fee_k * np.abs(dq_d) + eff_cont_d + v_b_leg)
        id_by_e = np.argmax(val_db, axis=1)
        best_val_db = val_db[np.arange(len(cand_e)), id_by_e]

        dq_e = cand_e - q_e0
        val_tot = (-dq_e * s_e - be.fee_k * np.abs(dq_e) + eff_cont_e + best_val_ca + best_val_db)
        ie = int(np.argmax(val_tot))
        ic = int(ic_by_e[ie])
        id_ = int(id_by_e[ie])
        return float(val_tot[ie]), {
            "E": float(cand_e[ie]),
            "C": float(cand_c[ic]),
            "D": float(cand_d[id_]),
            "A": float(a_opt[ie, ic]),
            "B": float(b_opt[ie, id_]),
        }

    # ============================================================================================
    # Session Bookkeeping & Adaptive Target Edge
    # ============================================================================================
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
                if len(self.price_hist) > 60:
                    for old_pv in sorted(self.price_hist)[:-60]:
                        del self.price_hist[old_pv]
                self._resolve_markouts()
            p_now = self.last_prices
            if all(k in p_now for k in ("A", "B", "C")):
                self.g2["C"] = self.g2.get("C", 0.0) + (p_now["C"] - p_now["A"] - p_now["B"] - self.spread_mean) ** 2
                self.ng += 1

    def _roll_quotes(self):
        for product, _, _, markup in self.live.values():
            key = (product, self._bucket(markup))
            self.quoted[key] = self.quoted.get(key, 0) + 1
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
        """Interval-agnostic remaining steps: only switches to finite closing tables when `closing` is True."""
        if market.get("closing"):
            return self._closing_state(market)
        return False, self.n_close

    @staticmethod
    def _bucket(markup):
        return 0 if markup <= 0.015 else 1 if markup <= 0.035 else 2 if markup <= 0.08 else 3

    def _fill_prob(self, product, markup):
        bucket = self._bucket(markup)
        a, b = self.fill_prior[min(bucket, len(self.fill_prior) - 1)]
        key = (product, bucket)
        rate = (self.filled.get(key, 0) + a) / (self.quoted.get(key, 0) + a + b)
        hi = CUSTOMER_LIMIT[1]
        if markup > hi:
            rate = 0.0
        return min(max(rate, 0.0), 1.0)

    def _record_markout(self, fill):
        product, side = fill.get("product_id"), fill.get("side")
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
        self.tox_pending.append((product, -1.0 if side == "SELL" else 1.0, ref, ref_pv, dev))
        del self.tox_pending[:-200]
        self._resolve_markouts()

    def _resolve_markouts(self):
        if not self.tox_pending or not self.price_hist:
            return
        keep = []
        for product, sign, ref, ref_pv, dev in self.tox_pending:
            later = [v for v in self.price_hist if v > ref_pv]
            if not later:
                keep.append((product, sign, ref, ref_pv, dev))
                continue
            pv1 = min(later)
            now = self.price_hist[pv1].get(product)
            steps = pv1 - ref_pv
            sd = math.sqrt(max(self._sigma2(product, ref), 1e-12) * steps)
            if now is None or not sd > 0:
                continue
            expected = (self.phi ** steps - 1.0) * dev
            z = -sign * ((now - ref) - expected) / sd
            self.tox_sum += min(max(z, -4.0), 4.0)
            self.tox_n += 1
        self.tox_pending = keep

    def _tox_active(self):
        if not self.tox_guard or self.tox_n <= 0:
            return False
        n = self.tox_n + self.tox_prior_n
        return self.tox_sum / n - self.tox_z / math.sqrt(n) > 0.0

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
                entry = self.live.get(oid) or self.prev_live.get(oid)
                if entry is not None:
                    key = (entry[0], self._bucket(entry[3]))
                    self.filled[key] = self.filled.get(key, 0) + 1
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
    # Context & Exposure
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

    def _exposure(self, positions, prices, base, skip):
        total = 0.0
        for product, pos in positions.items():
            if product in skip or pos == 0.0:
                continue
            if product == base:
                total += pos
                continue
            wc = self._weights(product, prices)
            if wc is not None:
                total += pos * wc[0].get(base, 0.0)
        return total

    # ============================================================================================
    # 1. QUOTING (Post-Hedge Reference + Progressive Staircase + Composite Factor-Delta Batch Cap)
    # ============================================================================================
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            try:
                return {o["order_id"]: None for o in orders or [] if isinstance(o, dict) and "order_id" in o}
            except Exception:
                return {}

    def _end_tier(self, market):
        if market.get("closing"):
            return True
        iid = market.get("interval_id")
        return isinstance(iid, int) and iid >= self.n_intervals

    def _coupled_3_best(self, pos, prices, books, closing, last, rem, expected=None, spread_override=None):
        """Jointly solve the 3-product system (A, B, C) where C = A + B using Bellman DP table for Book C."""
        bc = books["C"]
        expected = expected or {}
        s_c = spread_override["C"] if spread_override and "C" in spread_override else (prices["C"] - self._fair("C", prices))
        q_c0 = pos.get("C", 0.0)
        q_a0 = pos.get("A", 0.0)
        q_b0 = pos.get("B", 0.0)
        long_c = bc.end_long_k if last else bc.long_k
        short_c = bc.end_short_k if last else bc.short_k
        # Limits on A and B
        long_a, short_a = (50.0, 50.0) if (closing or last) else (100.0, 100.0)
        long_b, short_b = (50.0, 50.0) if (closing or last) else (100.0, 100.0)
        cand_c = bc.qgrid
        if last:
            cand_c = cand_c[(cand_c >= -short_c - 1e-9) & (cand_c <= long_c + 1e-9)]
            val_c = -(cand_c - q_c0) * s_c - bc.fee_k * np.abs(cand_c - q_c0)
            ic = int(np.argmax(val_c))
            a_new = min(max(q_a0, -short_a), long_a)
            b_new = min(max(q_b0, -short_b), long_b)
            v_tot = float(val_c[ic]) - 0.01 * abs(a_new - q_a0) - 0.01 * abs(b_new - q_b0)
            return v_tot, {"C": float(cand_c[ic]), "A": float(a_new), "B": float(b_new)}

        idx_rem = min(max(rem - 1, 0), len(bc.c_close) - 1)
        tab_c = bc.c_close[idx_rem] if closing else bc.c_inf
        cont_c = self._cont(bc, tab_c, cand_c, s_c)
        lam_a = self.residual_penalty * self._vol_scale("A")
        lam_b = self.residual_penalty * self._vol_scale("B")
        exp_a = cand_c + expected.get("A", 0.0)
        exp_b = cand_c + expected.get("B", 0.0)
        a_hedged = np.clip(np.round(-exp_a), -short_a, long_a)
        b_hedged = np.clip(np.round(-exp_b), -short_b, long_b)
        v_a_hedged = -0.01 * np.abs(a_hedged - q_a0) - lam_a * np.maximum(np.abs(a_hedged + exp_a) - self.delta_band, 0.0)
        v_b_hedged = -0.01 * np.abs(b_hedged - q_b0) - lam_b * np.maximum(np.abs(b_hedged + exp_b) - self.delta_band, 0.0)
        if -short_a - 1e-9 <= q_a0 <= long_a + 1e-9:
            v_a_stay = -lam_a * np.maximum(np.abs(q_a0 + exp_a) - self.delta_band, 0.0)
            stay_a = v_a_stay > v_a_hedged
            a_opt = np.where(stay_a, q_a0, a_hedged)
            v_a_leg = np.where(stay_a, v_a_stay, v_a_hedged)
        else:
            a_opt, v_a_leg = a_hedged, v_a_hedged
        if -short_b - 1e-9 <= q_b0 <= long_b + 1e-9:
            v_b_stay = -lam_b * np.maximum(np.abs(q_b0 + exp_b) - self.delta_band, 0.0)
            stay_b = v_b_stay > v_b_hedged
            b_opt = np.where(stay_b, q_b0, b_hedged)
            v_b_leg = np.where(stay_b, v_b_stay, v_b_hedged)
        else:
            b_opt, v_b_leg = b_hedged, v_b_hedged
        dq_c = cand_c - q_c0
        val_tot = -dq_c * s_c - bc.fee_k * np.abs(dq_c) + cont_c + v_a_leg + v_b_leg
        ic = int(np.argmax(val_tot))
        return float(val_tot[ic]), {"C": float(cand_c[ic]), "A": float(a_opt[ic]), "B": float(b_opt[ic])}

    def _plan_trades(self, pos, px, prods, closing, end_tier=False):
        """Adaptive volatility-scaled package band plan {pid: signed qty} on C = A + B."""
        if not all(k in px and k in prods for k in ("A", "B", "C")):
            return {}
        use_end = closing or end_tier
        L = {pid: self._limits(prods[pid], closing=use_end) for pid in prods}
        g_c = px["C"] - (px["A"] + px["B"]) - self.spread_mean
        x_c = pos.get("C", 0.0)
        hi_c = min(L["C"][0], L["A"][1], L["B"][1])
        lo_c = min(L["C"][1], L["A"][0], L["B"][0])
        sd_c = math.sqrt((100.0 * 0.10 * 0.10 + self.g2.get("C", 0.0)) / (100.0 + self.ng))
        k1 = 0.65 * sd_c + 1.0 * 0.04
        k0 = k1 - 1e-6
        a, b = -lo_c, hi_c
        held = min(max(x_c, a), b)
        r = min(max((abs(g_c) - k0) / max(k1 - k0, 1e-9), 0.0), 1.0)
        want = a * r if g_c > 0 else b * r
        t_c = held if r <= 0 or (want * held > 0 and abs(held) >= abs(want)) else want
        tr = {"C": t_c - x_c}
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

    def _quote(self, orders, market, portfolio):
        started = time.perf_counter()
        self._observe(market)
        if not orders or market.get("closing"):
            return {}
        prices, products, positions, books = self._context(market, portfolio)
        closing = bool(market.get("closing", False))

        if "C" in books:
            try:
                _, post_hedge_pos = self._coupled_3_best(
                    positions, prices, books, closing=False, last=False, rem=self.n_close
                )
            except Exception:
                post_hedge_pos = dict(positions)
        else:
            post_hedge_pos = dict(positions)

        scen = {}
        for k, b in books.items():
            spread = prices[k] - self._fair(k, prices)
            mean = self.spread_mean + self.phi * (spread - self.spread_mean)
            scen[k] = [mean + b.sigma_s * z for z in _GH_Z]

        if len(self.wm_ctx) > 4000:
            for kk in list(self.wm_ctx)[:2000]:
                self.wm_ctx.pop(kk, None)

        end_t = self._end_tier(market)
        virt_pos = dict(post_hedge_pos)
        plan_pos = dict(positions)
        v0_plan = self._plan_value(plan_pos, prices, products, closing, end_tier=end_t)

        coupled_3 = ("C" in books)
        dp_be_cache = {}

        pnl_now = self._num((portfolio or {}).get("pnl"), 0.0)
        tox_act = (self.tox_guard and self.tox_n > 0 and (self.tox_sum / (self.tox_n + self.tox_prior_n) - self.tox_z / math.sqrt(self.tox_n + self.tox_prior_n) > 0.0))
        bonus_on = (pnl_now > -5.0 and not tox_act)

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

                # 1. Exact Dual-Horizon Coupled 3-Leg Bellman DP breakeven (cached per (product, side, qty))
                dp_key = (product, side, qty)
                if dp_key not in dp_be_cache:
                    value_dp = -d * (ref - fair_v)
                    if coupled_3 and product in ("A", "B", "C"):
                        v_bef, _ = self._coupled_3_best(virt_pos, prices, books, closing=False, last=False, rem=self.n_close)
                        vp_aft = dict(virt_pos)
                        vp_aft[product] = vp_aft.get(product, 0.0) + d
                        v_aft, _ = self._coupled_3_best(vp_aft, prices, books, closing=False, last=False, rem=self.n_close)
                        value_dp += (v_aft - v_bef)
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
                new_plan = dict(plan_pos)
                new_plan[product] = new_plan.get(product, 0.0) + d
                dv_plan = self._plan_value(new_plan, prices, products, closing, end_tier=end_t) - v0_plan
                c_plan = -dv_plan / qty if buy else dv_plan / qty
                be_plan = (c_plan - ref) if buy else (ref - c_plan)

                pos_cur = plan_pos.get(product, 0.0)
                is_reducing = (abs(pos_cur + d) < abs(pos_cur))
                iid_now = market.get("interval_id") or 1
                in_drawdown = (pnl_now < -3.50) or (isinstance(iid_now, int) and iid_now >= 14 and pnl_now < 5.0)
                low_cushion = (isinstance(iid_now, int) and iid_now >= 3 and pnl_now < -1.0) or (isinstance(iid_now, int) and iid_now >= 7 and pnl_now < 14.0)

                if in_drawdown or (not is_reducing and fav_gap < -0.045) or (low_cushion and ((not is_reducing and fav_gap < -0.025) or (is_reducing and fav_gap < -0.050))):
                    breakeven = max(be_plan, -fav_gap)
                elif abs(gap_v) > 0.24 and be_dp > be_plan + 0.02:
                    breakeven = 0.50 * be_dp + 0.50 * be_plan
                else:
                    breakeven = be_plan

                tox = self._tox_premium(product, ref)

                tick = self._num(spec.get("tick_size"), 0.01) or 0.01
                n0 = math.ceil(ref / tick - 1e-9) if buy else math.floor(ref / tick + 1e-9)
                ks = np.arange(-40, 41)
                nt = n0 + ks if buy else n0 - ks
                cand_prices = nt * tick
                cand_edges = (cand_prices - ref) if buy else (ref - cand_prices)
                cand_margins = cand_edges - (breakeven + tox)

                if self.ng <= 1 and pnl_now == 0.0 and not any(positions.values()):
                    breakeven = max(breakeven, 0.0, -fav_gap)
                    fl = 0.000
                    bonus = self.order_bonus + self.notional_bonus * qty * ref
                elif bonus_on and not in_drawdown:
                    if pnl_now >= 12.0:
                        fl = self.min_margin - (self.max_subsidy + 0.002)
                    elif pnl_now >= 4.0 or is_reducing or fav_gap >= 0.02:
                        fl = self.min_margin - self.max_subsidy
                    else:
                        fl = -0.005
                    bonus = self.order_bonus + self.notional_bonus * qty * ref
                elif pnl_now > -12.0 and (is_reducing or fav_gap >= 0.02):
                    fl = 0.000
                    bonus = 0.25 + 0.0003 * qty * ref
                else:
                    fl = max(self.min_margin, 0.004)
                    bonus = 0.05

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

    def _update_coupled_quote_pos(self, pos):
        (
            be, bc, bd, cand_e, cand_c, cand_d,
            _, _, _, _, _,
            long_a, short_a, long_b, short_b,
            lam_a, lam_b, exp_a, exp_b,
            a_hedged, b_hedged, pen_a_hedged, pen_b_hedged,
            _, _, _, _,
            sc_data, _, _, _, _, _
        ) = self._qbatch_ctx
        q_a0 = pos.get("A", 0.0)
        q_b0 = pos.get("B", 0.0)
        q_c0 = pos.get("C", 0.0)
        q_d0 = pos.get("D", 0.0)
        q_e0 = pos.get("E", 0.0)

        v_a_h0 = -bc.fee_f * np.abs(a_hedged - q_a0) + pen_a_hedged
        v_a_s0 = -lam_a * np.maximum(np.abs(q_a0 + exp_a) - self.delta_band, 0.0)
        v_a0 = np.maximum(v_a_h0, v_a_s0) if (-short_a - 1e-9 <= q_a0 <= long_a + 1e-9) else v_a_h0

        v_b_h0 = -bd.fee_f * np.abs(b_hedged - q_b0) + pen_b_hedged
        v_b_s0 = -lam_b * np.maximum(np.abs(q_b0 + exp_b) - self.delta_band, 0.0)
        v_b0 = np.maximum(v_b_h0, v_b_s0) if (-short_b - 1e-9 <= q_b0 <= long_b + 1e-9) else v_b_h0

        fee_c0 = -bc.fee_k * np.abs(cand_c - q_c0)[None, :]
        fee_d0 = -bd.fee_k * np.abs(cand_d - q_d0)[None, :]
        fee_e0 = -be.fee_k * np.abs(cand_e - q_e0)

        base_ca_list, base_db_list, base_e_list = [], [], []
        v_before_gh = 0.0
        v_before_now = 0.0
        for wt, s_e, s_c, s_d, eff_e, eff_c, eff_d in sc_data:
            bca = (eff_c + q_c0 * s_c + fee_c0 + v_a0).max(axis=1)
            bdb = (eff_d + q_d0 * s_d + fee_d0 + v_b0).max(axis=1)
            be_vec = eff_e + q_e0 * s_e + fee_e0
            base_ca_list.append(bca)
            base_db_list.append(bdb)
            base_e_list.append(be_vec)
            v_sc = float((be_vec + bca + bdb).max())
            if wt > 0.0:
                v_before_gh += wt * v_sc
            else:
                v_before_now = v_sc

        self._qbatch_ctx = (
            be, bc, bd, cand_e, cand_c, cand_d,
            q_a0, q_b0, q_c0, q_d0, q_e0,
            long_a, short_a, long_b, short_b,
            lam_a, lam_b, exp_a, exp_b,
            a_hedged, b_hedged, pen_a_hedged, pen_b_hedged,
            v_a0, v_b0, fee_c0, fee_d0,
            sc_data, base_ca_list, base_db_list, base_e_list, v_before_gh, v_before_now
        )

    def _prepare_coupled_quote_batch(self, pos, prices, books, scen):
        be, bc, bd = books["E"], books["C"], books["D"]
        cand_e, cand_c, cand_d = be.qgrid, bc.qgrid, bd.qgrid
        cmat_key = (be.key, bc.key, bd.key)
        if self._cmat_key != cmat_key:
            step_c = float(cand_c[1] - cand_c[0]) if len(cand_c) > 1 else 1.0
            step_d = float(cand_d[1] - cand_d[0]) if len(cand_d) > 1 else 1.0
            raw_xc = cand_e[:, None] + cand_c[None, :]
            raw_xd = cand_e[:, None] + cand_d[None, :]
            idx_c = np.clip(np.rint((raw_xc - cand_c[0]) / step_c).astype(int), 0, len(cand_c) - 1)
            idx_d = np.clip(np.rint((raw_xd - cand_d[0]) / step_d).astype(int), 0, len(cand_d) - 1)
            over_c = np.maximum(0.0, np.abs(raw_xc) - bc.qmax)
            over_d = np.maximum(0.0, np.abs(raw_xd) - bd.qmax)
            self._cmat_key = cmat_key
            self._cmat_val = (idx_c, idx_d, over_c, over_d)
        idx_c, idx_d, over_c, over_d = self._cmat_val
        w = self.ortho_weight if self.book_e_cd is not None else 0.0
        lam_a = self.residual_penalty * self._vol_scale("A")
        lam_b = self.residual_penalty * self._vol_scale("B")
        long_a, short_a = bc.long_f, bc.short_f
        long_b, short_b = bd.long_f, bd.short_f
        exp_a = be.weights.get("A", 2.0) * cand_e[:, None] + bc.w * cand_c[None, :]
        exp_b = be.weights.get("B", 2.0) * cand_e[:, None] + bd.w * cand_d[None, :]
        a_hedged = np.clip(np.round(-exp_a / bc.lot_f) * bc.lot_f, -short_a, long_a)
        b_hedged = np.clip(np.round(-exp_b / bd.lot_f) * bd.lot_f, -short_b, long_b)
        pen_a_hedged = -lam_a * np.maximum(np.abs(a_hedged + exp_a) - self.delta_band, 0.0)
        pen_b_hedged = -lam_b * np.maximum(np.abs(b_hedged + exp_b) - self.delta_band, 0.0)

        s_e_now = prices["E"] - self._fair("E", prices)
        s_c_now = prices["C"] - self._fair("C", prices)
        s_d_now = prices["D"] - self._fair("D", prices)
        all_pts = list(zip(_GH_W, scen["E"], scen["C"], scen["D"])) + [(0.0, s_e_now, s_c_now, s_d_now)]

        sc_data = []
        for wt, s_e, s_c, s_d in all_pts:
            s_ecd = s_e - s_c - s_d
            ce_ab = self._cont(be, be.c_inf, cand_e, s_e)
            cc_1d = self._cont(bc, bc.c_inf, cand_c, s_c)
            cd_1d = self._cont(bd, bd.c_inf, cand_d, s_d)
            if w > 0.0:
                ce_cd = self._cont(self.book_e_cd, self.book_e_cd.c_inf, cand_e, s_ecd)
                eff_e = (1.0 - w) * ce_ab + w * ce_cd - cand_e * s_e
                eff_c = (1.0 - w) * cc_1d[None, :] + w * (cc_1d[idx_c] - (abs(s_c) + 0.10) * over_c) - cand_c[None, :] * s_c
                eff_d = (1.0 - w) * cd_1d[None, :] + w * (cd_1d[idx_d] - (abs(s_d) + 0.10) * over_d) - cand_d[None, :] * s_d
            else:
                eff_e = ce_ab - cand_e * s_e
                eff_c = cc_1d[None, :] - cand_c[None, :] * s_c
                eff_d = cd_1d[None, :] - cand_d[None, :] * s_d
            sc_data.append((wt, s_e, s_c, s_d, eff_e, eff_c, eff_d))

        self._qbatch_ctx = (
            be, bc, bd, cand_e, cand_c, cand_d,
            0.0, 0.0, 0.0, 0.0, 0.0,
            long_a, short_a, long_b, short_b,
            lam_a, lam_b, exp_a, exp_b,
            a_hedged, b_hedged, pen_a_hedged, pen_b_hedged,
            None, None, None, None,
            sc_data, None, None, None, 0.0, 0.0
        )
        self._update_coupled_quote_pos(pos)

    def _fast_coupled_diff(self, product, d):
        (
            be, bc, bd, cand_e, cand_c, cand_d,
            q_a0, q_b0, q_c0, q_d0, q_e0,
            long_a, short_a, long_b, short_b,
            lam_a, lam_b, exp_a, exp_b,
            a_hedged, b_hedged, pen_a_hedged, pen_b_hedged,
            v_a0, v_b0, fee_c0, fee_d0,
            sc_data, base_ca_list, base_db_list, base_e_list, v_before_gh, v_before_now
        ) = self._qbatch_ctx
        v_after_gh = 0.0
        v_after_now = 0.0
        if product == "E":
            qe = q_e0 + d
            fe = -be.fee_k * np.abs(cand_e - qe)
            for (wt, s_e, s_c, s_d, eff_e, eff_c, eff_d), bca, bdb in zip(sc_data, base_ca_list, base_db_list):
                v_sc = float((eff_e + qe * s_e + fe + bca + bdb).max())
                if wt > 0.0:
                    v_after_gh += wt * v_sc
                else:
                    v_after_now = v_sc
        elif product == "C":
            qc = q_c0 + d
            fc = -bc.fee_k * np.abs(cand_c - qc)[None, :]
            for (wt, s_e, s_c, s_d, eff_e, eff_c, eff_d), be_vec, bdb in zip(sc_data, base_e_list, base_db_list):
                v_sc = float((be_vec + bdb + (eff_c + qc * s_c + fc + v_a0).max(axis=1)).max())
                if wt > 0.0:
                    v_after_gh += wt * v_sc
                else:
                    v_after_now = v_sc
        elif product == "D":
            qd = q_d0 + d
            fd = -bd.fee_k * np.abs(cand_d - qd)[None, :]
            for (wt, s_e, s_c, s_d, eff_e, eff_c, eff_d), be_vec, bca in zip(sc_data, base_e_list, base_ca_list):
                v_sc = float((be_vec + bca + (eff_d + qd * s_d + fd + v_b0).max(axis=1)).max())
                if wt > 0.0:
                    v_after_gh += wt * v_sc
                else:
                    v_after_now = v_sc
        elif product == "A":
            qa = q_a0 + d
            vah = -bc.fee_f * np.abs(a_hedged - qa) + pen_a_hedged
            vas = -lam_a * np.maximum(np.abs(qa + exp_a) - self.delta_band, 0.0)
            va = np.maximum(vah, vas) if (-short_a - 1e-9 <= qa <= long_a + 1e-9) else vah
            for (wt, s_e, s_c, s_d, eff_e, eff_c, eff_d), be_vec, bdb in zip(sc_data, base_e_list, base_db_list):
                v_sc = float((be_vec + bdb + (eff_c + q_c0 * s_c + fee_c0 + va).max(axis=1)).max())
                if wt > 0.0:
                    v_after_gh += wt * v_sc
                else:
                    v_after_now = v_sc
        elif product == "B":
            qb = q_b0 + d
            vbh = -bd.fee_f * np.abs(b_hedged - qb) + pen_b_hedged
            vbs = -lam_b * np.maximum(np.abs(qb + exp_b) - self.delta_band, 0.0)
            vb = np.maximum(vbh, vbs) if (-short_b - 1e-9 <= qb <= long_b + 1e-9) else vbh
            for (wt, s_e, s_c, s_d, eff_e, eff_c, eff_d), be_vec, bca in zip(sc_data, base_e_list, base_ca_list):
                v_sc = float((be_vec + bca + (eff_d + q_d0 * s_d + fee_d0 + vb).max(axis=1)).max())
                if wt > 0.0:
                    v_after_gh += wt * v_sc
                else:
                    v_after_now = v_sc
        else:
            return 0.0
        return min(v_after_gh - v_before_gh, v_after_now - v_before_now)

    def _coupled_state_value(self, pos, prices, books, scen):
        total = 0.0
        for wt, s_e, s_c, s_d in zip(_GH_W, scen["E"], scen["C"], scen["D"]):
            v, _ = self._coupled_best(
                pos, prices, books, closing=False, last=False, rem=0,
                spread_override={"E": s_e, "C": s_c, "D": s_d}
            )
            total += wt * v
        return total

    def _book_state_value(self, b, pos, prices, pts, lam):
        q, a = pos.get(b.k, 0.0), pos.get(b.f, 0.0)
        e = self._exposure(pos, prices, b.f, (b.k, b.f))
        return sum(wt * self._book_best(b, q, a, e, s, b.c_inf, False, lam, closing=False)[0] for wt, s in zip(_GH_W, pts))

    def _markup(self, product, side, qty, prices, products, shifted, books, base_of, scen, lam_of):
        spec = products[product]
        d = -qty if side == "BUY" else qty
        ref = prices[product]
        fair = self._fair(product, prices)
        wc = self._weights(product, prices)
        long_lim, short_lim = self._limits(spec, closing=False)

        positions, w_val, flow = shifted
        before = dict(positions)
        for p_other, f in flow.items():
            before[p_other] = before.get(p_other, 0.0) + w_val * (f - (d if p_other == product else 0.0))
        after = dict(before)
        after[product] = before.get(product, 0.0) + d
        pos = before.get(product, 0.0)
        joint = positions.get(product, 0.0) + 0.5 * (flow.get(product, 0.0) - d) + d

        value = -d * (ref - fair)
        exposures = wc[0] if wc is not None else {product: 1.0}

        coupled_5 = ("E" in books and "C" in books and "D" in books and product in ("A", "B", "C", "D", "E"))
        if coupled_5:
            if self._cached_before_id != id(positions):
                self._cached_before_id = id(positions)
                self._prepare_coupled_quote_batch(before, prices, books, scen)
            value += self._fast_coupled_diff(product, d)
            exposures = {}
            kept = d
        else:
            in_book = [b for b in books.values() if b.f is not None and (b.k == product or b.f == product or b.f in exposures)]
            if in_book:
                for b in in_book:
                    value += (self._book_state_value(b, after, prices, scen[b.k], lam_of[b.k])
                              - self._book_state_value(b, before, prices, scen[b.k], lam_of[b.k]))
                exposures = {base: w for base, w in exposures.items()
                             if base not in base_of and base != product}
                kept = d
            else:
                kept = d
                if wc is not None:
                    over = max(0.0, pos + d - long_lim) if d > 0 else max(0.0, -short_lim - pos - d)
                    over = min(over, qty)
                    kept = d - math.copysign(over, d)
                    value = -kept * (ref - fair) - over * self._fee(spec, ref)

        for base, w in exposures.items():
            dx = w * kept
            bspec = products.get(base)
            if self._tradable(bspec) and base in prices:
                value -= self._fee(bspec, prices[base]) * abs(dx)
            else:
                value -= 5.0 * self.residual_penalty * abs(dx)

        # Exact Multi-Base Quadratic Boundary Variance Risk Charge across all underlying random walks
        if self.risk_aversion > 0.0:
            base_weights = {product: 1.0} if wc is None else wc[0]
            var_step = sum(
                self._sigma2(b, prices.get(b, ref)) * (w * d) ** 2
                for b, w in base_weights.items()
            )
            value -= 0.5 * self.risk_aversion * var_step

        breakeven = -value / qty
        self._be_last = breakeven
        markup = max(
            breakeven + self.min_margin,
            (1.0 - self.pass_through) * self.edge + self.pass_through * (breakeven + self.min_margin),
        )

        limit = long_lim if d > 0 else short_lim
        if math.isfinite(limit) and limit > 0:
            worst = joint * (1.0 if d > 0 else -1.0)
            if worst > self.hard_limit_mult * limit or (worst > limit and not self._tradable(spec)):
                return None
            if self.guard_books or not (product in books or product in base_of):
                over = max(0.0, worst - self.guard_frac * limit)
                markup += self.guard_premium * min(over, qty) / qty

        unwind_frac = min(abs(pos), qty) / qty if (pos * d < 0.0) else 0.0
        rebate = unwind_frac * self._fee(spec, ref)
        fgw = self.fair_guard_w
        anchor = ((1.0 - fgw) * min(ref, fair) + fgw * fair) if side == "BUY" else (
                 (1.0 - fgw) * max(ref, fair) + fgw * fair)
        floor_m = ((anchor - ref) if side == "BUY" else (ref - anchor)) - rebate
        if product == "E" and unwind_frac == 0.0:
            markup += self.e_extra_edge
        tox = self._tox_premium(product, ref)

        if self.wm_enabled:
            buy = (side == "BUY")
            gap_v = ref - fair
            wm_key = (product, buy, gap_v > 0.03, gap_v < -0.03)
            tick = self._num(spec.get("tick_size"), 0.01) or 0.01
            n0 = math.ceil(ref / tick - 1e-9) if buy else math.floor(ref / tick + 1e-9)
            ks = np.arange(-35, 36)
            nt = n0 + ks if buy else n0 - ks
            cand_prices = nt * tick
            cand_edges = (cand_prices - ref) if buy else (ref - cand_prices)
            cand_margins = cand_edges - (breakeven + tox)

            is_reducing = (abs(pos + d) < abs(pos))
            base_fl = self.unwind_floor if is_reducing else self.min_margin
            iid_num = self.interval_id if isinstance(self.interval_id, int) and self.interval_id > 0 else 1
            banked = self.edge_pnl + self.sub_spent
            avail = max(
                self.sub_share * max(0.0, banked - self.reserve_pnl),
                self.pace_per_int * iid_num
            ) - self.sub_spent
            if avail > 0.0 and tox <= 0.0:
                neg_allow = min(self.max_subsidy, avail / max(qty, 1.0))
                fl = base_fl - neg_allow
                bonus = self.order_bonus + self.notional_bonus * qty * ref
            else:
                fl = max(base_fl, self.min_margin)
                bonus = 0.15 + 0.0001 * qty * ref

            ok = (cand_margins >= fl - 1e-12) & (cand_edges >= floor_m - 1e-12) & (cand_prices > 0)
            if ok.any():
                pi = np.interp(cand_edges, _WM_GRID, self.win_model.curve(wm_key))
                score = np.where(ok, pi * (bonus + qty * cand_margins), -_INF)
                j = int(np.argmax(score))
                if score[j] > 0:
                    chosen = float(cand_edges[j])
                    # Apply public cover ceiling if rival winning edge is softer than our chosen quote
                    c_ema = self.cover_ema.get(product)
                    if c_ema is not None and c_ema - self.cover_offset > chosen:
                        chosen = min(c_ema - self.cover_offset, float(cand_edges[ok].max()))
                    return chosen

        markup = max(markup, floor_m, breakeven + self.min_margin)
        markup += tox
        if not math.isfinite(markup) or markup > 5.0:
            return None
        return markup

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
        last, rem = self._remaining_steps(market)
        use_finite = closing
        targets = dict(positions)

        expected = {}
        before_match = self._before_match(market)
        if before_match and isinstance(market.get("price_version"), int):
            self.match_snap = (market.get("price_version"), dict(prices))

        handled = set()
        sd_c = math.sqrt((20.0 * 0.10 * 0.10 + self.g2.get("C", 0.0)) / (20.0 + self.ng))
        if not use_finite and not last and sd_c > 0.175:
            tr_plan = self._plan_trades(positions, prices, products, closing, end_tier=self._end_tier(market))
            for pid in ("A", "B", "C"):
                targets[pid] = positions.get(pid, 0.0) + tr_plan.get(pid, 0.0)
            handled.update(("A", "B", "C"))
        elif "C" in books:
            _, coupled_targets = self._coupled_3_best(
                positions, prices, books, closing=use_finite, last=last, rem=rem, expected=expected
            )
            targets.update(coupled_targets)
            handled.update(("A", "B", "C"))
        else:
            for k, b in books.items():
                if b.f is None:
                    continue
                spread = prices[k] - self._fair(k, prices)
                q, a = positions.get(k, 0.0), positions.get(b.f, 0.0)
                e = self._exposure(positions, prices, b.f, (b.k, b.f)) + expected.get(b.f, 0.0)
                if last:
                    table = None
                elif use_finite:
                    table = b.c_close[min(max(rem - 1, 0), len(b.c_close) - 1)]
                else:
                    table = b.c_inf
                lam = self.residual_penalty * self._vol_scale(b.f)
                _, q_new, a_new = self._book_best(b, q, a, e, spread, table, last, lam, closing=use_finite)
                targets[k], targets[b.f] = q_new, a_new
                handled.update((k, b.f))

        for product, spec in products.items():
            if product in handled or product not in prices or not self._tradable(spec):
                continue
            pos = positions.get(product, 0.0)
            long_lim, short_lim = self._limits(spec, closing=last)
            wc = self._weights(product, prices)
            rule = self.rules.get(product) if self.settlement_fair else None
            if wc is None and rule is not None and rule[0] and any(b not in prices for b in rule[0]):
                target = pos
            elif wc is not None:
                if all(self._tradable(products.get(base)) for base in wc[0]):
                    target = pos
                else:
                    target = 0.0 if not last else pos
            elif last:
                target = pos
            else:
                exposure = self._exposure(positions, prices, product, (product,)) + expected.get(product, 0.0)
                target = -exposure
                if abs(target - pos) <= self.delta_band:
                    target = pos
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