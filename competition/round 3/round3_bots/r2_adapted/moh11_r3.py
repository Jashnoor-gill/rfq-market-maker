"""moh11: moh9 + the informed-customer defence from R2_V5 (faster detection, and no subsidies while
customers look informed). Everything else is moh9.

moh9: Round 2 dealer (products A-E) = v5 spread books + expected-value-maximising quotes.

DEFAULT: quote_mode "holdunwind" (moh8 pricing) + the hedge-failure brake below. The EV model is kept
selectable (quote_mode="evmax") for grid search: in testing it lost 13-20 per session to the default
against real rival bots, because its cost input ignores how customer flow feeds the spread books.

EV QUOTE MODEL (quote_mode "evmax", markups m are measured against the exchange price, in our favour):
  cost per unit           c = c_hold/unwind + c_risk + c_capacity
    c_hold/unwind  = -max(rich - h, (1 - phi) rich - f_own)            (value of the unit on its own)
    c_risk         = gamma/2 * sum_b sigma_b^2 [ (X_b + w_b d)^2 - X_b^2 ] / qty
                     (one price move of the batch's unhedged base exposure X; A-S style, on BATCH flow)
    c_capacity     = [pen(u_after) - pen(u_before)] / qty,  pen(u) = kappa L (exp(beta (u - u0)) - 1), u > u0
                     (u = |position| / during-session limit; continuous, non-linear, beyond the limit)
  win probability         P(win | m) = 1 / (1 + exp((m - mu_p) / s))       (logistic; mu_p per product)
                          learned online from OUR OWN quote outcomes only (stochastic gradient on the
                          log-likelihood, with a small random dither of the quote for identification)
  objective               maximise (m - c + lam) P(win | m),   lam = value of volume (only while the subsidy
                          budget lasts, see moh8)
  optimum (closed form)   m* = c' + s (1 + W(exp((mu_p - c') / s - 1))),   c' = c - lam,  W = Lambert W
  HEDGE-FAILURE BRAKE: if the base (A/B) exposure stays above alarm_units for 3+ hedge calls in a row
  (hedges rejected or impossible), quote only RFQs whose fill reduces that exposure.

moh8 notes follow.
moh8: Round 2 dealer (products A-E) = v5 spread books + a volume-hunting quote().

Why v5-style quoting can register 0 customer trades with positive PnL: its quotes never go below
break-even (exchange price + about 0.01-0.04). In Round 1 every RFQ was won about 0.10 BETTER than the
exchange price, i.e. rivals paid customers to trade; a break-even floor then wins nothing while the
exchange spread books keep earning. moh8 changes quote() only:
  * dynamic edge per product that keeps tightening while we lose, and may go BELOW break-even (a
    subsidy of up to subsidy_max per unit) to buy customer volume;
  * a hard subsidy budget: total subsidy paid this session may not exceed
    subsidy_budget_frac x current PnL + subsidy_budget_floor, so buying volume cannot sink the PnL;
  * case/format-tolerant parsing of RFQs ("buy", " SELL", quantities as strings);
  * per-interval diagnostics counting every declined RFQ by reason.

The v5 description follows.

Rename to <team_code>_round2.py before submitting (team code only, no institute name).

Offline facts (round 2/r2_data.csv, and the same model ran live in Round 1):
  * A and B are independent Gaussian random walks in price units: sd 0.32 and 0.197 per 0.5 s update.
  * Settlement is exact: C = 2A, D = 2B, E = C + D = 2A + 2B (on SETTLEMENT prices).
  * Exchange prices of formula products trade near their formula on the legs' TRADING prices:
        C = 2A + S_C,   D = 2B + S_D,   E = C + D + S_E
    and S_C, S_D, S_E are three INDEPENDENT AR(1) spreads: phi 0.945 per update, innovation sd 0.036,
    stationary sd 0.11, half-life about 12 updates, all starting at 0. No lead-lag, no drift.

Valuation. Mark every position at its settlement fair value f (formula on the current base prices). Once
the base deltas are hedged, wealth W = cash + sum(q * f) no longer moves with prices, and settlement pays
exactly W. A trade of dq units of product p at price P changes W by -dq * (P - f_p) - fee. So the only
things that create PnL are (i) the gap between trade price and fair, and (ii) fees/penalties.

Spread instruments. Any delta-neutral book is a combination of three "instruments", one per formula
product, each defined by its own settlement rule on its direct legs:
    X_C = +1 C - 2 A      (trades at S_C)
    X_D = +1 D - 2 B      (trades at S_D)
    X_E = +1 E - 1 C - 1 D (trades at S_E)
Positions map one-to-one: q_E = x_E, q_C = x_C - x_E, q_D = x_D - x_E, q_A = -2 x_C, q_B = -2 x_D.
Each instrument's spread is an independent AR(1), so its value function V_k(x, S, time) is solved once by
dynamic programming (backward induction, L1 trade costs = the legs' fees). The book value is the sum of the
three, and the product limits (which couple them, e.g. q_C = x_C - x_E) are enforced when choosing trades.

1. hedge(): choose new instrument positions x' maximising
       sum_k [ -(x'_k - x_k) * S_k + Cont_k(x'_k, S_k) ]  -  exact exchange fees  -  limit breach cost
   by coordinate ascent, then trade every product to the implied positions (bases delta-neutral).
   During the session the 2x interval limits apply; the DP's terminal condition and the closing window
   bring everything inside the end-of-session limits before settlement.
2. quote() (default quote_mode "holdunwind"): one unit is worth the better of holding it, delta-hedged,
   to settlement (locks the mispricing vs settlement fair, minus base hedge fees) and unwinding it at
   the next update (the 1 - phi share of the mispricing that reverts in one step, minus its own fee):
       value = max(rich - hedge_fees, (1 - phi) * rich - own_fee),   rich = mispricing in our favour
       markup = max(-value + min_margin, edge)          (vs the exchange price, as customers measure it)
   The edge adapts per product from our OWN fills: win -> +0.004, loss -> -0.006 (target win rate 60%),
   floor 0.01, cap 0.15. Against tight rivals it stays at 0.01, where equal quotes tie and split the flow;
   the DP book then decides what to keep. Alternatives: quote_mode "marginal" (the fill's marginal value
   to the DP book, v1-v4) and "blend" (blend_w x hold/unwind + rest x marginal; 0.75 never did worse
   than v4 in any simulated field, but gained less against real rival bots).
   Same-side quoted quantity per product is capped at the room to the interval limit plus half a limit
   of "cure room": a fill past the limit is traded back on the exchange at the next update, before the
   next checkpoint, which costs about one fee. Sizes are computed from the post-hedge position.
3. Final update: its prices ARE the settlement prices, so C, D and E are traded to the end-of-session
   limit against their exact settlement values when the gap beats fee + 0.005 (riskless).
4. Guardrails: every call is wrapped; on any error the main pricer falls back to simple positive-EV
   quotes and the hedge to curing limit breaches; errors are printed. An informed-customer guard adds the
   measured adverse move once our own fills' markouts are beyond noise.

Information rules: own fills, public prices and the clock only. Winning quotes of other dealers
(on_customer_result) are NOT used. No memory across sessions.
Imports: numpy and rfq.sdk (plus math/time). No I/O.
"""
import math
import random
import time

import numpy as np

from rfq.sdk import round_lot, round_quote

# ------------------------------------------------------------------------------------------------
# Offline-embedded data
# ------------------------------------------------------------------------------------------------
SETTLEMENT_RULES_TEXT = """product,settlement
A,LAST_PRICE
B,LAST_PRICE
C,A + B
"""
SPREAD_PHI = 0.931
SPREAD_SIGMA = 0.036
SPREAD_MEAN = -0.013
SIGMA_PER_UPDATE = {"A": 0.375, "B": 0.200, "C": 0.434}
DEFAULT_SPECS = {
    "A": {"max": 50, "imax": 100, "pen": 1.0, "fee": 0.01},
    "B": {"max": 50, "imax": 100, "pen": 0.5, "fee": 0.01},
    "C": {"max": 25, "imax": 50, "pen": 1.5, "fee": 0.02},
}
_INF = float("inf")
_DP_CACHE = {}          # offline-model DP tables, keyed by (caps, cost, model); never session data
BOT_VERSION = "moh11 (2026-10-25)"


# ------------------------------------------------------------------------------------------------
# Settlement rules
# ------------------------------------------------------------------------------------------------
def parse_rules(text):
    """{product: None (LAST_PRICE) | (direct weights {ref: w}, const)} in file order."""
    rules = {}
    for line in [l.strip() for l in text.strip().splitlines() if l.strip()][1:]:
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
            else:
                weights[name] = weights.get(name, 0.0) + coef
        rules[product] = ({k: v for k, v in weights.items() if v != 0.0}, const)
    return rules


def expand_rules(rules):
    """Settlement weights in BASE products: E = C + D -> {A: 2, B: 2}."""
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


# ------------------------------------------------------------------------------------------------
# Spread-instrument dynamic programme
# ------------------------------------------------------------------------------------------------
def solve_instrument(cap_d, cap_e, step, cost, pen, phi, sigma, mean, rmax, s_points=81):
    """Backward induction for one hedged spread instrument.

    State (x, S): x = instrument position (grid of `step` lots in [-cap_d, cap_d]); S = its spread.
    One decision per price update: move x -> x' at spread S, earning -(x' - x) * S - cost * |x' - x|.
    After the LAST decision, units beyond the end-of-session cap cost `pen` each at settlement.
    Returns (xgrid, sgrid, cont) with cont[r] = E[ value going forward | positions x', spread S now ]
    when r further decisions follow this one (cont[0] = settlement penalty only).

    V(x, S) = x S + max_x' [cont(x', S) - x' S - cost |x' - x|] is an L1 distance transform in x',
    computed in two linear passes vectorised over S.
    """
    n = int(round(2 * cap_d / step)) + 1
    xgrid = -cap_d + step * np.arange(n, dtype=float)
    sd = sigma / math.sqrt(max(1.0 - phi * phi, 1e-6))
    sgrid = mean + np.linspace(-5.0 * sd, 5.0 * sd, s_points)
    mean_next = mean + phi * (sgrid - mean)
    z = (sgrid[None, :] - mean_next[:, None]) / max(sigma, 1e-9)
    trans = np.exp(-0.5 * z * z)
    trans /= trans.sum(axis=1, keepdims=True)                 # P[S_now -> S_next]
    xs = xgrid[:, None] * sgrid[None, :]
    drop = cost * step
    terminal = -pen * np.maximum(np.abs(xgrid) - cap_e, 0.0)
    cont = [np.repeat(terminal[:, None], s_points, axis=1)]
    for _ in range(rmax):
        f = cont[-1] - xs
        for i in range(1, n):
            np.maximum(f[i], f[i - 1] - drop, out=f[i])
        for i in range(n - 2, -1, -1):
            np.maximum(f[i], f[i + 1] - drop, out=f[i])
        value = xs + f                                        # V at the next decision point
        cont.append(value @ trans.T)                          # expectation over the next spread move
    return xgrid, sgrid, np.array(cont, dtype=np.float32)


class _Instrument:
    """Formula product k hedged by its direct legs: vector +1 k, -w legs."""

    def __init__(self, product, legs, const):
        self.k = product
        self.legs = dict(legs)
        self.const = float(const)
        self.vec = {product: 1.0}
        for ref, w in legs.items():
            self.vec[ref] = self.vec.get(ref, 0.0) - w
        self.table = None


# ------------------------------------------------------------------------------------------------
# Dealer
# ------------------------------------------------------------------------------------------------
class Dealer:
    def __init__(self, edge=0.01, pass_through=0.0, min_margin=0.0, max_markup=1.0,
                 book=True, quote_mode="holdunwind", skew=0.0,
                 phi=SPREAD_PHI, spread_sigma=SPREAD_SIGMA, spread_mean=SPREAD_MEAN,
                 n_intervals=20, ticks_per_interval=10, final_updates=3, rmax=60,
                 fill_prior=(1.0, 4.0), limit_use=1.0, cure_room=0.5, quote_time_budget=0.3,
                 adapt=True, edge_min=0.01, edge_max=0.15, adapt_up=0.004, adapt_down=0.004,
                 adapt_be_max=0.05,
                 tox_guard=True, tox_prior_n=4.0, tox_z=1.0, tox_max_sigma=1.0, verbose=True, tox_kill=True,
                 final_trade=True, final_margin=0.005, blend_w=0.5,
                 volume_mode=True, subsidy_max=0.05, subsidy_budget_frac=0.3, subsidy_budget_floor=2.0,
                 ev_mu0=0.02, ev_s0=0.02, ev_lr_mu=0.3, ev_lr_s=0.3, ev_s_min=0.003, ev_s_max=0.10,
                 ev_dither=0.004, vol_lambda=0.0, risk_gamma=0.0, cap_kappa=0.01, cap_beta=6.0, cap_u0=1.0,
                 alarm_units=10.0, alarm_calls=3, seed=7):
        # Quoting (markups in price units, measured against the exchange price as customers do).
        self.edge = float(edge)                    # starting target markup for a fill worth exactly fair
        self.pass_through = float(pass_through)    # share of a fill's extra value given to the customer
        self.min_margin = float(min_margin)        # never quote below break-even + this
        # Adaptive edge, per product, from OWN fills only: each scored quote we win raises the target edge by
        # adapt_up, each one we lose lowers it by adapt_down, so the win rate settles near
        # adapt_down / (adapt_up + adapt_down) = 60%. Against tight rivals it stays at the 0.01 floor, where
        # equal quotes tie and split the flow; it only climbs when we win far too easily (soft rivals).
        # Only quotes whose break-even was <= adapt_be_max are scored: losing an RFQ we priced wide on
        # purpose (the fill was bad for the book) says nothing about the competition.
        self.adapt = bool(adapt)
        self.edge_min, self.edge_max = float(edge_min), float(edge_max)
        self.adapt_up, self.adapt_down = float(adapt_up), float(adapt_down)
        self.adapt_be_max = float(adapt_be_max)
        self.max_markup = float(max_markup)
        self.quote_mode = str(quote_mode)          # "marginal" (DP value) or "fixed" (fair +- edge)
        self.skew = float(skew)                    # fixed mode: markup cut per unit of |x| reduced / cap
        # Book: True = trade spreads on the exchange with the DP; False = hold what customers give us.
        self.book = bool(book)
        self.phi, self.spread_sigma, self.spread_mean = float(phi), float(spread_sigma), float(spread_mean)
        self.n_intervals, self.ticks = int(n_intervals), int(ticks_per_interval)
        self.final_updates, self.rmax = int(final_updates), int(rmax)
        self.fill_prior = tuple(float(v) for v in fill_prior)
        self.limit_use = float(limit_use)          # share of the interval limit quotes may use
        # Extra room beyond the limit, as a share of it: a fill past the limit is traded back on the
        # exchange at the next update (always accepted, since it reduces the breach), long before the
        # next interval checkpoint, so it costs about one fee rather than a penalty.
        self.cure_room = float(cure_room)
        self.quote_time_budget = float(quote_time_budget)
        self.tox_guard, self.tox_prior_n = bool(tox_guard), max(float(tox_prior_n), 1.0)
        self.tox_z, self.tox_max_sigma = float(tox_z), float(tox_max_sigma)
        # From R2_V5: once our fills show informed flow, stop paying subsidies on top of the premium.
        self.tox_kill = bool(tox_kill)

        try:
            self.rules = parse_rules(SETTLEMENT_RULES_TEXT)
        except Exception:
            self.rules = {}
        try:
            self.expanded = expand_rules(self.rules)
        except Exception:
            self.expanded = {}

        # Session state: prices, clock and OWN quotes/fills only.
        self.instruments = []
        self.spec_key = None
        self.interval_id = None
        self.close_pv0 = None
        self.live = {}               # order_id -> (product, side, qty, markup, breakeven) quoted this interval
        self.prev_live = {}          # last interval's quotes (their fills arrive after the next roll)
        self.won_ids = set()         # order ids of our customer fills not yet scored
        self.edge_p = {}             # product -> adaptive target edge
        self.quoted_n = 0            # own quotes that went into a match
        self.filled_n = 0            # own customer fills
        self.price_hist = {}         # price_version -> prices (recent), for markouts
        self.tox_pending = []
        self.tox_sum, self.tox_n = 0.0, 0
        # Diagnostics: one line per interval (cheap), and the first few errors with their location, so a
        # silent failure can never again look like "the bot just doesn't trade".
        self.verbose = bool(verbose)
        # Final update: trade C, D, E against their exact settlement values (see _final_targets).
        self.final_trade, self.final_margin = bool(final_trade), float(final_margin)
        self.blend_w = float(blend_w)              # quote_mode "blend": weight of the hold/unwind price
        # moh8 volume mode: while we keep losing RFQs the adaptive edge may fall to -subsidy_max, i.e. below
        # break-even; the total subsidy is capped by a budget tied to the session's PnL.
        self.volume_mode = bool(volume_mode)
        self.subsidy_max = max(float(subsidy_max), 0.0)
        self.subsidy_budget_frac = max(float(subsidy_budget_frac), 0.0)
        self.subsidy_budget_floor = max(float(subsidy_budget_floor), 0.0)
        if self.volume_mode:
            self.edge_min = -self.subsidy_max
        self.subsidy_spent = 0.0          # sum over our fills of qty x (break-even - markup), when positive
        self.pnl_now = 0.0
        self.declined = {}                # reason -> count since the last summary line
        # EV model: logistic win curve per product (mu) with a shared width (s), learned from own quotes.
        self.ev_mu0, self.ev_s = float(ev_mu0), float(ev_s0)
        self.ev_lr_mu, self.ev_lr_s = float(ev_lr_mu), float(ev_lr_s)
        self.ev_s_min, self.ev_s_max = float(ev_s_min), float(ev_s_max)
        self.ev_dither, self.vol_lambda = float(ev_dither), float(vol_lambda)
        self.ev_mu = {}
        self.rng = random.Random(seed)
        # Skew terms: risk aversion on the batch's one-move variance, and the soft capacity penalty.
        self.risk_gamma = float(risk_gamma)
        self.cap_kappa, self.cap_beta, self.cap_u0 = float(cap_kappa), float(cap_beta), float(cap_u0)
        self._tgt, self._batch_x = {}, {}
        # Hedge-failure brake.
        self.alarm_units, self.alarm_calls = float(alarm_units), int(alarm_calls)
        self.bad_hedges, self.alarm = 0, False
        self.errors = {"quote": 0, "hedge": 0}
        self.fallback_quotes = 0

        # Pre-solve the DP tables for the published specs, both with the 2x interval-limit tier and
        # without it (an exchange that only sends max_long/max_short), so no live call has to solve them
        # (a solve takes ~0.1-0.2 s per instrument; the constructor has 10 s, a call only 1 s).
        for tier in (False, True):
            try:
                specs = {}
                for p, s in DEFAULT_SPECS.items():
                    spec = {"max_long": s["max"], "max_short": s["max"], "fee_per_unit": s["fee"], "lot_size": 1,
                            "breach_penalty_per_unit": s["pen"], "tradable_against_exchange": True}
                    if tier:
                        spec["interval_max_long"] = spec["interval_max_short"] = s["imax"]
                    specs[p] = spec
                self._sync(specs)
            except Exception as exc:
                self.instruments = []
                self._report("init", exc)
        # Warm-up: run the optimiser and pricing once on synthetic data so the first live call does not
        # pay one-time numpy setup costs (measured ~200 ms); the constructor has 10 s, a call only 1 s.
        try:
            wp = {"A": 100.0, "B": 50.0, "C": 150.1}
            wprod = {k: {"max_long": v["max"], "max_short": v["max"], "interval_max_long": v["imax"],
                         "interval_max_short": v["imax"], "fee_per_unit": v["fee"], "lot_size": 1,
                         "tick_size": 0.01, "breach_penalty_per_unit": v["pen"], "tradable_against_exchange": True}
                     for k, v in DEFAULT_SPECS.items()}
            wpos = {k: 0.0 for k in wp}
            self._optimise(wpos, wp, wprod, 40, False, True)
            winsts = {i.k: i for i in self.instruments}
            wspr = {k: self._spread(i, wp) for k, i in winsts.items()}
            for k in wp:
                self._markup(k, "BUY", 4.0, wp, wprod, wpos, {}, winsts, wspr, 40)
        except Exception:
            pass
        self.spec_key = None
        self._say(f"ready: {len(self.instruments)} spread books "
                  f"({', '.join(i.k for i in self.instruments) or 'none'}), start edge {self.edge}, "
                  f"adaptive={self.adapt}")

    # ============================================================================================
    # Diagnostics
    # ============================================================================================
    def _say(self, text):
        if self.verbose:
            print(f"[{BOT_VERSION}] {text}", flush=True)

    def _report(self, where, exc):
        """Count an error; print the first few with the line it came from (no imports needed)."""
        if where in self.errors:
            self.errors[where] += 1
        count = self.errors.get(where, 1)
        if count <= 3 or count in (10, 100, 1000):
            tb, frames = exc.__traceback__, []
            while tb is not None:
                frames.append(f"{tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
                tb = tb.tb_next
            self._say(f"ERROR #{count} in {where}(): {type(exc).__name__}: {exc} at {' > '.join(frames[-4:])}")

    def _summary(self, iid):
        edges = " ".join(f"{p}={e:.3f}" for p, e in sorted(self.edge_p.items())) or f"all={self.edge:.3f}"
        why = " ".join(f"{k}={v}" for k, v in sorted(self.declined.items())) or "none"
        if self.quote_mode == "evmax":
            edges = "win-curve mu " + " ".join(f"{p}={m:.3f}" for p, m in sorted(self.ev_mu.items())) + \
                    f" s={self.ev_s:.3f}"
        self._say(f"interval {iid}: quotes into matches so far {self.quoted_n}, customer fills {self.filled_n}, "
                  f"edge {edges}, subsidy spent {self.subsidy_spent:.2f} (budget left {self._budget_left():.2f}), "
                  f"declined: {why}, errors quote/hedge {self.errors['quote']}/{self.errors['hedge']}")
        self.declined = {}

    # ============================================================================================
    # Helpers
    # ============================================================================================
    @staticmethod
    def _num(x, default=0.0):
        try:
            x = float(x)
            return x if math.isfinite(x) else default
        except Exception:
            return default

    @staticmethod
    def _lim(spec, closing):
        """(long, short) limit: end-of-session when closing, else the during-session (interval) limit."""
        def get(key, fallback):
            v = spec.get(key, fallback)
            return _INF if v is None else abs(float(v))
        if closing:
            return get("max_long", None), get("max_short", None)
        return (get("interval_max_long", spec.get("max_long")),
                get("interval_max_short", spec.get("max_short")))

    @staticmethod
    def _sym(spec, closing):
        long_, short = Dealer._lim(spec, closing)
        return min(long_, short)

    def _fee(self, spec, price):
        return self._num(spec.get("fee_per_unit")) + abs(price) * self._num(spec.get("fee_rate"))

    @staticmethod
    def _tradable(spec):
        return bool(spec) and spec.get("tradable_against_exchange", True) is not False

    def _lot(self, spec):
        lot = self._num((spec or {}).get("lot_size", 1), 1.0)
        return lot if lot > 0 else 1.0

    def _fair(self, product, prices):
        rule = self.expanded.get(product)
        if not rule or not all(b in prices for b in rule[0]):
            return prices[product]
        return rule[1] + sum(w * prices[b] for b, w in rule[0].items())

    # ============================================================================================
    # Instruments and DP tables
    # ============================================================================================
    def _sync(self, products):
        """(Re)build instruments for every formula product whose legs are all tradable; solve DPs."""
        key = tuple(sorted((p, tuple(sorted((k, str(v)) for k, v in s.items() if k != "initial_price")))
                           for p, s in products.items()))
        if key == self.spec_key:
            return
        insts = []
        for product, rule in self.rules.items():
            if rule is None or product not in products:
                continue
            legs, const = rule
            if not legs or not all(r in products and r != product for r in legs):
                continue
            if not all(self._tradable(products[p]) for p in [product, *legs]):
                continue
            insts.append(_Instrument(product, legs, const))
        for inst in insts:
            specs = {p: products[p] for p in inst.vec}
            lot = self._lot(specs[inst.k])
            # Capacity: the instrument's own limit and room for each leg (|w| units of leg per unit).
            cap_d = min(self._sym(specs[p], False) / abs(w) for p, w in inst.vec.items())
            cap_e = min(self._sym(specs[p], True) / abs(w) for p, w in inst.vec.items())
            cap_d = 50.0 * lot if not math.isfinite(cap_d) else cap_d
            cap_e = cap_d if not math.isfinite(cap_e) else min(cap_e, cap_d)
            step = lot * max(1, int(math.ceil(2 * cap_d / lot / 120)))
            cap_d = step * math.floor(cap_d / step + 1e-9)
            cost = sum(abs(w) * self._num(specs[p].get("fee_per_unit")) for p, w in inst.vec.items())
            # Terminal cost per unit past the end-of-session cap. A fixed large value (not the spec's
            # penalty) keeps the DP cache key independent of penalty settings, so an unexpected penalty
            # never forces a re-solve inside a live call; the DP only needs it to dominate any spread edge.
            pen = 5.0 + cost
            dkey = (cap_d, cap_e, step, round(cost, 6), round(pen, 6), self.phi, self.spread_sigma,
                    self.spread_mean, self.rmax)
            if dkey not in _DP_CACHE:
                if len(_DP_CACHE) > 12:
                    _DP_CACHE.clear()
                _DP_CACHE[dkey] = solve_instrument(cap_d, cap_e, step, cost, pen, self.phi, self.spread_sigma,
                                                   self.spread_mean, self.rmax)
            inst.xgrid, inst.sgrid, inst.table = _DP_CACHE[dkey]
            inst.cap_d, inst.cap_e, inst.step, inst.cost, inst.pen = cap_d, cap_e, step, cost, pen
            inst.s0 = float(inst.sgrid[0])
            inst.ds = float(inst.sgrid[1] - inst.sgrid[0])
        self.instruments = insts
        self.spec_key = key

    def _cont(self, inst, r, s, x):
        """Continuation value of instrument positions x (array) at spread s with r decisions left."""
        table = inst.table[min(max(r, 0), len(inst.table) - 1)]
        u = min(max((s - inst.s0) / inst.ds, 0.0), len(inst.sgrid) - 1.0)
        i0 = int(u)
        i1 = min(i0 + 1, len(inst.sgrid) - 1)
        col = table[:, i0] * (1.0 - (u - i0)) + table[:, i1] * (u - i0)
        x = np.asarray(x, dtype=float)
        val = np.interp(x, inst.xgrid, col)               # clamps to the boundary value outside the grid
        # Beyond the grid the extra units are traded back at the next update: a long unit is sold at the
        # expected next spread (earning +S'), a short one bought back (paying S'), each for one cost.
        # On the last decision they would sit at settlement instead and pay the breach penalty.
        if r <= 0:
            return val - np.maximum(np.abs(x) - inst.cap_d, 0.0) * inst.pen
        s_next = self.spread_mean + self.phi * (s - self.spread_mean)
        above = np.maximum(x - inst.cap_d, 0.0)
        below = np.maximum(-inst.cap_d - x, 0.0)
        return val + above * (s_next - inst.cost - 0.01) + below * (-s_next - inst.cost - 0.01)

    def _spread(self, inst, prices):
        return prices[inst.k] - inst.const - sum(w * prices[r] for r, w in inst.legs.items())

    def _to_x(self, positions):
        """Instrument positions implied by product positions (later formulas first: E before C, D)."""
        x = {}
        for inst in reversed(self.instruments):
            xk = positions.get(inst.k, 0.0)
            for other in self.instruments:
                if other.k in x and inst.k in other.vec and other.k != inst.k:
                    xk -= x[other.k] * other.vec[inst.k]
            x[inst.k] = xk
        return x

    def _to_q(self, x, products):
        """Delta-neutral product positions for instrument positions x (bases carry the hedge legs)."""
        q = {p: 0.0 for p in products}
        for inst in self.instruments:
            for p, w in inst.vec.items():
                q[p] = q.get(p, 0.0) + w * x.get(inst.k, 0.0)
        return q

    # ============================================================================================
    # Clock
    # ============================================================================================
    def _observe(self, market):
        pv = market.get("price_version")
        iid = market.get("interval_id")
        closing = bool(market.get("closing", False))
        if iid != self.interval_id and not closing:
            self._roll()
            if self.interval_id is not None:
                self._summary(iid)
            self.interval_id = iid
        if closing and self.close_pv0 is None:
            self._roll()
            self._summary("closing")
            self.close_pv0 = pv if isinstance(pv, int) else None
        if isinstance(pv, int) and pv not in self.price_hist:
            self.price_hist[pv] = dict(market.get("prices") or {})
            if len(self.price_hist) > 40:
                for old in sorted(self.price_hist)[:-40]:
                    del self.price_hist[old]
            self._resolve_markouts()

    def _roll(self):
        """New interval: count last interval's quotes and score the interval before it for the edge.

        Fills of a match arrive just AFTER the next interval's first quote() (which is when this runs),
        so the quotes of the interval before last are the latest ones whose fills are all known.
        """
        self.quoted_n += len(self.live)
        if self.adapt:
            for oid, entry in self.prev_live.items():
                product, be = entry[0], entry[4]
                if be is None or be > self.adapt_be_max:
                    continue
                e = self.edge_p.get(product, self.edge)
                e = e + self.adapt_up if oid in self.won_ids else e - self.adapt_down
                self.edge_p[product] = min(max(e, self.edge_min), self.edge_max)
        if self.quote_mode == "evmax":
            for oid, entry in self.prev_live.items():
                if entry[3] is not None and entry[3] < 0.5:
                    self._update_ev(entry[0], float(entry[3]), oid in self.won_ids)
        self.won_ids.difference_update(self.prev_live)
        if len(self.won_ids) > 2000:
            self.won_ids = set()
        self.prev_live = self.live
        self.live = {}

    def _remaining(self, market):
        """Decisions left after this one, until settlement."""
        pv = market.get("price_version")
        if market.get("closing"):
            if self.close_pv0 is not None and isinstance(pv, int):
                return max(self.final_updates - (pv - self.close_pv0), 0)
            return self.final_updates
        last = self.n_intervals * self.ticks + 1 + self.final_updates
        if isinstance(pv, int):
            return max(last - pv, self.final_updates + 1)
        return self.rmax

    # ============================================================================================
    # Book optimisation
    # ============================================================================================
    def _optimise(self, positions, prices, products, rem, closing, trade_book):
        """Best target product positions. Coordinate ascent over instrument positions."""
        last = closing and rem <= 0
        names = [p for p in products if p in prices]
        idx = {p: i for i, p in enumerate(names)}
        q0 = np.array([positions.get(p, 0.0) for p in names])
        fee = np.array([self._fee(products[p], prices[p]) if self._tradable(products[p]) else 0.0
                        for p in names])
        lim_long = np.array([self._lim(products[p], last)[0] for p in names])
        lim_short = np.array([self._lim(products[p], last)[1] for p in names])
        # Breach cost per unit: far above any spread edge, so limits act as hard constraints.
        breach = np.array([10.0 + 3.0 * self._num(products[p].get("breach_penalty_per_unit"))
                           for p in names])
        insts = [i for i in self.instruments if i.k in idx and all(p in idx for p in i.vec)]
        x0 = self._to_x(positions)
        spreads = {i.k: self._spread(i, prices) for i in insts}
        vec = {i.k: np.array([i.vec.get(p, 0.0) for p in names]) for i in insts}
        # Products outside any instrument and not a leg: flatten (they have no hedge here).
        loose = np.array([1.0 if (p not in [i.k for i in insts] and not any(p in i.vec for i in insts))
                          else 0.0 for p in names])

        def base_target(x):
            q = np.zeros(len(names))
            for i in insts:
                q += vec[i.k] * x[i.k]
            # Base residual delta is hedged to zero; loose products are flattened (held on the last update).
            if last:
                q = np.where(loose > 0, q0, q)
            return q

        def objective(qs, xk_vals, k):
            """Total value for candidate rows qs (n_cand x products) where instrument k takes xk_vals."""
            val = -np.abs(qs - q0) @ fee
            over = np.maximum(qs - lim_long, 0.0) + np.maximum(-lim_short - qs, 0.0)
            val -= over @ breach
            return val

        x = {i.k: float(x0.get(i.k, 0.0)) for i in insts}
        if not trade_book:
            # Hold instrument inventory; only cure breaches (book products) and neutralise deltas.
            for i in insts:
                xi = x[i.k]
                cap = i.cap_e if last else i.cap_d
                x[i.k] = min(max(xi, -cap), cap)
        for sweep in range(3 if trade_book else 2):
            changed = False
            for i in insts:
                k = i.k
                if trade_book:
                    cand = np.unique(np.concatenate([i.xgrid, [x0.get(k, 0.0), x[k]]]))
                else:
                    cap = i.cap_e if last else i.cap_d
                    cand = np.unique(np.array([x0.get(k, 0.0), x[k], min(max(x0.get(k, 0.0), -cap), cap)]))
                rest = {kk: v for kk, v in x.items() if kk != k}
                q_rest = base_target({**rest, k: 0.0})
                qs = q_rest[None, :] + cand[:, None] * vec[k][None, :]
                val = objective(qs, cand, k)
                if trade_book:
                    # Spread captured now plus the DP value of holding the new position from here on.
                    val += -(cand - x0.get(k, 0.0)) * spreads[k]
                    val += self._cont(i, rem, spreads[k], cand)
                else:
                    # Holding: penalise instrument units beyond the caps at the cost of curing them.
                    cap = i.cap_e if last else i.cap_d
                    val -= np.maximum(np.abs(cand) - cap, 0.0) * 5.0
                best = float(cand[int(np.argmax(val))])
                if abs(best - x[k]) > 1e-9:
                    x[k] = best
                    changed = True
            if not changed:
                break
        q = base_target(x)
        return {p: float(q[idx[p]]) for p in names}

    # ============================================================================================
    # 1. QUOTING
    # ============================================================================================
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception as exc:
            self._report("quote", exc)
            try:
                return self._safe_quote(orders, market, portfolio)
            except Exception as exc2:
                self._report("quote", exc2)
                try:
                    return {o["order_id"]: None for o in orders or [] if isinstance(o, dict) and "order_id" in o}
                except Exception:
                    return {}

    def _safe_quote(self, orders, market, portfolio):
        """Fallback if the main pricer fails: simple, always-positive-EV quotes.

        Ask = max(exchange, fair) + 3 fees + 0.05, bid = min(exchange, fair) - (3 fees + 0.05), so a fill
        beats both the exchange price and the settlement value; declined if the fill could take the
        product past its interval limit. Keeps the bot trading customers instead of going silent.
        """
        if not orders or market.get("closing"):
            return {}
        products = market.get("products") or {}
        prices = market.get("prices") or {}
        positions = (portfolio or {}).get("positions") or {}
        quotes = {}
        for o in orders:
            oid = o.get("order_id")
            try:
                product, side, qty = o["product_id"], self._side(o), float(o["quantity"])
                if side is None:
                    quotes[oid] = None
                    continue
                spec, ref = products[product], float(prices[product])
                try:
                    fair = float(self._fair(product, prices))
                except Exception:
                    fair = ref
                pad = 3.0 * self._fee(spec, ref) + 0.05
                long_, short = self._lim(spec, False)
                pos = self._num(positions.get(product, 0.0))
                if side == "BUY":
                    price, ok = max(ref, fair) + pad, pos - qty >= -short
                else:
                    price, ok = min(ref, fair) - pad, pos + qty <= long_
                tick = self._num(spec.get("tick_size"), 0.01) or 0.01
                price = round_quote(price, tick, side)
                quotes[oid] = float(price) if ok and math.isfinite(price) and price > 0 else None
                if quotes[oid] is not None:
                    self.fallback_quotes += 1
            except Exception:
                if oid is not None:
                    quotes[oid] = None
        return quotes

    @staticmethod
    def _lambert_w(z):
        """Principal branch W(z) for z >= 0 (w e^w = z), Newton iterations."""
        if z <= 0.0:
            return 0.0
        w = math.log1p(z) if z < 3.0 else math.log(z) - math.log(max(math.log(z), 1e-12))
        for _ in range(30):
            ew = math.exp(w)
            f = w * ew - z
            step = f / (ew * (w + 1.0))
            w -= step
            if abs(step) < 1e-10 * (1.0 + abs(w)):
                break
        return w

    def _win_prob(self, product, m):
        mu, s = self.ev_mu.get(product, self.ev_mu0), self.ev_s
        x = max(min((m - mu) / s, 50.0), -50.0)
        return 1.0 / (1.0 + math.exp(x))

    def _ev_markup(self, product, cost):
        """argmax_m (m - cost) * P(win | m) for the logistic curve: closed form via Lambert W."""
        mu, s = self.ev_mu.get(product, self.ev_mu0), self.ev_s
        arg = min((mu - cost) / s - 1.0, 700.0)
        return cost + s * (1.0 + self._lambert_w(math.exp(arg)))

    def _cap_pen(self, pos, limit):
        """Continuous capacity cost of holding |pos| against a limit (0 up to cap_u0 x limit)."""
        if not (limit > 0 and math.isfinite(limit)):
            return 0.0
        u = abs(pos) / limit
        if u <= self.cap_u0:
            return 0.0
        return self.cap_kappa * limit * (math.exp(min(self.cap_beta * (u - self.cap_u0), 50.0)) - 1.0)

    def _base_exposure(self, positions):
        """Exposure to each base product (A, B) implied by all positions, via the settlement weights."""
        out = {}
        for p, q in positions.items():
            rule = self.expanded.get(p)
            weights = rule[0] if rule else {p: 1.0}
            for b, w in weights.items():
                out[b] = out.get(b, 0.0) + w * q
        return out

    def _update_ev(self, product, markup, won):
        """One stochastic-gradient step on the logistic log-likelihood (natural scaling by s)."""
        mu, s = self.ev_mu.get(product, self.ev_mu0), self.ev_s
        p = self._win_prob(product, markup)
        y = 1.0 if won else 0.0
        mu += self.ev_lr_mu * (y - p) * s
        s += self.ev_lr_s * (y - p) * (markup - mu) * 0.1
        self.ev_mu[product] = min(max(mu, -0.3), 0.5)
        self.ev_s = min(max(s, self.ev_s_min), self.ev_s_max)

    @staticmethod
    def _side(order):
        """Customer side as "BUY"/"SELL" whatever the case or spacing; None if unusable."""
        side = str((order or {}).get("side", "")).strip().upper()
        return side if side in ("BUY", "SELL") else None

    def _decline(self, reason):
        self.declined[reason] = self.declined.get(reason, 0) + 1

    def _budget_left(self):
        """Subsidy we may still spend this session: a share of what we have earned, plus a small floor."""
        return self.subsidy_budget_frac * max(self.pnl_now, 0.0) + self.subsidy_budget_floor - self.subsidy_spent

    def _context(self, market, portfolio):
        products = market.get("products") or {}
        prices = {}
        for p, v in (market.get("prices") or {}).items():
            v = self._num(v, None)
            if v is not None and v > 0 and p in products:
                prices[p] = v
        positions = {p: self._num(v) for p, v in ((portfolio or {}).get("positions") or {}).items()}
        self._sync(products)
        return prices, products, positions

    def _fill_rate(self):
        a, b = self.fill_prior
        return (self.filled_n + a) / (self.quoted_n + a + b)

    def _dx(self, product, d):
        """Instrument position changes caused by d units of `product` (customer fill), plus base deltas."""
        x0 = self._to_x({})
        x1 = self._to_x({product: d})
        return {k: x1[k] - x0.get(k, 0.0) for k in x1}

    def _quote(self, orders, market, portfolio):
        started = time.perf_counter()
        self._observe(market)
        if not orders or market.get("closing"):
            return {}
        prices, products, positions = self._context(market, portfolio)
        self.pnl_now = self._num((portfolio or {}).get("pnl"), self.pnl_now)
        rem = self._remaining(market)
        insts = {i.k: i for i in self.instruments if i.k in prices and all(p in prices for p in i.vec)}
        spreads = {k: self._spread(i, prices) for k, i in insts.items()}
        # hedge() runs right after quote() on every update and can move the book a lot (e.g. flip a full
        # spread position just before the match). Value fills and size quotes against where the book will
        # be after that hedge, not where it is now; the capacity guard below uses the worse of the two.
        try:
            target = self._optimise(positions, prices, products, rem, False, self.book)
        except Exception:
            target = dict(positions)
        x_now = self._to_x(target)
        self._tgt = target
        f_hat_b = self._fill_rate()
        bx = {}
        for o in orders:
            try:
                sd = self._side(o)
                if sd is None or o["product_id"] not in prices:
                    continue
                d0 = -float(o["quantity"]) if sd == "BUY" else float(o["quantity"])
                for b, w in self._base_exposure({o["product_id"]: d0}).items():
                    bx[b] = bx.get(b, 0.0) + f_hat_b * w
            except Exception:
                continue
        self._batch_x = bx

        # Expected flow of the batch (own fill rate x every RFQ we are likely to quote), in instruments.
        f_hat = self._fill_rate()
        flow = {}
        for o in orders:
            try:
                d = -float(o["quantity"]) if self._side(o) == "BUY" else float(o["quantity"])
                for k, v in self._dx(o["product_id"], d).items():
                    flow[k] = flow.get(k, 0.0) + f_hat * v
            except Exception:
                continue
        x_ref = {k: x_now.get(k, 0.0) + 0.5 * flow.get(k, 0.0) for k in insts}

        cache, quotes, groups = {}, {}, {}
        for o in orders:
            oid = o.get("order_id") if isinstance(o, dict) else None
            try:
                if time.perf_counter() - started > self.quote_time_budget:
                    quotes[oid] = None
                    self._decline("time_budget")
                    continue
                product, side, qty = o["product_id"], self._side(o), float(o["quantity"])
                spec = products.get(product)
                if product not in prices or not spec:
                    quotes[oid] = None
                    self._decline("no_price_or_spec")
                    continue
                if side is None or not qty > 0:
                    quotes[oid] = None
                    self._decline("bad_side_or_qty")
                    continue
                ck = (product, side, qty)
                if ck not in cache:
                    cache[ck] = self._markup(product, side, qty, prices, products, positions, x_ref,
                                             insts, spreads, rem)
                markup, be = cache[ck]
                if markup is None:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self._decline("too_wide")
                    continue
                groups.setdefault((product, side), []).append((markup, qty, oid, be))
            except Exception:
                if oid is not None:
                    quotes[oid] = None
                    self._decline("bad_input")

        # Capacity guard: if every same-side quote filled at one match, the product may go at most
        # cure_room x its interval limit past that limit; the excess is traded back on the exchange at the
        # next update, before the next checkpoint (its cost is in the fill's value). Most attractive
        # (lowest markup = highest value to us) first.
        for (product, side), items in groups.items():
            spec = products[product]
            long_, short = self._lim(spec, False)
            now, after = positions.get(product, 0.0), target.get(product, positions.get(product, 0.0))
            limit = short if side == "BUY" else long_
            # Customer BUY makes us sell (position falls): the binding case is the lower of now/after-hedge.
            pos = min(now, after) if side == "BUY" else max(now, after)
            # Under a hedge alarm, no cure room: fills past the limit could not be traded back.
            cure = 0.0 if self.alarm else self.cure_room
            room = (pos + short if side == "BUY" else long_ - pos) * self.limit_use + cure * limit
            if not math.isfinite(room):
                room = _INF
            tick = self._num(spec.get("tick_size"), 0.01) or 0.01
            ref = prices[product]
            for markup, qty, oid, be in sorted(items, key=lambda t: t[0]):
                if self.alarm:
                    # Hedges are failing: only take fills that shrink the unhedged base exposure.
                    d_fill = -qty if side == "BUY" else qty
                    now_x = self._base_exposure(positions)
                    add_x = self._base_exposure({product: d_fill})
                    if sum(abs(now_x.get(b, 0.0) + v) for b, v in add_x.items()) >= \
                            sum(abs(now_x.get(b, 0.0)) for b in add_x):
                        quotes[oid] = None
                        self.live.pop(oid, None)
                        self._decline("hedge_alarm")
                        continue
                if qty > room + 1e-9:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    self._decline("position_limit")
                    continue
                price = round_quote(ref + markup if side == "BUY" else ref - markup, tick, side)
                if not (math.isfinite(price) and price > 0):
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    continue
                room -= qty
                quotes[oid] = float(price)
                self.live[oid] = (product, side, qty, markup, be)
        return quotes

    def _markup(self, product, side, qty, prices, products, positions, x_ref, insts, spreads, rem):
        """(markup vs the exchange price, or None to decline; break-even markup) for one RFQ."""
        spec = products[product]
        edge = self.edge_p.get(product, self.edge) if self.adapt else self.edge
        d = -qty if side == "BUY" else qty                 # our position change if we win
        ref = prices[product]
        fair = self._fair(product, prices)
        # Cash vs settlement fair at zero markup: we sell at ref (BUY) or buy at ref (SELL).
        value = -d * (ref - fair)
        dx = self._dx(product, d)
        # Base legs that must be traded to stay delta-neutral after the fill.
        q_before = self._to_q({k: x_ref.get(k, 0.0) for k in insts}, prices)
        q_after = self._to_q({k: x_ref.get(k, 0.0) + dx.get(k, 0.0) for k in insts}, prices)
        q_before[product] = q_before.get(product, 0.0)
        hedge_trade = {}
        for p in prices:
            change = q_after.get(p, 0.0) - q_before.get(p, 0.0) - (d if p == product else 0.0)
            if abs(change) > 1e-12:
                hedge_trade[p] = change
        for p, change in hedge_trade.items():
            pspec = products.get(p)
            if self._tradable(pspec):
                value -= self._fee(pspec, prices[p]) * abs(change)
            else:
                value -= 1.0 * abs(change)
        if self.quote_mode == "evmax":
            sign = 1.0 if side == "BUY" else -1.0
            rich = sign * (ref - fair)
            own_fee = self._fee(spec, ref)
            rule = self.expanded.get(product)
            base_w = rule[0] if rule else {product: 1.0}
            hedge_fee = sum(abs(w) * self._fee(products[b], prices[b])
                            for b, w in base_w.items() if b in products and b in prices)
            cost = -max(rich - hedge_fee, (1.0 - self.phi) * rich - own_fee)
            # Risk skew: one price move on the batch's unhedged base exposure (quadratic, A-S style).
            if self.risk_gamma > 0.0:
                var = 0.0
                for b, w in base_w.items():
                    x0 = self._batch_x.get(b, 0.0)
                    var += SIGMA_PER_UPDATE.get(b, 0.003 * prices.get(b, ref)) ** 2 * ((x0 + w * d) ** 2 - x0 ** 2)
                cost += 0.5 * self.risk_gamma * var / qty
            # Capacity skew: continuous, non-linear cost of going past the during-session limit.
            long_, short = self._lim(spec, False)
            lim = long_ if d > 0 else short
            q0 = self._tgt.get(product, positions.get(product, 0.0))
            cost += (self._cap_pen(q0 + d, lim) - self._cap_pen(q0, lim)) / qty
            breakeven = cost
            lam = self.vol_lambda if (self.volume_mode and self._budget_left() > 0.0) else 0.0
            markup = self._ev_markup(product, cost - lam)
            if self.ev_dither > 0.0:
                markup += self.rng.uniform(-self.ev_dither, self.ev_dither)
            markup = max(markup, cost - lam, -self.subsidy_max)
            markup += self._tox_premium(product, ref)
            if not math.isfinite(markup) or markup > self.max_markup:
                return None, breakeven
            return markup, breakeven
        if self.quote_mode == "blend":
            # Average of the two valuations below: the stand-alone hold/unwind price and the book's
            # marginal-value price (both already include this order's hedge-leg fees where relevant).
            saved = self.quote_mode
            try:
                self.quote_mode = "holdunwind"
                m_hu, be_hu = self._markup(product, side, qty, prices, products, positions, x_ref, insts, spreads, rem)
                self.quote_mode = "marginal"
                m_mg, be_mg = self._markup(product, side, qty, prices, products, positions, x_ref, insts, spreads, rem)
            finally:
                self.quote_mode = saved
            if m_hu is None or m_mg is None:
                return None, be_hu if be_hu is not None else be_mg
            w = self.blend_w
            return w * m_hu + (1.0 - w) * m_mg, w * be_hu + (1.0 - w) * be_mg
        if self.quote_mode == "holdunwind":
            # Value of one unit on its own, ignoring the book: the better of (a) holding it, delta-hedged,
            # to settlement, which locks the full mispricing `rich` vs settlement fair at the cost of the
            # base hedge fees, and (b) unwinding it at the next update, which captures only the (1 - phi)
            # share of `rich` that reverts in one step, at the product's own fee.
            sign = 1.0 if side == "BUY" else -1.0               # +1: we sell to the customer
            rich = sign * (ref - fair)
            own_fee = self._fee(spec, ref)
            rule = self.expanded.get(product)
            base_w = rule[0] if rule else {product: 1.0}
            hedge_fee = sum(abs(w) * self._fee(products[b], prices[b])
                            for b, w in base_w.items() if b in products and b in prices)
            unit = max(rich - hedge_fee, (1.0 - self.phi) * rich - own_fee)
            breakeven = -unit
            if (self.volume_mode and edge < 0.0 and self._budget_left() > 0.0
                    and not (self.tox_kill and self._tox_premium(product, ref) > 0.0)):
                # Subsidy: quote |edge| below break-even (the customer gets a better price than our cost),
                # never more than subsidy_max beyond the exchange price.
                markup = max(breakeven + self.min_margin + edge, edge, -self.subsidy_max)
            else:
                markup = max(breakeven + self.min_margin, max(edge, 0.01) - self.pass_through * max(unit, 0.0))
        elif self.quote_mode == "marginal" and self.book:
            for k, change in dx.items():
                if k in insts and abs(change) > 0:
                    i = insts[k]
                    xa = x_ref.get(k, 0.0)
                    v = self._cont(i, rem, spreads[k], np.array([xa, xa + change]))
                    value += float(v[1] - v[0])
            breakeven = -value / qty
            markup = max(breakeven + self.min_margin,
                         (1.0 - self.pass_through) * edge
                         + self.pass_through * (breakeven + self.min_margin))
        else:
            # Fixed: quote settlement fair +- edge (fees of the hedge legs included), skewed toward
            # reducing inventory: every unit that shrinks |x| relative to its cap cuts the markup.
            breakeven = -value / qty
            markup = breakeven + edge
            if self.skew and dx:
                cut = 0.0
                for k, change in dx.items():
                    if k in insts:
                        xa = x_ref.get(k, 0.0)
                        cut += (abs(xa) - abs(xa + change)) / max(insts[k].cap_d, 1.0)
                markup -= self.skew * cut
            # Without a book, held inventory beyond the end cap must be cured on the exchange later.
            if not self.book:
                for k, change in dx.items():
                    if k in insts:
                        i = insts[k]
                        xa = x_ref.get(k, 0.0)
                        over = max(abs(xa + change) - i.cap_d, 0.0) - max(abs(xa) - i.cap_d, 0.0)
                        markup += max(over, 0.0) * (i.cost + abs(spreads[k]) + 0.05) / qty
        markup += self._tox_premium(product, ref)
        if not math.isfinite(markup) or markup > self.max_markup:
            return None, breakeven
        return markup, breakeven

    # ============================================================================================
    # Informed-customer guard (own fills only)
    # ============================================================================================
    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            if fill.get("source") != "customer":
                return
            if fill.get("order_id") is not None:
                self.filled_n += 1
                self.won_ids.add(fill.get("order_id"))
                entry = self.live.get(fill.get("order_id")) or self.prev_live.get(fill.get("order_id"))
                if entry is not None and entry[4] is not None:
                    self.subsidy_spent += float(entry[2]) * max(float(entry[4]) - float(entry[3]), 0.0)
            product, side, pv = fill.get("product_id"), fill.get("side"), fill.get("price_version")
            if side in ("BUY", "SELL") and isinstance(pv, int) and pv in self.price_hist:
                ref = self.price_hist[pv].get(product)
                if ref is not None:
                    self.tox_pending.append((product, 1.0 if side == "BUY" else -1.0, ref, pv))
                    del self.tox_pending[:-300]
                    self._resolve_markouts()
        except Exception:
            pass

    def _resolve_markouts(self):
        if not self.tox_pending:
            return
        keep = []
        for product, sign, ref, pv in self.tox_pending:
            later = [v for v in self.price_hist if v > pv]
            if not later:
                keep.append((product, sign, ref, pv))
                continue
            now = self.price_hist[min(later)].get(product)
            sd = SIGMA_PER_UPDATE.get(product, 0.003 * ref) * math.sqrt(min(later) - pv)
            if now is None or not sd > 0:
                continue
            z = -sign * (now - ref) / sd                  # > 0: price moved against our new position
            self.tox_sum += min(max(z, -4.0), 4.0)
            self.tox_n += 1
        self.tox_pending = keep

    def _tox_premium(self, product, price):
        """Extra markup = the average adverse move after our fills, once it is beyond noise.

        Markouts are in sd units of one price update (random customers: mean 0, sd 1). The shrunk mean
        (tox_prior_n zero pseudo-fills) must clear tox_z standard errors before it counts; then the whole
        measured mean is charged, since that is what an informed fill costs per unit on average
        (e.g. 30% informed customers -> about 0.8 x 0.3 = 0.24 sd per unit).
        """
        if not self.tox_guard or self.tox_n <= 0:
            return 0.0
        n = self.tox_n + self.tox_prior_n
        mean = self.tox_sum / n
        if not mean - self.tox_z / math.sqrt(n) > 0.0:
            return 0.0
        return min(mean, self.tox_max_sigma) * SIGMA_PER_UPDATE.get(product, 0.003 * price)

    # ============================================================================================
    # 2. HEDGING
    # ============================================================================================
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception as exc:
            self._report("hedge", exc)
            try:
                return self._cure_only(market, portfolio)
            except Exception:
                return []

    def _hedge(self, market, portfolio):
        self._observe(market)
        prices, products, positions = self._context(market, portfolio)
        expo = self._base_exposure(positions)
        if max((abs(v) for v in expo.values()), default=0.0) > self.alarm_units:
            self.bad_hedges += 1
        else:
            self.bad_hedges = 0
        alarm = self.bad_hedges >= self.alarm_calls
        if alarm and not self.alarm:
            self._say(f"HEDGE ALARM: base exposure {expo} unhedged for {self.bad_hedges} calls; quoting only "
                      f"exposure-reducing RFQs")
        self.alarm = alarm
        closing = bool(market.get("closing", False))
        rem = self._remaining(market)
        targets = self._optimise(positions, prices, products, rem, closing, self.book)
        if closing and rem <= 0 and self.final_trade and self._last_update(market):
            targets = self._final_targets(positions, prices, products)
        trades = []
        for product, target in targets.items():
            spec = products.get(product)
            if not self._tradable(spec):
                continue
            delta = target - positions.get(product, 0.0)
            qty = round_lot(abs(delta), self._lot(spec))
            if qty > 0:
                trades.append((str(product), "BUY" if delta > 0 else "SELL", float(qty)))
        # Reductions first: a trade that cures a breach is always accepted, so do those before the rest.
        trades.sort(key=lambda t: 0 if (positions.get(t[0], 0.0) > 0) == (t[1] == "SELL") else 1)
        return trades

    def _last_update(self, market):
        """True only on the final window's last price update, whose prices ARE the settlement prices.

        Needs both the update count (rem == 0, checked by the caller) and the clock: less than 1.5 updates'
        time left before the window closes. If the deadline is unknown, the trade is skipped (safe side).
        """
        closes_at = self._num(market.get("closes_at"), None)
        if closes_at is None:
            return False
        tick = self._num(market.get("interval_seconds"), 5.0) / max(self.ticks, 1)
        return closes_at - time.time() < 1.5 * tick

    def _final_targets(self, positions, prices, products):
        """Last update: trade each formula product against its now-exact settlement value.

        No price moves remain, so a C bought at price P settles at exactly 2A (same for D, E): the gain is
        (settlement - P) - fee per unit, with no hedge needed. Go to the end-of-session limit in the
        profitable direction when the gap beats fee + final_margin; otherwise just stay inside the limits.
        Base products are only cured (their mispricing is zero by definition).
        """
        targets = {}
        for product, spec in products.items():
            if product not in prices or not self._tradable(spec):
                continue
            long_, short = self._lim(spec, True)
            pos = positions.get(product, 0.0)
            target = min(max(pos, -short), long_)
            if self.expanded.get(product):
                gap = prices[product] - self._fair(product, prices)     # > 0: product is rich
                hurdle = self._fee(spec, prices[product]) + self.final_margin
                if gap > hurdle and math.isfinite(short):
                    target = -short
                elif -gap > hurdle and math.isfinite(long_):
                    target = long_
            targets[product] = target
        return targets

    def _cure_only(self, market, portfolio):
        """Fallback: bring every position back inside its limits, nothing else."""
        trades = []
        products = market.get("products") or {}
        closing = bool(market.get("closing", False))
        for product, pos in ((portfolio or {}).get("positions") or {}).items():
            spec = products.get(product)
            if not self._tradable(spec):
                continue
            pos = self._num(pos)
            long_, short = self._lim(spec, closing)
            lot = self._lot(spec)
            if pos > long_:
                qty = round_lot(pos - long_ + lot - 1e-9, lot)
                if qty > 0:
                    trades.append((str(product), "SELL", float(qty)))
            elif pos < -short:
                qty = round_lot(-short - pos + lot - 1e-9, lot)
                if qty > 0:
                    trades.append((str(product), "BUY", float(qty)))
        return trades
