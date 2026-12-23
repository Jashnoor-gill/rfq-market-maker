"""Round 3 dealer (products A, B, C; C settles at A + B).

Rename to <IIT_code>_round3.py before submitting (team code only, no institute name).

Offline facts (r3_data.csv, r3_rfqs.csv; see r3/dev/*.py):
  * A and B are independent random walks with a LATENT, SLOWLY MOVING DRIFT:
        dP_t = mu_t + e_t,   mu_t = rho mu_{t-1} + eta_t
    fitted per 0.5 s update: rho ~ 0.987 (half-life ~55 updates), sigma_e A 0.375 / B 0.200,
    sigma_eta A 0.010 / B 0.0052 (stationary sd of mu: A 0.065, B 0.033 per update).
    Variance ratios reach 4 at 200 updates; an EMA of past moves predicts the next with t ~ 6.
    No lead-lag between A and B. C's drift is mu_A + mu_B.
  * C trades at A + B + S with S an AR(1) gap: phi 0.931, innovation sd 0.036, mean -0.013,
    stationary sd 0.099, half-life ~10 updates. C SETTLES at exactly A + B.
  * Customers: a fixed roster of 12 ids. Four are informed (H3VN, FK5S strongly; VG2P, B7TR less so):
    each of their RFQs is followed by a FLAT DRIFT of the product for ~20 intervals after the match,
    growing with RFQ size (strong pair: 2-lots ~0.5, 4-lots ~7, 10-lots ~9 bp per interval; VG2P/B7TR
    about 1 / 2 / 6). C RFQs push both A and B. Established by a joint per-update regression of all 12
    customers' box-car signals (t 5.6 / 5.1 / 3.7 / 3.0, exact randomisation p < 0.005); the other eight
    are noise, and the apparent "wrong-way" customers of a one-at-a-time analysis were a shadow of the
    informed flow. A fill costs only one update of that drift (< 0.01) when hedged at once, so customers
    are priced like everyone else, with a small premium for the four informed names.
  * Volatility is geometric: the one-update log-return sd is constant (A 31 bp, B 39 bp) while the
    price-unit sd scales with the level.
  * Round 1 live sessions: 23 dealers quoted every RFQ and the winning markup was a median 0.10 INSIDE
    the exchange price (rivals paid for flow). Competition is learned online from on_customer_result.

Strategy (expected-value maximisation; the round is scored on the MEAN PnL over many sessions, so risk
only matters through limits, penalties and model error):
  1. Drift engine: the known customer drift (sum of the active RFQ box-cars, bp per update x price) is
     subtracted from every price change and a Kalman filter on the residual estimates the hidden drift;
     mu_hat = hidden + flow_gain x customer drift. Fair value for the next update = price + mu_hat
     (+ spread reversion for C). Noise and drift scales follow the price level (bp).
  2. Book optimiser (hedge()): choose integer positions (q_A, q_B, q_C) maximising
         sum_f [ H mu_f e_f - H kappa sd_mu e_f^2 / (2 L_f) ]      (drift value, saturating at kappa sd;
                                                                   mu_f scaled by min(1, |mu|/sd/z0) early on)
         + spread continuation of q_C (dynamic programme on the AR(1) gap, as in rounds 1-2)
         - exchange fees - breach penalties,
     with e_A = q_A + q_C, e_B = q_B + q_C. Customer inventory is netted into this: a fill that moves
     the book toward its target is kept (no fee), the rest is traded back at the next update.
  3. Quoting: markup m maximises (m - cost + value_of_volume) P(win | m). cost = hedge fee +/- one update
     of expected drift (+ C mispricing vs A + B). P(win | m) = P(best rival markup > m) x P(limit >= m),
     learned per product and customer class from every RFQ's result (Kaplan-Meier on winning prices,
     censored by our own wins; a logistic model on our own outcomes if prices are not reported).
     value_of_volume buys customer volume/order points out of a budget tied to realised PnL, so the
     session's mean PnL stays positive. A RANK GOVERNOR scales that value from the live leaderboard:
     on_customer_result names every RFQ's winner, so the bot counts each dealer's orders and notional.
     A rival can win at most the RFQs still to come; while our lead is below half of those the
     multiplier rises linearly to 2x (same per-unit cap: a deeper cap only drains the budget), and once the lead is secure it falls
     to 0.3x, so the subsidy is spent where a rank is at stake and saved where it is not.
  4. Final window: positions are brought inside the end-of-session limits; on the last update (whose
     prices ARE the settlement prices) C is traded against its exact settlement value, risk-free.
  5. Guardrails: every call is wrapped; on error quote() falls back to wide positive-EV quotes and
     hedge() to curing limit breaches. No I/O, numpy + rfq.sdk only.

Local evidence (r3/dev/harness.py, identical seeds), r3v10 vs r3v9: real history replayed in 103-row windows
+630 / +782 vs +623 / +777 per half with 146 / 149 vs 184 / 184 customer orders (rank 1 in both); four-informed
world +650 vs +638 (347 vs 427 orders); fitted drift world +456 vs +447; elite field identical (+417, 201 orders);
war field +427 vs +422 (259 vs 260); snipers +414 vs +414 (164 vs 163); head-to-head with r3v9 in one field
equal orders and PnL; two copies in one field do not start a subsidy war; no drift -57 vs -65. The governor
gives back surplus orders only where rank 1 is already secure (for +1 to +2% PnL) and matches r3v9 order for
order where a rank is contested. An aggression sweep of r3v9 showed orders saturate at its order valuation:
the income-funded subsidy budget binds, and snipers that pay customers to trade cannot be out-ranked without
failing the PnL gate. Demo +709, 188 orders, rank 1, no rejects.
Earlier, r3v9 vs r3v8: real history replayed in 103-row windows
+1,400 vs +1,441 summed over the two halves with 184 vs 120 customer orders per session; world built from the
corrected customer model (four informed, linear in size) +564 vs +559 with 430 vs 276 orders; fitted drift world
without any customer effect +386 vs +401 (432 vs 276 orders, ~210k vs 137k notional, fees ~29, penalties 0,
no errors, max call < 0.2 s); elite field +419 vs +445 (201 vs 176 orders); war field +426 vs +452 (260 vs 220).
Without any drift in prices the mean is ~0 (-30); anti-momentum prices -103. Fitted on one half of the history
and run on the other, the customer engine is worth ~+70 per session (in-sample +240); the hidden-drift filter is
the main source of PnL. Ablations: spread book ~ +6, winning-price feedback ~ +90 orders per session at equal
PnL, C directional capacity ~ +115.
"""
import math
import random

import numpy as np

from rfq.sdk import round_lot, round_quote

BOT_VERSION = "r3v10"
_INF = float("inf")

# ------------------------------------------------------------------------------------------------
# Offline-embedded data
# ------------------------------------------------------------------------------------------------
SETTLEMENT_RULES_TEXT = """product,settlement
A,LAST_PRICE
B,LAST_PRICE
C,A + B
"""
# Latent drift model per base product (price units per 0.5 s update).
DRIFT_RHO = 0.987
DRIFT_SIG_ETA = {"A": 0.0100, "B": 0.0052}
DRIFT_SIG_E = {"A": 0.375, "B": 0.200}
# C's own one-update noise (for guards only): sqrt(0.375^2 + 0.2^2 + 0.036^2).
SIGMA_PER_UPDATE = {"A": 0.375, "B": 0.200, "C": 0.434}
# Gap S = C - (A + B): AR(1) per update.
SPREAD_PHI = 0.931
SPREAD_SIGMA = 0.036
SPREAD_MEAN = -0.013
# Geometric scales (bp of the price level per 0.5 s update): one-update noise and the drift innovation
# (DRIFT_SIG_E / DRIFT_SIG_ETA at the history's mean levels, A ~120 / B ~50).
NOISE_BP = {"A": 31.3, "B": 39.3}
ETA_BP = {"A": 0.83, "B": 1.04}
LEVEL_REF = {"A": 120.0, "B": 50.0}
# Customer box-car drift: bp per interval that one RFQ adds to each leg of its product for the 19 intervals
# after its match, by RFQ size (C RFQs count on A and B). Four customers are informed (joint regression of all
# 12 box-car signals, t 5.6 / 5.1 / 3.7 / 3.0); the per-size shape for the strong pair is the one that
# generalises across halves of the history in the bot (a fit on the first half earns on the second what the
# full-history table earns). The one-at-a-time "wrong-way" customers were a shadow of the informed flow and
# carry zero; MR8Y / ZP9C are near-noise and carry half weight.
_STRONG = {2: 0.5, 4: 7.0, 10: 9.0}
_INF2 = {2: 1.1, 4: 2.2, 10: 5.6}            # VG2P / B7TR: joint per-size estimate
_MID = {2: 0.6, 4: 0.8, 10: 1.9}
CUSTOMER_COEF = {"H3VN": {k: 1.1 * v for k, v in _STRONG.items()}, "FK5S": {k: 0.9 * v for k, v in _STRONG.items()},
                 "VG2P": _INF2, "B7TR": _INF2, "ZP9C": _MID, "MR8Y": _MID}
BOX_UPDATES = 190              # 19 intervals of 10 updates after the match
BOX_LAG = 10                   # the first affected move is the one right after the RFQ's match
# Legacy flow term (one RFQ side as a drift observation, decayed); off by default since r3v8.
INFORMED_WEIGHT = {"H3VN": 1.0, "FK5S": 1.0, "VG2P": 0.7, "B7TR": 0.7}
# Bayesian customer prior for the adverse-selection premium: theta = mean markout 10 updates after an RFQ in
# units of noise sd; updated live from every RFQ's markout.
CUSTOMER_THETA0 = {"H3VN": 0.08, "FK5S": 0.08, "VG2P": 0.07, "B7TR": 0.07}
# Drift-model mixture: filters with different persistence plus a "no drift" null model, weighted online by
# their decayed log-likelihood ratios (regime protection: anti-momentum or fast-fading drift shrinks the book).
FILTER_RHOS = (0.95, 0.987)
# Published Round 3 specs (r3_exchange.py); live values in market["products"] always take precedence.
DEFAULT_SPECS = {
    "A": {"max": 50, "imax": 100, "pen": 1.0, "fee": 0.01},
    "B": {"max": 50, "imax": 100, "pen": 0.5, "fee": 0.01},
    "C": {"max": 25, "imax": 50, "pen": 1.5, "fee": 0.02},
}
_DP_CACHE = {}


# ------------------------------------------------------------------------------------------------
# Settlement rules
# ------------------------------------------------------------------------------------------------
def parse_rules(text):
    """{product: None (LAST_PRICE) | ({ref: weight}, const)} in file order."""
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
    """Settlement weights in base products."""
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
# Spread-instrument dynamic programme (hedged C vs A + B)
# ------------------------------------------------------------------------------------------------
def solve_instrument(cap_d, cap_e, step, cost, pen, phi, sigma, mean, rmax, s_points=81):
    """Backward induction for one hedged spread instrument x (units of C, legs -1 A, -1 B).

    One decision per price update: move x -> x' at gap S, earning -(x' - x) S - cost |x' - x|.
    After the last decision, units beyond cap_e cost `pen` each. Returns (xgrid, sgrid, cont) with
    cont[r] = E[value going forward | position x', gap S now] when r further decisions follow.
    """
    n = int(round(2 * cap_d / step)) + 1
    xgrid = -cap_d + step * np.arange(n, dtype=float)
    sd = sigma / math.sqrt(max(1.0 - phi * phi, 1e-6))
    sgrid = mean + np.linspace(-5.0 * sd, 5.0 * sd, s_points)
    mean_next = mean + phi * (sgrid - mean)
    z = (sgrid[None, :] - mean_next[:, None]) / max(sigma, 1e-9)
    trans = np.exp(-0.5 * z * z)
    trans /= trans.sum(axis=1, keepdims=True)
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
        value = xs + f
        cont.append(value @ trans.T)
    return xgrid, sgrid, np.array(cont, dtype=np.float32)


# ------------------------------------------------------------------------------------------------
# Competition model: P(win | markup) per (product, customer class)
# ------------------------------------------------------------------------------------------------
class WinModel:
    """Kaplan-Meier survival of the best rival markup, with a prior, on a fixed markup grid.

    Observations: lost & filled -> rival best = m exactly; we won -> rival best > our m (censored);
    expired -> every quote was outside the limit (treated as rival best > our m when we quoted).
    """

    def __init__(self, grid, prior_lo=0.0, prior_hi=0.15, prior_n=6.0, limit=(0.03, 0.25), decay=0.97):
        self.grid = grid
        self.decay = decay
        # Prior: best rival markup uniform on [prior_lo, prior_hi], weight prior_n pseudo-observations.
        self.events = []            # (markup, uncensored?, weight)
        step = (prior_hi - prior_lo) / max(prior_n, 1.0)
        for i in range(int(prior_n)):
            self.events.append((prior_lo + (i + 0.5) * step, True, 0.999))     # fixed weight (see survival)
        self.n_prior = int(prior_n)
        self.limit_lo, self.limit_hi = limit
        self.n_obs = 0
        self.logit_mu, self.logit_s = 0.03, 0.03        # fallback (binary feedback only)
        self.own = []                                     # (our markup, won?)
        self.cache = None

    def observe(self, markup, uncensored):
        self.events.append((float(markup), bool(uncensored), 1.0))
        self.n_obs += 1
        if len(self.events) > 400:
            self.events = self.events[:self.n_prior] + self.events[-300:]
        self.cache = None

    def observe_own(self, markup, won):
        self.own.append((float(markup), bool(won)))
        if len(self.own) > 300:
            del self.own[:-200]
        p = 1.0 / (1.0 + math.exp(max(min((markup - self.logit_mu) / self.logit_s, 50.0), -50.0)))
        y = 1.0 if won else 0.0
        self.logit_mu += 0.25 * (y - p) * self.logit_s
        self.logit_mu = min(max(self.logit_mu, -0.3), 0.5)
        self.cache = None

    def note_fill_markup(self, markup):
        if markup > self.limit_hi - 0.02:
            self.limit_hi = min(markup + 0.02, 1.0)

    def survival(self):
        """P(best rival markup > m) on the grid (Kaplan-Meier with time-decayed weights)."""
        if self.cache is not None:
            return self.cache
        g = self.grid
        if not self.events:
            self.cache = np.ones_like(g)
            return self.cache
        n = len(self.events)
        # Prior pseudo-observations (weight 1.0 flagged by index) never decay; real ones do.
        w = np.array([e[2] if e[2] != 1.0 else self.decay ** (n - 1 - i) for i, e in enumerate(self.events)])
        m = np.array([e[0] for e in self.events])
        unc = np.array([e[1] for e in self.events])
        # KM over the grid: at each grid point, risk set = observations with markup >= g, deaths = uncensored == g bin
        order = np.argsort(m)
        m, unc, w = m[order], unc[order], w[order]
        surv = np.ones_like(g)
        s = 1.0
        j = 0
        total = w.sum()
        at_risk = total
        for i, x in enumerate(g):
            # process all observations with markup < x (they left the risk set below x)
            while j < len(m) and m[j] < x:
                if unc[j]:
                    s *= max(1.0 - w[j] / max(at_risk, 1e-9), 0.0)
                at_risk -= w[j]
                j += 1
            surv[i] = s
        self.cache = surv
        return surv

    def p_win(self):
        """P(win | m) on the grid: rivals beaten x inside the customer's limit."""
        lim = np.clip((self.limit_hi - self.grid) / max(self.limit_hi - self.limit_lo, 1e-6), 0.0, 1.0)
        return self.survival() * lim

    def p_win_logistic(self):
        x = np.clip((self.grid - self.logit_mu) / self.logit_s, -50, 50)
        lim = np.clip((self.limit_hi - self.grid) / max(self.limit_hi - self.limit_lo, 1e-6), 0.0, 1.0)
        return 1.0 / (1.0 + np.exp(x)) * lim


# ------------------------------------------------------------------------------------------------
# Dealer
# ------------------------------------------------------------------------------------------------
class _BaseDealer:
    def __init__(self,
                 # drift engine
                 rho=DRIFT_RHO, sig_eta=None, sig_e=None, flow_weight=0.0, flow_decay=0.985,
                 cust_flow=True, flow_gain=1.0, flow_shrink=1.0, hidden_scale=1.0, level_noise=True, resid_kalman=True,
                 kappa=0.25, dir_frac=1.0, horizon_cap=60, deadband=4.0, drift_on=True, z0=1.0,
                 mix_on=True, mix_prior=(0.05, 0.92, 0.03), llr_decay=0.986, llr_gain=3.0, vol_adapt=True, vol_hl=20,
                 gamma_vol=0.002, vol_curv_power=0.5, bayes_cust=True, cust_prior_n=200.0, cust_scale=0.08,
                 cust_threshold=0.03,
                 tox_premium=True,
                 # spread book
                 book=True, phi=SPREAD_PHI, spread_sigma=SPREAD_SIGMA, spread_mean=SPREAD_MEAN,
                 n_intervals=10, ticks_per_interval=10, final_updates=3, rmax=120,
                 # quoting
                 lam_order=0.72, lam_notional=0.0012, subsidy_max=0.025, budget_income_frac=0.5,
                 governor=True, gov_max=2.0, gov_safe=0.5, gov_floor=0.3, gov_cap=False, gov_budget_boost=1.0,
                 budget_pnl_frac=0.3, pnl_threshold=250.0, budget_floor=3.0, pace_floor_units=300.0, c_dir=True,
                 min_markup=-0.15, max_markup=0.40, grid_step=0.005, prior_hi=0.15, use_results=True,
                 limit_prior=(0.03, 0.25), cure_room=0.5, limit_use=1.0, informed_class=True,
                 min_edge=0.0, final_trade=True, final_margin=0.005,
                 verbose=False, seed=7):
        self.rho = float(rho)
        self.sig_eta = dict(sig_eta or DRIFT_SIG_ETA)
        self.sig_e = dict(sig_e or DRIFT_SIG_E)
        self.flow_weight, self.flow_decay = float(flow_weight), float(flow_decay)
        self.cust_flow, self.flow_gain, self.flow_shrink = bool(cust_flow), float(flow_gain), float(flow_shrink)
        self.resid_kalman = bool(resid_kalman)       # subtract the customer drift before the hidden-drift filter
        self.hidden_scale, self.level_noise = float(hidden_scale), bool(level_noise)
        self.kappa, self.dir_frac = float(kappa), float(dir_frac)
        self.horizon_cap, self.deadband = int(horizon_cap), float(deadband)
        self.z0 = float(z0)                        # > 0: scale the directional book by min(1, |mu|/sd(mu)/z0)
        self.mix_on = bool(mix_on)
        self.mix_prior = tuple(float(v) for v in mix_prior)      # (rho 0.95 filter, rho 0.987 filter, null)
        self.llr_decay, self.llr_gain = float(llr_decay), float(llr_gain)
        self.vol_adapt, self.gamma_vol = bool(vol_adapt), float(gamma_vol)
        self.vol_curv_power = float(vol_curv_power)        # book shrinks by (realised/fitted variance)^power
        self.vol_alpha = 1.0 - 0.5 ** (1.0 / max(float(vol_hl), 1.0))
        self.bayes_cust, self.cust_prior_n, self.cust_scale = bool(bayes_cust), float(cust_prior_n), float(cust_scale)
        self.cust_threshold = float(cust_threshold)
        self.tox_premium = bool(tox_premium)
        self.drift_on = bool(drift_on)
        self.book = bool(book)
        self.phi, self.spread_sigma, self.spread_mean = float(phi), float(spread_sigma), float(spread_mean)
        self.n_intervals, self.ticks, self.final_updates, self.rmax = int(n_intervals), int(ticks_per_interval), int(final_updates), int(rmax)
        self.lam_order, self.lam_notional = float(lam_order), float(lam_notional)
        self.subsidy_max, self.budget_floor = float(subsidy_max), float(budget_floor)
        self.governor, self.gov_max, self.gov_safe = bool(governor), float(gov_max), float(gov_safe)
        self.gov_floor, self.gov_cap = float(gov_floor), bool(gov_cap)
        self.gov_budget_boost = float(gov_budget_boost)
        self.budget_income_frac, self.budget_pnl_frac = float(budget_income_frac), float(budget_pnl_frac)
        self.pnl_threshold, self.pace_floor_units = float(pnl_threshold), float(pace_floor_units)
        self.c_dir = bool(c_dir)
        self.rfq_rate, self.qty_sum, self.qty_n = 20.0, 0.0, 0
        self.min_markup, self.max_markup = float(min_markup), float(max_markup)
        self.grid = np.round(np.arange(self.min_markup, self.max_markup + 1e-9, float(grid_step)), 4)
        self.prior_hi = float(prior_hi)
        self.use_results = bool(use_results)
        self.limit_prior = tuple(limit_prior)
        self.cure_room, self.limit_use = float(cure_room), float(limit_use)
        self.informed_class = bool(informed_class)
        self.min_edge = float(min_edge)
        self.final_trade, self.final_margin = bool(final_trade), float(final_margin)
        self.verbose = bool(verbose)
        self.rng = random.Random(seed)

        try:
            self.rules = parse_rules(SETTLEMENT_RULES_TEXT)
            self.expanded = expand_rules(self.rules)
        except Exception:
            self.rules, self.expanded = {"A": None, "B": None, "C": ({"A": 1.0, "B": 1.0}, 0.0)}, \
                                        {"A": None, "B": None, "C": ({"A": 1.0, "B": 1.0}, 0.0)}
        self.bases = [p for p, r in self.expanded.items() if r is None]

        # Drift state per base product: Kalman mean / variance, informed flow.
        self.mu = {b: 0.0 for b in self.bases}
        self.var = {b: (self.sig_eta.get(b, 0.01) ** 2) / max(1.0 - self.rho ** 2, 1e-6) for b in self.bases}
        self.flow = {b: 0.0 for b in self.bases}
        self.cflow = {b: {} for b in self.bases}        # active box-cars: start_pv -> bp per update (end = start + BOX_UPDATES - 1)
        self.sd_mu = {b: math.sqrt(self.var[b]) for b in self.bases}
        # Mixture members: one (m, V) per rho in FILTER_RHOS; log-likelihood ratios vs the null model.
        self.filt = {b: [[0.0, self.var[b]] for _ in FILTER_RHOS] for b in self.bases}
        self.llr = {b: [0.0 for _ in FILTER_RHOS] for b in self.bases}
        self.mix_w = {b: list(self.mix_prior) for b in self.bases}
        # Realised variance of one update (EWMA), starts at the fitted value.
        self.ewvar = {b: self.sig_e.get(b, 0.3) ** 2 for b in self.bases}
        self.ew_init = {}
        # Bayesian customer informedness: cid -> [sum of markouts (z units), count]; pending RFQs to mark out.
        self.cust = {}
        self.pending_mk = []
        self.price_hist = {}

        # Session clock / price memory.
        self.interval_id = None
        self.price_version = None
        self.last_prices = None
        self.match_ref = {}           # interval_id -> prices at its matching moment
        self.close_pv0 = None
        self.seen_orders = {}         # order_id -> (product, side, qty, customer, interval)
        self.live = {}                # order_id -> (product, side, qty, markup, cost)
        self.prev_live = {}
        self.won = set()
        # Live leaderboard from on_customer_result (every RFQ's winner and price): our own counts, and each
        # rival's, so the volume subsidy is spent only while rank 1 in orders / notional is not yet secure.
        self.my_name = None
        self.my_orders, self.my_notional = 0, 0.0
        self.rival_orders, self.rival_notional = {}, {}
        self.ntl_sum, self.ntl_n = 0.0, 0
        self.gov = (1.0, 1.0)

        # Competition models and bookkeeping.
        self.win = {}
        self.results_have_price = None
        self.subsidy_spent = 0.0
        self.pnl_now = 0.0
        self.stats = {"quotes": 0, "wins": 0, "expired": 0, "subsidy": 0.0, "dir_turnover": 0.0,
                      "c_turnover": 0.0, "errors": 0, "fallback": 0, "markup_sum": 0.0, "fills_units": 0.0,
                      "gov_o_sum": 0.0, "gov_n_sum": 0.0, "gov_calls": 0, "gov_lock": 0}
        self.spec_key = None
        self.inst = None
        self._target = {}
        self.errors = 0

        # Pre-solve the spread DP for the published specs (both limit tiers).
        for tier in (True, False):
            try:
                specs = {}
                for p, s in DEFAULT_SPECS.items():
                    spec = {"max_long": s["max"], "max_short": s["max"], "fee_per_unit": s["fee"], "lot_size": 1,
                            "breach_penalty_per_unit": s["pen"], "tradable_against_exchange": True, "tick_size": 0.01}
                    if tier:
                        spec["interval_max_long"] = spec["interval_max_short"] = s["imax"]
                    specs[p] = spec
                self._sync(specs)
            except Exception:
                self.inst = None
        self.spec_key = None
        # Warm-up numpy paths.
        try:
            wp = {"A": 100.0, "B": 50.0, "C": 150.05}
            wprod = {k: {"max_long": v["max"], "max_short": v["max"], "interval_max_long": v["imax"],
                         "interval_max_short": v["imax"], "fee_per_unit": v["fee"], "lot_size": 1, "tick_size": 0.01,
                         "breach_penalty_per_unit": v["pen"], "tradable_against_exchange": True}
                     for k, v in DEFAULT_SPECS.items()}
            self._sync(wprod)
            self._optimise({k: 0.0 for k in wp}, wp, wprod, 50, False)
            self._win_model("A", "uni").p_win()
        except Exception:
            pass
        self.spec_key = None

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
        def get(key, fallback):
            v = spec.get(key, fallback)
            return _INF if v is None else abs(float(v))
        if closing:
            return get("max_long", None), get("max_short", None)
        return get("interval_max_long", spec.get("max_long")), get("interval_max_short", spec.get("max_short"))

    def _fee(self, spec, price):
        return self._num(spec.get("fee_per_unit")) + abs(price) * self._num(spec.get("fee_rate"))

    @staticmethod
    def _tradable(spec):
        return bool(spec) and spec.get("tradable_against_exchange", True) is not False

    def _lot(self, spec):
        lot = self._num((spec or {}).get("lot_size", 1), 1.0)
        return lot if lot > 0 else 1.0

    @staticmethod
    def _side(order):
        side = str((order or {}).get("side", "")).strip().upper()
        return side if side in ("BUY", "SELL") else None

    def _fair(self, product, prices):
        rule = self.expanded.get(product)
        if not rule or not all(b in prices for b in rule[0]):
            return prices[product]
        return rule[1] + sum(w * prices[b] for b, w in rule[0].items())

    def _base_weights(self, product):
        rule = self.expanded.get(product)
        return rule[0] if rule else {product: 1.0}

    def _say(self, text):
        if self.verbose:
            print(f"[{BOT_VERSION}] {text}", flush=True)

    def _report(self, where, exc):
        self.errors += 1
        self.stats["errors"] += 1
        if self.errors <= 3:
            tb, frames = exc.__traceback__, []
            while tb is not None:
                frames.append(f"{tb.tb_frame.f_code.co_name}:{tb.tb_lineno}")
                tb = tb.tb_next
            print(f"[{BOT_VERSION}] ERROR in {where}: {type(exc).__name__}: {exc} at {' > '.join(frames[-4:])}", flush=True)

    def diag(self):
        d = dict(self.stats)
        d["win_rate"] = d["wins"] / max(d["quotes"], 1)
        d["avg_markup_won"] = d["markup_sum"] / max(d["fills_units"], 1)
        d["gov_o"] = d["gov_o_sum"] / max(d["gov_calls"], 1)
        d["gov_n"] = d["gov_n_sum"] / max(d["gov_calls"], 1)
        d["gov_lock_frac"] = d["gov_lock"] / max(d["gov_calls"], 1)
        d["rivals_seen"] = len(self.rival_orders)
        d["best_rival_orders"] = max(self.rival_orders.values(), default=0)
        for b in self.bases:
            d[f"w_null_{b}"] = self.mix_w.get(b, [0, 0, 0])[-1]
            d[f"vol_ratio_{b}"] = math.sqrt(self.ewvar.get(b, 1.0) / max(self._se2(b), 1e-9))
            d[f"cust_bp_{b}"] = round(self._cust_bp(b, self.price_version), 2) if isinstance(self.price_version, int) else 0.0
        for cid in CUSTOMER_THETA0:
            d[f"theta_{cid}"] = self._theta(cid)
        return d

    # ============================================================================================
    # Spread instrument
    # ============================================================================================
    def _sync(self, products):
        key = tuple(sorted((p, tuple(sorted((k, str(v)) for k, v in s.items() if k != "initial_price")))
                           for p, s in products.items()))
        if key == self.spec_key:
            return
        self.inst = None
        for product, rule in self.rules.items():
            if rule is None or product not in products:
                continue
            legs, const = rule
            if not legs or not all(r in products and r != product and self.expanded.get(r) is None for r in legs):
                continue
            if not all(self._tradable(products[p]) for p in [product, *legs]):
                continue
            vec = {product: 1.0}
            for r, w in legs.items():
                vec[r] = vec.get(r, 0.0) - w
            lot = self._lot(products[product])
            cap_d = min(min(self._lim(products[p], False)) / abs(w) for p, w in vec.items())
            cap_e = min(min(self._lim(products[p], True)) / abs(w) for p, w in vec.items())
            cap_d = 50.0 * lot if not math.isfinite(cap_d) else cap_d
            cap_e = cap_d if not math.isfinite(cap_e) else min(cap_e, cap_d)
            step = lot * max(1, int(math.ceil(2 * cap_d / lot / 120)))
            cap_d = step * math.floor(cap_d / step + 1e-9)
            cost = sum(abs(w) * self._num(products[p].get("fee_per_unit")) for p, w in vec.items())
            pen = 5.0 + cost
            dkey = (cap_d, cap_e, step, round(cost, 6), round(pen, 6), self.phi, self.spread_sigma, self.spread_mean, self.rmax)
            if dkey not in _DP_CACHE:
                if len(_DP_CACHE) > 8:
                    _DP_CACHE.clear()
                _DP_CACHE[dkey] = solve_instrument(cap_d, cap_e, step, cost, pen, self.phi, self.spread_sigma,
                                                   self.spread_mean, self.rmax)
            xgrid, sgrid, table = _DP_CACHE[dkey]
            self.inst = {"k": product, "legs": dict(legs), "const": float(const), "vec": vec, "xgrid": xgrid,
                         "sgrid": sgrid, "table": table, "cap_d": cap_d, "cap_e": cap_e, "step": step, "cost": cost,
                         "pen": pen, "s0": float(sgrid[0]), "ds": float(sgrid[1] - sgrid[0])}
            break           # Round 3 has one formula product
        self.spec_key = key

    def _spread(self, prices):
        i = self.inst
        return prices[i["k"]] - i["const"] - sum(w * prices[r] for r, w in i["legs"].items())

    def _cont(self, r, s, x):
        """Continuation value of spread positions x (array) at gap s with r decisions left."""
        i = self.inst
        table = i["table"][min(max(r, 0), len(i["table"]) - 1)]
        u = min(max((s - i["s0"]) / i["ds"], 0.0), len(i["sgrid"]) - 1.0)
        i0 = int(u)
        i1 = min(i0 + 1, len(i["sgrid"]) - 1)
        col = table[:, i0] * (1.0 - (u - i0)) + table[:, i1] * (u - i0)
        x = np.asarray(x, dtype=float)
        val = np.interp(x, i["xgrid"], col)
        if r <= 0:
            return val - np.maximum(np.abs(x) - i["cap_d"], 0.0) * i["pen"]
        s_next = self.spread_mean + self.phi * (s - self.spread_mean)
        above = np.maximum(x - i["cap_d"], 0.0)
        below = np.maximum(-i["cap_d"] - x, 0.0)
        return val + above * (s_next - i["cost"] - 0.01) + below * (-s_next - i["cost"] - 0.01)

    # ============================================================================================
    # Clock, prices, drift engine
    # ============================================================================================
    def _observe(self, market):
        pv = market.get("price_version")
        iid = market.get("interval_id")
        closing = bool(market.get("closing", False))
        prices = {}
        for p, v in (market.get("prices") or {}).items():
            v = self._num(v, None)
            if v is not None and v > 0:
                prices[p] = v
        if iid != self.interval_id and not closing:
            if self.interval_id is not None and self.last_prices is not None:
                self.match_ref[self.interval_id] = dict(self.last_prices)
                if len(self.match_ref) > 6:
                    for old in sorted(self.match_ref)[:-6]:
                        del self.match_ref[old]
            self._roll()
            self.interval_id = iid
        if closing and self.close_pv0 is None:
            if self.interval_id is not None and self.last_prices is not None:
                self.match_ref[self.interval_id] = dict(self.last_prices)
            self._roll()
            self.close_pv0 = pv if isinstance(pv, int) else None
        if isinstance(pv, int) and self.price_version is not None and pv > self.price_version and self.last_prices:
            k = pv - self.price_version
            self._kalman(prices, k)
        if isinstance(pv, int) and (self.price_version is None or pv > self.price_version):
            self.price_version = pv
            self.last_prices = dict(prices)
            self.price_hist[pv] = dict(prices)
            if len(self.price_hist) > 30:
                for old in sorted(self.price_hist)[:-30]:
                    del self.price_hist[old]
            self._resolve_markouts(pv)
        elif self.last_prices is None:
            self.last_prices = dict(prices)

    def _scale(self, b, price=None):
        """Price-level factor for bp-based constants (1 at the history's mean level)."""
        if not self.level_noise:
            return 1.0
        if price is None:
            price = (self.last_prices or {}).get(b)
        ref = LEVEL_REF.get(b)
        if price is None or ref is None or price <= 0:
            return 1.0
        return min(max(price / ref, 0.2), 5.0)

    def _se2(self, b, price=None):
        return (self.sig_e.get(b, 0.3) * self._scale(b, price)) ** 2

    def _eta2(self, b, price=None):
        return (self.sig_eta.get(b, 0.01) * self.hidden_scale * self._scale(b, price)) ** 2

    def _sigma(self, product, price=None):
        base = SIGMA_PER_UPDATE.get(product)
        if base is None:
            return 0.003 * (price or 100.0)
        w = self._base_weights(product)
        if len(w) == 1 and product in w:
            return base * self._scale(product, price)
        return math.sqrt(sum((wt * self.sig_e.get(b, 0.3) * self._scale(b)) ** 2 for b, wt in w.items()) + 0.036 ** 2)

    def _cust_bp(self, b, pv):
        """Customer drift of base b at price version pv (bp per update), pruning expired box-cars."""
        box = self.cflow.get(b)
        if not box or not isinstance(pv, int):
            return 0.0
        dead = [s0 for s0 in box if s0 + BOX_UPDATES - 1 < pv]
        for s0 in dead:
            del box[s0]
        return sum(bp for s0, bp in box.items() if s0 <= pv)

    def _cust_drift(self, b, pv=None, price=None):
        """Customer drift of base b in price units per update."""
        if not self.cust_flow:
            return 0.0
        if pv is None:
            pv = self.price_version
        if price is None:
            price = (self.last_prices or {}).get(b, LEVEL_REF.get(b, 100.0))
        return self._cust_bp(b, pv) * price / 1e4

    def _cust_value(self, b, pv, price, h):
        """Sum over the next h updates of the customer drift (price units), box-cars expiring as they do."""
        if not self.cust_flow or not isinstance(pv, int) or h <= 0:
            return 0.0
        tot = 0.0
        for s0, bp in self.cflow.get(b, {}).items():
            lo = max(s0, pv + 1)
            hi = min(s0 + BOX_UPDATES - 1, pv + h)
            if hi >= lo:
                tot += bp * (hi - lo + 1)
        return tot * price / 1e4

    def _kalman(self, prices, k):
        """One (or k skipped) update(s) of the latent drift filters; informed flow decays.

        Each mixture member is a Kalman filter with its own persistence rho; its log-likelihood of the observed
        move, relative to the no-drift null, accumulates with decay. mu[b] is the posterior-weighted mixture
        (the null contributes 0), so a world where drift forecasts fail shrinks the directional book by itself.
        """
        k = max(int(k), 1)
        for b in self.bases:
            if b not in prices or b not in self.last_prices:
                continue
            d = prices[b] - self.last_prices[b]
            if self.cust_flow and self.resid_kalman and isinstance(self.price_version, int):
                # remove the known customer drift over the k updates (box-cars active at the new versions)
                d -= sum(self._cust_bp(b, self.price_version + j) for j in range(1, k + 1)) * self.last_prices[b] / 1e4
            se2_fit = self._se2(b, self.last_prices[b])
            if not self.ew_init.get(b):
                self.ewvar[b], self.ew_init[b] = se2_fit, True
            if self.vol_adapt:
                # realised one-update variance (EWMA), floored and capped around the fitted value
                self.ewvar[b] = (1.0 - self.vol_alpha) * self.ewvar[b] + self.vol_alpha * (d * d / k)
                se2 = 0.5 * se2_fit + 0.5 * min(max(self.ewvar[b], 0.25 * se2_fit), 9.0 * se2_fit)
            else:
                se2 = se2_fit
            eta2 = self._eta2(b, self.last_prices[b])
            null_ll = -0.5 * d * d / (k * se2)
            rhos = FILTER_RHOS if self.mix_on else (self.rho,)
            for j, rho in enumerate(rhos):
                m, V = self.filt[b][j] if self.mix_on else (self.mu[b], self.var[b])
                rk = rho ** k
                m = rk * m
                V = rk * rk * V + eta2 * (1.0 - rho ** (2 * k)) / max(1.0 - rho * rho, 1e-9)
                # predictive density of the observed k-step move under this member
                pv_ = k * k * V + k * se2
                ll = -0.5 * (d - k * m) ** 2 / pv_ - 0.5 * math.log(pv_ / (k * se2))
                K = (k * V) / pv_
                m = m + K * (d - k * m)
                V = max((1.0 - K * k) * V, 1e-12)
                if self.mix_on:
                    self.filt[b][j] = [m, V]
                    self.llr[b][j] = (self.llr_decay ** k) * self.llr[b][j] + self.llr_gain * (ll - null_ll)
                else:
                    self.mu[b], self.var[b] = m, V
            if self.mix_on:
                logw = [math.log(max(self.mix_prior[j], 1e-9)) + min(max(self.llr[b][j], -30.0), 30.0)
                        for j in range(len(rhos))] + [math.log(max(self.mix_prior[-1], 1e-9))]
                top = max(logw)
                w = [math.exp(x - top) for x in logw]
                tot = sum(w)
                w = [x / tot for x in w]
                self.mix_w[b] = w
                self.mu[b] = sum(w[j] * self.filt[b][j][0] for j in range(len(rhos)))
                # uncertainty: the main (most persistent) member's variance
                self.var[b] = self.filt[b][-1][1]
            self.flow[b] *= self.flow_decay ** k

    def _theta(self, cid):
        """Posterior mean informedness of a customer (z units of 10-update markout)."""
        t0 = CUSTOMER_THETA0.get(cid, 0.0)
        acc = self.cust.get(cid)
        if not acc or not self.bayes_cust:
            return t0
        return (self.cust_prior_n * t0 + acc[0]) / (self.cust_prior_n + acc[1])

    def _cust_weight(self, cid):
        """Flow weight of one RFQ side from the posterior (1.0 at the historical H3VN level)."""
        if not self.bayes_cust:
            return INFORMED_WEIGHT.get(cid, 0.0)
        # Only posteriors clearly above zero count, so noise customers cannot pollute the drift signal.
        t = self._theta(cid) - self.cust_threshold
        return min(max(t / max(self.cust_scale - self.cust_threshold, 1e-6), 0.0), 1.5)

    def _resolve_markouts(self, pv):
        """Score pending RFQs whose 10-update markout is now observable (all customers, all RFQs)."""
        if not self.pending_mk:
            return
        keep = []
        for cid, product, sign, pv0 in self.pending_mk:
            if pv < pv0 + 10:
                keep.append((cid, product, sign, pv0))
                continue
            p0 = self.price_hist.get(pv0)
            p1 = self.price_hist.get(pv0 + 10)
            if p0 is None or p1 is None or product not in p0 or product not in p1:
                continue
            sd = self._sigma(product, p0[product]) * math.sqrt(10.0)
            z = sign * (p1[product] - p0[product]) / max(sd, 1e-9)
            acc = self.cust.setdefault(cid, [0.0, 0])
            acc[0] += min(max(z, -4.0), 4.0)
            acc[1] += 1
        self.pending_mk = keep
        if len(self.pending_mk) > 1000:
            del self.pending_mk[:-600]

    def _drift(self, b):
        """Expected next-update move of base product b (price units)."""
        if not self.drift_on:
            return 0.0
        return (self.mu.get(b, 0.0) + self.flow_gain * self._cust_drift(b)
                + self.flow_weight * self.sd_mu.get(b, 0.0) * self.flow.get(b, 0.0))

    def _drift_product(self, product):
        return sum(w * self._drift(b) for b, w in self._base_weights(product).items() if b in self.mu)

    def _note_orders(self, orders):
        """Register this interval's RFQs once: informed customers' sides feed the drift signal."""
        for o in orders:
            try:
                oid = o.get("order_id")
                if oid in self.seen_orders:
                    continue
                side = self._side(o)
                product, qty, cid = o.get("product_id"), self._num(o.get("quantity")), str(o.get("customer_id"))
                self.seen_orders[oid] = (product, side, qty, cid, self.interval_id)
                if qty > 0:
                    self.qty_sum += qty
                    self.qty_n += 1
                if side and product in self.expanded and isinstance(self.price_version, int):
                    self.pending_mk.append((cid, product, 1.0 if side == "BUY" else -1.0, self.price_version))
                if self.cust_flow and side and product in self.expanded and isinstance(self.price_version, int):
                    table = CUSTOMER_COEF.get(cid)
                    if table:
                        qq = min(table, key=lambda kk: abs(kk - qty))
                        bp = table[qq] / 10.0 * self.flow_shrink * (1.0 if side == "BUY" else -1.0)
                        if bp:
                            start = self.price_version + BOX_LAG
                            for b in self._base_weights(product):
                                if b in self.cflow:
                                    self.cflow[b][start] = self.cflow[b].get(start, 0.0) + bp
                w = self._cust_weight(cid) if self.flow_weight else 0.0
                if w and side and product in self.expanded:
                    s = 1.0 if side == "BUY" else -1.0
                    weights = self._base_weights(product)
                    share = 1.0 / max(len(weights), 1)
                    for b in weights:
                        if b in self.flow:
                            self.flow[b] += w * s * share
            except Exception:
                continue
        if len(self.seen_orders) > 3000:
            keep = {k: v for k, v in self.seen_orders.items() if v[4] is not None and v[4] >= (self.interval_id or 0) - 2}
            self.seen_orders = keep

    def _roll(self):
        """New interval: last interval's quotes are decided; score the ones whose results arrived."""
        self.stats["quotes"] += len(self.live)
        self.prev_live = self.live
        self.live = {}

    def _remaining(self, market):
        pv = market.get("price_version")
        if market.get("closing"):
            if self.close_pv0 is not None and isinstance(pv, int):
                return max(self.final_updates - (pv - self.close_pv0), 0)
            return self.final_updates
        last = self.n_intervals * self.ticks + 1 + self.final_updates
        if isinstance(pv, int):
            # Never assume the end is nearer than 10 updates while the exchange has not said "closing".
            return max(last - pv, self.ticks)
        return self.rmax

    def _context(self, market, portfolio):
        products = market.get("products") or {}
        prices = {}
        for p, v in (market.get("prices") or {}).items():
            v = self._num(v, None)
            if v is not None and v > 0 and p in products:
                prices[p] = v
        positions = {p: self._num(v) for p, v in ((portfolio or {}).get("positions") or {}).items()}
        for p in products:
            positions.setdefault(p, 0.0)
        self._sync(products)
        return prices, products, positions

    # ============================================================================================
    # Book optimiser
    # ============================================================================================
    def _optimise(self, positions, prices, products, rem, closing):
        """Target positions: drift value + spread continuation - fees - breach costs (coordinate ascent)."""
        last = closing and rem <= 0
        names = [p for p in products if p in prices]
        idx = {p: i for i, p in enumerate(names)}
        q0 = np.array([positions.get(p, 0.0) for p in names], dtype=float)
        fee = np.array([self._fee(products[p], prices[p]) if self._tradable(products[p]) else 0.0 for p in names])
        tradable = np.array([1.0 if self._tradable(products[p]) else 0.0 for p in names])
        lim_long = np.array([self._lim(products[p], closing)[0] for p in names])
        lim_short = np.array([self._lim(products[p], closing)[1] for p in names])
        breach = np.array([10.0 + 3.0 * self._num(products[p].get("breach_penalty_per_unit")) for p in names])
        # Drift value per base product: H * (mu e - kappa sd_mu e^2 / (2 L)).
        h = min(max(rem, 0), self.horizon_cap)
        H = 0.0 if last else self.rho * (1.0 - self.rho ** h) / max(1.0 - self.rho, 1e-9)
        bases = [b for b in self.bases if b in idx]
        W = np.zeros((len(bases), len(names)))
        for bi, b in enumerate(bases):
            for p in names:
                if not self.c_dir and self.expanded.get(p):
                    continue                              # formula products carry no directional book
                W[bi, idx[p]] = self._base_weights(p).get(b, 0.0)
        mu = np.array([self.mu.get(b, 0.0) + self.flow_weight * self.sd_mu.get(b, 0.0) * self.flow.get(b, 0.0)
                       for b in bases])
        if self.z0 > 0.0:
            conf = np.array([min(1.0, abs(self.mu.get(b, 0.0)) / math.sqrt(max(self.var.get(b, 1e-9), 1e-12)) / self.z0)
                             for b in bases])
            mu = mu * conf
        if self.cust_flow and H > 0.0 and not last:
            # known customer drift over the horizon, expressed as an equivalent per-update drift under H
            pv = self.price_version
            mu = mu + self.flow_gain * np.array([self._cust_value(b, pv, prices.get(b, LEVEL_REF.get(b, 100.0)), h) / H
                                                 for b in bases])
        L = np.array([self.dir_frac * min(lim_long[idx[b]], lim_short[idx[b]]) if math.isfinite(min(lim_long[idx[b]], lim_short[idx[b]])) else 50.0 for b in bases])
        curv = np.array([self.kappa * self.sd_mu.get(b, 0.05) for b in bases]) / (2.0 * np.maximum(L, 1.0))
        if self.vol_adapt:
            ratio = np.array([max(1.0, self.ewvar.get(b, 1.0) / max(self._se2(b), 1e-9)) for b in bases])
            curv = curv * ratio ** self.vol_curv_power   # higher realised vol -> smaller directional book
        inst = self.inst if (self.book and self.inst and self.inst["k"] in idx and all(p in idx for p in self.inst["vec"])) else None
        S = self._spread(prices) if inst else 0.0
        # Products that are neither bases nor the instrument: flatten.
        loose = np.array([0.0 if (p in bases or (inst and p in inst["vec"])) else 1.0 for p in names])

        def objective(qs):
            """qs: (n_cand, n_products) candidate position rows."""
            val = -np.abs(qs - q0) @ fee
            over = np.maximum(qs - lim_long, 0.0) + np.maximum(-lim_short - qs, 0.0)
            val -= over @ breach
            e = qs @ W.T                                  # (n_cand, n_bases)
            val += H * (e @ mu - (e * e) @ curv)
            val -= (np.abs(qs) * loose).sum(axis=1) * 1.0
            if inst:
                xc = qs[:, idx[inst["k"]]]
                val += -(xc - q0[idx[inst["k"]]]) * S + self._cont(rem, S, xc)
            return val

        q = q0.copy()
        cands = {}
        for p in names:
            i = idx[p]
            lot = self._lot(products[p])
            lo = -lim_short[i] if math.isfinite(lim_short[i]) else -200.0 * lot
            hi = lim_long[i] if math.isfinite(lim_long[i]) else 200.0 * lot
            grid = np.arange(lo, hi + 1e-9, lot)
            if len(grid) > 241:
                grid = np.linspace(lo, hi, 241)
                grid = np.round(grid / lot) * lot
            cands[p] = np.unique(np.concatenate([grid, [q0[i]]]))
        for sweep in range(4):
            changed = False
            for p in names:
                if not tradable[idx[p]]:
                    continue
                i = idx[p]
                c = cands[p]
                qs = np.repeat(q[None, :], len(c), axis=0)
                qs[:, i] = c
                val = objective(qs)
                best = float(c[int(np.argmax(val))])
                if abs(best - q[i]) > 1e-9:
                    q[i] = best
                    changed = True
            if not changed:
                break
        return {p: float(q[idx[p]]) for p in names}

    # ============================================================================================
    # Quoting
    # ============================================================================================
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception as exc:
            self._report("quote", exc)
            try:
                return self._safe_quote(orders, market, portfolio)
            except Exception as exc2:
                self._report("quote-fallback", exc2)
                try:
                    return {o["order_id"]: None for o in orders or [] if isinstance(o, dict) and "order_id" in o}
                except Exception:
                    return {}

    def _safe_quote(self, orders, market, portfolio):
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
                    self.stats["fallback"] += 1
            except Exception:
                if oid is not None:
                    quotes[oid] = None
        return quotes

    def _win_model(self, product, cls):
        key = (product, cls)
        wm = self.win.get(key)
        if wm is None:
            wm = WinModel(self.grid, 0.0, self.prior_hi, 6.0, self.limit_prior)
            self.win[key] = wm
        return wm

    def _governor(self, market):
        """(orders multiplier, notional multiplier) for the volume bonus from the live leaderboard.
        A rival can win at most the RFQs still to come; a lead of gov_safe x that many is treated as secure
        (multiplier 0: quote at full edge), no lead or behind gets gov_max, linear in between. Before the
        first result the multiplier is 1 (plain r3m2 behaviour)."""
        if not self.rival_orders and self.my_orders == 0:
            return 1.0, 1.0
        rem_rfqs = self.rfq_rate * max(self._remaining(market), 0) / max(self.ticks, 1)
        ntl_per = self.ntl_sum / self.ntl_n if self.ntl_n else 500.0
        best_o = max(self.rival_orders.values(), default=0)
        best_n = max(self.rival_notional.values(), default=0.0)
        out = []
        for lead, span in ((self.my_orders - best_o, self.gov_safe * rem_rfqs),
                           (self.my_notional - best_n, self.gov_safe * rem_rfqs * ntl_per)):
            u = lead / span if span > 0 else (1.0 if lead > 0 else 0.0)
            g = self.gov_max * min(max(1.0 - u, 0.0), 1.0)
            out.append(max(g, self.gov_floor))
        return out[0], out[1]

    def _budget_left(self):
        """Subsidy we may still pay: a share of the markup income earned so far (safe, drift-independent),
        plus a share of realised PnL beyond a threshold (so a zero-mean world funds almost nothing)."""
        income = max(self.stats["markup_sum"], 0.0)
        # While the live rank is contested (multiplier above 1) the budget shares are boosted, up to
        # gov_budget_boost x at full escalation; the income share never exceeds the income itself.
        esc = min(max(max(self.gov) - 1.0, 0.0) / max(self.gov_max - 1.0, 1e-9), 1.0) if self.governor else 0.0
        boost = 1.0 + (self.gov_budget_boost - 1.0) * esc
        return (min(self.budget_income_frac * boost, 1.0) * income
                + self.budget_pnl_frac * boost * max(self.pnl_now - self.pnl_threshold, 0.0)
                + self.budget_floor - self.subsidy_spent)

    def _pace(self):
        """Budget spread over the units still expected this session, as a per-unit bonus."""
        left = self._budget_left()
        if left <= 0.0:
            return 0.0
        iid = self.interval_id if isinstance(self.interval_id, int) else 1
        intervals_left = max(self.n_intervals - iid + 1, 1)
        avg_qty = self.qty_sum / self.qty_n if self.qty_n else 5.3
        units = max(intervals_left * self.rfq_rate * avg_qty, self.pace_floor_units)
        return min(left / units, self.subsidy_max)

    def _quote(self, orders, market, portfolio):
        self._observe(market)
        if not orders or market.get("closing"):
            return {}
        prices, products, positions = self._context(market, portfolio)
        self.pnl_now = self._num((portfolio or {}).get("pnl"), self.pnl_now)
        self._note_orders(orders)
        self.rfq_rate = max(float(len(orders)), 1.0)
        rem = self._remaining(market)
        # Book after the hedge that follows this quote(): fills are valued against that book.
        try:
            target = self._optimise(positions, prices, products, rem, False)
        except Exception as exc:
            self._report("optimise", exc)
            target = dict(positions)
        self._target = target
        budget_ok = self._budget_left() > 0.0
        pace = self._pace() if budget_ok else 0.0
        self.gov = self._governor(market) if self.governor else (1.0, 1.0)
        self.stats["gov_o_sum"] += self.gov[0]
        self.stats["gov_n_sum"] += self.gov[1]
        self.stats["gov_calls"] += 1
        if max(self.gov) <= 0.0:
            self.stats["gov_lock"] += 1
        quotes, groups, cache = {}, {}, {}
        for o in orders:
            oid = o.get("order_id") if isinstance(o, dict) else None
            try:
                product, side, qty = o["product_id"], self._side(o), float(o["quantity"])
                spec = products.get(product)
                if product not in prices or not spec or side is None or not qty > 0:
                    quotes[oid] = None
                    continue
                cid = str(o.get("customer_id"))
                self.ntl_sum += prices[product] * qty
                self.ntl_n += 1
                # Competition class follows the names rivals are likely to treat as informed (the published history);
                # our own posterior only sets the flow weight and the adverse-selection premium.
                cls = "inf" if (self.informed_class and cid in INFORMED_WEIGHT) else "uni"
                theta = round(max(self._theta(cid), 0.0), 2) if self.tox_premium else 0.0
                ck = (product, side, qty, cls, theta)
                if ck not in cache:
                    cache[ck] = self._markup(product, side, qty, cls, prices, products, positions, target, budget_ok,
                                             pace, theta)
                markup, cost = cache[ck]
                if markup is None:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    continue
                groups.setdefault((product, side), []).append((markup, qty, oid, cost))
            except Exception:
                if oid is not None:
                    quotes[oid] = None
        # Capacity: if every same-side quote filled at once, stay within the interval limit plus cure room
        # (the excess is traded back at the next update, before the next checkpoint).
        for (product, side), items in groups.items():
            spec = products[product]
            long_, short = self._lim(spec, False)
            now, after = positions.get(product, 0.0), target.get(product, positions.get(product, 0.0))
            limit = short if side == "BUY" else long_
            pos = min(now, after) if side == "BUY" else max(now, after)
            room = (pos + short if side == "BUY" else long_ - pos) * self.limit_use + self.cure_room * limit
            if not math.isfinite(room):
                room = _INF
            tick = self._num(spec.get("tick_size"), 0.01) or 0.01
            ref = prices[product]
            for markup, qty, oid, cost in sorted(items, key=lambda t: t[0]):
                if qty > room + 1e-9:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    continue
                price = round_quote(ref + markup if side == "BUY" else ref - markup, tick, side)
                if not (math.isfinite(price) and price > 0):
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    continue
                room -= qty
                quotes[oid] = float(price)
                self.live[oid] = (product, side, qty, float(markup), float(cost))
        return quotes

    def _markup(self, product, side, qty, cls, prices, products, positions, target, budget_ok, pace=0.0, theta=0.0):
        """(markup vs exchange price or None, cost) for one RFQ class."""
        spec = products[product]
        ref = prices[product]
        d = -qty if side == "BUY" else qty                    # our position change if we win
        sign = 1.0 if side == "BUY" else -1.0                  # +1: we sell to the customer
        fair = self._fair(product, prices)
        rich = sign * (ref - fair)                             # > 0: we trade the product in our favour vs settlement
        own_fee = self._fee(spec, ref)
        base_w = self._base_weights(product)
        hedge_fee = sum(abs(w) * self._fee(products[b], prices[b]) for b, w in base_w.items() if b in products and b in prices)
        drift1 = self._drift_product(product)                  # expected next move of the product
        if self.expanded.get(product):
            # spread reversion of the formula product over one update
            s_now = ref - fair
            drift1 += (self.phi - 1.0) * (s_now - self.spread_mean)
        # Unit value at zero markup: hold hedged with the legs to settlement, or unwind next update.
        hold = rich - hedge_fee
        unwind = -own_fee - sign * drift1
        if self.expanded.get(product):
            unwind = (1.0 - self.phi) * rich - own_fee - sign * self._drift_product(product)
        # Does the fill move the book toward its target (then the hedge fee is saved)?
        q_now, q_tgt = positions.get(product, 0.0), target.get(product, positions.get(product, 0.0))
        toward = abs(q_now + d - q_tgt) < abs(q_now - q_tgt) - 1e-9
        unit = max(hold, unwind)
        if toward:
            unit = max(unit, -sign * drift1 + own_fee * min(1.0, abs(q_now - q_tgt) / qty))
        cost = -unit
        # Adverse selection: an informed customer's expected one-update move against us (theta is the posterior
        # 10-update markout in noise-sd units, so one update is theta x sigma / sqrt(10)).
        if theta > 0.0:
            cost += theta * self._sigma(product, ref) / math.sqrt(10.0)
        # Volatility-scaled risk charge on the one move between the match and our hedge (grows with vol^2).
        if self.gamma_vol > 0.0:
            var1 = 0.0
            for b, w in base_w.items():
                var1 += (w * w) * (self.ewvar.get(b, self._se2(b)) if self.vol_adapt else self._se2(b))
            cost += 0.5 * self.gamma_vol * var1 * qty
        # Value of volume (points), only while the subsidy budget lasts.
        bonus = 0.0
        g_o, g_n = self.gov
        if budget_ok:
            bonus = g_o * self.lam_order / qty + g_n * self.lam_notional * ref + max(g_o, g_n) * pace
        wm = self._win_model(product, cls)
        pw = wm.p_win() if (self.results_have_price or self.results_have_price is None) else wm.p_win_logistic()
        g = self.grid
        ev = (g - cost + bonus) * pw
        # Never quote below (cost - subsidy_max) or below the budget; never below min_edge over cost without bonus.
        cap = self.subsidy_max * (max(1.0, g_o, g_n) if self.gov_cap else 1.0)
        floor = max(cost - (cap if budget_ok else 0.0), self.min_markup)
        mask = g >= floor - 1e-9
        if not mask.any():
            return None, cost
        ev = np.where(mask, ev, -_INF)
        i = int(np.argmax(ev))
        m = float(g[i])
        if ev[i] <= 0.0 and m < cost + self.min_edge:
            # no positive expected value anywhere: quote at cost + min_edge (harmless if it fills)
            m = cost + max(self.min_edge, 0.01)
        if not math.isfinite(m) or m > self.max_markup:
            return None, cost
        return m, cost

    # ============================================================================================
    # Results and fills
    # ============================================================================================
    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            info = self.seen_orders.get(oid)
            if info is None:
                return
            product, side, qty, cid, iid = info
            if product is None or side is None:
                return
            cls = "inf" if (self.informed_class and cid in INFORMED_WEIGHT) else "uni"
            wm = self._win_model(product, cls)
            mine = self.live.get(oid) or self.prev_live.get(oid)
            our_m = mine[3] if mine else None
            won = bool(result.get("traded"))
            status = result.get("status")
            price = result.get("price")
            winner = result.get("winner")
            if winner is not None and price is not None and status != "expired" and qty > 0:
                ntl = float(price) * qty
                if won:
                    self.my_name = winner
                    self.my_orders += 1
                    self.my_notional += ntl
                elif winner != self.my_name:
                    self.rival_orders[winner] = self.rival_orders.get(winner, 0) + 1
                    self.rival_notional[winner] = self.rival_notional.get(winner, 0.0) + ntl
            if mine is not None:
                wm.observe_own(our_m, won)
                if won:
                    self.stats["wins"] += 1
                    self.stats["markup_sum"] += our_m * qty
                    self.stats["fills_units"] += qty
                    sub = max(mine[4] - our_m, 0.0) * qty
                    self.subsidy_spent += sub
                    self.stats["subsidy"] += sub
            if status == "expired":
                self.stats["expired"] += 1
                if our_m is not None:
                    wm.observe(our_m, False)
                return
            ref = (self.match_ref.get(result.get("interval_id")) or {}).get(product)
            if price is not None and ref is not None and self.use_results:
                self.results_have_price = True
                win_m = (float(price) - ref) if side == "BUY" else (ref - float(price))
                if won:
                    wm.observe(our_m if our_m is not None else win_m, False)
                else:
                    wm.observe(win_m, True)
                wm.note_fill_markup(win_m)
            else:
                if self.results_have_price is None and price is None:
                    self.results_have_price = False
                if our_m is not None:
                    wm.observe(our_m, False) if won else None
        except Exception as exc:
            self._report("result", exc)

    def on_fill(self, fill, portfolio=None, exchange=None):
        try:
            if fill.get("source") == "customer" and fill.get("order_id") is not None:
                self.won.add(fill.get("order_id"))
                if len(self.won) > 3000:
                    self.won = set()
        except Exception:
            pass

    # ============================================================================================
    # Hedging / exchange trading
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
        self.pnl_now = self._num((portfolio or {}).get("pnl"), self.pnl_now)
        closing = bool(market.get("closing", False))
        rem = self._remaining(market)
        targets = self._optimise(positions, prices, products, rem, closing)
        if closing and rem <= 0 and self.final_trade:
            targets = self._final_targets(positions, prices, products)
        trades = []
        for product, tgt in targets.items():
            spec = products.get(product)
            if not self._tradable(spec):
                continue
            delta = tgt - positions.get(product, 0.0)
            lot = self._lot(spec)
            long_, short = self._lim(spec, closing)
            pos = positions.get(product, 0.0)
            over = pos > long_ + 1e-9 or pos < -short - 1e-9
            # Deadband: small rebalances are not worth the fee unless curing a breach or closing.
            if abs(delta) < self.deadband * lot and not over and not closing:
                continue
            qty = round_lot(abs(delta), lot)
            if qty > 0:
                trades.append((str(product), "BUY" if delta > 0 else "SELL", float(qty)))
        trades.sort(key=lambda t: 0 if (positions.get(t[0], 0.0) > 0) == (t[1] == "SELL") else 1)
        for t in trades:
            if t[0] == (self.inst or {}).get("k"):
                self.stats["c_turnover"] += t[2]
            else:
                self.stats["dir_turnover"] += t[2]
        return trades

    def _final_targets(self, positions, prices, products):
        """Last update: its prices are the settlement prices; trade formula products against them."""
        targets = {}
        for product, spec in products.items():
            if product not in prices or not self._tradable(spec):
                continue
            long_, short = self._lim(spec, True)
            pos = positions.get(product, 0.0)
            target = min(max(pos, -short), long_)
            if self.expanded.get(product):
                gap = prices[product] - self._fair(product, prices)
                hurdle = self._fee(spec, prices[product]) + self.final_margin
                if gap > hurdle and math.isfinite(short):
                    target = -short
                elif -gap > hurdle and math.isfinite(long_):
                    target = long_
            targets[product] = target
        return targets

    def _cure_only(self, market, portfolio):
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



# =====================================================================================================
# ORDER LAYER (team 1960 r3_hybrid "fixed" quoter, appended to the engine above, renamed _BaseDealer).
# The engine prices, hedges and handles limits as before. Every quote it makes is then moved to at least the
# fixed rule's edge vs the exchange price, fix_a + fix_b / qty per unit (negative = we pay the customer),
# while the subsidy budget lay_base + lay_share x max(PnL so far, 0) lasts, so a session that has made no
# money buys no orders. Never makes a quote worse than the engine's, never quotes where the engine declined.
# =====================================================================================================
PRESET_KW = {'lay_share': 1.0, 'fix_a': -0.05, 'fix_b': -0.2, 'kappa': 0.1}      # this file's settings (layer and engine keywords); constructor keywords override them


class Dealer(_BaseDealer):
    LAYER = dict(lay_on=True, fix_a=-0.02, fix_b=-0.25, lay_base=0.0, lay_share=0.3)

    def __init__(self, **kw):
        kw = {**PRESET_KW, **kw}
        lay = dict(self.LAYER)
        for k in list(kw):
            if k in lay:
                lay[k] = kw.pop(k)
        super().__init__(**kw)
        self._lay = lay
        self._lay_spent = 0.0
        self._lay_last = {}

    def quote(self, orders, market, portfolio):
        q = super().quote(orders, market, portfolio)
        try:
            return self._lay_adjust(q, orders, market, portfolio)
        except Exception:
            return q

    def _lay_adjust(self, q, orders, market, portfolio):
        g = self._lay
        if not g["lay_on"] or market.get("closing") or not isinstance(q, dict):
            return q
        pnl = float((portfolio or {}).get("pnl", 0.0) or 0.0)
        left = g["lay_base"] + g["lay_share"] * max(pnl, 0.0) - self._lay_spent
        prices, products = market.get("prices") or {}, market.get("products") or {}
        out = dict(q)
        for o in orders or ():
            oid = o.get("order_id")
            p = q.get(oid)
            if p is None or left <= 0.0:
                continue
            product, side, qty = o["product_id"], o["side"], float(o["quantity"])
            ref = float(prices[product])
            tick = float(products[product].get("tick_size") or 0.01)
            want = g["fix_a"] + g["fix_b"] / qty
            newp = round_quote(ref + want if side == "BUY" else ref - want, tick, side)
            used = (p - newp) if side == "BUY" else (newp - p)       # extra paid per unit vs the engine's quote
            if not (newp > 0 and used > 1e-9):
                continue
            out[oid] = float(newp)
            self._lay_last[oid] = used
            live = getattr(self, "live", {}).get(oid)
            if live is not None:                                     # the engine's win model sees the real markup
                self.live[oid] = live[:3] + ((newp - ref) if side == "BUY" else (ref - newp),) + live[4:]
            left -= used * qty                                       # reserve as if it fills
        if len(self._lay_last) > 2000:
            self._lay_last = dict(list(self._lay_last.items())[-1000:])
        return out

    def on_customer_result(self, result):
        r = super().on_customer_result(result)
        try:
            used = self._lay_last.pop(result.get("order_id"), None)
            if used is not None and result.get("traded"):
                self._lay_spent += used * float(result.get("quantity", 0) or 0)
        except Exception:
            pass
        return r
