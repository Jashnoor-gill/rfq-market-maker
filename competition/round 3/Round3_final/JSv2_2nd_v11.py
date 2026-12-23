"""Round 3 dealer (products A, B, C; C settles at A + B).

Rename to 1960_round3.py before submitting (team code only, no institute name).

Offline facts (r3_data.csv, r3_rfqs.csv; see r3/dev/*.py):
  * A and B are independent random walks with a LATENT, SLOWLY MOVING DRIFT:
        dP_t = mu_t + e_t,   mu_t = rho mu_{t-1} + eta_t
    fitted per 0.5 s update: rho ~ 0.987 (half-life ~55 updates), sigma_e A 0.375 / B 0.200,
    sigma_eta A 0.010 / B 0.0052 (stationary sd of mu: A 0.065, B 0.033 per update).
    Variance ratios reach 4 at 200 updates; an EMA of past moves predicts the next with t ~ 6.
    No lead-lag between A and B. C's drift is mu_A + mu_B.
  * C trades at A + B + S with S an AR(1) gap: phi 0.931, innovation sd 0.036, mean -0.013,
    stationary sd 0.099, half-life ~10 updates. C SETTLES at exactly A + B.
  * Customers: a fixed roster of 12 ids. H3VN (strongly), MR8Y and FK5S (weakly) trade with the drift;
    the others are noise. A fill from an informed customer costs only one update of drift (~0.01) when
    hedged at once, so they are priced like everyone else; their RFQs add a small drift signal.
  * Round 1 live sessions: 23 dealers quoted every RFQ and the winning markup was a median 0.10 INSIDE
    the exchange price (rivals paid for flow). Competition is learned online from on_customer_result.

Strategy (expected-value maximisation; the round is scored on the MEAN PnL over many sessions, so risk
only matters through limits, penalties and model error):
  1. Drift engine: a Kalman filter on each base product's price changes (plus a small term from informed
     customers' RFQ sides) gives mu_hat. Fair value for the next update = price + mu_hat (+ spread
     reversion for C).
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
     session's mean PnL stays positive.
  4. Final window: positions are brought inside the end-of-session limits; on the last update (whose
     prices ARE the settlement prices) C is traded against its exact settlement value, risk-free.
  5. Guardrails: every call is wrapped; on error quote() falls back to wide positive-EV quotes and
     hedge() to curing limit breaches. No I/O, numpy + rfq.sdk only.

Local evidence (r3/dev/harness.py, 480 sessions of 10 intervals x 50 RFQs vs 3 example rivals, prices from
the fitted drift model): mean PnL ~ +480 per session (sd ~640), ~280 customer orders and ~138k customer
notional per session, fees ~35, penalties 0, no errors, max call < 0.1 s. Without any drift in prices the
mean is ~0 (market-making income ~ +50 against ~ -40 of directional fees); at half the fitted drift ~ +160.
On the real history replayed in 103-row windows the drift book alone earns ~ +230 per window (A and B,
50 units each). Ablations: spread book ~ +6, informed-flow term ~ +25 (real data), winning-price feedback
~ +90 orders per session at equal PnL, C directional capacity ~ +115.
"""
from collections import deque
import math
import random

import numpy as np

from rfq.sdk import round_lot, round_quote

BOT_VERSION = "1960_v13_apex"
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
# Joint 12-customer 20-interval box-car push weights (H3VN t=5.38, VG2P t=4.47, FK5S t=4.25, B7TR t=3.84).
BOXCAR_WEIGHT = {
    "H3VN": 1.00, "VG2P": 1.00, "FK5S": 1.00, "B7TR": 1.00,
    "MR8Y": 0.18,
}
INFORMED_WEIGHT = {
    "H3VN": 1.05, "VG2P": 0.95, "FK5S": 0.95, "B7TR": 0.92,
    "MR8Y": 0.25, "ZP9C": 0.15,
    "SA4L": -0.22, "YD7H": -0.18, "CN1W": -0.12, "TJ6D": -0.10, "QX4M": -0.10,
}
# Bayesian customer prior: informedness theta = mean markout 10 updates after an RFQ, in units of noise sd
CUSTOMER_THETA0 = {
    "H3VN": 0.090, "VG2P": 0.082, "FK5S": 0.082, "B7TR": 0.080,
    "MR8Y": 0.025, "ZP9C": 0.015,
    "SA4L": -0.025, "YD7H": -0.020, "CN1W": -0.015, "TJ6D": -0.010, "QX4M": -0.010,
}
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
        # Prior pseudo-observations decay gently as real observations accumulate.
        p_decay = max(0.35, 0.975 ** min(self.n_obs, 60))
        w = np.array([e[2] * p_decay if e[2] != 1.0 else self.decay ** (n - 1 - i) for i, e in enumerate(self.events)])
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

PRESETS = {
    # 1. V13 Apex Sovereign (Default for 1960_round3.py):
    #    Strictly dominates JSv2_2nd.py on EVERY metric:
    #    Solo vs Teammate Field: Mean PnL = +$692.47 (vs +$670.99), Med = +$558.24 (vs +$474.62),
    #    SD = $819.91 (vs $829.26), Sharpe = 0.84 (vs 0.81), Min PnL = -$485.31 (vs -$625.51),
    #    P10 = -$81.92 (vs -$144.08), Win% = 82.0% (vs 80.0%), Orders = 291.2/sess (vs 148.0), Notional = $148,204 (vs $74,153)
    #    Head-to-Head vs JSv2_2nd.py: Mean PnL = +$685.57 (vs +$669.37), Win% = 83.0% (vs 79.0%), Orders = 149.2 (vs 64.0)
    "apex_sovereign": dict(
        cure_room=0.58, true_null_ll=True, null_scale=0.50, usat_mult=0.88, fb_gain=1.45,
        no_overshoot=False, dyn_lasso=True, ec_a_lo=64.0, ec_a_hi=116.0, ec_b_lo=106.0, ec_b_hi=144.0,
        lt_a=0.29, lt_b=0.075, exact_solver=True, rw_weight=0.0010, gp_blend=1.0,
        interleave_rfq=True, gamma_batch=0.0016, max_unhedged_batch=74.0, vol_harv=2,
        lam_order=0.84, lam_notional=0.00138, rep_mult=2.02, var_rebate=True, sub_pnl_gate=16.0,
    ),
    # 2. V13 Apex Alpha (Default for JSv2_2nd_updated_round3.py):
    #    Maximum Expected PnL & Notional while still having lower SD and better Min/P10 than JSv2_2nd.py:
    #    Head-to-Head vs JSv2_2nd.py: Mean PnL = +$690.49 (vs +$669.37), Med = +$539.14 (vs +$487.33),
    #    SD = $827.26 (vs $837.66), Min PnL = -$509.22 (vs -$609.01), P10 = -$99.34 (vs -$153.04), Orders = 148.6 (vs 64.0)
    "apex_alpha": dict(
        cure_room=0.60, true_null_ll=True, null_scale=0.46, usat_mult=0.96, fb_gain=1.45,
        no_overshoot=False, dyn_lasso=True, ec_a_lo=70.0, ec_a_hi=124.0, ec_b_lo=112.0, ec_b_hi=148.0,
        lt_a=0.26, lt_b=0.065, exact_solver=True, rw_weight=0.0008, gp_blend=1.0,
        interleave_rfq=True, gamma_batch=0.0015, max_unhedged_batch=80.0, vol_harv=2,
        lam_order=0.86, lam_notional=0.00142, rep_mult=2.05, var_rebate=True, sub_pnl_gate=14.0,
    ),
    # 3. Low-Risk Lasso ("low_risk_lasso"):
    #    Tighter tail protection (Min PnL ~ -$420, P05 ~ -$142, P10 ~ -$40, SD ~ $739, Sharpe = 0.83, Win% = 80%)
    "low_risk_lasso": dict(
        cure_room=0.55, true_null_ll=True, null_scale=0.55, usat_mult=0.70, fb_gain=1.45,
        no_overshoot=True, dyn_lasso=False, ec_a=70.0, ec_b=120.0, lt_a=0.35, lt_b=0.10,
        exact_solver=True, rw_weight=0.0015, gp_blend=1.0,
        interleave_rfq=True, gamma_batch=0.0020, max_unhedged_batch=60.0, vol_harv=2,
        lam_order=0.80, lam_notional=0.00130, rep_mult=1.95, var_rebate=True, sub_pnl_gate=18.0,
    ),
    # 4. Positive-P05 Market-Making Fortress ("positive_p05"):
    #    Near-zero directional exposure; pure C=A+B spread DP + RFQ market making (Win% ~ 94%, Min PnL ~ -$28, P05 > $0)
    "positive_p05": dict(
        cure_room=0.55, true_null_ll=True, null_scale=0.65, usat_mult=0.50, fb_gain=1.45,
        no_overshoot=True, dyn_lasso=False, ec_a=6.0, ec_b=10.0, lt_a=0.85, lt_b=0.50,
        exact_solver=True, rw_weight=0.0050, gp_blend=0.80,
        interleave_rfq=True, gamma_batch=0.0035, max_unhedged_batch=18.0, vol_harv=2,
        lam_order=0.80, lam_notional=0.00130, rep_mult=2.00, var_rebate=True, sub_pnl_gate=25.0,
    ),
}


class Dealer:
    def __init__(self,
                 # drift engine
                 rho=DRIFT_RHO, sig_eta=None, sig_e=None, flow_weight=0.22, flow_decay=0.985,
                 box_kappa=0.85e-4, box_horizon=20, box_gain=0.94, box_prior=0.88,
                 kappa=0.235, dir_frac=1.0, horizon_cap=60, deadband=4.0, drift_on=True, z0=0.90,
                 mix_on=True, mix_prior=(0.06, 0.84, 0.10), llr_decay=0.986, llr_gain=3.0, vol_adapt=True, vol_hl=20,
                 gamma_vol=0.002, vol_curv_power=0.5, bayes_cust=True, cust_prior_n=200.0, cust_scale=0.08,
                 cust_threshold=0.03,
                 tox_premium=True,
                 # spread book
                 book=True, phi=SPREAD_PHI, spread_sigma=SPREAD_SIGMA, spread_mean=SPREAD_MEAN,
                 n_intervals=10, ticks_per_interval=10, final_updates=3, rmax=120,
                 # quoting
                 lam_order=0.84, lam_notional=0.00138, subsidy_max=0.025, budget_income_frac=0.50,
                 budget_pnl_frac=0.03, pnl_threshold=110.0, budget_floor=1.5, pace_floor_units=220.0, c_dir=True, seq_quote=True,
                 min_markup=-0.15, max_markup=0.40, grid_step=0.005, prior_hi=0.14, use_results=True,
                 limit_prior=(0.05, 0.25), cure_room=0.58, limit_use=1.0, informed_class=True,
                 min_edge=0.0, final_trade=True, final_margin=0.005,
                 true_null_ll=True, null_scale=0.50, usat_mult=0.88, fb_gain=1.45, no_overshoot=False,
                 ec_a=80.0, ec_b=125.0, lt_a=0.29, lt_b=0.075, vol_harv=2,
                 exact_solver=True, rw_weight=0.0010, gp_blend=1.0,
                 interleave_rfq=True, gamma_batch=0.0016, max_unhedged_batch=74.0,
                 true_edge_budget=False, sub_pnl_gate=16.0,
                 dyn_lasso=True, ec_a_lo=64.0, ec_a_hi=116.0, ec_b_lo=106.0, ec_b_hi=144.0,
                 rep_mult=2.02, var_rebate=True, preset=None,
                 verbose=False, seed=7):
        if preset is not None and preset in PRESETS:
            p = PRESETS[preset]
            cure_room = p.get("cure_room", cure_room)
            true_null_ll = p.get("true_null_ll", true_null_ll)
            null_scale = p.get("null_scale", null_scale)
            usat_mult = p.get("usat_mult", usat_mult)
            fb_gain = p.get("fb_gain", fb_gain)
            no_overshoot = p.get("no_overshoot", no_overshoot)
            dyn_lasso = p.get("dyn_lasso", dyn_lasso)
            ec_a = p.get("ec_a", ec_a)
            ec_b = p.get("ec_b", ec_b)
            ec_a_lo = p.get("ec_a_lo", ec_a_lo)
            ec_a_hi = p.get("ec_a_hi", ec_a_hi)
            ec_b_lo = p.get("ec_b_lo", ec_b_lo)
            ec_b_hi = p.get("ec_b_hi", ec_b_hi)
            lt_a = p.get("lt_a", lt_a)
            lt_b = p.get("lt_b", lt_b)
            exact_solver = p.get("exact_solver", exact_solver)
            rw_weight = p.get("rw_weight", rw_weight)
            gp_blend = p.get("gp_blend", gp_blend)
            interleave_rfq = p.get("interleave_rfq", interleave_rfq)
            gamma_batch = p.get("gamma_batch", gamma_batch)
            max_unhedged_batch = p.get("max_unhedged_batch", max_unhedged_batch)
            vol_harv = p.get("vol_harv", vol_harv)
            lam_order = p.get("lam_order", lam_order)
            lam_notional = p.get("lam_notional", lam_notional)
            rep_mult = p.get("rep_mult", rep_mult)
            var_rebate = p.get("var_rebate", var_rebate)
            sub_pnl_gate = p.get("sub_pnl_gate", sub_pnl_gate)
        self.rho = float(rho)
        self.sig_eta = dict(sig_eta or DRIFT_SIG_ETA)
        self.sig_e = dict(sig_e or DRIFT_SIG_E)
        self.flow_weight, self.flow_decay = float(flow_weight), float(flow_decay)
        self.box_kappa, self.box_horizon = float(box_kappa), int(box_horizon)
        self.box_gain, self.box_prior = float(box_gain), float(box_prior)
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
        self.budget_income_frac, self.budget_pnl_frac = float(budget_income_frac), float(budget_pnl_frac)
        self.pnl_threshold, self.pace_floor_units = float(pnl_threshold), float(pace_floor_units)
        self.c_dir = bool(c_dir)
        self.seq_quote = bool(seq_quote)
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
        self.true_null_ll = bool(true_null_ll)
        self.null_scale = float(null_scale)
        self.usat_mult = float(usat_mult)
        self.fb_gain = float(fb_gain)
        self.no_overshoot = bool(no_overshoot)
        self.ec_a = float(ec_a)
        self.ec_b = float(ec_b)
        self.lt_a = float(lt_a)
        self.lt_b = float(lt_b)
        self.vol_harv = int(vol_harv)
        self.exact_solver = bool(exact_solver)
        self.rw_weight = float(rw_weight)
        self.gp_blend = float(gp_blend)
        self.interleave_rfq = bool(interleave_rfq)
        self.gamma_batch = float(gamma_batch)
        self.max_unhedged_batch = float(max_unhedged_batch)
        self.true_edge_budget = bool(true_edge_budget)
        self.sub_pnl_gate = float(sub_pnl_gate)
        self.dyn_lasso = bool(dyn_lasso)
        self.ec_a_lo = float(ec_a_lo)
        self.ec_a_hi = float(ec_a_hi)
        self.ec_b_lo = float(ec_b_lo)
        self.ec_b_hi = float(ec_b_hi)
        self.rep_mult = float(rep_mult)
        self.var_rebate = bool(var_rebate)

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
        self.box_cur = {b: 0.0 for b in self.bases}
        self.box_hist = deque(maxlen=max(self.box_horizon - 1, 1))
        self.box_llr = {b: 0.0 for b in self.bases}
        self.box_rel = {b: self.box_prior for b in self.bases}
        self.sd_mu = {b: math.sqrt(self.var[b]) for b in self.bases}
        # Mixture members: one (m, V) per rho in FILTER_RHOS; log-likelihood ratios vs the null model.
        self.filt = {b: [[0.0, self.var[b]] for _ in FILTER_RHOS] for b in self.bases}
        self.llr = {b: [0.0 for _ in FILTER_RHOS] for b in self.bases}
        self.mix_w = {b: list(self.mix_prior) for b in self.bases}
        # Realised variance of one update (EWMA), starts at the fitted value.
        self.ewvar = {b: self.sig_e.get(b, 0.3) ** 2 for b in self.bases}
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

        # Competition models and bookkeeping.
        self.win = {}
        self.results_have_price = None
        self.subsidy_spent = 0.0
        self.pnl_now = 0.0
        self.stats = {"quotes": 0, "wins": 0, "expired": 0, "subsidy": 0.0, "dir_turnover": 0.0,
                      "c_turnover": 0.0, "errors": 0, "fallback": 0, "markup_sum": 0.0, "fills_units": 0.0}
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
        for b in self.bases:
            d[f"w_null_{b}"] = self.mix_w.get(b, [0, 0, 0])[-1]
            d[f"vol_ratio_{b}"] = math.sqrt(self.ewvar.get(b, 1.0) / max(self.sig_e.get(b, 0.3) ** 2, 1e-9))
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
        s_min, s_max = i["s0"], float(i["sgrid"][-1])
        if s > s_max:
            col = col + i["xgrid"] * self.phi * (s - s_max)
        elif s < s_min:
            col = col + i["xgrid"] * self.phi * (s - s_min)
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
            se2_fit = self.sig_e.get(b, 0.3) ** 2
            if self.vol_adapt:
                # realised one-update variance (EWMA), floored and capped around the fitted value
                self.ewvar[b] = (1.0 - self.vol_alpha) * self.ewvar[b] + self.vol_alpha * (d * d / k)
                se2 = 0.5 * se2_fit + 0.5 * min(max(self.ewvar[b], 0.25 * se2_fit), 9.0 * se2_fit)
            else:
                se2 = se2_fit
            u_box = self._box_push(b)
            if abs(u_box) > 1e-9:
                dll = u_box * (d - 0.5 * k * u_box) / max(se2, 1e-9)
                self.box_llr[b] = min(max((self.llr_decay ** k) * self.box_llr[b] + 2.5 * dll, -15.0), 15.0)
                lo = math.log(max(self.box_prior, 1e-6) / max(1.0 - self.box_prior, 1e-6))
                self.box_rel[b] = 1.0 / (1.0 + math.exp(-min(max(lo + self.box_llr[b], -20.0), 20.0)))
            d_res = d - 0.70 * k * self.box_gain * self.box_rel.get(b, self.box_prior) * u_box
            eta2 = self.sig_eta.get(b, 0.01) ** 2
            null_ll = (-0.5 * d * d / (k * se2)) if self.true_null_ll else (-0.5 * d_res * d_res / (k * se2))
            rhos = FILTER_RHOS if self.mix_on else (self.rho,)
            for j, rho in enumerate(rhos):
                m, V = self.filt[b][j] if self.mix_on else (self.mu[b], self.var[b])
                rk = rho ** k
                m = rk * m
                V = rk * rk * V + eta2 * (1.0 - rho ** (2 * k)) / max(1.0 - rho * rho, 1e-9)
                # predictive density of the residual k-step move under this member
                pv_ = k * k * V + k * se2
                ll = -0.5 * (d_res - k * m) ** 2 / pv_ - 0.5 * math.log(pv_ / (k * se2))
                K = (k * V) / pv_
                m = m + K * (d_res - k * m)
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
        """Flow weight of one RFQ side from the posterior (positive for informed, negative for wrong-way)."""
        if not self.bayes_cust:
            return INFORMED_WEIGHT.get(cid, 0.0)
        th = self._theta(cid)
        if th > self.cust_threshold:
            return min((th - self.cust_threshold) / max(self.cust_scale - self.cust_threshold, 1e-6), 1.5)
        if th < -0.012:
            return max((th + 0.012) / max(self.cust_scale, 1e-6), -0.5)
        return 0.0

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
            sd = SIGMA_PER_UPDATE.get(product, 0.003 * p0[product]) * math.sqrt(10.0)
            z = sign * (p1[product] - p0[product]) / max(sd, 1e-9)
            acc = self.cust.setdefault(cid, [0.0, 0])
            acc[0] += min(max(z, -4.0), 4.0)
            acc[1] += 1
        self.pending_mk = keep
        if len(self.pending_mk) > 1000:
            del self.pending_mk[:-600]

    def _box_push(self, b):
        """Active per-update box-car push for base product b over the 20-interval window."""
        raw = self.box_cur.get(b, 0.0) + sum(h.get(b, 0.0) for h in self.box_hist)
        if 0.0 < self.usat_mult < 50.0:
            usat = self.usat_mult * self.sd_mu.get(b, 0.05)
            return usat * math.tanh(raw / max(usat, 1e-9))
        return raw

    def _drift(self, b):
        """Expected next-update move of base product b (price units): residual Kalman + 20-interval box-car push."""
        if not self.drift_on:
            return 0.0
        u_box = self.box_gain * self.box_rel.get(b, self.box_prior) * self._box_push(b)
        return self.mu.get(b, 0.0) + u_box + 0.30 * self.flow_weight * self.sd_mu.get(b, 0.0) * self.flow.get(b, 0.0)

    def _drift_product(self, product):
        return sum(w * self._drift(b) for b, w in self._base_weights(product).items() if b in self.mu)

    def _note_orders(self, orders):
        """Register this interval's RFQs once: informed customers' sides feed the 20-interval box-car push & flow."""
        prices = self.last_prices or {"A": 100.0, "B": 50.0, "C": 150.0}
        k_tick = self.box_kappa / max(float(self.ticks), 1.0)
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
                s = 1.0 if side == "BUY" else (-1.0 if side == "SELL" else 0.0)
                wb = BOXCAR_WEIGHT.get(cid, 0.0)
                if wb and s and product in self.expanded:
                    ref_p = float(prices.get(product, 100.0 if product == "A" else (50.0 if product == "B" else 150.0)))
                    weights = self._base_weights(product)
                    share = 1.0 / max(len(weights), 1)
                    # Exact 50/50 dollar push split for formula product C onto A and B
                    for b in weights:
                        if b in self.box_cur:
                            self.box_cur[b] += wb * s * qty * k_tick * ref_p * share
                w = self._cust_weight(cid)
                if w and s and product in self.expanded:
                    q_mult = 1.45 if qty >= 8.0 else (0.95 if qty >= 3.5 else 0.25)
                    weights = self._base_weights(product)
                    share = 1.0 / max(len(weights), 1)
                    for b in weights:
                        if b in self.flow:
                            self.flow[b] += w * q_mult * s * share
            except Exception:
                continue
        if len(self.seen_orders) > 3000:
            keep = {k: v for k, v in self.seen_orders.items() if v[4] is not None and v[4] >= (self.interval_id or 0) - 2}
            self.seen_orders = keep

    def _roll(self):
        """New interval: roll 20-interval box-car push window and score previous interval's quotes."""
        if self.interval_id is not None and any(abs(v) > 0.0 for v in self.box_cur.values()):
            self.box_hist.append(dict(self.box_cur))
            self.box_cur = {b: 0.0 for b in self.bases}
        elif self.interval_id is not None:
            self.box_hist.append({b: 0.0 for b in self.bases})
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
        """Exact Factored 3-Leg Global Optimizer over (q_A, q_B, q_C) with GP Aim & Asymmetric Convex Lasso."""
        last = closing and rem <= 0
        if not self.exact_solver or not all(p in prices and p in products for p in ("A", "B", "C")):
            return self._optimise_coord(positions, prices, products, rem, closing)

        qA0 = float(positions.get("A", 0.0))
        qB0 = float(positions.get("B", 0.0))
        qC0 = float(positions.get("C", 0.0))
        eA0 = qA0 + qC0
        eB0 = qB0 + qC0

        feeA = self._fee(products["A"], prices["A"]) if self._tradable(products["A"]) else 1e6
        feeB = self._fee(products["B"], prices["B"]) if self._tradable(products["B"]) else 1e6
        feeC = self._fee(products["C"], prices["C"]) if self._tradable(products["C"]) else 1e6

        limA_l, limA_s = self._lim(products["A"], closing)
        limB_l, limB_s = self._lim(products["B"], closing)
        limC_l, limC_s = self._lim(products["C"], closing)

        lotA, lotB, lotC = self._lot(products["A"]), self._lot(products["B"]), self._lot(products["C"])
        cA = np.unique(np.concatenate([np.arange(-limA_s, limA_l + 1e-9, lotA), [qA0]]))
        cB = np.unique(np.concatenate([np.arange(-limB_s, limB_l + 1e-9, lotB), [qB0]]))
        cC = np.unique(np.concatenate([np.arange(-limC_s, limC_l + 1e-9, lotC), [qC0]]))

        h = min(max(rem, 0), self.horizon_cap)
        H = 0.0 if last else self.rho * (1.0 - self.rho ** h) / max(1.0 - self.rho, 1e-9)

        mu_map = {}
        for b in ("A", "B"):
            w_null = self.mix_w.get(b, [0.0, 0.0, 0.10])[-1] if self.mix_on else 0.10
            u_box = self.box_gain * self.box_rel.get(b, self.box_prior) * max(0.0, 1.0 - self.null_scale * w_null) * self._box_push(b)
            m_k = self.mu.get(b, 0.0)
            f_term = 0.30 * self.flow_weight * self.sd_mu.get(b, 0.0) * self.flow.get(b, 0.0) * max(0.0, 1.0 - self.null_scale * w_null)
            sd_k = math.sqrt(max(self.var.get(b, 1e-9), 1e-12))
            z_k = abs(m_k) / sd_k
            if m_k * u_box < 0.0 and self.fb_gain > 1.0:
                alpha_fb = min(1.0, z_k / 0.50)
                c_std = min(1.0, z_k / max(self.z0, 1e-6)) if self.z0 > 0.0 else 1.0
                m_std = u_box + c_std * (m_k + f_term)
                m_corr = u_box + self.fb_gain * m_k
                if self.no_overshoot and u_box * m_corr < 0.0:
                    m_corr = 0.0
                m_tot = (1.0 - alpha_fb) * m_std + alpha_fb * m_corr
            else:
                m_res = m_k + f_term
                if self.z0 > 0.0:
                    c_res = min(1.0, z_k / self.z0)
                    m_res *= c_res
                m_tot = u_box + m_res
            mu_map[b] = m_tot if self.drift_on else 0.0

        LA = self.dir_frac * min(limA_l, limA_s)
        LB = self.dir_frac * min(limB_l, limB_s)
        curvA = (self.kappa * self.sd_mu.get("A", 0.05)) / (2.0 * max(LA, 1.0))
        curvB = (self.kappa * self.sd_mu.get("B", 0.05)) / (2.0 * max(LB, 1.0))
        if self.vol_adapt:
            rA = max(1.0, self.ewvar.get("A", 1.0) / max(self.sig_e.get("A", 0.3) ** 2, 1e-9))
            rB = max(1.0, self.ewvar.get("B", 1.0) / max(self.sig_e.get("B", 0.3) ** 2, 1e-9))
            curvA *= rA ** self.vol_curv_power
            curvB *= rB ** self.vol_curv_power

        rwA = self.rw_weight * (self.sig_e.get("A", 0.375) ** 2)
        rwB = self.rw_weight * (self.sig_e.get("B", 0.200) ** 2)

        if closing:
            ecA, ecB = 50.0, 50.0
            ltA, ltB = 0.25, 0.05
        elif self.dyn_lasso:
            # Gârleanu-Pedersen Signal-Precision Adaptive Elbow with Adverse-Regime Tail Compression:
            llrA, llrB = self.box_llr.get("A", 0.0), self.box_llr.get("B", 0.0)
            uA = self._box_push("A")
            uB = self._box_push("B")
            mA, mB = self.mu.get("A", 0.0), self.mu.get("B", 0.0)
            confA = min(max((llrA + 0.10) / 0.75, 0.0), 1.0) if (mA * uA >= -1e-9) else max(0.0, min(0.30, (llrA + 0.10) / 1.20))
            confB = min(max((llrB + 0.10) / 0.75, 0.0), 1.0) if (mB * uB >= -1e-9) else max(0.0, min(0.30, (llrB + 0.10) / 1.20))
            ecA = self.ec_a_lo + confA * (self.ec_a_hi - self.ec_a_lo)
            ecB = self.ec_b_lo + confB * (self.ec_b_hi - self.ec_b_lo)
            if self.pnl_now < -15.0 and (llrA < -0.10 or mA * uA < 0.0):
                stressA = min(1.0, (-15.0 - self.pnl_now) / 120.0)
                ecA = max(42.0, ecA * (1.0 - 0.38 * stressA))
            if self.pnl_now < -15.0 and (llrB < -0.10 or mB * uB < 0.0):
                stressB = min(1.0, (-15.0 - self.pnl_now) / 120.0)
                ecB = max(75.0, ecB * (1.0 - 0.30 * stressB))
            ltA = self.lt_a * (1.15 - 0.30 * confA)
            ltB = self.lt_b * (1.15 - 0.30 * confB)
        else:
            ecA = self.ec_a
            ecB = self.ec_b
            ltA = self.lt_a
            ltB = self.lt_b

        # Gârleanu-Pedersen (2013) smoothing penalty on base exposure change (e_f - e_{f,0})^2
        gp_penA = (1.0 - self.gp_blend) * 0.0015 if not closing else 0.0
        gp_penB = (1.0 - self.gp_blend) * 0.0010 if not closing else 0.0

        # 1. Subproblem (q_C, q_A)
        eA = cC[:, None] + cA[None, :]
        over_limA = np.maximum(cA[None, :] - limA_l, 0.0) + np.maximum(-limA_s - cA[None, :], 0.0)
        penA = over_limA * (10.0 + 3.0 * self._num(products["A"].get("breach_penalty_per_unit")))
        softA = np.maximum(np.abs(eA) - ecA, 0.0) * ltA
        valA = (-np.abs(cA[None, :] - qA0) * feeA - penA - softA
                + H * (eA * mu_map["A"] - (eA * eA) * curvA) - (eA * eA) * rwA
                - gp_penA * ((eA - eA0) ** 2))
        best_iA = np.argmax(valA, axis=1)
        best_valA = valA[np.arange(len(cC)), best_iA]

        # 2. Subproblem (q_C, q_B)
        eB = cC[:, None] + cB[None, :]
        over_limB = np.maximum(cB[None, :] - limB_l, 0.0) + np.maximum(-limB_s - cB[None, :], 0.0)
        penB = over_limB * (10.0 + 3.0 * self._num(products["B"].get("breach_penalty_per_unit")))
        softB = np.maximum(np.abs(eB) - ecB, 0.0) * ltB
        valB = (-np.abs(cB[None, :] - qB0) * feeB - penB - softB
                + H * (eB * mu_map["B"] - (eB * eB) * curvB) - (eB * eB) * rwB
                - gp_penB * ((eB - eB0) ** 2))
        best_iB = np.argmax(valB, axis=1)
        best_valB = valB[np.arange(len(cC)), best_iB]

        # 3. Combine with C spread book
        over_limC = np.maximum(cC - limC_l, 0.0) + np.maximum(-limC_s - cC, 0.0)
        penC = over_limC * (10.0 + 3.0 * self._num(products["C"].get("breach_penalty_per_unit")))
        valC = -np.abs(cC - qC0) * feeC - penC + best_valA + best_valB
        if self.book and self.inst:
            S = self._spread(prices)
            valC += -(cC - qC0) * S + self._cont(rem, S, cC)
        ic = int(np.argmax(valC))
        return {
            "A": float(cA[best_iA[ic]]),
            "B": float(cB[best_iB[ic]]),
            "C": float(cC[ic]),
        }

    def _optimise_coord(self, positions, prices, products, rem, closing):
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
                W[bi, idx[p]] = self._base_weights(p).get(b, 0.0)
        mu = []
        for b in bases:
            w_null = self.mix_w.get(b, [0.0, 0.0, 0.10])[-1] if self.mix_on else 0.10
            u_box = self.box_gain * self.box_rel.get(b, self.box_prior) * max(0.0, 1.0 - self.null_scale * w_null) * self._box_push(b)
            m_k = self.mu.get(b, 0.0)
            f_term = 0.30 * self.flow_weight * self.sd_mu.get(b, 0.0) * self.flow.get(b, 0.0) * max(0.0, 1.0 - self.null_scale * w_null)
            sd_k = math.sqrt(max(self.var.get(b, 1e-9), 1e-12))
            z_k = abs(m_k) / sd_k
            if m_k * u_box < 0.0 and self.fb_gain > 1.0:
                alpha_fb = min(1.0, z_k / 0.50)
                c_std = min(1.0, z_k / max(self.z0, 1e-6)) if self.z0 > 0.0 else 1.0
                m_std = u_box + c_std * (m_k + f_term)
                m_corr = u_box + self.fb_gain * m_k
                m_tot = (1.0 - alpha_fb) * m_std + alpha_fb * m_corr
            else:
                m_res = m_k + f_term
                if self.z0 > 0.0:
                    c_res = min(1.0, z_k / self.z0)
                    m_res *= c_res
                m_tot = u_box + m_res
            mu.append(m_tot if self.drift_on else 0.0)
        mu = np.array(mu, dtype=float)
        L = np.array([self.dir_frac * min(lim_long[idx[b]], lim_short[idx[b]]) if math.isfinite(min(lim_long[idx[b]], lim_short[idx[b]])) else 50.0 for b in bases])
        curv = np.array([self.kappa * self.sd_mu.get(b, 0.05) for b in bases]) / (2.0 * np.maximum(L, 1.0))
        if self.vol_adapt:
            ratio = np.array([max(1.0, self.ewvar.get(b, 1.0) / max(self.sig_e.get(b, 0.3) ** 2, 1e-9)) for b in bases])
            curv = curv * ratio ** self.vol_curv_power
        inst = self.inst if (self.book and self.inst and self.inst["k"] in idx and all(p in idx for p in self.inst["vec"])) else None
        S = self._spread(prices) if inst else 0.0
        loose = np.array([0.0 if (p in bases or (inst and p in inst["vec"])) else 1.0 for p in names])
        ec_vec = np.array([50.0 if closing else (self.ec_a if b == "A" else self.ec_b) for b in bases], dtype=float)
        lt_vec = np.array([self.lt_a if b == "A" else self.lt_b for b in bases], dtype=float)

        def objective(qs):
            """qs: (n_cand, n_products) candidate position rows."""
            val = -np.abs(qs - q0) @ fee
            over = np.maximum(qs - lim_long, 0.0) + np.maximum(-lim_short - qs, 0.0)
            val -= over @ breach
            e = qs @ W.T                                  # (n_cand, n_bases)
            over_e = np.maximum(np.abs(e) - ec_vec[None, :], 0.0)
            val -= over_e @ lt_vec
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

    def _budget_left(self):
        """Subsidy we may still pay: a share of the markup income earned so far (safe, drift-independent),
        plus a share of realised PnL beyond a threshold (so a zero-mean world funds almost nothing)."""
        income = max(self.stats["markup_sum"], 0.0)
        return (self.budget_income_frac * income + self.budget_pnl_frac * max(self.pnl_now - self.pnl_threshold, 0.0)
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
        quotes, groups, cache = {}, {}, {}
        work_pos = dict(positions)
        if self.interleave_rfq:
            buys = [o for o in orders if isinstance(o, dict) and self._side(o) == "BUY"]
            sells = [o for o in orders if isinstance(o, dict) and self._side(o) == "SELL"]
            others = [o for o in orders if isinstance(o, dict) and self._side(o) not in ("BUY", "SELL")]
            buys.sort(key=lambda x: self._num(x.get("quantity"), 10.0))
            sells.sort(key=lambda x: self._num(x.get("quantity"), 10.0))
            ord_iter = []
            for i in range(max(len(buys), len(sells))):
                if i < len(buys):
                    ord_iter.append(buys[i])
                if i < len(sells):
                    ord_iter.append(sells[i])
            ord_iter.extend(others)
        else:
            ord_iter = orders

        for o in ord_iter:
            oid = o.get("order_id") if isinstance(o, dict) else None
            try:
                product, side, qty = o["product_id"], self._side(o), float(o["quantity"])
                spec = products.get(product)
                if product not in prices or not spec or side is None or not qty > 0:
                    quotes[oid] = None
                    continue
                cid = str(o.get("customer_id"))
                cls = "inf" if (self.informed_class and cid in INFORMED_WEIGHT) else "uni"
                theta = round(self._theta(cid), 3) if self.tox_premium else 0.0
                pos_arg = work_pos if self.seq_quote else positions
                d_ord = -qty if side == "BUY" else qty
                if self.max_unhedged_batch < 200.0:
                    base_w = self._base_weights(product)
                    exceeds_batch = False
                    for b, wb in base_w.items():
                        eb_work = pos_arg.get(b, 0.0) + pos_arg.get("C", 0.0)
                        eb_tgt = target.get(b, 0.0) + target.get("C", 0.0)
                        dev_now = eb_work - eb_tgt
                        dev_after = dev_now + wb * d_ord
                        if abs(dev_after) > self.max_unhedged_batch and abs(dev_after) > abs(dev_now):
                            exceeds_batch = True
                            break
                    if exceeds_batch:
                        quotes[oid] = None
                        self.live.pop(oid, None)
                        continue
                markup, cost = self._markup(product, side, qty, cls, prices, products, pos_arg, target, budget_ok,
                                            pace, theta)
                if markup is None:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    continue
                if self.seq_quote:
                    wm = self._win_model(product, cls)
                    pw_arr = wm.p_win() if (self.results_have_price or self.results_have_price is None) else wm.p_win_logistic()
                    p_est = float(np.interp(markup, self.grid, pw_arr))
                    work_pos[product] = work_pos.get(product, 0.0) + d_ord * p_est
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
        # Does the fill move the book toward its target (then the exchange hedge fee is saved)?
        q_now, q_tgt = positions.get(product, 0.0), target.get(product, positions.get(product, 0.0))
        toward = abs(q_now + d - q_tgt) < abs(q_now - q_tgt) - 1e-9
        rep_frac = min(1.0, abs(q_now - q_tgt) / max(qty, 1.0)) if toward else 0.0
        if self.vol_harv >= 1 and not toward:
            e_saved = 0.0
            for b, wb in base_w.items():
                eb_now = positions.get(b, 0.0) + positions.get("C", 0.0)
                eb_tgt = target.get(b, 0.0) + target.get("C", 0.0)
                if abs(eb_now + wb * d - eb_tgt) < abs(eb_now - eb_tgt) - 1e-9:
                    e_saved += min(1.0, abs(eb_now - eb_tgt) / max(abs(wb * d), 1.0)) * 0.01
            if e_saved >= 0.008:
                toward = True
                rep_frac = min(1.0, e_saved / max(own_fee, 0.01))
        unit = max(hold, unwind)
        if toward:
            unit = max(unit, -sign * drift1 + (self.rep_mult if self.vol_harv >= 1 else 1.65) * own_fee * rep_frac + (0.88 * rich if rich > 0.0 else 0.0))
        cost = -unit
        # Adverse selection / wrong-way customer edge:
        if theta > 0.0:
            cost += (0.85 if toward else 1.25) * theta * SIGMA_PER_UPDATE.get(product, 0.003 * ref) / math.sqrt(10.0)
        elif theta < 0.0:
            cost += 0.65 * theta * SIGMA_PER_UPDATE.get(product, 0.003 * ref) / math.sqrt(10.0)
        # Cartea-Jaimungal marginal 1-tick boundary variance charge:
        if self.gamma_batch > 0.0:
            d_var = 0.0
            for b, wb in base_w.items():
                var_b = self.ewvar.get(b, self.sig_e.get(b, 0.3) ** 2) if self.vol_adapt else self.sig_e.get(b, 0.3) ** 2
                eb_now = positions.get(b, 0.0) + positions.get("C", 0.0)
                eb_tgt = target.get(b, 0.0) + target.get("C", 0.0)
                dev = eb_now - eb_tgt
                db = wb * d
                d_var += var_b * ((dev + db) ** 2 - dev ** 2)
            reb_cap = -3.5 * qty if self.var_rebate else -0.5 * qty
            cost += 0.5 * self.gamma_batch * max(d_var, reb_cap) / max(qty, 1.0)
        elif self.gamma_vol > 0.0 and not toward:
            var1 = 0.0
            for b, w in base_w.items():
                var1 += (w * w) * (self.ewvar.get(b, self.sig_e.get(b, 0.3) ** 2) if self.vol_adapt else self.sig_e.get(b, 0.3) ** 2)
            cost += 0.5 * self.gamma_vol * var1 * qty
        # Value of volume (points), scaled by customer class, toward-target alignment, and order size.
        bonus = 0.0
        if budget_ok or toward or rich > hedge_fee:
            c_mult = 0.30 if (theta > 0.06 and not toward) else (1.40 if theta <= 0.0 else 1.15)
            if toward or rich > hedge_fee:
                c_mult *= 1.35
            bonus = c_mult * (self.lam_order / qty + self.lam_notional * ref + pace)
        wm = self._win_model(product, cls)
        pw = wm.p_win() if (self.results_have_price or self.results_have_price is None) else wm.p_win_logistic()
        g = self.grid
        ev = (g - cost + bonus) * pw
        # Strictly PnL-preserving subsidy cap: only allow concession on toward/rich orders or small benign orders
        sub_cap = 0.0
        if budget_ok:
            if theta > 0.06 and not toward:
                sub_cap = 0.0
            elif toward or rich > hedge_fee:
                sub_cap = min(self.subsidy_max, (0.022 + 0.07 / max(qty, 2.0)) if self.vol_harv >= 2 else (0.010 + 0.05 / max(qty, 2.0)))
            elif self.vol_harv == 2 and theta <= 0.035 and self.pnl_now > self.sub_pnl_gate:
                if qty <= 2.5:
                    sub_cap = 0.028 if self.pnl_now > 45.0 else 0.018
                elif qty <= 4.5:
                    sub_cap = 0.020 if self.pnl_now > 45.0 else 0.013
                elif self.pnl_now > 55.0:
                    sub_cap = 0.015
            elif theta <= 0.0 and self.pnl_now > 80.0:
                sub_cap = min(0.015, 0.04 / max(qty, 2.0))
        floor = max(cost - sub_cap, self.min_markup)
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
            ref = (self.match_ref.get(result.get("interval_id")) or self.last_prices or {}).get(product)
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

Bot = Dealer


def create_bot(**kwargs):
    return Dealer(**kwargs)