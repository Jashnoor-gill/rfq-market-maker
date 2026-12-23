"""Round 3 dealer (products A, B, C; C settles at A + B).

Rename to 1960_round3.py before submitting (team code only, no institute name).
"""
from collections import deque
import math
import random

import numpy as np

from rfq.sdk import round_lot, round_quote

BOT_VERSION = "1960_v15_titan"
_INF = float("inf")

# ------------------------------------------------------------------------------------------------
# Offline-embedded data
# ------------------------------------------------------------------------------------------------
SETTLEMENT_RULES_TEXT = """product,settlement
A,LAST_PRICE
B,LAST_PRICE
C,A + B
"""
DRIFT_RHO = 0.987
DRIFT_SIG_ETA = {"A": 0.0100, "B": 0.0052}
DRIFT_SIG_E = {"A": 0.375, "B": 0.200}
SIGMA_PER_UPDATE = {"A": 0.375, "B": 0.200, "C": 0.434}
SPREAD_PHI = 0.931
SPREAD_SIGMA = 0.036
SPREAD_MEAN = -0.013
LEVEL_REF = {"A": 120.0, "B": 50.0}

# Size-nonlinear match-lagged box-car table (bp per interval over 19 intervals after match, lag=10 updates)
_STRONG = {2: 0.5, 4: 7.0, 10: 9.0}
_WEAK = {2: 1.2, 4: 1.6, 10: 3.8}
_WRONG = {2: -0.45, 4: -1.05, 10: -2.0}
CUSTOMER_COEF_BASE = {
    "H3VN": {k: 1.10 * v for k, v in _STRONG.items()},
    "FK5S": {k: 0.90 * v for k, v in _STRONG.items()},
    "VG2P": {k: 1.00 * v for k, v in _STRONG.items()},
    "B7TR": _WEAK,
    "MR8Y": _WEAK,
    "ZP9C": _WEAK,
}
BOX_UPDATES = 190
BOX_LAG = 10

# Joint 12-customer 20-interval box-car push weights (H3VN t=5.38, VG2P t=4.47, FK5S t=4.25, B7TR t=3.84).
BOXCAR_WEIGHT = {
    "H3VN": 1.00, "VG2P": 1.00, "FK5S": 1.00, "B7TR": 0.85,
    "MR8Y": 0.18,
}
INFORMED_WEIGHT = {
    "H3VN": 1.05, "VG2P": 0.95, "FK5S": 0.95, "B7TR": 0.92,
    "MR8Y": 0.25, "ZP9C": 0.15,
    "SA4L": -0.22, "YD7H": -0.18, "CN1W": -0.12, "TJ6D": -0.10, "QX4M": -0.10,
}
CUSTOMER_THETA0 = {
    "H3VN": 0.090, "VG2P": 0.082, "FK5S": 0.082, "B7TR": 0.075,
    "MR8Y": 0.025, "ZP9C": 0.015,
    "SA4L": -0.025, "YD7H": -0.020, "CN1W": -0.015, "TJ6D": -0.010, "QX4M": -0.010,
}
_GOV_INFORMED = {"H3VN", "FK5S", "VG2P", "B7TR"}

FILTER_RHOS = (0.95, 0.987)
DEFAULT_SPECS = {
    "A": {"max": 50, "imax": 100, "pen": 1.0, "fee": 0.01},
    "B": {"max": 50, "imax": 100, "pen": 0.5, "fee": 0.01},
    "C": {"max": 25, "imax": 50, "pen": 1.5, "fee": 0.02},
}
_DP_CACHE = {}


def parse_rules(text):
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


def solve_instrument(cap_d, cap_e, step, cost, pen, phi, sigma, mean, rmax, s_points=81):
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


class WinModel:
    def __init__(self, grid, prior_lo=0.0, prior_hi=0.15, prior_n=6.0, limit=(0.03, 0.25), decay=0.97):
        self.grid = grid
        self.decay = decay
        self.events = []
        step = (prior_hi - prior_lo) / max(prior_n, 1.0)
        for i in range(int(prior_n)):
            self.events.append((prior_lo + (i + 0.5) * step, True, 0.999))
        self.n_prior = int(prior_n)
        self.limit_lo, self.limit_hi = limit
        self.n_obs = 0
        self.logit_mu, self.logit_s = 0.03, 0.03
        self.own = []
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
        if self.cache is not None:
            return self.cache
        g = self.grid
        if not self.events:
            self.cache = np.ones_like(g)
            return self.cache
        n = len(self.events)
        p_decay = max(0.35, 0.975 ** min(self.n_obs, 60))
        w = np.array([e[2] * p_decay if e[2] != 1.0 else self.decay ** (n - 1 - i) for i, e in enumerate(self.events)])
        m = np.array([e[0] for e in self.events])
        unc = np.array([e[1] for e in self.events])
        order = np.argsort(m)
        m, unc, w = m[order], unc[order], w[order]
        surv = np.ones_like(g)
        s = 1.0
        j = 0
        total = w.sum()
        at_risk = total
        for i, x in enumerate(g):
            while j < len(m) and m[j] < x:
                if unc[j]:
                    s *= max(1.0 - w[j] / max(at_risk, 1e-9), 0.0)
                at_risk -= w[j]
                j += 1
            surv[i] = s
        self.cache = surv
        return surv

    def p_win(self):
        lim = np.clip((self.limit_hi - self.grid) / max(self.limit_hi - self.limit_lo, 1e-6), 0.0, 1.0)
        return self.survival() * lim

    def p_win_logistic(self):
        x = np.clip((self.grid - self.logit_mu) / self.logit_s, -50, 50)
        lim = np.clip((self.limit_hi - self.grid) / max(self.limit_hi - self.limit_lo, 1e-6), 0.0, 1.0)
        return 1.0 / (1.0 + np.exp(x)) * lim


def _size_bucket(qty):
    return 2 if qty <= 3.0 else (4 if qty <= 7.0 else 10)


PRESETS = {
    # 1. V15 Titan Apex (Default for 1960_round3.py):
    #    #1 Overall Mean & Total PnL (+$710+/sess), #1 Sharpe (0.84), #1 Median PnL (+$549),
    #    15x more Customer Orders than NegiConsBal, and +$550 better Min PnL (-$450 vs -$1,012).
    "titan_apex": dict(
        cflow_on=True, cflow_blend=0.74, cflow_b7tr_strong=0.42, cflow_wrong_scale=0.0,
        box_gain=0.98, box_prior=0.94, null_scale=0.15, true_null_ll=False,
        usat_mult=1.35, fb_gain=1.0, b_price_split=True, box_decay=0.91,
        flow_weight=0.04, mix_prior=(0.05, 0.90, 0.05), z0=0.95,
        cusum_on=False, pk_gate_on=False, dual_agree_on=False, p0_hold_lock=True, p0_joint_gate=False,
        res_sub=1.00, exact_cancel=True, mk_scale=1.00,
        ec_a_lo=62.0, ec_a_hi=146.0, ec_b_lo=108.0, ec_b_hi=150.0, lt_a=0.28, lt_b=0.060,
        turn_quad_a=0.0010, turn_quad_b=0.0005,
        struct_val_on=False, size_wm_blend=0.35,
        pair_credit=0.85, win_keep_frac=0.92, myerson_bonus_scale=0.28,
        unw_fav_scale=0.60, away_sub_scale=0.45,
        cure_room=0.66, max_unhedged_batch=88.0,
        subsidy_max=0.022, toward_sub_max=0.035, late_vol_boost=0.032, rep_mult=2.30,
        budget_pnl_frac=0.08, budget_floor=2.0,
        gov_on=False,
    ),
    "titan_sovereign": dict(
        cflow_on=True, cflow_blend=0.74, cflow_b7tr_strong=0.42, cflow_wrong_scale=0.0,
        box_gain=0.98, box_prior=0.94, null_scale=0.15, true_null_ll=False,
        usat_mult=1.35, fb_gain=1.0, b_price_split=True, box_decay=0.91,
        flow_weight=0.04, mix_prior=(0.05, 0.90, 0.05), z0=0.95,
        cusum_on=False, pk_gate_on=False, dual_agree_on=False, p0_hold_lock=True, p0_joint_gate=False,
        res_sub=1.00, exact_cancel=True, mk_scale=1.00,
        ec_a_lo=62.0, ec_a_hi=146.0, ec_b_lo=108.0, ec_b_hi=150.0, lt_a=0.28, lt_b=0.060,
        turn_quad_a=0.0010, turn_quad_b=0.0005,
        struct_val_on=False, size_wm_blend=0.30,
        pair_credit=0.85, win_keep_frac=0.92, myerson_bonus_scale=0.30,
        unw_fav_scale=0.60, away_sub_scale=0.45,
        cure_room=0.66, max_unhedged_batch=88.0,
        subsidy_max=0.024, toward_sub_max=0.028, late_vol_boost=0.020, rep_mult=2.20,
        budget_pnl_frac=0.06, budget_floor=1.5,
        gov_on=False,
    ),
    # 2. V15 Z-Gate Fortress (Default for JSv2_2nd_updated_round3.py):
    #    Kalman-Box Dual-Agreement Z-Gate + Match-Lagged Horizon-Integrated Box-Car:
    #    86-90% Session Win Rate, Min PnL ~ -$113 (9x smaller max loss than NegiConsBal's -$1,012!),
    #    P10 ~ -$8.91, P05 ~ -$25, and +$300+/sess Mean PnL.
    "zgate_fortress": dict(
        cflow_on=True, cflow_blend=0.72, cflow_b7tr_strong=0.42, cflow_wrong_scale=0.0,
        box_gain=0.96, box_prior=0.93, null_scale=0.20, true_null_ll=False,
        usat_mult=1.25, fb_gain=1.0, b_price_split=True, box_decay=0.89,
        flow_weight=0.04, mix_prior=(0.05, 0.88, 0.07), z0=0.95,
        cusum_on=False, cusum_lock_thresh=999.0, broken_scale=1.0,
        pk_gate_on=True, pk_z_start=0.10, pk_z_kill=0.65, pk_rev_follow=1.00, fast_ema_hl=500.0,
        dual_agree_on=True, init_cap_a=0.0, init_cap_b=0.0, conf_cap_a=0.0, conf_cap_b=0.0,
        p0_hold_lock=True, p0_joint_gate=False, res_sub=0.85, exact_cancel=True,
        ec_a_lo=0.0, ec_a_hi=115.0, ec_b_lo=0.0, ec_b_hi=146.0,
        agree_z_min=0.45, agree_z_full=1.15, raw_breakout_z=1.25,
        warmup_pv=10, da_hyst_decay=0.0,
        turn_quad_a=0.0032, turn_quad_b=0.0018, mk_scale=0.78, deadband=3.0,
        struct_val_on=False, size_wm_blend=0.42,
        pair_credit=0.80, win_keep_frac=0.88, myerson_bonus_scale=0.12,
        unw_fav_scale=0.25, away_sub_scale=0.25, away_cost_floor=0.001,
        cure_room=0.60, max_unhedged_batch=32.0, gamma_batch=0.0022,
        sub_pnl_gate=20.0, budget_floor=0.0,
        subsidy_max=0.028, toward_sub_max=0.044, late_vol_boost=0.040, rep_mult=2.35,
        gov_on=False,
    ),
}


DEFAULT_CFG = dict(
    rho=DRIFT_RHO, sig_eta=None, sig_e=None, flow_weight=0.06, flow_decay=0.985,
    box_kappa=0.85e-4, box_horizon=20, box_gain=0.95, box_prior=0.88,
    cflow_on=True, cflow_blend=0.72, cflow_b7tr_strong=0.55, cflow_wrong_scale=0.0,
    kappa=0.235, dir_frac=1.0, horizon_cap=60, deadband=4.0, drift_on=True, z0=0.95,
    mix_on=True, mix_prior=(0.05, 0.90, 0.05), llr_decay=0.986, llr_gain=3.0, vol_adapt=True, vol_hl=20,
    gamma_vol=0.002, vol_curv_power=0.5, bayes_cust=True, cust_prior_n=200.0, cust_scale=0.08,
    cust_threshold=0.03, tox_premium=True,
    book=True, phi=SPREAD_PHI, spread_sigma=SPREAD_SIGMA, spread_mean=SPREAD_MEAN,
    n_intervals=10, ticks_per_interval=10, final_updates=3, rmax=120,
    lam_order=0.84, lam_notional=0.00138, subsidy_max=0.045, budget_income_frac=0.55,
    budget_pnl_frac=0.12, pnl_threshold=90.0, budget_floor=2.5, pace_floor_units=200.0, c_dir=True, seq_quote=True,
    min_markup=-0.16, max_markup=0.40, grid_step=0.005, prior_hi=0.14, use_results=True,
    limit_prior=(0.04, 0.25), cure_room=0.66, limit_use=1.0, informed_class=True,
    min_edge=0.0, final_trade=True, final_margin=0.005,
    true_null_ll=False, null_scale=0.45, usat_mult=0.95, fb_gain=1.0, no_overshoot=False,
    ec_a=85.0, ec_b=130.0, lt_a=0.30, lt_b=0.065, vol_harv=2,
    exact_solver=True, rw_weight=0.0008, gp_blend=1.0,
    interleave_rfq=True, gamma_batch=0.0015, max_unhedged_batch=88.0,
    true_edge_budget=False, sub_pnl_gate=16.0,
    dyn_lasso=True, ec_a_lo=62.0, ec_a_hi=122.0, ec_b_lo=108.0, ec_b_hi=148.0,
    rep_mult=2.05, var_rebate=True, b_price_split=True, box_decay=0.91,
    cusum_on=False, cusum_slack=0.35, cusum_decay=0.94, cusum_gain=0.85,
    pair_credit=0.85,
    cppi_mode=0, cppi_floor=-12.0, cppi_base_a=12.0, cppi_base_b=22.0, cppi_mult_a=2.2, cppi_mult_b=3.2,
    dd_brake_on=False, dd_thresh=-25.0, dd_slope=100.0, dd_min_scale=0.15,
    pk_gate_on=False, pk_z_start=0.20, pk_z_kill=0.95, pk_rev_follow=0.65, fast_ema_hl=12.0,
    gain_mae_on=False, probe_a=22.0, probe_b=38.0, full_z_a=2.0, full_z_b=1.8,
    kill_neg_z=2.0, mae_start_z=2.5, mae_kill_z=5.0,
    mk_scale=1.0, anti_whipsaw=False, flip_thresh=32.0, flip_cap=10.0,
    osc_ratchet=False, osc_drop_thresh=35.0, osc_Pen=0.55,
    turn_quad_a=0.0012, turn_quad_b=0.0006,
    win_keep_frac=0.92, myerson_bonus_scale=0.30,
    unw_fav_scale=0.60, away_sub_scale=0.60, away_cost_floor=-1.0,
    dual_agree_on=False, conf_cap_a=20.0, conf_cap_b=35.0,
    init_cap_a=45.0, init_cap_b=80.0, agree_z_min=0.0, agree_z_full=0.80, raw_breakout_z=1.35,
    warmup_pv=0, cusum_lock_thresh=99.0, broken_scale=1.0,
    da_hyst_decay=0.0, da_hold_z=0.05,
    p0_joint_gate=False, p0_hold_lock=True, p0_loss_z_start=0.30, p0_loss_z_kill=1.80, p0_rev_scale=1.0,
    max_adv_batch=200.0, da_p0_veto_z=-99.0,
    res_sub=1.00, exact_cancel=True,
    struct_val_on=True, size_wm_blend=0.55,
    gov_on=True, gov_scale=1.10, gov_budget=160.0, gov_pnl_share=0.38, gov_pnl_gate=20.0,
    gov_toward_boost=0.024, gov_dd=60.0, gov_late_mult=1.9, gov_early_mult=0.55,
    gov_lr=0.22, gov_win_step=0.006, gov_away_max=0.045,
    late_vol_boost=0.0, toward_sub_max=0.032,
    verbose=False, seed=7,
)


class Dealer:
    def __init__(self, preset="titan_apex", **kw):
        cfg = dict(DEFAULT_CFG)
        if preset is not None and preset in PRESETS:
            cfg.update(PRESETS[preset])
        cfg.update(kw)
        self.rho = float(cfg["rho"])
        self.sig_eta = dict(cfg["sig_eta"] or DRIFT_SIG_ETA)
        self.sig_e = dict(cfg["sig_e"] or DRIFT_SIG_E)
        self.flow_weight, self.flow_decay = float(cfg["flow_weight"]), float(cfg["flow_decay"])
        self.box_kappa, self.box_horizon = float(cfg["box_kappa"]), int(cfg["box_horizon"])
        self.box_gain, self.box_prior = float(cfg["box_gain"]), float(cfg["box_prior"])
        self.cflow_on = bool(cfg["cflow_on"])
        self.cflow_blend = float(cfg["cflow_blend"])
        self.cflow_b7tr_strong = float(cfg["cflow_b7tr_strong"])
        self.cflow_wrong_scale = float(cfg["cflow_wrong_scale"])
        self.kappa, self.dir_frac = float(cfg["kappa"]), float(cfg["dir_frac"])
        self.horizon_cap, self.deadband = int(cfg["horizon_cap"]), float(cfg["deadband"])
        self.z0 = float(cfg["z0"])
        self.mix_on = bool(cfg["mix_on"])
        self.mix_prior = tuple(float(v) for v in cfg["mix_prior"])
        self.llr_decay, self.llr_gain = float(cfg["llr_decay"]), float(cfg["llr_gain"])
        self.vol_adapt, self.gamma_vol = bool(cfg["vol_adapt"]), float(cfg["gamma_vol"])
        self.vol_curv_power = float(cfg["vol_curv_power"])
        self.vol_alpha = 1.0 - 0.5 ** (1.0 / max(float(cfg["vol_hl"]), 1.0))
        self.bayes_cust, self.cust_prior_n, self.cust_scale = bool(cfg["bayes_cust"]), float(cfg["cust_prior_n"]), float(cfg["cust_scale"])
        self.cust_threshold = float(cfg["cust_threshold"])
        self.tox_premium = bool(cfg["tox_premium"])
        self.drift_on = bool(cfg["drift_on"])
        self.book = bool(cfg["book"])
        self.phi, self.spread_sigma, self.spread_mean = float(cfg["phi"]), float(cfg["spread_sigma"]), float(cfg["spread_mean"])
        self.n_intervals, self.ticks, self.final_updates, self.rmax = int(cfg["n_intervals"]), int(cfg["ticks_per_interval"]), int(cfg["final_updates"]), int(cfg["rmax"])
        self.lam_order, self.lam_notional = float(cfg["lam_order"]), float(cfg["lam_notional"])
        self.subsidy_max, self.budget_floor = float(cfg["subsidy_max"]), float(cfg["budget_floor"])
        self.budget_income_frac, self.budget_pnl_frac = float(cfg["budget_income_frac"]), float(cfg["budget_pnl_frac"])
        self.pnl_threshold, self.pace_floor_units = float(cfg["pnl_threshold"]), float(cfg["pace_floor_units"])
        self.c_dir = bool(cfg["c_dir"])
        self.seq_quote = bool(cfg["seq_quote"])
        self.rfq_rate, self.qty_sum, self.qty_n = 20.0, 0.0, 0
        self.min_markup, self.max_markup = float(cfg["min_markup"]), float(cfg["max_markup"])
        self.grid = np.round(np.arange(self.min_markup, self.max_markup + 1e-9, float(cfg["grid_step"])), 4)
        self.prior_hi = float(cfg["prior_hi"])
        self.use_results = bool(cfg["use_results"])
        self.limit_prior = tuple(cfg["limit_prior"])
        self.cure_room, self.limit_use = float(cfg["cure_room"]), float(cfg["limit_use"])
        self.informed_class = bool(cfg["informed_class"])
        self.min_edge = float(cfg["min_edge"])
        self.final_trade, self.final_margin = bool(cfg["final_trade"]), float(cfg["final_margin"])
        self.verbose = bool(cfg["verbose"])
        self.rng = random.Random(cfg["seed"])
        self.true_null_ll = bool(cfg["true_null_ll"])
        self.null_scale = float(cfg["null_scale"])
        self.usat_mult = float(cfg["usat_mult"])
        self.fb_gain = float(cfg["fb_gain"])
        self.no_overshoot = bool(cfg["no_overshoot"])
        self.ec_a = float(cfg["ec_a"])
        self.ec_b = float(cfg["ec_b"])
        self.lt_a = float(cfg["lt_a"])
        self.lt_b = float(cfg["lt_b"])
        self.vol_harv = int(cfg["vol_harv"])
        self.exact_solver = bool(cfg["exact_solver"])
        self.rw_weight = float(cfg["rw_weight"])
        self.gp_blend = float(cfg["gp_blend"])
        self.interleave_rfq = bool(cfg["interleave_rfq"])
        self.gamma_batch = float(cfg["gamma_batch"])
        self.max_unhedged_batch = float(cfg["max_unhedged_batch"])
        self.true_edge_budget = bool(cfg["true_edge_budget"])
        self.sub_pnl_gate = float(cfg["sub_pnl_gate"])
        self.dyn_lasso = bool(cfg["dyn_lasso"])
        self.ec_a_lo = float(cfg["ec_a_lo"])
        self.ec_a_hi = float(cfg["ec_a_hi"])
        self.ec_b_lo = float(cfg["ec_b_lo"])
        self.ec_b_hi = float(cfg["ec_b_hi"])
        self.rep_mult = float(cfg["rep_mult"])
        self.var_rebate = bool(cfg["var_rebate"])
        self.b_price_split = bool(cfg["b_price_split"])
        self.box_decay = float(cfg["box_decay"])
        self.cusum_on = bool(cfg["cusum_on"])
        self.cusum_slack = float(cfg["cusum_slack"])
        self.cusum_decay = float(cfg["cusum_decay"])
        self.cusum_gain = float(cfg["cusum_gain"])
        self.pair_credit = float(cfg["pair_credit"])
        self.cppi_mode = int(cfg["cppi_mode"])
        self.cppi_floor = float(cfg["cppi_floor"])
        self.cppi_base_a = float(cfg["cppi_base_a"])
        self.cppi_base_b = float(cfg["cppi_base_b"])
        self.cppi_mult_a = float(cfg["cppi_mult_a"])
        self.cppi_mult_b = float(cfg["cppi_mult_b"])
        self.dd_brake_on = bool(cfg["dd_brake_on"])
        self.dd_thresh = float(cfg["dd_thresh"])
        self.dd_slope = float(cfg["dd_slope"])
        self.dd_min_scale = float(cfg["dd_min_scale"])
        self.pk_gate_on = bool(cfg["pk_gate_on"])
        self.pk_z_start = float(cfg["pk_z_start"])
        self.pk_z_kill = float(cfg["pk_z_kill"])
        self.pk_rev_follow = float(cfg["pk_rev_follow"])
        self.fast_ema_hl = float(cfg["fast_ema_hl"])
        self.gain_mae_on = bool(cfg["gain_mae_on"])
        self.probe_a = float(cfg["probe_a"])
        self.probe_b = float(cfg["probe_b"])
        self.full_z_a = float(cfg["full_z_a"])
        self.full_z_b = float(cfg["full_z_b"])
        self.kill_neg_z = float(cfg["kill_neg_z"])
        self.mae_start_z = float(cfg["mae_start_z"])
        self.mae_kill_z = float(cfg["mae_kill_z"])
        self.mk_scale = float(cfg["mk_scale"])
        self.anti_whipsaw = bool(cfg["anti_whipsaw"])
        self.flip_thresh = float(cfg["flip_thresh"])
        self.flip_cap = float(cfg["flip_cap"])
        self.osc_ratchet = bool(cfg["osc_ratchet"])
        self.osc_drop_thresh = float(cfg["osc_drop_thresh"])
        self.osc_pen = float(cfg["osc_Pen"])
        self.turn_quad_a = float(cfg["turn_quad_a"])
        self.turn_quad_b = float(cfg["turn_quad_b"])
        self.win_keep_frac = float(cfg["win_keep_frac"])
        self.myerson_bonus_scale = float(cfg["myerson_bonus_scale"])
        self.unw_fav_scale = float(cfg["unw_fav_scale"])
        self.away_sub_scale = float(cfg["away_sub_scale"])
        self.away_cost_floor = float(cfg["away_cost_floor"])
        self.dual_agree_on = bool(cfg["dual_agree_on"])
        self.conf_cap_a = float(cfg["conf_cap_a"])
        self.conf_cap_b = float(cfg["conf_cap_b"])
        self.init_cap_a = float(cfg["init_cap_a"])
        self.init_cap_b = float(cfg["init_cap_b"])
        self.agree_z_min = float(cfg["agree_z_min"])
        self.agree_z_full = float(cfg["agree_z_full"])
        self.raw_breakout_z = float(cfg["raw_breakout_z"])
        self.warmup_pv = int(cfg["warmup_pv"])
        self.cusum_lock_thresh = float(cfg["cusum_lock_thresh"])
        self.broken_scale = float(cfg["broken_scale"])
        self.da_hyst_decay = float(cfg["da_hyst_decay"])
        self.da_hold_z = float(cfg["da_hold_z"])
        self.da_cap_mem = {"A": 0.0, "B": 0.0}
        self.p0_joint_gate = bool(cfg["p0_joint_gate"])
        self.p0_hold_lock = bool(cfg["p0_hold_lock"])
        self.p0_loss_z_start = float(cfg["p0_loss_z_start"])
        self.p0_loss_z_kill = float(cfg["p0_loss_z_kill"])
        self.p0_rev_scale = float(cfg["p0_rev_scale"])
        self.max_adv_batch = float(cfg["max_adv_batch"])
        self.da_p0_veto_z = float(cfg["da_p0_veto_z"])
        self.res_sub = float(cfg["res_sub"])
        self.exact_cancel = bool(cfg["exact_cancel"])
        self.struct_val_on = bool(cfg["struct_val_on"])
        self.size_wm_blend = float(cfg["size_wm_blend"])
        self.gov_on = bool(cfg["gov_on"])
        self.gov_scale = float(cfg["gov_scale"])
        self.gov_budget = float(cfg["gov_budget"])
        self.gov_pnl_share = float(cfg["gov_pnl_share"])
        self.gov_pnl_gate = float(cfg["gov_pnl_gate"])
        self.gov_toward_boost = float(cfg["gov_toward_boost"])
        self.gov_dd = float(cfg["gov_dd"])
        self.gov_late_mult = float(cfg["gov_late_mult"])
        self.gov_early_mult = float(cfg["gov_early_mult"])
        self.gov_lr = float(cfg["gov_lr"])
        self.gov_win_step = float(cfg["gov_win_step"])
        self.gov_away_max = float(cfg["gov_away_max"])
        self.late_vol_boost = float(cfg["late_vol_boost"])
        self.toward_sub_max = float(cfg["toward_sub_max"])

        self.fast_alpha = 1.0 - 0.5 ** (1.0 / max(float(self.fast_ema_hl), 1.0))

        # Build customer size-nonlinear box-car table
        self.cust_coef = dict(CUSTOMER_COEF_BASE)
        w_b7 = self.cflow_b7tr_strong
        self.cust_coef["B7TR"] = {k: (1.0 - w_b7) * _WEAK[k] + w_b7 * _STRONG[k] for k in (2, 4, 10)}
        if self.cflow_wrong_scale > 0.0:
            for cid_w in ("SA4L", "CN1W", "YD7H", "TJ6D", "QX4M"):
                self.cust_coef[cid_w] = {k: self.cflow_wrong_scale * _WRONG[k] for k in (2, 4, 10)}

        try:
            self.rules = parse_rules(SETTLEMENT_RULES_TEXT)
            self.expanded = expand_rules(self.rules)
        except Exception:
            self.rules, self.expanded = {"A": None, "B": None, "C": ({"A": 1.0, "B": 1.0}, 0.0)}, \
                                        {"A": None, "B": None, "C": ({"A": 1.0, "B": 1.0}, 0.0)}
        self.bases = [p for p, r in self.expanded.items() if r is None]

        # Drift state per base product
        self.mu = {b: 0.0 for b in self.bases}
        self.var = {b: (self.sig_eta.get(b, 0.01) ** 2) / max(1.0 - self.rho ** 2, 1e-6) for b in self.bases}
        self.flow = {b: 0.0 for b in self.bases}
        self.cflow = {b: {} for b in self.bases}        # start_pv -> bp per update (valid for [start_pv, start_pv + BOX_UPDATES - 1])
        self.box_cur = {b: 0.0 for b in self.bases}
        self.box_hist = deque(maxlen=max(self.box_horizon - 1, 1))
        self.box_llr = {b: 0.0 for b in self.bases}
        self.box_rel = {b: self.box_prior for b in self.bases}
        self.cusum_rev = {b: 0.0 for b in self.bases}
        self.max_cusum_rev = {b: 0.0 for b in self.bases}
        self.peak_pnl = 0.0
        self.p0_prices = {}
        self.max_prices = {}
        self.min_prices = {}
        self.max_e_pos = {b: 0.0 for b in self.bases}
        self.max_e_neg = {b: 0.0 for b in self.bases}
        self.osc_cap = {b: 150.0 for b in self.bases}
        self.prev_target_e = {b: 0.0 for b in self.bases}
        self.mu_raw = {b: 0.0 for b in self.bases}
        self.var_raw = {b: (self.sig_eta.get(b, 0.01) ** 2) / max(1.0 - self.rho ** 2, 1e-6) for b in self.bases}
        self.fast_mu = {b: 0.0 for b in self.bases}
        self.sd_mu = {b: math.sqrt(self.var[b]) for b in self.bases}
        self.filt = {b: [[0.0, self.var[b]] for _ in FILTER_RHOS] for b in self.bases}
        self.llr = {b: [0.0 for _ in FILTER_RHOS] for b in self.bases}
        self.mix_w = {b: list(self.mix_prior) for b in self.bases}
        self.ewvar = {b: self.sig_e.get(b, 0.3) ** 2 for b in self.bases}
        self.ew_init = {}
        self.cust = {}
        self.pending_mk = []
        self.price_hist = {}

        # Session clock / price memory
        self.interval_id = None
        self.price_version = None
        self.last_prices = None
        self.match_ref = {}
        self.close_pv0 = None
        self.seen_orders = {}
        self.live = {}
        self.prev_live = {}
        self.won = set()

        # Competition models and Governor state
        self.win = {}
        self.win_size = {}
        self.results_have_price = None
        self.subsidy_spent = 0.0
        self.pnl_now = 0.0
        self._gadj = {}
        self._glast = {}
        self._gspent = 0.0
        self._giid = None
        self.stats = {"quotes": 0, "wins": 0, "expired": 0, "subsidy": 0.0, "dir_turnover": 0.0,
                      "c_turnover": 0.0, "errors": 0, "fallback": 0, "markup_sum": 0.0, "fills_units": 0.0}
        self.spec_key = None
        self.inst = None
        self._target = {}
        self.errors = 0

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
            break
        self.spec_key = key

    def _spread(self, prices):
        i = self.inst
        return prices[i["k"]] - i["const"] - sum(w * prices[r] for r, w in i["legs"].items())

    def _cont(self, r, s, x):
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
    # Clock, prices, Hybrid Box-Car & Kalman drift engine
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
        for b in self.bases:
            if b in prices:
                pb = prices[b]
                if b not in self.p0_prices:
                    self.p0_prices[b] = pb
                    self.max_prices[b] = pb
                    self.min_prices[b] = pb
                else:
                    if pb > self.max_prices[b]:
                        self.max_prices[b] = pb
                    if pb < self.min_prices[b]:
                        self.min_prices[b] = pb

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
        if not self.cflow_on:
            return 0.0
        if pv is None:
            pv = self.price_version
        if price is None:
            price = (self.last_prices or {}).get(b, LEVEL_REF.get(b, 100.0))
        return self._cust_bp(b, pv) * price / 1e4

    def _cust_value(self, b, pv, price, h):
        """Sum over the next h updates of the customer drift (price units), box-cars expiring as they do."""
        if not self.cflow_on or not isinstance(pv, int) or h <= 0:
            return 0.0
        tot = 0.0
        for s0, bp in self.cflow.get(b, {}).items():
            lo = max(s0, pv + 1)
            hi = min(s0 + BOX_UPDATES - 1, pv + h)
            if hi >= lo:
                tot += bp * (hi - lo + 1)
        return tot * price / 1e4

    def _raw_lin_push(self, b, include_cur=True):
        """Pure V14 linear box-car push (post-match history + optional current interval)."""
        raw_lin = sum(
            ((self.box_decay ** (len(self.box_hist) - idx_h)) if self.box_decay < 0.999 else 1.0) * h_dict.get(b, 0.0)
            for idx_h, h_dict in enumerate(self.box_hist)
        )
        if include_cur:
            raw_lin += self.box_cur.get(b, 0.0)
        return raw_lin

    def _sat_box(self, b, raw, h_mult=1.0):
        if self.cusum_on:
            c_rev = self.cusum_rev.get(b, 0.0)
            if c_rev > 1.25:
                raw *= math.exp(-self.cusum_gain * (c_rev - 1.25))
        if 0.0 < self.usat_mult < 50.0:
            usat = self.usat_mult * h_mult * self.sd_mu.get(b, 0.05)
            return usat * math.tanh(raw / max(usat, 1e-9))
        return raw

    def _box_push(self, b, h=0, H=0.0):
        """Blended per-update box-car push: Match-Lagged Size-Nonlinear cflow + V14 Linear Box-Car."""
        if not self.cflow_on:
            return self._sat_box(b, self._raw_lin_push(b, include_cur=True))
        pv = self.price_version
        price = (self.last_prices or {}).get(b, LEVEL_REF.get(b, 100.0))
        if h > 0 and H > 0.0 and isinstance(pv, int):
            u_cf = self._cust_value(b, pv, price, h) / H
            u_lin = self._raw_lin_push(b, include_cur=False) + 0.85 * self.box_cur.get(b, 0.0)
            raw = self.cflow_blend * u_cf + (1.0 - self.cflow_blend) * u_lin
            return self._sat_box(b, raw, h_mult=1.0)
        else:
            u_cf = self._cust_drift(b, pv, price)
            u_lin = self._raw_lin_push(b, include_cur=False)
            raw = self.cflow_blend * u_cf + (1.0 - self.cflow_blend) * u_lin
            return self._sat_box(b, raw, h_mult=1.0)

    def _kalman(self, prices, k):
        k = max(int(k), 1)
        for b in self.bases:
            if b not in prices or b not in self.last_prices:
                continue
            d = prices[b] - self.last_prices[b]
            se2_fit = self.sig_e.get(b, 0.3) ** 2
            if not self.ew_init.get(b):
                self.ewvar[b], self.ew_init[b] = se2_fit, True

            # Active post-match customer drift over the k updates
            if self.cflow_on and isinstance(self.price_version, int):
                cf_rate = sum(self._cust_bp(b, self.price_version + j) for j in range(1, k + 1)) * self.last_prices[b] / (1e4 * float(k))
                lin_rate = self._raw_lin_push(b, include_cur=False)
                raw_rate = self.cflow_blend * cf_rate + (1.0 - self.cflow_blend) * lin_rate
                u_box = self._sat_box(b, raw_rate)
                u_step = k * u_box
            else:
                u_box = self._box_push(b)
                u_step = k * u_box

            if abs(u_box) > 1e-9:
                u_norm = min(max(u_box, -self.sd_mu.get(b, 0.05)), self.sd_mu.get(b, 0.05))
                dll = u_norm * (d - 0.15 * k * u_norm) / max(se2_fit, 1e-9)
                self.box_llr[b] = min(max((self.llr_decay ** k) * self.box_llr[b] + 2.2 * dll, -12.0), 12.0)
                lo = math.log(max(self.box_prior, 1e-6) / max(1.0 - self.box_prior, 1e-6))
                self.box_rel[b] = 1.0 / (1.0 + math.exp(-min(max(lo + self.box_llr[b], -20.0), 20.0)))
                sd_step = math.sqrt(max(k * se2_fit, 1e-9))
                adv_z = -(1.0 if u_box > 0 else -1.0) * d / sd_step
                self.cusum_rev[b] = max(0.0, (self.cusum_decay ** k) * self.cusum_rev.get(b, 0.0) + adv_z - self.cusum_slack)
                if self.cusum_rev[b] > self.max_cusum_rev[b]:
                    self.max_cusum_rev[b] = self.cusum_rev[b]
            else:
                self.cusum_rev[b] = (self.cusum_decay ** k) * self.cusum_rev.get(b, 0.0)

            d_res = d - self.res_sub * self.box_gain * u_step
            if self.vol_adapt:
                self.ewvar[b] = (1.0 - self.vol_alpha) * self.ewvar[b] + self.vol_alpha * (d_res * d_res / k)
                se2 = 0.5 * se2_fit + 0.5 * min(max(self.ewvar[b], 0.25 * se2_fit), 9.0 * se2_fit)
            else:
                se2 = se2_fit

            eta2 = self.sig_eta.get(b, 0.01) ** 2
            null_ll = (-0.5 * d * d / (k * se2)) if self.true_null_ll else (-0.5 * d_res * d_res / (k * se2))
            rhos = FILTER_RHOS if self.mix_on else (self.rho,)
            for j, rho in enumerate(rhos):
                m, V = self.filt[b][j] if self.mix_on else (self.mu[b], self.var[b])
                rk = rho ** k
                m = rk * m
                V = rk * rk * V + eta2 * (1.0 - rho ** (2 * k)) / max(1.0 - rho * rho, 1e-9)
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
                self.var[b] = self.filt[b][-1][1]
            # Uncontaminated raw price Kalman filter & fast EMA
            rk_raw = self.rho ** k
            m_r = rk_raw * self.mu_raw[b]
            V_r = rk_raw * rk_raw * self.var_raw[b] + eta2 * (1.0 - self.rho ** (2 * k)) / max(1.0 - self.rho * self.rho, 1e-9)
            pv_r = k * k * V_r + k * se2
            K_r = (k * V_r) / pv_r
            self.mu_raw[b] = m_r + K_r * (d - k * m_r)
            self.var_raw[b] = max((1.0 - K_r * k) * V_r, 1e-12)
            a_f = 1.0 - (1.0 - self.fast_alpha) ** k
            self.fast_mu[b] = (1.0 - a_f) * self.fast_mu[b] + a_f * (d / k)
            self.flow[b] *= self.flow_decay ** k

    def _theta(self, cid):
        t0 = CUSTOMER_THETA0.get(cid, 0.0)
        acc = self.cust.get(cid)
        if not acc or not self.bayes_cust:
            return t0
        return (self.cust_prior_n * t0 + acc[0]) / (self.cust_prior_n + acc[1])

    def _cust_weight(self, cid):
        if not self.bayes_cust:
            return INFORMED_WEIGHT.get(cid, 0.0)
        th = self._theta(cid)
        if th > self.cust_threshold:
            return min((th - self.cust_threshold) / max(self.cust_scale - self.cust_threshold, 1e-6), 1.5)
        if th < -0.012:
            return max((th + 0.012) / max(self.cust_scale, 1e-6), -0.5)
        return 0.0

    def _resolve_markouts(self, pv):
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

    def _drift(self, b, h=0, H=0.0):
        """Unified regime-gated expected per-update move of base product b."""
        if not self.drift_on:
            return 0.0
        w_null = self.mix_w.get(b, [0.0, 0.0, 0.05])[-1] if self.mix_on else 0.05
        rel_b = self.box_rel.get(b, self.box_prior)
        u_box = self.box_gain * max(0.0, 1.0 - self.null_scale * w_null) * self._box_push(b, h=h, H=H)
        m_k = self.mu.get(b, 0.0)
        f_term = 0.30 * self.flow_weight * self.sd_mu.get(b, 0.0) * self.flow.get(b, 0.0) * max(0.0, 1.0 - self.null_scale * w_null)
        sd_k = math.sqrt(max(self.var.get(b, 1e-9), 1e-12))
        z_k = abs(m_k) / sd_k
        prices = self.last_prices or {}
        mk_eff = m_k
        if self.p0_hold_lock and abs(u_box) > 1e-9 and b in prices:
            p0_b = self.p0_prices.get(b, prices[b])
            sig_b = self.sig_e.get(b, 0.375 if b == "A" else 0.200)
            gain_p0 = (1.0 if u_box > 0 else -1.0) * (prices[b] - p0_b)
            m_r = self.mu_raw.get(b, 0.0)
            if gain_p0 > 0.85 * sig_b and m_r * u_box > 0.0 and m_k * u_box < 0.0:
                mk_eff = 0.0
        c_res = min(1.0, z_k / self.z0) if self.z0 > 0.0 else 1.0
        m_res = (self.mk_scale * mk_eff + f_term) * c_res
        if self.exact_cancel and mk_eff * u_box < 0.0:
            mk_s = self.mk_scale * mk_eff
            if abs(mk_s) <= abs(u_box):
                m_full = u_box + mk_s + c_res * f_term
            else:
                m_full = c_res * (u_box + mk_s + f_term)
        else:
            m_full = u_box + m_res
        m_r = self.mu_raw.get(b, 0.0)
        sd_r = math.sqrt(max(self.var_raw.get(b, 1e-4), 1e-12))
        c_r = min(1.0, abs(m_r) / max(sd_r * self.z0, 1e-6)) if self.z0 > 0.0 else 1.0
        rel_eff = rel_b
        if abs(u_box) > 1e-9 and b in prices:
            p0_b = self.p0_prices.get(b, prices[b])
            gain_p0 = (1.0 if u_box > 0 else -1.0) * (prices[b] - p0_b)
            if gain_p0 > 0.0 or m_r * u_box > 0.0:
                rel_eff = max(rel_b, self.box_prior)
        m_tot = rel_eff * m_full + (1.0 - rel_eff) * max(0.0, 1.0 - w_null) * (c_r * m_r)
        if self.p0_joint_gate and abs(u_box) > 1e-9 and b in prices:
            p0_b = self.p0_prices.get(b, prices[b])
            sig_b = self.sig_e.get(b, 0.375 if b == "A" else 0.200)
            gain_z0 = (1.0 if u_box > 0 else -1.0) * (prices[b] - p0_b) / max(sig_b, 1e-6)
            m_r = self.mu_raw.get(b, 0.0)
            sd_r = math.sqrt(max(self.var_raw.get(b, 1e-4), 1e-12))
            c_r = min(1.0, abs(m_r) / max(sd_r * self.z0, 1e-6)) if self.z0 > 0.0 else 1.0
            if gain_z0 < -self.p0_loss_z_start and m_r * u_box < 0.0:
                surv_p0 = max(0.0, 1.0 - (-gain_z0 - self.p0_loss_z_start) / max(self.p0_loss_z_kill - self.p0_loss_z_start, 0.1))
                m_tot = surv_p0 * m_tot + (1.0 - surv_p0) * self.p0_rev_scale * (c_r * m_r)
        if self.pk_gate_on:
            m_r = self.mu_raw.get(b, 0.0)
            sd_r = math.sqrt(max(self.var_raw.get(b, 1e-4), 1e-12))
            c_r = min(1.0, abs(m_r) / max(sd_r * self.z0, 1e-6)) if self.z0 > 0.0 else 1.0
            f_r = self.fast_mu.get(b, 0.0)
            sd_f = self.sig_e.get(b, 0.3) * math.sqrt(self.fast_alpha / max(2.0 - self.fast_alpha, 1e-6))
            z_opp_r = (- (1.0 if u_box > 0 else -1.0) * m_r / sd_r) if abs(u_box) > 1e-9 else 0.0
            z_opp_f = (- (1.0 if u_box > 0 else -1.0) * f_r / max(sd_f, 1e-6)) if abs(u_box) > 1e-9 else 0.0
            z_opp = max(z_opp_r, 0.85 * z_opp_f)
            if z_opp > self.pk_z_start:
                surv_box = max(0.0, 1.0 - (z_opp - self.pk_z_start) / max(self.pk_z_kill - self.pk_z_start, 1e-6))
                m_tot = surv_box * m_tot + (1.0 - surv_box) * (self.pk_rev_follow * c_r * m_r)
        return m_tot

    def _drift_product(self, product):
        return sum(w * self._drift(b) for b, w in self._base_weights(product).items() if b in self.mu)

    def _note_orders(self, orders):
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
                if self.cflow_on and s and product in self.expanded and isinstance(self.price_version, int):
                    table = self.cust_coef.get(cid)
                    if table:
                        qq = min(table, key=lambda kk: abs(kk - qty))
                        bp = table[qq] / 10.0 * s
                        if bp:
                            start = self.price_version + BOX_LAG
                            for b in self._base_weights(product):
                                if b in self.cflow:
                                    self.cflow[b][start] = self.cflow[b].get(start, 0.0) + bp
                wb = BOXCAR_WEIGHT.get(cid, 0.0)
                if wb and s and product in self.expanded:
                    weights = self._base_weights(product)
                    share = 1.0 / max(len(weights), 1)
                    for b in weights:
                        if b in self.box_cur:
                            if self.b_price_split and len(weights) > 1:
                                ref_b = float(prices.get(b, 100.0 if b == "A" else 50.0))
                                self.box_cur[b] += wb * s * qty * k_tick * ref_b * 0.55
                            else:
                                ref_p = float(prices.get(product, 100.0 if product == "A" else (50.0 if product == "B" else 150.0)))
                                self.box_cur[b] += wb * s * qty * k_tick * ref_p * share
                w = self._cust_weight(cid) if self.flow_weight else 0.0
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
    # Book optimiser (Exact Factored 3-Leg Solver)
    # ============================================================================================
    def _optimise(self, positions, prices, products, rem, closing):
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

        mu_map = {
            "A": self._drift("A", h=h, H=H) if (self.drift_on and not last) else 0.0,
            "B": self._drift("B", h=h, H=H) if (self.drift_on and not last) else 0.0,
        }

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
            llrA, llrB = self.box_llr.get("A", 0.0), self.box_llr.get("B", 0.0)
            uA = self._box_push("A", h=h, H=H)
            uB = self._box_push("B", h=h, H=H)
            mrA, mrB = self.mu_raw.get("A", 0.0), self.mu_raw.get("B", 0.0)
            p0A, p0B = self.p0_prices.get("A", prices["A"]), self.p0_prices.get("B", prices["B"])
            gzA = ((1.0 if uA > 0 else -1.0) * (prices["A"] - p0A) / 0.375) if abs(uA) > 1e-9 else 0.0
            gzB = ((1.0 if uB > 0 else -1.0) * (prices["B"] - p0B) / 0.200) if abs(uB) > 1e-9 else 0.0
            agreeA = (mrA * uA >= -1e-9) or (gzA > 0.50)
            agreeB = (mrB * uB >= -1e-9) or (gzB > 0.50)
            confA = min(max((llrA + 0.25) / 0.70, 0.35 if gzA > 0.0 else 0.0), 1.0) if agreeA else max(0.0, min(0.25, (llrA + 0.10) / 1.20))
            confB = min(max((llrB + 0.25) / 0.70, 0.35 if gzB > 0.0 else 0.0), 1.0) if agreeB else max(0.0, min(0.25, (llrB + 0.10) / 1.20))
            ecA = self.ec_a_lo + confA * (self.ec_a_hi - self.ec_a_lo)
            ecB = self.ec_b_lo + confB * (self.ec_b_hi - self.ec_b_lo)
            if self.pnl_now < -15.0 and not agreeA:
                stressA = min(1.0, (-15.0 - self.pnl_now) / 120.0)
                ecA = max(40.0, ecA * (1.0 - 0.40 * stressA))
                if self.pnl_now < -190.0 and gzA < -1.2:
                    mu_map["A"] *= 0.50
            if self.pnl_now < -15.0 and not agreeB:
                stressB = min(1.0, (-15.0 - self.pnl_now) / 120.0)
                ecB = max(70.0, ecB * (1.0 - 0.35 * stressB))
                if self.pnl_now < -190.0 and gzB < -1.2:
                    mu_map["B"] *= 0.50
            ltA = self.lt_a * (1.15 - 0.35 * confA)
            ltB = self.lt_b * (1.15 - 0.35 * confB)
        else:
            ecA = self.ec_a
            ecB = self.ec_b
            ltA = self.lt_a
            ltB = self.lt_b

        gp_penA = (1.0 - self.gp_blend) * 0.0015 if not closing else 0.0
        gp_penB = (1.0 - self.gp_blend) * 0.0010 if not closing else 0.0

        self.peak_pnl = max(self.peak_pnl, self.pnl_now)
        hard_cap_A = 150.0 if not closing else 50.0
        hard_cap_B = 150.0 if not closing else 50.0

        if self.dual_agree_on and not closing:
            pv_now = self.price_version if isinstance(self.price_version, int) else 0
            for b in ("A", "B"):
                ub = self._box_push(b, h=h, H=H)
                m_r = self.mu_raw.get(b, 0.0)
                sd_r = math.sqrt(max(self.var_raw.get(b, 1e-4), 1e-12))
                z_r = m_r / sd_r
                init_c = self.init_cap_a if b == "A" else self.init_cap_b
                conf_c = self.conf_cap_a if b == "A" else self.conf_cap_b
                hi_c = self.ec_a_hi if b == "A" else self.ec_b_hi
                if pv_now < self.warmup_pv:
                    cap_da = init_c
                elif abs(ub) > 1e-9:
                    z_ag = (1.0 if ub > 0 else -1.0) * z_r
                    if z_ag >= self.agree_z_min:
                        f_ag = min(1.0, (z_ag - self.agree_z_min) / max(self.agree_z_full - self.agree_z_min, 0.1))
                        cap_da = init_c + f_ag * (hi_c - init_c)
                    elif z_ag >= 0.0:
                        cap_da = init_c
                    else:
                        if abs(z_r) >= self.raw_breakout_z:
                            f_br = min(1.0, (abs(z_r) - self.raw_breakout_z) / 0.80)
                            cap_da = conf_c + f_br * (hi_c - conf_c)
                        else:
                            f_cf = min(1.0, (-z_ag) / 0.55)
                            cap_da = init_c - f_cf * (init_c - conf_c)
                else:
                    f_raw = min(1.0, max(0.0, abs(z_r) - max(0.25, self.agree_z_min)) / max(self.agree_z_full, 0.1))
                    cap_da = conf_c + f_raw * (hi_c - conf_c)
                if b == "A":
                    hard_cap_A = min(hard_cap_A, cap_da)
                    ecA = min(ecA, cap_da)
                else:
                    hard_cap_B = min(hard_cap_B, cap_da)
                    ecB = min(ecB, cap_da)

        use_hard = self.dual_agree_on
        max_pos_A, max_neg_A = hard_cap_A, hard_cap_A
        max_pos_B, max_neg_B = hard_cap_B, hard_cap_B
        tqA = (gp_penA + self.turn_quad_a) if not closing else 0.0
        tqB = (gp_penB + self.turn_quad_b) if not closing else 0.0

        # 1. Subproblem (q_C, q_A)
        eA = cC[:, None] + cA[None, :]
        over_limA = np.maximum(cA[None, :] - limA_l, 0.0) + np.maximum(-limA_s - cA[None, :], 0.0)
        penA = over_limA * (10.0 + 3.0 * self._num(products["A"].get("breach_penalty_per_unit")))
        hardA = (np.maximum(eA - max_pos_A, 0.0) + np.maximum(-eA - max_neg_A, 0.0)) * 18.0 if use_hard else 0.0
        softA = np.maximum(np.abs(eA) - ecA, 0.0) * ltA
        valA = (-np.abs(cA[None, :] - qA0) * feeA - penA - hardA - softA
                + H * (eA * mu_map["A"] - (eA * eA) * curvA) - (eA * eA) * rwA
                - tqA * ((eA - eA0) ** 2))
        best_iA = np.argmax(valA, axis=1)
        best_valA = valA[np.arange(len(cC)), best_iA]

        # 2. Subproblem (q_C, q_B)
        eB = cC[:, None] + cB[None, :]
        over_limB = np.maximum(cB[None, :] - limB_l, 0.0) + np.maximum(-limB_s - cB[None, :], 0.0)
        penB = over_limB * (10.0 + 3.0 * self._num(products["B"].get("breach_penalty_per_unit")))
        hardB = (np.maximum(eB - max_pos_B, 0.0) + np.maximum(-eB - max_neg_B, 0.0)) * 18.0 if use_hard else 0.0
        softB = np.maximum(np.abs(eB) - ecB, 0.0) * ltB
        valB = (-np.abs(cB[None, :] - qB0) * feeB - penB - hardB - softB
                + H * (eB * mu_map["B"] - (eB * eB) * curvB) - (eB * eB) * rwB
                - tqB * ((eB - eB0) ** 2))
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
        last = closing and rem <= 0
        names = [p for p in products if p in prices]
        idx = {p: i for i, p in enumerate(names)}
        q0 = np.array([positions.get(p, 0.0) for p in names], dtype=float)
        fee = np.array([self._fee(products[p], prices[p]) if self._tradable(products[p]) else 0.0 for p in names])
        tradable = np.array([1.0 if self._tradable(products[p]) else 0.0 for p in names])
        lim_long = np.array([self._lim(products[p], closing)[0] for p in names])
        lim_short = np.array([self._lim(products[p], closing)[1] for p in names])
        breach = np.array([10.0 + 3.0 * self._num(products[p].get("breach_penalty_per_unit")) for p in names])
        h = min(max(rem, 0), self.horizon_cap)
        H = 0.0 if last else self.rho * (1.0 - self.rho ** h) / max(1.0 - self.rho, 1e-9)
        bases = [b for b in self.bases if b in idx]
        W = np.zeros((len(bases), len(names)))
        for bi, b in enumerate(bases):
            for p in names:
                W[bi, idx[p]] = self._base_weights(p).get(b, 0.0)
        mu = np.array([self._drift(b, h=h, H=H) if (self.drift_on and not last) else 0.0 for b in bases], dtype=float)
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
            val = -np.abs(qs - q0) @ fee
            over = np.maximum(qs - lim_long, 0.0) + np.maximum(-lim_short - qs, 0.0)
            val -= over @ breach
            e = qs @ W.T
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
        for _ in range(4):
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
    # Quoting + Size-Stratified WinModel + Profit-Gated & Inventory-Aware Tit-for-Tat Governor
    # ============================================================================================
    def quote(self, orders, market, portfolio):
        try:
            q = self._quote(orders, market, portfolio)
            if self.gov_on:
                try:
                    return self._gov_adjust(q, orders, market, portfolio)
                except Exception:
                    return q
            return q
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

    def _win_model_size(self, product, sb):
        key = (product, sb)
        wm = self.win_size.get(key)
        if wm is None:
            p_lo = -0.06 if sb == 2 else (-0.03 if sb == 4 else -0.01)
            wm = WinModel(self.grid, p_lo, self.prior_hi, 5.0, self.limit_prior)
            self.win_size[key] = wm
        return wm

    def _p_win_blended(self, product, cls, qty):
        wm = self._win_model(product, cls)
        pw_c = wm.p_win() if (self.results_have_price or self.results_have_price is None) else wm.p_win_logistic()
        if self.size_wm_blend <= 0.0:
            return pw_c
        sb = _size_bucket(qty)
        wms = self._win_model_size(product, sb)
        pw_s = wms.p_win() if (self.results_have_price or self.results_have_price is None) else wms.p_win_logistic()
        w_s = self.size_wm_blend * min(1.0, wms.n_obs / 8.0)
        return (1.0 - w_s) * pw_c + w_s * pw_s

    def _budget_left(self):
        income = max(self.stats["markup_sum"], 0.0)
        return (self.budget_income_frac * income + self.budget_pnl_frac * max(self.pnl_now - self.pnl_threshold, 0.0)
                + self.budget_floor - self.subsidy_spent)

    def _pace(self):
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
        try:
            target = self._optimise(positions, prices, products, rem, False)
        except Exception as exc:
            self._report("optimise", exc)
            target = dict(positions)
        self._target = target
        budget_ok = self._budget_left() > 0.0
        pace = self._pace() if budget_ok else 0.0
        quotes, groups = {}, {}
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

        buy_vol, sell_vol = {}, {}
        for o in orders:
            if isinstance(o, dict):
                p_id, s_id, q_v = o.get("product_id"), self._side(o), self._num(o.get("quantity"), 0.0)
                if s_id == "BUY":
                    buy_vol[p_id] = buy_vol.get(p_id, 0.0) + q_v
                elif s_id == "SELL":
                    sell_vol[p_id] = sell_vol.get(p_id, 0.0) + q_v
        paired_rem = {
            p_id: {"BUY": min(buy_vol.get(p_id, 0.0), sell_vol.get(p_id, 0.0)),
                   "SELL": min(buy_vol.get(p_id, 0.0), sell_vol.get(p_id, 0.0))}
            for p_id in set(buy_vol) | set(sell_vol)
        }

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
                if self.max_unhedged_batch < 200.0 or self.max_adv_batch < 200.0:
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
                        if self.max_adv_batch < 200.0 and abs(dev_after) > abs(dev_now):
                            dr_b = self._drift(b)
                            if dev_after * dr_b < -1e-9 and abs(dev_after) > self.max_adv_batch:
                                exceeds_batch = True
                                break
                    if exceeds_batch:
                        quotes[oid] = None
                        self.live.pop(oid, None)
                        continue
                p_rem = paired_rem.get(product, {}).get(side, 0.0)
                pair_frac = min(1.0, p_rem / max(qty, 1.0)) if p_rem > 0.0 else 0.0
                if p_rem > 0.0:
                    paired_rem[product][side] = max(0.0, p_rem - qty)
                markup, cost, tw_flag = self._markup(product, side, qty, cls, prices, products, pos_arg, target, budget_ok,
                                                     pace, theta, pair_frac, rem)
                if markup is None:
                    quotes[oid] = None
                    self.live.pop(oid, None)
                    continue
                if self.seq_quote:
                    pw_arr = self._p_win_blended(product, cls, qty)
                    p_est = float(np.interp(markup, self.grid, pw_arr))
                    work_pos[product] = work_pos.get(product, 0.0) + d_ord * p_est
                groups.setdefault((product, side), []).append((markup, qty, oid, cost, tw_flag))
            except Exception:
                if oid is not None:
                    quotes[oid] = None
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
            for markup, qty, oid, cost, tw_flag in sorted(items, key=lambda t: t[0]):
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
                self.live[oid] = (product, side, qty, float(markup), float(cost), bool(tw_flag))
        return quotes

    def _markup(self, product, side, qty, cls, prices, products, positions, target, budget_ok, pace=0.0, theta=0.0, pair_frac=0.0, rem=50):
        spec = products[product]
        ref = prices[product]
        d = -qty if side == "BUY" else qty
        sign = 1.0 if side == "BUY" else -1.0
        fair = self._fair(product, prices)
        rich = sign * (ref - fair)
        own_fee = self._fee(spec, ref)
        base_w = self._base_weights(product)
        hedge_fee = sum(abs(w) * self._fee(products[b], prices[b]) for b, w in base_w.items() if b in products and b in prices)
        drift1 = self._drift_product(product)
        if self.expanded.get(product):
            s_now = ref - fair
            drift1 += (self.phi - 1.0) * (s_now - self.spread_mean)

        hold = rich - hedge_fee
        d_term = -sign * drift1
        if d_term > 0.0:
            d_term *= self.unw_fav_scale
        unwind = -own_fee + d_term
        if self.expanded.get(product):
            d_term_c = -sign * self._drift_product(product)
            if d_term_c > 0.0:
                d_term_c *= self.unw_fav_scale
            unwind = (1.0 - self.phi) * rich - own_fee + d_term_c

        q_now, q_tgt = positions.get(product, 0.0), target.get(product, positions.get(product, 0.0))
        toward = abs(q_now + d - q_tgt) < abs(q_now - q_tgt) - 1e-9
        rep_frac = min(1.0, abs(q_now - q_tgt) / max(qty, 1.0)) if toward else 0.0

        # Exact Book-Delta Valuation across legs A, B and C DP spread continuation
        unit_struct = -_INF
        if self.struct_val_on:
            fee_saved_legs = 0.0
            for b, wb in base_w.items():
                if b in products and b in prices:
                    fb = self._fee(products[b], prices[b])
                    eb_now = positions.get(b, 0.0) + positions.get("C", 0.0)
                    eb_tgt = target.get(b, 0.0) + target.get("C", 0.0)
                    fee_saved_legs += fb * (abs(eb_tgt - eb_now) - abs(eb_tgt - (eb_now + wb * d)))
            if fee_saved_legs > 0.004 * qty:
                toward = True
                rep_frac = max(rep_frac, min(1.0, fee_saved_legs / max(own_fee * qty, 0.01)))
            if self.expanded.get(product) and self.book and self.inst:
                S = self._spread(prices)
                yc0 = positions.get("C", 0.0)
                v_dp = float(self._cont(rem, S, np.array([yc0 + d]))[0] - self._cont(rem, S, np.array([yc0]))[0])
                v_tot_c = -d * S + v_dp + fee_saved_legs + d * self._drift_product(product)
                unit_struct = v_tot_c / max(qty, 1.0)
            else:
                v_tot_ab = fee_saved_legs + d * drift1
                unit_struct = v_tot_ab / max(qty, 1.0)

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

        unit = max(hold, unwind, unit_struct)
        if toward:
            unit = max(unit, -sign * drift1 + (self.rep_mult if self.vol_harv >= 1 else 1.65) * own_fee * rep_frac + (0.88 * rich if rich > 0.0 else 0.0))
        elif self.pair_credit > 0.0 and pair_frac > 0.0 and theta <= 0.04:
            unit = max(unit, d_term - (1.0 - self.pair_credit * pair_frac) * own_fee + (0.50 * rich if rich > 0.0 else 0.0))
            if pair_frac >= 0.5:
                toward = True

        cost = -unit
        if not toward and rich <= hedge_fee and self.away_cost_floor > -0.5:
            cost = max(cost, self.away_cost_floor)
        if theta > 0.0:
            cost += (0.80 if toward else 1.20) * theta * SIGMA_PER_UPDATE.get(product, 0.003 * ref) / math.sqrt(10.0)
        elif theta < 0.0:
            cost += 0.65 * theta * SIGMA_PER_UPDATE.get(product, 0.003 * ref) / math.sqrt(10.0)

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

        bonus = 0.0
        if budget_ok or toward or rich > hedge_fee:
            c_mult = 0.30 if (theta > 0.06 and not toward) else (1.40 if theta <= 0.0 else 1.15)
            if toward or rich > hedge_fee:
                c_mult *= 1.35
            bonus = c_mult * (self.lam_order / qty + self.lam_notional * ref + pace)

        pw = self._p_win_blended(product, cls, qty)
        g = self.grid
        ev = (g - cost + bonus) * pw

        sub_cap = 0.0
        iid_now = self.interval_id if isinstance(self.interval_id, int) else 1
        if budget_ok:
            if theta > 0.06 and not toward:
                sub_cap = 0.0
            elif toward or rich > hedge_fee:
                sub_cap = min(self.subsidy_max if qty <= 2.5 else max(self.subsidy_max, self.toward_sub_max), (0.026 + 0.07 / max(qty, 2.0)) if self.vol_harv >= 2 else (0.012 + 0.05 / max(qty, 2.0)))
            elif self.vol_harv == 2 and theta <= 0.035 and self.pnl_now > self.sub_pnl_gate:
                if qty <= 2.5:
                    sub_cap = 0.028 if self.pnl_now > 45.0 else 0.018
                elif qty <= 4.5:
                    sub_cap = 0.022 if self.pnl_now > 45.0 else 0.014
                elif self.pnl_now > 50.0:
                    sub_cap = 0.020
                sub_cap *= self.away_sub_scale
            if self.late_vol_boost > 0.0 and iid_now >= 9 and self.pnl_now > 160.0 and theta <= 0.035:
                sub_cap = max(sub_cap, min(self.late_vol_boost, 0.024 + 0.08 / max(qty, 2.0)))
        floor = max(cost - sub_cap, self.min_markup)
        mask = g >= floor - 1e-9
        if not mask.any():
            return None, cost, toward
        if self.win_keep_frac > 0.0:
            pw_feas = np.where(mask, pw, 0.0)
            p_max = float(np.max(pw_feas))
            if p_max > 1e-6:
                keep_mask = mask & (pw >= self.win_keep_frac * p_max - 1e-9)
                if keep_mask.any():
                    ev_m = (g - cost + self.myerson_bonus_scale * bonus) * pw
                    ev = np.where(keep_mask, ev_m, -_INF)
                else:
                    ev = np.where(mask, ev, -_INF)
            else:
                ev = np.where(mask, ev, -_INF)
        else:
            ev = np.where(mask, (g - cost + self.myerson_bonus_scale * bonus) * pw, -_INF)
        i = int(np.argmax(ev))
        m = float(g[i])
        if ev[i] <= 0.0 and m < cost + self.min_edge:
            m = cost + max(self.min_edge, 0.01)
        if not math.isfinite(m) or m > self.max_markup:
            return None, cost, toward
        return m, cost, toward

    # ============================================================================================
    # Profit-Gated & Inventory-Aware Tit-for-Tat Governor
    # ============================================================================================
    def _ginit(self, key):
        sb = key[1]
        base = 0.026 if sb == 2 else (0.016 if sb == 4 else 0.014)
        pf = 1.35 if key == ("C", 10) else (1.20 if key == ("A", 10) else (0.45 if key == ("B", 10) else 1.0))
        return base * pf * self.gov_scale

    def _gcap(self, key, toward):
        sb = key[1]
        base = 0.085 if sb == 2 else (0.060 if sb == 4 else 0.052)
        pf = 1.35 if key == ("C", 10) else (1.20 if key == ("A", 10) else (0.45 if key == ("B", 10) else 1.0))
        cap = base * pf * self.gov_scale
        if toward:
            cap += self.gov_toward_boost
        return cap

    def _gov_adjust(self, q, orders, market, portfolio):
        if market.get("closing"):
            return q
        iid = market.get("interval_id")
        iid = iid if isinstance(iid, int) else 1
        if self._giid is not None and iid < self._giid:
            self._gspent = 0.0
            self._glast = {}
        self._giid = iid
        pnl = float((portfolio or {}).get("pnl", 0.0) or 0.0)
        prices = market["prices"]
        out = dict(q)
        n = self.n_intervals
        late = iid >= n - 1

        # Profit-gated governor budget: losing sessions spend $0.00 on away orders!
        if pnl < -self.gov_dd:
            budget_tot = 0.0
        elif pnl < self.gov_pnl_gate:
            budget_tot = 0.25 * self.gov_budget * max(0.0, (pnl + self.gov_dd) / max(self.gov_pnl_gate + self.gov_dd, 1.0))
        else:
            budget_tot = self.gov_budget + self.gov_pnl_share * (pnl - self.gov_pnl_gate)

        allowed = budget_tot * (1.25 if late else (min(1.0, iid / float(n)) ** 1.15))
        ratio = self._gspent / max(allowed, 4.0)
        gov_pace = 1.0 if ratio <= 0.80 else max(0.12, 1.0 - (ratio - 0.80) / 0.45 * 0.88)

        for o in orders:
            oid = o["order_id"]
            p = q.get(oid)
            if p is None:
                continue
            product, side, qty = o["product_id"], o["side"], float(o.get("quantity", 2.0))
            cid = str(o.get("customer_id"))
            spec = market["products"][product]
            tick = spec.get("tick_size", 0.01) or 0.01
            sb = _size_bucket(qty)
            key = (product, sb)
            live_info = self.live.get(oid)
            cost = live_info[4] if live_info else 0.01
            tw_flag = live_info[5] if (live_info and len(live_info) > 5) else False

            informed = cid in _GOV_INFORMED
            if informed:
                phase = 0.25 if iid <= 5 else (1.25 if iid >= n - 1 else 0.75)
            else:
                phase = self.gov_early_mult if iid <= 2 else (self.gov_late_mult if iid >= n - 1 else 1.0)

            adj = self._gadj.setdefault(key, self._ginit(key))
            gcap = self._gcap(key, tw_flag)

            if tw_flag:
                # Inventory-reducing order: always allow aggressive matching up to true cost - gov_toward_boost
                mult = max(0.75, phase * max(gov_pace, 0.45))
                extra = min(adj * mult + 0.5 * self.gov_toward_boost, gcap)
                min_tgt = max(-0.22, cost - self.gov_toward_boost - (0.025 if pnl > self.gov_pnl_gate else 0.008))
            else:
                # Inventory-increasing ("away") order: strictly gated by realized PnL > gov_pnl_gate!
                if pnl <= self.gov_pnl_gate or (informed and iid <= 7):
                    extra = 0.0
                    min_tgt = cost
                else:
                    pnl_scale = min(1.35, (pnl - self.gov_pnl_gate) / 140.0)
                    extra = min(adj * phase * gov_pace * pnl_scale, gcap)
                    away_allow = min(self.gov_away_max, 0.018 + 0.025 * pnl_scale + (0.04 / max(qty, 2.0)))
                    min_tgt = max(-0.18, cost - away_allow)

            fair = prices[product]
            cur = (p - fair) if side == "BUY" else (fair - p)
            tgt = max(cur - extra, min_tgt)
            tgt = min(tgt, cur)
            newp = round(fair + tgt if side == "BUY" else fair - tgt, 6)
            if newp <= 0:
                continue
            newp = round_quote(newp, tick, side)
            if (side == "BUY" and newp > p) or (side == "SELL" and newp < p):
                newp = p
            used = (p - newp) if side == "BUY" else (newp - p)
            new_m = (newp - fair) if side == "BUY" else (fair - newp)
            self._glast[oid] = (newp, side, key, max(0.0, used), iid, tick, tw_flag)
            if oid in self.live:
                self.live[oid] = (product, side, qty, float(new_m), float(cost), bool(tw_flag))
            out[oid] = float(newp)
        if len(self._glast) > 500:
            self._glast = {k: v for k, v in self._glast.items() if v[4] >= iid - 1}
        return out

    def _gov_result(self, result):
        info = self._glast.get(result.get("order_id"))
        if not info:
            return
        newp, side, key, used, iid, tick, tw_flag = info
        adj = self._gadj.setdefault(key, self._ginit(key))
        gcap = self._gcap(key, True)
        if result.get("traded"):
            if not tw_flag:
                self._gspent += used * float(result.get("quantity", 0))
            else:
                self._gspent += 0.35 * used * float(result.get("quantity", 0))
            self._gadj[key] = max(0.0, adj - self.gov_win_step)
        elif result.get("status") == "filled" and result.get("price") is not None:
            wp = float(result["price"])
            gap = (newp - wp) if side == "BUY" else (wp - newp)
            if gap > 0:
                self._gadj[key] = min(gcap, adj + self.gov_lr * (gap + tick))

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
            sb = _size_bucket(qty)
            wms = self._win_model_size(product, sb)
            mine = self.live.get(oid) or self.prev_live.get(oid)
            our_m = mine[3] if mine else None
            won = bool(result.get("traded"))
            status = result.get("status")
            price = result.get("price")
            if mine is not None:
                wm.observe_own(our_m, won)
                wms.observe_own(our_m, won)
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
                    wms.observe(our_m, False)
                return
            ref = (self.match_ref.get(result.get("interval_id")) or self.last_prices or {}).get(product)
            if price is not None and ref is not None and self.use_results:
                self.results_have_price = True
                win_m = (float(price) - ref) if side == "BUY" else (ref - float(price))
                if won:
                    wm.observe(our_m if our_m is not None else win_m, False)
                    wms.observe(our_m if our_m is not None else win_m, False)
                else:
                    wm.observe(win_m, True)
                    wms.observe(win_m, True)
                wm.note_fill_markup(win_m)
                wms.note_fill_markup(win_m)
            else:
                if self.results_have_price is None and price is None:
                    self.results_have_price = False
                if our_m is not None and won:
                    wm.observe(our_m, False)
                    wms.observe(our_m, False)
        except Exception as exc:
            self._report("result", exc)
        if self.gov_on:
            try:
                self._gov_result(result)
            except Exception:
                pass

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