"""Round 8 SNIPER dealer (products M001-M300), modelled on the R7 PnL leader: impact-fade exchange engine with micro trades, edge-first quoting with a low volume bonus, customer model switched on only by in-session evidence [v2: picky exchange rule, fade only pushes beyond 6 bps, at least 4 lots per trade] [min exchange trade 2 lots: many small positive-edge trades, as the top harness bot does].

Quote: for every RFQ, the markup that maximises (markup - reserve + volume bonus) x P(win), where
  * fair price = robust cross-sectional fit of the 250 formula screens to the 50 independents, with other dealers' impact removed;
  * reserve = -expected drift + inventory cost, the drift coming from who sent the RFQ (online hit rate per customer, 60-tick window)
    scaled by a per-session customer-strength gate that switches the drift off when customers carry no information;
  * P(win) = monotone win curve per bucket (role x lot band x liquidity tier), updated for every markup bin from every RFQ result;
  * volume bonus by role, ramped in as banked session PnL grows.
Capacity: worst-case guard over all open quotes (products and risk groups), penalty-aware caps, glide to the session limits in the last
10 intervals, breach stop, message-rate guard and hard time budgets.
Round 8 changes vs the Round 7 engine: new product/group/customer tables, 60-tick signal window (the customer edge builds for ~6 intervals), per-customer hit-rate priors, fee-aware sizing.
Exchange overlay: trades the predicted drift MINUS other dealers' impact (fade), 1 to 40 lots, sized against the worst case of all pending quotes, sized by the marginal walk-the-book rule, 8 to 40 lots per trade, every trade carries a limit price.
Only the standard library, numpy and rfq.sdk. Every callback is wrapped and never raises.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")   # one BLAS thread per bot: many bots share one machine
import math
import re
import time as _t
from collections import deque
from fractions import Fraction

import numpy as np

try:
    from rfq.sdk import round_lot, round_quote
except Exception:  # pragma: no cover - only used when the sdk is absent (local tests)
    def round_lot(qty, lot=1.0):
        lot = float(lot) if lot else 1.0
        return math.floor(float(qty) / lot + 1e-9) * lot

    def round_quote(price, tick, side):
        tick = float(tick) if tick else 0.01
        n = float(price) / tick
        n = math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)
        return round(n * tick, 10)
try:
    from rfq.sdk import round_info, intervals_left
except Exception:  # pragma: no cover
    def round_info(market):
        return dict(market.get("round") or {})
    def intervals_left(market):
        total = round_info(market).get("NUM_INTERVALS")
        return None if total is None else max(0, total - market.get("interval_id", 1))

try:
    from rfq.sdk import risk_groups
except Exception:  # pragma: no cover
    risk_groups = None
try:
    from rfq.sdk import breach_count
except Exception:  # pragma: no cover
    breach_count = None

_TKC = {}
def _fast_round_quote(price, tick, side):
    """Exactly rfq.sdk.round_quote (verified on 1M random inputs, 0 mismatches) without Decimal on the common path."""
    t = _TKC.get(tick)
    if t is None:
        s = str(tick)
        d = len(s.split(".")[1].rstrip("0")) if ("." in s and "e" not in s.lower()) else None
        t = (float(tick), d)
        _TKC[tick] = t
    tf, d = t
    p = float(price)
    x = p / tf
    if d is None or not math.isfinite(x) or abs(x - round(x)) < 1e-6:
        return round_quote(p, tick, side)
    return round((math.ceil(x) if side == "BUY" else math.floor(x)) * tf, d)

# RULES-BEGIN
SIG_E_BPS = [
    1.16, 1.31, 0.82, 1.90, 1.11, 1.91, 1.63, 2.04, 1.07, 4.74,
    1.38, 0.80, 1.11, 2.83, 1.02, 1.29, 1.31, 1.70, 1.03, 1.11,
    1.21, 1.03, 1.89, 5.05, 1.07, 1.29, 0.94, 3.61, 1.96, 1.07,
    1.36, 1.38, 1.11, 0.88, 1.24, 1.70, 1.90, 1.22, 5.86, 1.24,
    0.71, 1.48, 1.18, 0.80, 1.18, 1.13, 1.93, 2.14, 9.09, 1.46
]

class FairEstimator:
    """Robust cross-sectional estimate of the 50 base fairs from the 250 formula screens."""

    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=6,
                 adaptive_sig_f=True, adapt_lo=0.5, adapt_hi=4.0, regime_adapt=False,
                 kalman_adapt=False, kalman_lam_var=0.90, kalman_lam_base=0.999, kalman_floor=1e-10,
                 kalman_lo=0.5, kalman_hi=2.5):
        self.W = W
        self.fm = ~is_base
        self.Wf = W[self.fm]
        self.sig_e = np.asarray(sig_e_bps, float) * 1e-4
        self.tau_sd, self.guard, self.sig_f, self.c, self.iters = float(tau_sd), float(guard), sig_f, c, int(iters)
        self.adaptive_sig_f = bool(adaptive_sig_f)
        self.adapt_lo, self.adapt_hi = float(adapt_lo), float(adapt_hi)
        self.last_frac = 0.0
        self.last_sig_f_eff = sig_f
        # optional 3-state Bayesian regime filter on base-screen realized moves, rescaling sig_e
        # (the base-vs-formula impact-detection threshold) by detected volatility regime -- addresses
        # "overreaction to noise" (sig_e too tight in a calm regime misreads quiet drift as impact) and
        # "underreaction to genuine impact" (sig_e too loose in a stressed regime, same mechanism as
        # adaptive_sig_f but for the OTHER noise parameter: sig_e gates impact detection, sig_f gates the
        # robust fit's own residual reweighting -- the two are independent inputs, not duplicates).
        # Same 3-state structure as a hidden-Markov volatility regime filter,
        # adapted to a base-screen snapshot instead of a factor-level one.
        self.regime_adapt = bool(regime_adapt)
        self._reg_prob = np.array([0.15, 0.70, 0.15])
        self._reg_vol = np.array([0.65, 1.0, 1.65])
        self._reg_trans = np.array([[0.94, 0.055, 0.005], [0.025, 0.95, 0.025], [0.005, 0.055, 0.94]])
        self._reg_anchor = None
        self.vol_scale = 1.0
        # EM-adaptive two-noise regime detector (Nadkarni, Kulkarni & Viswanath 2024,
        # arXiv:2406.13794), the principled retry of regime_adapt -- see the method note below for the exact
        # method-of-moments approximation and why it avoids regime_adapt's conflation of measurement noise
        # with price-process noise.
        self.kalman_adapt = bool(kalman_adapt)
        self.kalman_lam_var, self.kalman_lam_base = float(kalman_lam_var), float(kalman_lam_base)
        self.kalman_floor = float(kalman_floor)
        self.kalman_lo, self.kalman_hi = float(kalman_lo), float(kalman_hi)
        self._k_prev_d = None
        self._k_ema_var = None
        self._k_ema_cov = None
        self._k_base_proc2 = None
        self._k_fair_anchor = None

    def _wls(self, Sf, w):
        sw = np.sqrt(w)
        A = (self.Wf / Sf[:, None]) * sw[:, None]
        ATA = A.T @ A
        np.fill_diagonal(ATA, ATA.diagonal() + 1e-8)
        return np.linalg.solve(ATA, A.T @ sw)

    def _regime_update(self, Sb):
        if self._reg_anchor is not None:
            y = np.log(np.maximum(Sb, 1e-9) / np.maximum(self._reg_anchor, 1e-9)) / np.maximum(self.sig_e, 1e-9)
            energy = float(np.minimum(y * y, 16.0).sum())
            n = len(y)
            s = self._reg_vol
            ll = 0.32 * (-n * np.log(s) - energy / (2.0 * s * s))     # tempered: avoids overconfidence
            pr = self._reg_prob @ self._reg_trans                      # from correlated recovery errors
            pr = pr * np.exp(ll - ll.max())
            self._reg_prob = pr / max(pr.sum(), 1e-12)
            self.vol_scale = math.sqrt(float(self._reg_prob @ (s * s)))
        self._reg_anchor = Sb.copy()

    def _kalman_update(self, F):
        """method-of-moments approximation of Nadkarni/Kulkarni/Viswanath's EM two-noise filter.
        Separates real price-process variance from base-screen measurement-noise variance in the pooled,
        cross-sectional RMS log-move of the robust fair-value fit F (not the raw noisy base screen -- using
        the already-cleaned fit is what avoids regime_adapt's bug of normalizing against a noise constant)."""
        if self._k_fair_anchor is not None:
            d = np.log(np.maximum(F, 1e-9) / np.maximum(self._k_fair_anchor, 1e-9))
            Dt = float(np.sqrt(np.mean(d * d)))
            if self._k_prev_d is not None:
                v, c = Dt * Dt, Dt * self._k_prev_d
                lv = self.kalman_lam_var
                self._k_ema_var = v if self._k_ema_var is None else lv * self._k_ema_var + (1 - lv) * v
                self._k_ema_cov = c if self._k_ema_cov is None else lv * self._k_ema_cov + (1 - lv) * c
                sigma_meas2 = max(-self._k_ema_cov, self.kalman_floor)
                sigma_proc2 = max(self._k_ema_var - 2.0 * sigma_meas2, self.kalman_floor)
                lb = self.kalman_lam_base
                self._k_base_proc2 = sigma_proc2 if self._k_base_proc2 is None else (
                    lb * self._k_base_proc2 + (1 - lb) * sigma_proc2)
                ratio = max(sigma_proc2, self.kalman_floor) / max(self._k_base_proc2, self.kalman_floor)
                self.vol_scale = float(np.clip(math.sqrt(ratio), self.kalman_lo, self.kalman_hi))
            self._k_prev_d = Dt
        self._k_fair_anchor = F.copy()

    def estimate(self, px, bcol):
        """px: all 300 screens. Returns (fair[300], impact[300]); impact = ln(screen/fair), + means screen too high."""
        Sb, Sf = px[bcol], px[self.fm]
        if self.regime_adapt and not self.kalman_adapt:
            self._regime_update(Sb)
        F = self._wls(Sf, np.ones(len(Sf)))
        sig_f_eff = self.sig_f
        if self.adaptive_sig_f:
            # Huber's "Proposal 2" / MADN: estimate the residual scale from the data each call instead of
            # trusting one fixed global sig_f for every regime.
            e0 = np.abs((Sf - self.Wf @ F) / Sf)
            madn = 1.4826 * float(np.median(e0))
            sig_f_eff = float(np.clip(madn, self.adapt_lo * self.sig_f, self.adapt_hi * self.sig_f))
        self.last_sig_f_eff = sig_f_eff
        for _ in range(self.iters):
            a = np.abs((Sf - self.Wf @ F) / Sf) / sig_f_eff
            F = self._wls(Sf, np.where(a <= self.c, 1.0, self.c / np.maximum(a, 1e-12)))
        F = np.maximum(F, 1e-6)
        if self.kalman_adapt:
            self._kalman_update(F)
        r = np.log(np.maximum(Sb, 1e-6) / F)
        Ih = np.sign(r) * np.maximum(np.abs(r) - self.tau_sd * self.sig_e * self.vol_scale, 0.0)
        F3 = Sb * np.exp(-Ih)
        denom = np.maximum(self.Wf @ F, 1e-6)
        self.last_frac = float((np.abs(np.log(np.maximum(Sf, 1e-6) / denom)) > 3 * sig_f_eff).mean())
        if self.last_frac > self.guard:
            F3 = Sb.copy()
        fair = np.maximum(self.W @ F3, 1e-6)
        return fair, np.log(np.maximum(px, 1e-6) / fair)

def lots_for_edge(edge_bps, k, fee_bps=2.0, rho=None, nmax=10, avg=False):
    """Most lots n whose marginal lot still earns > 0."""
    if avg:
        n = 2.0 * k * (edge_bps - fee_bps) / 1e4 - 1.0
    elif rho is None:
        n = k * (edge_bps - fee_bps) / 1e4
    else:
        n = (k * (edge_bps - 2 * fee_bps) / 1e4 - 1.0) / (2.0 * max(1.0 - rho, 1e-3))
    return int(max(0, min(nmax, math.floor(n))))

RULES = {
    "M001": "LAST_PRICE",
    "M002": "LAST_PRICE",
    "M003": "LAST_PRICE",
    "M004": "LAST_PRICE",
    "M005": "LAST_PRICE",
    "M006": "LAST_PRICE",
    "M007": "LAST_PRICE",
    "M008": "LAST_PRICE",
    "M009": "LAST_PRICE",
    "M010": "LAST_PRICE",
    "M011": "LAST_PRICE",
    "M012": "LAST_PRICE",
    "M013": "LAST_PRICE",
    "M014": "LAST_PRICE",
    "M015": "LAST_PRICE",
    "M016": "LAST_PRICE",
    "M017": "LAST_PRICE",
    "M018": "LAST_PRICE",
    "M019": "LAST_PRICE",
    "M020": "LAST_PRICE",
    "M021": "LAST_PRICE",
    "M022": "LAST_PRICE",
    "M023": "LAST_PRICE",
    "M024": "LAST_PRICE",
    "M025": "LAST_PRICE",
    "M026": "LAST_PRICE",
    "M027": "LAST_PRICE",
    "M028": "LAST_PRICE",
    "M029": "LAST_PRICE",
    "M030": "LAST_PRICE",
    "M031": "LAST_PRICE",
    "M032": "LAST_PRICE",
    "M033": "LAST_PRICE",
    "M034": "LAST_PRICE",
    "M035": "LAST_PRICE",
    "M036": "LAST_PRICE",
    "M037": "LAST_PRICE",
    "M038": "LAST_PRICE",
    "M039": "LAST_PRICE",
    "M040": "LAST_PRICE",
    "M041": "LAST_PRICE",
    "M042": "LAST_PRICE",
    "M043": "LAST_PRICE",
    "M044": "LAST_PRICE",
    "M045": "LAST_PRICE",
    "M046": "LAST_PRICE",
    "M047": "LAST_PRICE",
    "M048": "LAST_PRICE",
    "M049": "LAST_PRICE",
    "M050": "LAST_PRICE",
    "M051": "M033 + 0.25*M032 + 2*M042",
    "M052": "1.5*M051 + 0.5*M015",
    "M053": "1.5*M012 + 2*M038 + M003 + 0.25*M027",
    "M054": "1.5*M052 + 1.5*M051",
    "M055": "1.5*M034",
    "M056": "2*M054 + M001 + 2*M052 + 0.5*M055 + 2*M018",
    "M057": "2*M022 + M006 + 0.5*M024 + 0.5*M042",
    "M058": "1.5*M051 + 0.5*M048",
    "M059": "1.5*M042 + 1.5*M032 + 1.5*M045 + 0.5*M014",
    "M060": "2*M053",
    "M061": "2*M055",
    "M062": "3*M027",
    "M063": "0.25*M010 + 0.25*M037 + 0.25*M021",
    "M064": "0.5*M016 + 2*M052 + 0.25*M049",
    "M065": "0.5*M040",
    "M066": "0.25*M021 + M012 + 0.25*M001",
    "M067": "1.5*M041 + 1.5*M016 + M025 + 2*M034 + 1.5*M038",
    "M068": "M003 + 0.25*M032",
    "M069": "2*M032 + 1.5*M037 + 0.25*M025 + M053",
    "M070": "M041 + 1.5*M022",
    "M071": "3*M063",
    "M072": "M046 + 0.25*M019 + M011 + 0.5*M018",
    "M073": "1.5*M022",
    "M074": "M044 + 2*M060 + 0.5*M054 + 0.5*M066",
    "M075": "0.25*M029 + M003 + 1.5*M025",
    "M076": "0.5*M067 + 0.25*M026 + 2*M042",
    "M077": "0.5*M036",
    "M078": "2*M008 + 2*M053",
    "M079": "0.5*M076",
    "M080": "0.5*M068 + 0.5*M006 + 1.5*M050 + 0.5*M023 + M035",
    "M081": "0.5*M003",
    "M082": "1.5*M008 + 1.5*M014 + 0.25*M056 + M068",
    "M083": "2*M008 + 0.25*M058 + 2*M029 + 0.25*M015 + 2*M028",
    "M084": "1.5*M035",
    "M085": "M011 + 0.25*M046 + 0.5*M045 + 2*M055 + 2*M076",
    "M086": "0.25*M014 + M068 + 0.25*M038",
    "M087": "M023 + 0.25*M080 + M018 + 1.5*M062",
    "M088": "M039 + 0.25*M055 + M006 + 1.5*M068",
    "M089": "0.5*M012",
    "M090": "1.5*M040",
    "M091": "0.25*M056 + 0.5*M010 + 2*M077 + 2*M015",
    "M092": "M010 + 0.25*M022 + M075 + 0.25*M015",
    "M093": "0.25*M012 + 0.5*M015",
    "M094": "2*M041",
    "M095": "M001 + 0.5*M031 + 0.5*M087",
    "M096": "3*M053",
    "M097": "1.5*M030",
    "M098": "M072 + 0.25*M006",
    "M099": "0.5*M061 + M048 + M070 + 0.25*M047 + 2*M052",
    "M100": "2*M047",
    "M101": "1.5*M007",
    "M102": "3*M031",
    "M103": "0.5*M021",
    "M104": "0.5*M011",
    "M105": "M008 + 0.5*M060 + 1.5*M010 + 2*M091 + 0.25*M031",
    "M106": "0.5*M011",
    "M107": "2*M029 + 1.5*M028 + M074 + 0.5*M027 + 0.5*M022",
    "M108": "0.5*M007 + 0.5*M006 + 0.5*M004",
    "M109": "0.5*M033",
    "M110": "0.5*M076 + 0.25*M097 + M016",
    "M111": "0.25*M026 + M042 + 0.25*M009 + 1.5*M085 + 0.25*M024",
    "M112": "3*M041",
    "M113": "0.5*M036 + M043 + 2*M091",
    "M114": "M016 + 0.25*M048 + 2*M026",
    "M115": "3*M044",
    "M116": "2*M041",
    "M117": "2*M064",
    "M118": "1.5*M046 + 0.5*M005 + M020",
    "M119": "1.5*M112 + 1.5*M004 + 1.5*M009 + 2*M092",
    "M120": "0.5*M102 + 0.25*M009 + 0.5*M047 + 1.5*M054 + 2*M036",
    "M121": "M051 + 2*M008",
    "M122": "2*M046",
    "M123": "0.5*M049 + 1.5*M059 + 2*M066",
    "M124": "M003 + M048 + 0.25*M034 + M040",
    "M125": "2*M048 + 1.5*M093 + 1.5*M002 + 1.5*M040",
    "M126": "0.25*M020 + 2*M093",
    "M127": "1.5*M004 + 2*M007 + 0.25*M022 + 0.5*M037",
    "M128": "M021 + 2*M027 + 1.5*M023",
    "M129": "0.5*M012 + 2*M017 + 0.5*M001",
    "M130": "2*M004",
    "M131": "M021 + M050 + 0.25*M022",
    "M132": "2*M024 + 0.5*M007 + M096",
    "M133": "M044 + 0.5*M030",
    "M134": "0.5*M010 + 2*M048 + 2*M101 + 1.5*M045",
    "M135": "0.5*M003 + 2*M024 + 1.5*M118",
    "M136": "0.5*M095",
    "M137": "0.25*M063 + M112 + 0.25*M005 + 1.5*M042 + 0.5*M039",
    "M138": "0.5*M001",
    "M139": "0.5*M043 + 0.25*M036",
    "M140": "1.5*M018 + 0.25*M013 + M029",
    "M141": "1.5*M025",
    "M142": "2*M097",
    "M143": "1.5*M120",
    "M144": "0.5*M029 + 0.5*M004 + 0.5*M050 + 0.25*M072",
    "M145": "0.5*M020",
    "M146": "1.5*M119 + 2*M087 + 0.5*M042 + 0.5*M028 + 2*M122",
    "M147": "0.5*M013 + M024 + 2*M031 + 0.5*M003 + 0.5*M036",
    "M148": "2*M066 + 1.5*M029 + M016 + M043",
    "M149": "M022 + M050 + 0.5*M051",
    "M150": "1.5*M047 + 0.25*M091 + M031 + 1.5*M123",
    "M151": "2*M056 + 0.5*M076 + 0.5*M036",
    "M152": "2*M004 + 2*M038",
    "M153": "2*M001 + 0.25*M025",
    "M154": "2*M033",
    "M155": "1.5*M013 + 0.25*M024 + 0.5*M026 + M044",
    "M156": "2*M018 + 2*M029",
    "M157": "1.5*M152 + 1.5*M117 + 0.5*M031 + M005 + 0.25*M012",
    "M158": "M038 + M097 + M022 + 0.5*M031",
    "M159": "0.25*M045 + 0.25*M024 + 0.5*M009",
    "M160": "2*M146 + M134 + 1.5*M032 + 0.25*M002 + M033",
    "M161": "3*M013",
    "M162": "3*M041",
    "M163": "1.5*M005",
    "M164": "1.5*M043",
    "M165": "M002 + 0.25*M005",
    "M166": "1.5*M044",
    "M167": "0.25*M047 + M021",
    "M168": "0.25*M002 + 0.25*M016 + 1.5*M006 + 0.25*M125 + 2*M060",
    "M169": "M157 + M094 + 0.5*M025",
    "M170": "2*M112",
    "M171": "0.5*M044",
    "M172": "2*M067",
    "M173": "3*M043",
    "M174": "0.25*M007 + M128",
    "M175": "2*M038",
    "M176": "1.5*M027 + 2*M044 + 1.5*M031",
    "M177": "0.5*M050",
    "M178": "2*M044 + 2*M087 + 0.25*M004 + 2*M001 + 0.25*M046",
    "M179": "1.5*M014 + 0.5*M012 + M015 + 0.25*M003",
    "M180": "0.5*M025 + M040 + M045 + 1.5*M026",
    "M181": "0.25*M102 + 0.25*M047",
    "M182": "0.5*M009",
    "M183": "1.5*M005 + 0.25*M125",
    "M184": "2*M022",
    "M185": "1.5*M023",
    "M186": "1.5*M018 + 2*M108",
    "M187": "2*M038 + 0.25*M049",
    "M188": "1.5*M029 + 2*M162 + 2*M031",
    "M189": "0.5*M001 + 0.25*M154 + 2*M029 + 0.5*M033",
    "M190": "2*M019 + 0.25*M004 + 0.25*M122",
    "M191": "0.5*M041 + 1.5*M051",
    "M192": "M034 + M048 + M029",
    "M193": "2*M041",
    "M194": "1.5*M003",
    "M195": "2*M030 + 2*M017 + M042 + 0.25*M165",
    "M196": "1.5*M043 + 2*M159",
    "M197": "0.5*M017",
    "M198": "1.5*M030",
    "M199": "1.5*M025",
    "M200": "1.5*M129 + 0.5*M084",
    "M201": "0.5*M046 + M045",
    "M202": "0.25*M098 + 1.5*M020 + 0.25*M018",
    "M203": "1.5*M044",
    "M204": "3*M009",
    "M205": "1.5*M011 + M202",
    "M206": "2*M203 + 2*M012",
    "M207": "2*M007 + 1.5*M004 + 0.25*M062 + 0.5*M047 + 0.25*M114",
    "M208": "2*M061",
    "M209": "0.5*M082 + 1.5*M049 + M171",
    "M210": "2*M018 + 0.5*M006 + 0.5*M026 + M015 + 0.5*M159",
    "M211": "2*M002 + 1.5*M019",
    "M212": "2*M057 + 1.5*M023 + 0.25*M050 + M013 + 0.5*M200",
    "M213": "0.5*M018 + 0.25*M010 + 0.5*M027 + M043 + M030",
    "M214": "1.5*M105",
    "M215": "2*M012 + 2*M137",
    "M216": "0.5*M020",
    "M217": "0.25*M003 + 2*M208 + 2*M114 + 1.5*M018",
    "M218": "2*M108",
    "M219": "0.5*M015",
    "M220": "1.5*M003 + 0.5*M095",
    "M221": "3*M046",
    "M222": "1.5*M002",
    "M223": "2*M032 + 0.25*M034",
    "M224": "1.5*M207 + 2*M067 + 0.5*M019",
    "M225": "1.5*M018 + 1.5*M149",
    "M226": "2*M016",
    "M227": "0.5*M142 + 0.5*M052 + 2*M032 + 0.25*M049",
    "M228": "0.5*M005",
    "M229": "0.5*M035",
    "M230": "0.25*M009 + M122 + 1.5*M013 + 2*M012 + 1.5*M002",
    "M231": "3*M003",
    "M232": "2*M182 + 0.5*M075 + 0.25*M037",
    "M233": "2*M043 + 2*M013 + 0.5*M003 + 2*M229 + M022",
    "M234": "M134 + M164 + 0.25*M029 + M219",
    "M235": "1.5*M022",
    "M236": "0.5*M001 + 1.5*M024 + M020",
    "M237": "1.5*M075 + 1.5*M035 + 0.25*M180 + 1.5*M025 + 1.5*M013",
    "M238": "M074 + 1.5*M050",
    "M239": "0.5*M035 + 2*M143 + 0.25*M014 + 0.5*M004",
    "M240": "3*M026",
    "M241": "2*M003 + 2*M018 + M028",
    "M242": "0.5*M006 + M033 + 1.5*M020",
    "M243": "0.5*M001",
    "M244": "1.5*M016 + 0.5*M040",
    "M245": "M039 + 0.5*M001 + 2*M021 + 0.25*M031",
    "M246": "0.25*M015 + 0.25*M041",
    "M247": "1.5*M037",
    "M248": "1.5*M018 + 0.25*M039",
    "M249": "M026 + M034 + 0.25*M075 + 2*M027",
    "M250": "2*M035 + 0.5*M164 + M176",
    "M251": "3*M012",
    "M252": "0.5*M026 + 1.5*M002 + M189",
    "M253": "0.25*M044 + 0.25*M010 + M012",
    "M254": "M009 + 0.25*M033 + M002 + M005",
    "M255": "2*M058 + 0.5*M039",
    "M256": "0.5*M038 + 0.25*M036 + 0.5*M198",
    "M257": "M069 + M182 + 2*M047",
    "M258": "2*M001 + 1.5*M023 + 1.5*M034",
    "M259": "0.25*M021 + 0.5*M092 + M041 + M048 + M027",
    "M260": "0.5*M042",
    "M261": "1.5*M207 + M037 + 2*M112 + 0.5*M010",
    "M262": "1.5*M020",
    "M263": "3*M190",
    "M264": "0.5*M019",
    "M265": "1.5*M046",
    "M266": "1.5*M029 + 2*M016",
    "M267": "0.25*M193 + M007 + 0.5*M219",
    "M268": "0.5*M020 + 2*M015 + 0.25*M010",
    "M269": "M019 + 0.25*M183 + 0.25*M141",
    "M270": "0.5*M012",
    "M271": "0.5*M026 + 1.5*M015 + 0.25*M234 + 2*M003",
    "M272": "0.5*M191 + M028",
    "M273": "1.5*M123 + 2*M018",
    "M274": "1.5*M049 + 1.5*M043 + 1.5*M083 + 2*M016 + 2*M023",
    "M275": "0.5*M007 + M015 + M005 + 2*M026 + M011",
    "M276": "0.5*M112 + M249",
    "M277": "1.5*M048 + 2*M023 + 2*M011 + M018",
    "M278": "1.5*M008",
    "M279": "0.5*M166 + 0.25*M038 + 0.5*M008 + 1.5*M165 + M270",
    "M280": "0.5*M030 + 2*M117 + 1.5*M198 + 2*M003 + 0.25*M028",
    "M281": "0.5*M027",
    "M282": "2*M023 + 2*M046 + 1.5*M008 + 2*M223",
    "M283": "M008 + 0.5*M028 + 1.5*M013",
    "M284": "M018 + 2*M015",
    "M285": "M008 + M027 + 2*M040 + 2*M017 + 2*M009",
    "M286": "2*M171",
    "M287": "0.5*M037 + 1.5*M002 + 0.25*M014",
    "M288": "2*M013",
    "M289": "0.25*M032 + 0.5*M046 + 0.25*M045",
    "M290": "1.5*M048 + 0.25*M015",
    "M291": "M007 + 1.5*M028 + 2*M027 + 0.5*M071",
    "M292": "M086 + M242 + 1.5*M040 + 0.25*M031",
    "M293": "0.25*M011 + 0.25*M179",
    "M294": "1.5*M031 + 1.5*M036 + 1.5*M029 + 1.5*M009",
    "M295": "0.5*M045",
    "M296": "1.5*M020",
    "M297": "M042 + M197 + 0.25*M116 + 2*M020 + 0.25*M188",
    "M298": "1.5*M018 + M100 + 0.25*M171",
    "M299": "2*M021 + 1.5*M009 + 0.25*M005 + 0.5*M087",
    "M300": "0.25*M007 + 0.25*M014 + M080 + M006",
}
# RULES-END

# Fallback copy of the risk groups (used only if rfq.sdk.risk_groups is unavailable): (weights, session limit, interval limit, max_risk)
GROUPS_FALLBACK = [
    ({'M151': 2.0, 'M153': 2.0, 'M178': 2.0}, 50, 100, 150),
    ({'M211': 2.0, 'M125': 1.5, 'M222': 1.5}, 50, 100, 150),
    ({'M160': 6.5, 'M074': 4.0, 'M107': 4.0}, 50, 100, 150),
    ({'M160': 4.5, 'M157': 3.0, 'M169': 3.0}, 50, 100, 150),
    ({'M163': 1.5, 'M183': 1.5, 'M157': 1.0}, 50, 100, 150),
    ({'M212': 2.0, 'M168': 1.5, 'M300': 1.5}, 50, 100, 150),
    ({'M134': 3.0, 'M160': 3.0, 'M224': 3.0}, 50, 100, 150),
    ({'M274': 3.0, 'M078': 2.0, 'M083': 2.0}, 50, 100, 150),
    ({'M160': 4.5, 'M204': 3.0, 'M146': 2.25}, 50, 100, 150),
    ({'M160': 6.5, 'M214': 3.75, 'M146': 3.0}, 50, 100, 150),
    ({'M277': 2.0, 'M205': 1.75, 'M111': 1.5}, 50, 100, 150),
    ({'M074': 6.5, 'M107': 6.5, 'M238': 6.5}, 50, 100, 150),
    ({'M161': 3.0, 'M233': 2.0, 'M288': 2.0}, 50, 100, 150),
    ({'M082': 1.5, 'M179': 1.5, 'M150': 1.12}, 50, 100, 150),
    ({'M214': 7.88, 'M105': 5.25, 'M113': 5.25}, 50, 100, 150),
    ({'M224': 3.38, 'M172': 3.0, 'M111': 2.25}, 50, 100, 150),
    ({'M200': 3.0, 'M129': 2.0, 'M195': 2.0}, 50, 100, 150),
    ({'M151': 4.0, 'M160': 4.0, 'M056': 2.0}, 50, 100, 150),
    ({'M263': 6.0, 'M190': 2.0, 'M211': 1.5}, 50, 100, 150),
    ({'M297': 2.0, 'M135': 1.5, 'M202': 1.5}, 50, 100, 150),
    ({'M245': 2.0, 'M299': 2.0, 'M128': 1.0}, 50, 100, 150),
    ({'M212': 4.0, 'M057': 2.0, 'M184': 2.0}, 50, 100, 150),
    ({'M160': 4.5, 'M146': 2.25, 'M178': 2.25}, 50, 100, 150),
    ({'M132': 2.0, 'M135': 2.0, 'M236': 1.5}, 50, 100, 150),
    ({'M160': 9.0, 'M146': 4.5, 'M237': 3.88}, 50, 100, 150),
    ({'M217': 4.0, 'M240': 3.0, 'M114': 2.0}, 50, 100, 150),
    ({'M160': 18.0, 'M146': 9.0, 'M178': 9.0}, 50, 100, 150),
    ({'M274': 3.0, 'M083': 2.0, 'M107': 1.5}, 50, 100, 150),
    ({'M274': 3.0, 'M083': 2.0, 'M107': 2.0}, 50, 100, 150),
    ({'M142': 3.0, 'M280': 2.75, 'M195': 2.0}, 50, 100, 150),
    ({'M239': 4.5, 'M102': 3.0, 'M143': 2.25}, 50, 100, 150),
    ({'M151': 5.25, 'M239': 4.22, 'M282': 4.0}, 50, 100, 150),
    ({'M151': 21.0, 'M239': 16.88, 'M280': 12.0}, 50, 100, 150),
    ({'M217': 12.0, 'M111': 7.5, 'M208': 6.0}, 50, 100, 150),
    ({'M250': 2.0, 'M084': 1.5, 'M237': 1.5}, 50, 100, 150),
    ({'M239': 6.0, 'M143': 3.0, 'M214': 3.0}, 50, 100, 150),
    ({'M069': 1.5, 'M247': 1.5, 'M257': 1.5}, 50, 100, 150),
    ({'M074': 8.0, 'M107': 8.0, 'M168': 8.0}, 50, 100, 150),
    ({'M088': 1.0, 'M215': 1.0, 'M245': 1.0}, 50, 100, 150),
    ({'M285': 2.0, 'M090': 1.5, 'M125': 1.5}, 50, 100, 150),
    ({'M160': 13.5, 'M146': 6.75, 'M170': 6.0}, 50, 100, 150),
    ({'M151': 43.0, 'M239': 33.75, 'M280': 24.0}, 50, 100, 150),
    ({'M173': 3.0, 'M233': 2.0, 'M164': 1.5}, 50, 100, 150),
    ({'M115': 3.0, 'M206': 3.0, 'M176': 2.0}, 50, 100, 150),
    ({'M150': 3.38, 'M273': 3.38, 'M123': 2.25}, 50, 100, 150),
    ({'M160': 8.0, 'M146': 4.0, 'M221': 3.0}, 50, 100, 150),
    ({'M100': 2.0, 'M257': 2.0, 'M298': 2.0}, 50, 100, 150),
    ({'M125': 2.0, 'M134': 2.0, 'M160': 2.0}, 50, 100, 150),
    ({'M209': 1.5, 'M274': 1.5, 'M280': 1.0}, 50, 100, 150),
    ({'M080': 1.5, 'M160': 1.5, 'M225': 1.5}, 50, 100, 150),
]

INFORMED = ("EL5P", "HL4I", "WL2X")
WRONG_WAY = ("FI8G", "MH8G", "WC5L")
GROUP_OF = {c: 0 for c in INFORMED}
GROUP_OF.update({c: 1 for c in WRONG_WAY})  # everything else: 2 (noise)

_TERM = re.compile(r"([+-]?)\s*(?:(\d+\.?\d*)\*)?([A-Z]\d{3})")


def _parse(text):
    s = text.strip().replace(" ", "")
    if s == "LAST_PRICE":
        return None
    out = {}
    for sign, coef, pid in _TERM.findall(s):
        out[pid] = out.get(pid, 0.0) + (-1.0 if sign == "-" else 1.0) * float(coef or 1.0)
    return out


def _resolve(rules):
    memo = {}

    def go(p):
        if p in memo:
            return memo[p]
        r = rules[p]
        if r is None:
            memo[p] = {p: 1.0}
            return memo[p]
        res = {}
        for q, a in r.items():
            for b, v in go(q).items():
                res[b] = res.get(b, 0.0) + a * v
        memo[p] = res
        return res

    for p in rules:
        go(p)
    return memo


def _build_arb_groups():
    """Exact-ratio relationships between settlement-tradable products,
    derived once from RULES at import time using exact Fraction arithmetic (not the float _resolve above,
    since exactness is the whole point -- a 1e-9 float residue must never be mistaken for a real mispricing).
    Returns a list of {"members": [(product_id, Fraction coef), ...], "is_dup": bool}: every group of >=2
    products whose settlement values are exact scalar multiples of one another (same independent-combination
    direction). "is_dup" marks a group containing a literal 1:1 pair (Strategy A, exact duplicates); every
    group (dup or not) is also a Strategy B ratio-arb candidate. Covers both the 38 single-leg families
    (one independent) and the additionally-discovered multi-independent groups (2+ independents shared
    exactly, e.g. K063/K065/K217) -- the single-leg case is not structurally different, just sparser."""
    def parse_frac(text):
        s = text.strip().replace(" ", "")
        if s == "LAST_PRICE":
            return None
        out = {}
        for sign, coef, pid in _TERM.findall(s):
            c = Fraction(coef) if coef else Fraction(1)
            out[pid] = out.get(pid, Fraction(0)) + (-c if sign == "-" else c)
        return out

    rules_f = {p: parse_frac(RULES[p]) for p in RULES}
    memo = {}

    def go(p):
        if p in memo:
            return memo[p]
        r = rules_f[p]
        if r is None:
            memo[p] = {p: Fraction(1)}
            return memo[p]
        res = {}
        for q, a in r.items():
            for b, v in go(q).items():
                res[b] = res.get(b, Fraction(0)) + a * v
        memo[p] = {k: v for k, v in res.items() if v != 0}
        return memo[p]

    resolved = {p: go(p) for p in RULES}

    def signature(v):
        items = sorted(v.items())
        first = items[0][1]
        return tuple((k, c / first) for k, c in items)

    sig_groups = {}
    for p, v in resolved.items():
        if v:
            sig_groups.setdefault(signature(v), []).append(p)

    groups = []
    for sig, members in sig_groups.items():
        if len(members) < 2:
            continue
        # Each member's own scale relative to the group's canonical direction: resolved[m] == scale_m * sig
        # (sig is normalized so its own first coefficient is 1; recover scale_m from that shared key). Two
        # members with equal scale_m resolve to the exact same vector -- a literal duplicate (Strategy A).
        k0 = sig[0][0]
        pairs = [(m, resolved[m][k0]) for m in members]
        dup_members = [(m, c) for m, c in pairs if sum(1 for _, c2 in pairs if c2 == c) >= 2]
        groups.append({"members": pairs, "is_dup": bool(dup_members), "dup_members": dup_members})
    return groups


ARB_GROUPS = _build_arb_groups()


# ====================================================================== ENGINE
TPI_DEFAULT = 10          # ticks per interval
WIN_TICKS = 60            # signal window: 6 intervals (R8 customers: hit rate and edge peak at 6)
_SQ2PI = math.sqrt(2.0 * math.pi)
NOISE_IDS = ("KY0S", "MF4H", "MM8M", "QN1N", "VC9Y", "XA9V")
# measured hit rate at the 6-interval horizon (history), used as per-customer prior
CUST_PRIOR = {"EL5P": 0.5684, "HL4I": 0.5555, "WL2X": 0.5666, "FI8G": 0.4413, "MH8G": 0.4414, "WC5L": 0.4535}


def _erf(x):
    x = np.asarray(x, float)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _Phi(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, float) / math.sqrt(2.0)))


def _pava_dec(y, w):
    """Weighted isotonic fit, non-increasing."""
    v, wt, ln = [], [], []
    for yi, wi in zip(y, w):
        v.append(float(yi)); wt.append(float(wi)); ln.append(1)
        while len(v) > 1 and v[-2] < v[-1]:
            w2 = wt[-2] + wt[-1]
            v[-2] = (v[-2] * wt[-2] + v[-1] * wt[-1]) / max(w2, 1e-12)
            wt[-2] = w2; ln[-2] += ln[-1]
            v.pop(); wt.pop(); ln.pop()
    out = np.empty(len(y))
    i = 0
    for val, l in zip(v, ln):
        out[i:i + l] = val
        i += l
    return out


class Dealer:
    def __init__(
        self,
        soft_frac=0.95, cap_mult=1.9, tau=10, stop_breaches=8,
        prior_x_inf=0.563, prior_x_wrong=0.445, prior_n=300.0, shrink=0.9,
        vol_bonus_bps=3.0, min_margin_bps=0.0, inv_bps=1.5,
        bin_lo=-30.0, bin_hi=70.0, bin_step=2.0, forget=0.9995, prior_w=3.0,
        use_events=True, event_infl=1.0,
        ovl_on=True, ovl_exit=0.5, ovl_buffer=3.0, ovl_nmax=20, ovl_cap_frac=0.8,
        ovl_cool_ticks=10, ovl_stop_iv=8, ovl_shrink=1.2, ovl_max_trades=60,
        ovl_fade=0.0, fade_cap=30.0, fade_quiet=3,
        inv_lin=False, quote_budget_s=0.55, ovl_budget_s=0.25,
        ovl_limit_bps=2.0, pen_hi=5.0, pen_cap_frac=0.6, vb_neg=None, vb_pos=None, vb_pos_pnl=2000.0, ev_widen_bps=0.0,
        fast_ovl=False, fast_tol_bps=3.0, ev_cap_frac=0.5, ev_expo=0.25, ev_flatten=False,
        fair_guard=1.0, adaptive_sig_f=True, vb_informed_mult=1.0, regime_adapt=False, vb_safe_mult=7.0,
        vb_safe_floor_pnl=0.0, vb_safe_ramp_pnl=15000.0,
        vb_informed_ramp=True, vb_informed_lo=0.0, vb_informed_floor_pnl=0.0, vb_informed_ramp_pnl=10000.0,
        kalman_adapt=False, kalman_lam_var=0.90, kalman_lam_base=0.999, kalman_lo=0.5, kalman_hi=2.5,
        hitratio_adapt=False, hr_target=0.5, hr_gamma=1.5, hr_lr=0.3, hr_lo=0.3, hr_hi=3.0,
        expert_mix=False, expert_configs=((0.0, 1.0), (0.5, 7.0), (1.0, 14.0)), expert_eta=0.5,
        expert_reward_scale=2000.0, expert_seed=12345,
        pcurve_mle_stab=False, mle_stab_k=2.0, mle_stab_n0=30.0,
        vb_size_mult=(1.0, 1.0, 1.0),
        stale_resubmit=False, stale_resubmit_max=3,
        arb_dup=False, arb_ratio=False, arb_min_edge_bps=5.0, arb_base_qty=5.0, arb_cool_iv=3,
        arb_max_per_iv=3,
        lim_edge=True, lim_keep_bps=4.0, lim_max_bps=25.0, mu_floor_bps=-6.0,
        gap_on=False, gap_block_bps=30.0, gap_min_bps=8.0, gap_credit=1.0, gap_credit_cap=25.0,
        msg_cap=240, inv_decay=False, inv_clip=2, inv_every=20, inv_cost_bps=4.0, inv_max=8,
        kap_on=True, kap_prior=10.0, kap_z=1.0, kap_min=0.3, kap_max=1.3, ovl_min=1,
        **kwargs
    ):
        self.soft_frac, self.cap_mult, self.tau = float(soft_frac), float(cap_mult), int(tau)
        self.stop_breaches = int(stop_breaches)
        self.prior_x_inf, self.prior_x_wrong = float(prior_x_inf), float(prior_x_wrong)
        self.prior_n, self.shrink = float(prior_n), float(shrink)
        self.vb, self.min_margin, self.inv_bps = float(vol_bonus_bps), float(min_margin_bps), float(inv_bps)
        self.mu = np.arange(float(bin_lo), float(bin_hi) + 1e-9, float(bin_step))
        self.nb = len(self.mu)
        self.forget, self.prior_w = float(forget), float(prior_w)
        self.use_events, self.event_infl = bool(use_events), float(event_infl)
        self.ovl_on, self.ovl_exit, self.ovl_buffer = bool(ovl_on), float(ovl_exit), float(ovl_buffer)
        self.ovl_nmax, self.ovl_cap_frac = float(ovl_nmax), float(ovl_cap_frac)
        self.ovl_cool, self.ovl_stop_iv = int(ovl_cool_ticks), int(ovl_stop_iv)
        self.ovl_shrink, self.ovl_max_trades = float(ovl_shrink), int(ovl_max_trades)
        self.ovl_fade, self.fade_cap, self.fade_quiet = float(ovl_fade), float(fade_cap), int(fade_quiet)
        self.inv_lin = bool(inv_lin)           # GLFT-style linear inventory skew instead of quadratic
        self.pen_hi, self.pen_cap_frac = float(pen_hi), float(pen_cap_frac)    # penalty-aware capacity
        self.ovl_limit_bps = None if ovl_limit_bps is None else float(ovl_limit_bps)  # never pay a rival's push
        self.vb_neg = None if vb_neg is None else float(vb_neg)            # PnL-gated volume bonus
        self.vb_pos = None if vb_pos is None else float(vb_pos)
        self.vb_pos_pnl = float(vb_pos_pnl)
        self.vb_informed_mult = float(vb_informed_mult)  # suppress volume bonus on informed-role flow (adverse selection)
        self.vb_safe_mult = float(vb_safe_mult)          # boost volume bonus on wrong-way/noise flow (bandit cold-start fix)
        self.vb_safe_floor_pnl = float(vb_safe_floor_pnl)   # below this session PnL, the boost is fully off (mult==1.0)
        self.vb_safe_ramp_pnl = float(vb_safe_ramp_pnl)     # at/above this session PnL, the boost is fully on (mult==vb_safe_mult)
        self.vb_informed_ramp = bool(vb_informed_ramp)      # ramp vb_informed_mult itself by session PnL instead of a flat value
        self.vb_informed_lo = float(vb_informed_lo)         # informed-role multiplier below vb_informed_floor_pnl
        self.vb_informed_floor_pnl = float(vb_informed_floor_pnl)
        self.vb_informed_ramp_pnl = float(vb_informed_ramp_pnl)
        self.ev_widen_bps = float(ev_widen_bps)                             # event pre-widening
        self.quote_budget_s, self.ovl_budget_s = float(quote_budget_s), float(ovl_budget_s)  # hard time budgets (1 s kill)
        self.fast_ovl, self.fast_tol_bps = bool(fast_ovl), float(fast_tol_bps)
        self.ev_cap_frac, self.ev_expo = float(ev_cap_frac), float(ev_expo)   # risk: shrink capacity inside event windows
        self.ev_flatten = bool(ev_flatten)     # risk: trim existing inventory to the event-shrunk cap too (not just new quotes).
                                                # off by default: tested on gen02 (+5.0k avg, 1/2 sessions, se > mean -> not significant)
        self.fair_guard = float(fair_guard)    # FairEstimator's give-up threshold (fraction of screens disagreeing);
                                                # 1.0 = never give up on the robust impact correction, even under heavy rival impact
        self.adaptive_sig_f = bool(adaptive_sig_f)  # self-calibrate the IRLS noise scale (MADN) instead of a fixed
                                                     # sig_f for every regime
        self.regime_adapt = bool(regime_adapt)      # off by default: pending ablation
        self.kalman_adapt = bool(kalman_adapt)              # see FairEstimator
        self.kalman_lam_var, self.kalman_lam_base = float(kalman_lam_var), float(kalman_lam_base)
        self.kalman_lo, self.kalman_hi = float(kalman_lo), float(kalman_hi)
        self.hitratio_adapt = bool(hitratio_adapt)
        self.hr_target, self.hr_gamma, self.hr_lr = float(hr_target), float(hr_gamma), float(hr_lr)
        self.hr_lo, self.hr_hi = float(hr_lo), float(hr_hi)
        self.hr_xi = 1.0
        self._hr_last_iid = None
        self._hr_prev_won, self._hr_prev_quoted = 0, 0
        self.expert_mix = bool(expert_mix)                   # (partial-info Hedge)
        self.expert_configs = [tuple(c) for c in expert_configs]
        self.expert_n = len(self.expert_configs)
        self.expert_eta, self.expert_reward_scale = float(expert_eta), float(expert_reward_scale)
        self.expert_weights = np.ones(self.expert_n) / max(1, self.expert_n)
        self.expert_active = 0
        self.expert_rng = np.random.RandomState(int(expert_seed))
        self._expert_last_iid = None
        self._expert_last_pnl = None
        self.pcurve_mle_stab = bool(pcurve_mle_stab)
        self.mle_stab_k, self.mle_stab_n0 = float(mle_stab_k), float(mle_stab_n0)
        self.vb_size_mult = np.asarray(vb_size_mult, float)  # keyed on size band lb = (bucket%9)//3
        self.stale_resubmit = bool(stale_resubmit)     # (on_ack STALE_PRICE retry)
        self.stale_resubmit_max = int(stale_resubmit_max)   # cap consecutive resubmits of one trade batch
        self._pending_trades = None       # last unconfirmed trades batch (raw tuples); tracked only if stale_resubmit
        self._pending_resubmits = 0
        self.arb_dup = bool(arb_dup)              # exact-duplicate pairs
        self.arb_ratio = bool(arb_ratio)           # all exact-ratio groups (incl. Strategy A's)
        self.arb_min_edge_bps = float(arb_min_edge_bps)   # required screen-price gap before trading (net-of-cost buffer)
        self.arb_base_qty = float(arb_base_qty)    # per-trade size target, capped further by remaining capacity
        # Budgets are in INTERVALS (clock time), never in hedge() calls: every exchange trade -- the bot's own included --
        # mints a new impact price_version and re-triggers hedge(), so a per-call cooldown counts the bot's own impact.
        self.arb_cool_iv = int(arb_cool_iv)        # per-group cooldown, in intervals
        self.arb_max_per_iv = int(arb_max_per_iv)  # total arb pairs per interval across all groups
        self._arb_cool = {}                        # group index -> interval id of its last arb trade
        self._arb_iv, self._arb_iv_n = None, 0     # interval id being counted, pairs traded in it
        self.ev_masks = []
        self.ovl_fast_pv = None                # price version whose overlay already ran from on_market
        if not self.fast_ovl:
            # no on_market callback at all: the runner calls every defined callback, and each call delays this
            # dealer's reaction (first come, first served on the exchange)
            self.on_market = None
        self.last_ovl_iv = {}                  # product -> interval of the last overlay trade (fade skips the bot's own impact)
        self.msg_cap, self._mw0, self._mwn = int(msg_cap), -1e18, 0
        self.lim_edge, self.lim_keep, self.lim_max = bool(lim_edge), float(lim_keep_bps), float(lim_max_bps)
        self.mu_floor = None if mu_floor_bps is None else float(mu_floor_bps)
        self.gap_on, self.gap_block, self.gap_min = bool(gap_on), float(gap_block_bps), float(gap_min_bps)
        self.gap_credit, self.gap_credit_cap = float(gap_credit), float(gap_credit_cap)
        self.inv_decay, self.inv_clip, self.inv_every = bool(inv_decay), int(inv_clip), int(inv_every)
        self.inv_cost_bps, self.inv_max, self.last_dec = float(inv_cost_bps), int(inv_max), {}
        self.kap_on, self.kap_prior, self.kap_z = bool(kap_on), float(kap_prior), float(kap_z)
        self.kap_min, self.kap_max, self.ovl_min = float(kap_min), float(kap_max), float(ovl_min)
        self._kg_val, self._kg_n = 1.0, -1
        if not self.stale_resubmit:
            # no on_ack callback unless it does something (each defined callback costs reaction time)
            self.on_ack = None

        self.ready = False
        self.iid = None
        self.tpi = TPI_DEFAULT
        self._tk_key = None
        self._dr_key = None
        self._dr = None
        self.tick_g = 0
        self.last_hedge_pv = None
        self.closing_done = False
        # win curves: 27 buckets (role, lot band, liquidity tier)
        self.wins = np.zeros((27, self.nb))
        self.trials = np.zeros((27, self.nb))
        p0 = 1.0 / (1.0 + np.exp((self.mu - 6.0) / 4.0))
        self.p0 = p0
        self.pcurve = np.tile(p0, (27, 1))
        self.dirty = set(range(27))
        # customers
        self.cx = {}
        self.c_m0, self.c_n0, self.c_hit, self.c_tr, self.c_x = [], [], [], [], []
        self.orec = {}
        self.unres, self.cur_open = {}, {}
        # live RFQ arrays (all customers, for the hit-rate learner and the drift)
        self.r_A = np.zeros((0, 50)); self.r_j = np.zeros(0, int); self.r_sc = np.zeros(0)
        self.r_c = np.zeros(0, int); self.r_pv0 = np.zeros(0, int); self.r_iv0 = np.zeros(0, int)
        self.r_lf0 = np.zeros(0)
        self.iv_pv0 = {}
        self.fair0 = None
        self.s2sum = np.zeros(50); self.s2n = 0; self.prev_lb = None
        self.last_ovl = {}
        self.last_unw = {}
        self.stats = {"rfq": 0, "quoted": 0, "won": 0, "lost": 0, "expired": 0, "guard_declined": 0, "errors": 0,
                      "ovl_trades": 0, "ovl_lots": 0, "unw_trades": 0, "max_quote_ms": 0.0, "max_hedge_ms": 0.0,
                      "skipped_nosurplus": 0, "hits_done": 0, "stale_price_rejects": 0, "stale_price_resubmits": 0, "msg_guard": 0, "dec_trades": 0, "dec_lots": 0, "gap_block": 0, "gap_boost": 0, "lim_widened": 0, "mu_floored": 0}

    # ------------------------------------------------------------------ setup
    def _setup(self, market):
        names = sorted(market["prices"])
        self.names = names
        self.ix = {p: i for i, p in enumerate(names)}
        n = len(names)
        rules = {p: _parse(RULES[p]) for p in names}
        res = _resolve(rules)
        bases = [p for p in names if rules[p] is None]
        bi = {b: j for j, b in enumerate(bases)}
        self.bcol = np.array([self.ix[b] for b in bases], int)
        self.nbase = len(bases)
        self.W = np.zeros((n, len(bases)))
        for p in names:
            for b, a in res[p].items():
                self.W[self.ix[p], bi[b]] = a
        self.is_base = np.array([rules[p] is None for p in names], bool)
        self.base_of = {self.ix[b]: j for b, j in bi.items()}
        P = market["products"]
        g = lambda p, key, d: float(P[p].get(key, d) or d)
        self.hard_long = np.array([float(P[p]["max_long"]) for p in names])
        self.hard_short = np.array([float(P[p]["max_short"]) for p in names])
        self.int_long = np.array([float(P[p].get("interval_max_long", P[p]["max_long"])) for p in names])
        self.int_short = np.array([float(P[p].get("interval_max_short", P[p]["max_short"])) for p in names])
        self.lot = np.array([g(p, "lot_size", 1) for p in names])
        self.tick = np.array([g(p, "tick_size", 0.01) for p in names])
        self.tradable = np.array([bool(P[p].get("tradable_against_exchange", True)) for p in names])
        self.liq = np.array([g(p, "liquidity", 10000.0) for p in names])
        self.kt = np.where(self.liq <= 3500.0, 0, np.where(self.liq <= 8000.0, 1, 2))
        self.fee_bps = np.array([1e4 * g(p, "fee_rate", 0.0002) for p in names])
        self.pen = np.array([g(p, "breach_penalty_per_unit", 1.0) for p in names])
        groups = None
        if risk_groups is not None:
            try:
                groups = [(dict(x["weights"]), float(x.get("limit", 50)), float(x.get("interval_limit", 100)),
                           float(x.get("max_risk", 150))) for x in risk_groups(market)]
            except Exception:
                groups = None
        if not groups:
            groups = [(dict(w), float(a), float(b), float(c)) for w, a, b, c in GROUPS_FALLBACK]
        ng = len(groups)
        self.G = np.zeros((ng, n))
        for k, (w, _, _, _) in enumerate(groups):
            for p, v in w.items():
                if p in self.ix:
                    self.G[k, self.ix[p]] = float(v)
        self.Gp, self.Gn = np.clip(self.G, 0, None), np.clip(self.G, None, 0)
        self.g_hard = np.array([float(x[1]) for x in groups])
        self.g_int_limit = np.array([float(x[2]) for x in groups])
        self.prod_groups = [[(k, self.G[k, i]) for k in range(ng) if self.G[k, i] != 0.0] for i in range(n)]
        self.est = FairEstimator(self.W, self.is_base, SIG_E_BPS, guard=self.fair_guard,
                                  adaptive_sig_f=self.adaptive_sig_f, regime_adapt=self.regime_adapt,
                                  kalman_adapt=self.kalman_adapt, kalman_lam_var=self.kalman_lam_var,
                                  kalman_lam_base=self.kalman_lam_base, kalman_lo=self.kalman_lo,
                                  kalman_hi=self.kalman_hi)
        self.fm_idx = np.nonzero(~self.is_base)[0]
        isec = float(market.get("interval_seconds", 5.0) or 5.0)
        self.tpi = max(1, int(round(isec / 0.5)))
        # announced events -> (base idx, first, last, E x^2 as a fraction^2)
        self.ev = []
        if self.use_events:
            evs = None
            try:
                evs = market.get("events")
                if evs is None:
                    from rfq.sdk import price_events as _pe
                    evs = _pe(market)
            except Exception:
                evs = None
            for e in (evs or []):
                try:
                    b = self.base_of.get(self.ix.get(e["product_id"]))
                    if b is None:
                        continue
                    m = float(e["mean_abs_pct"]) / 100.0
                    self.ev.append((b, int(e["first_interval"]), int(e["last_interval"]), self.event_infl * 1.2840254 * m * m))
                    try:
                        px0 = np.array([float(market["prices"][p]) for p in self.names])
                        expo = np.abs(self.W[:, b]) * px0[self.bcol[b]] / np.maximum(px0, 1e-9)
                        self.ev_masks.append((int(e["first_interval"]), int(e["last_interval"]), expo >= self.ev_expo))
                    except Exception:
                        pass
                except Exception:
                    continue
        self._update_caps(market)
        self.ready = True

    def _update_caps(self, market):
        r = intervals_left(market)
        if r is None:
            r = max(0, 400 - (self.iid or 1))
        gf = 1.0 + (self.cap_mult - 1.0) * (float(r) / max(1.0, float(self.tau))) if r <= self.tau else self.cap_mult
        self.cap_long = self.soft_frac * np.minimum(self.int_long, self.hard_long * gf)
        self.cap_short = self.soft_frac * np.minimum(self.int_short, self.hard_short * gf)
        self.g_cap = self.soft_frac * np.minimum(self.g_int_limit, self.g_hard * gf)
        if self.pen_cap_frac < 1.0:
            hp = self.pen > self.pen_hi
            self.cap_long = np.where(hp, self.cap_long * self.pen_cap_frac, self.cap_long)
            self.cap_short = np.where(hp, self.cap_short * self.pen_cap_frac, self.cap_short)
        if self.ev_cap_frac < 1.0 and self.ev_masks:
            iv = self.iid or 0
            for F, L, mk in self.ev_masks:
                if F - 1 <= iv <= L:      # jump direction is a coin flip: hold less of it (variance cut, ~0 EV cost)
                    self.cap_long = np.where(mk, self.cap_long * self.ev_cap_frac, self.cap_long)
                    self.cap_short = np.where(mk, self.cap_short * self.ev_cap_frac, self.cap_short)
        self.r_left = r

    def _halted(self, portfolio):
        if breach_count is None:
            return False
        try:
            return int(breach_count(portfolio)) >= self.stop_breaches
        except Exception:
            return False

    def _vec_pos(self, portfolio):
        pos = np.zeros(len(self.names))
        for p, v in portfolio.get("positions", {}).items():
            i = self.ix.get(p)
            if i is not None:
                pos[i] = float(v)
        return pos

    # ------------------------------------------------------------------ per-tick state
    def _tick(self, market):
        if not self.ready:
            self._setup(market)
        iid = market.get("interval_id")
        pv = int(market.get("price_version", 0) or 0)
        key = (iid, pv)
        if self._tk_key == key:
            return
        px = np.array([market["prices"][p] for p in self.names], float)
        try:
            fair, imp = self.est.estimate(px, self.bcol)
        except Exception:
            self.stats["errors"] += 1
            fair = np.where(self.is_base, px, self.W @ px[self.bcol])
            imp = np.zeros_like(px)
        self.px, self.fair, self.imp, self.pv = px, fair, imp, pv
        lb = np.log(np.maximum(fair[self.bcol], 1e-9))
        if self.prev_lb is not None:
            self.s2sum += (lb - self.prev_lb) ** 2
            self.s2n += 1
        self.prev_lb = lb
        if iid != self.iid:
            for oid, (i, s) in self.cur_open.items():
                self.unres[oid] = (i, s, self.iid)
            self.cur_open = {}
            keep = (iid or 0) - 3
            self.unres = {k: v for k, v in self.unres.items() if (v[2] or 0) >= keep}
            self.orec = {k: v for k, v in self.orec.items() if v["iid"] >= keep}
            self.iid = iid
            self.iv_pv0[iid] = pv
            self.fair0 = fair.copy()
            self.wins *= self.forget
            self.trials *= self.forget
            if len(self.iv_pv0) > 12:
                for k in sorted(self.iv_pv0)[:-8]:
                    self.iv_pv0.pop(k, None)
        self._tk_key = key

    def _sig2_win(self):
        s0 = 33.2e-4
        n0 = 300.0
        s2 = (n0 * s0 * s0 + self.s2sum) / (n0 + self.s2n)
        return s2 * WIN_TICKS

    # ------------------------------------------------------------------ customers
    def _cust_idx(self, c):
        k = self.cx.get(c)
        if k is None:
            if c in CUST_PRIOR:
                m0, n0 = CUST_PRIOR[c], self.prior_n
            elif c in INFORMED:
                m0, n0 = self.prior_x_inf, self.prior_n
            elif c in WRONG_WAY:
                m0, n0 = self.prior_x_wrong, self.prior_n
            elif c in NOISE_IDS:
                m0, n0 = 0.5, self.prior_n
            else:
                m0, n0 = 0.5, 40.0
            k = len(self.c_m0)
            self.cx[c] = k
            self.c_m0.append(m0); self.c_n0.append(n0); self.c_hit.append(0.0); self.c_tr.append(0.0)
            self.c_x.append(m0)
        return k

    def _role(self, k):
        x = self.c_x[k]
        return 0 if x >= 0.52 else (1 if x <= 0.48 else 2)

    def _ingest(self, orders):
        newA, newj, newsc, newc, newpv, newiv, newlf = [], [], [], [], [], [], []
        Pb = self.fair0[self.bcol]
        pv0 = self.iv_pv0.get(self.iid, self.pv)
        for o in orders:
            oid = o["order_id"]
            if oid in self.orec:
                continue
            i = self.ix.get(o["product_id"])
            if i is None:
                continue
            sc = 1.0 if o["side"] == "BUY" else -1.0
            ck = self._cust_idx(o["customer_id"])
            q = float(o["quantity"])
            lb = 0 if q <= 2 else (1 if q <= 4 else 2)
            bucket = (self._role(ck) * 3 + lb) * 3 + int(self.kt[i])
            self.orec[oid] = {"i": i, "sc": sc, "q": q, "ref": float(self.fair[i]), "mu": None, "iid": self.iid or 0,
                              "bucket": bucket, "ck": ck}
            self.stats["rfq"] += 1
            a = np.zeros(50)
            if self.is_base[i]:
                a[self.base_of[i]] = 1.0
            else:
                a = self.W[i] * Pb / max(1e-9, float(self.fair0[i]))
            newA.append(a); newj.append(i); newsc.append(sc); newc.append(ck)
            newpv.append(pv0); newiv.append(self.iid or 0); newlf.append(math.log(max(1e-9, float(self.fair0[i]))))
        if newA:
            self.r_A = np.vstack([self.r_A, np.array(newA)])
            self.r_j = np.concatenate([self.r_j, np.array(newj, int)])
            self.r_sc = np.concatenate([self.r_sc, np.array(newsc)])
            self.r_c = np.concatenate([self.r_c, np.array(newc, int)])
            self.r_pv0 = np.concatenate([self.r_pv0, np.array(newpv, int)])
            self.r_iv0 = np.concatenate([self.r_iv0, np.array(newiv, int)])
            self.r_lf0 = np.concatenate([self.r_lf0, np.array(newlf)])
            self._dr_key = None

    def _finish_old(self):
        """RFQs whose 5-interval window is over: score the hit, update the customer posteriors, drop them."""
        if len(self.r_j) == 0:
            return
        age = self.pv - self.r_pv0
        done = age >= WIN_TICKS
        if not done.any():
            return
        lnf = np.log(np.maximum(self.fair, 1e-9))
        M = lnf[self.r_j[done]] - self.r_lf0[done]
        sc = self.r_sc[done]
        cs = self.r_c[done]
        for m, s, c in zip(M, sc, cs):
            if m != 0.0:
                self.c_tr[c] += 1.0
                if (m > 0) == (s > 0):
                    self.c_hit[c] += 1.0
        self.stats["hits_done"] += int(done.sum())
        for k in range(len(self.c_m0)):
            self.c_x[k] = (self.c_n0[k] * self.c_m0[k] + self.c_hit[k]) / (self.c_n0[k] + self.c_tr[k])
        keep = ~done
        self.r_A, self.r_j, self.r_sc, self.r_c = self.r_A[keep], self.r_j[keep], self.r_sc[keep], self.r_c[keep]
        self.r_pv0, self.r_iv0, self.r_lf0 = self.r_pv0[keep], self.r_iv0[keep], self.r_lf0[keep]
        self._dr_key = None

    def _kg(self):
        """Session customer-strength gate. kappa_hat = pooled least squares of (hits - n/2) on (prior mean - 1/2) over all customers,
        shrunk to 1 by kap_prior pseudo-RFQs per customer; the drift is scaled by its lower confidence bound (0 below kap_min)."""
        if not self.kap_on:
            return 1.0
        n = len(self.c_m0)
        tot = sum(self.c_tr)
        if self._kg_n == tot and n == getattr(self, '_kg_k', -1):
            return self._kg_val
        num = den = d2 = 0.0
        for k in range(n):
            d = self.c_m0[k] - 0.5
            d2 += d * d
            num += (self.c_hit[k] - 0.5 * self.c_tr[k]) * d
            den += self.c_tr[k] * d * d
        d2 = max(d2, 0.0156)
        w0 = self.kap_prior * d2
        kh = (num + w0) / (den + w0)
        se = 0.5 / math.sqrt(max(den + w0, 1e-9))
        kg = kh - self.kap_z * se
        v = 0.0 if kg < self.kap_min else min(kh, kg, self.kap_max)
        self._kg_val, self._kg_n, self._kg_k = v, tot, n
        return v

    def _drift(self):
        """Base drift vector D (expected log move of each independent over the remaining windows) and product drift."""
        if self._dr_key == self._tk_key and self._dr is not None:
            return self._dr
        self._finish_old()
        D = np.zeros(self.nbase)
        n = len(self.r_j)
        if n:
            X = 0.5 + self._kg() * (np.array(self.c_x)[self.r_c] - 0.5)
            use = np.abs(2.0 * X - 1.0) > 0.02
            if use.any():
                A = self.r_A[use]; j = self.r_j[use]; sc = self.r_sc[use]; x = X[use]
                iv0 = self.r_iv0[use]
                f = np.clip((self.pv - self.r_pv0[use]) / float(WIN_TICKS), 0.0, 0.999)
                V = self._sig2_win()[None, :] * (1.0 - f)[:, None]
                cur = float(self.iid or 0)
                for (b, F, L, e2) in self.ev:
                    hi = np.minimum(float(L), iv0 + 4.0)
                    lo = max(float(F), cur + 1.0)
                    cnt = np.clip(hi - lo + 1.0, 0.0, None) / float(max(1, L - F + 1))
                    V[:, b] += cnt * e2
                AV = A * V
                var = np.maximum((A * AV).sum(axis=1), 1e-12)
                s = np.sqrt(var)
                lnf = np.log(np.maximum(self.fair, 1e-9))
                z = (lnf[j] - self.r_lf0[use]) / s
                z = np.clip(z, -8.0, 8.0)
                Ph = np.clip(_Phi(z), 1e-12, 1.0 - 1e-12)
                ph = np.exp(-0.5 * z * z) / _SQ2PI
                xs = np.where(sc > 0, x, 1.0 - x)
                Pp = xs * Ph / (xs * Ph + (1.0 - xs) * (1.0 - Ph))
                E = Pp * (s * ph / Ph) + (1.0 - Pp) * (-s * ph / (1.0 - Ph))
                D = ((E / var)[:, None] * AV).sum(axis=0) * self.shrink
        Pb = self.fair[self.bcol]
        A_all = self.W * Pb[None, :] / np.maximum(self.fair[:, None], 1e-9)
        A_all[self.bcol, :] = np.eye(self.nbase)
        pd = A_all @ D
        self._dr = (D, pd)
        self._dr_key = self._tk_key
        return self._dr

    # ------------------------------------------------------------------ win curves
    def _refresh_curves(self):
        for b in list(self.dirty):
            pw = self.prior_w
            if self.pcurve_mle_stab:
                # Ke & Lin (2017)-style low-sample stabilization -- extra shrinkage exactly
                # when a bucket has few trials, tapering back to the unmodified prior_w as trials accumulate
                # (identical to the unmodified prior once a bucket is well-sampled).
                tot = float(self.trials[b].sum())
                pw = self.prior_w * (1.0 + self.mle_stab_k / (1.0 + tot / self.mle_stab_n0))
            a0 = pw * self.p0
            p = (self.wins[b] + a0) / (self.trials[b] + pw)
            self.pcurve[b] = np.clip(_pava_dec(p, self.trials[b] + pw), 0.0, 0.995)
        self.dirty.clear()

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            self.unres.pop(oid, None)
            rec = self.orec.get(oid)
            if rec is None:
                return
            traded = bool(result.get("traded"))
            w = None
            for key in ("price", "winning_price", "winner_price", "clearing_price", "fill_price"):
                if result.get(key) is not None:
                    w = float(result[key])
                    break
            b, sc, ref = rec["bucket"], rec["sc"], rec["ref"]
            mu = self.mu
            if traded:
                self.stats["won"] += 1
                mw = rec["mu"] if rec["mu"] is not None else (sc * (w / ref - 1.0) * 1e4 if w else None)
                if mw is not None:
                    m = mu <= mw + 1e-9
                    self.wins[b][m] += 1.0
                    self.trials[b][m] += 1.0
            elif w is not None and result.get("winner") is not None and ref > 0:
                self.stats["lost"] += 1
                mw = sc * (w / ref - 1.0) * 1e4
                win = mu < mw - 0.25
                self.wins[b][win] += 1.0
                self.trials[b] += 1.0
            else:
                self.stats["expired"] += 1
                if rec["mu"] is not None:
                    self.trials[b][mu >= rec["mu"] - 1e-9] += 1.0
            self.dirty.add(b)
        except Exception:
            self.stats["errors"] += 1

    # ------------------------------------------------------------------ quoting
    def _msg_ok(self):
        """True if one more message fits in the current 1 s window (and counts it)."""
        if self.msg_cap <= 0:
            return True
        now = _t.monotonic()
        if now - self._mw0 >= 1.0:
            self._mw0, self._mwn = now, 0
        if self._mwn >= self.msg_cap:
            self.stats["msg_guard"] += 1
            return False
        self._mwn += 1
        return True

    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            t0 = _t.perf_counter()
            self._tick(market)
            if self._halted(portfolio):
                self.cur_open = {}
                return out
            self._update_caps(market)
            self._ingest(orders)
            self._refresh_curves()
            D, pd = self._drift()
            fair = self.fair
            pos = self._vec_pos(portfolio)
            pend_up, pend_dn = np.zeros_like(pos), np.zeros_like(pos)
            for _, (i, s, _) in self.unres.items():
                if s > 0:
                    pend_up[i] += s
                else:
                    pend_dn[i] += s
            up, dn = pos + pend_up, pos + pend_dn
            ghi = self.Gp @ up + self.Gn @ dn
            glo = self.Gp @ dn + self.Gn @ up

            oo = []
            for o in orders:
                rec = self.orec.get(o["order_id"])
                if rec is None:
                    continue
                rec["ref"] = float(fair[rec["i"]])
                oo.append((o["order_id"], rec))
            if not oo:
                return out
            ii = np.array([r["i"] for _, r in oo], int)
            sc = np.array([r["sc"] for _, r in oo])
            q = np.array([r["q"] for _, r in oo])
            bk = np.array([r["bucket"] for _, r in oo], int)
            s_pos = -q * sc                                    # the bot's position change if filled
            g_bps = -sc * pd[ii] * 1e4                         # expected markout of that change, bps
            cap = np.where(s_pos > 0, self.cap_long[ii], self.cap_short[ii])
            u = np.minimum(np.abs(pos[ii]) / np.maximum(cap, 1e-9), 1.5)
            incr = (np.sign(pos[ii]) * s_pos) >= 0
            uu = u if self.inv_lin else u * u
            c_inv = np.where(incr, self.inv_bps * uu, -0.5 * self.inv_bps * uu)
            reserve = -g_bps + c_inv + self.min_margin
            if self.ev_widen_bps > 0.0 and self.ev_masks:
                ivn = self.iid or 0
                for F, L, mk in self.ev_masks:
                    if F - 1 <= ivn <= L:
                        reserve = reserve + self.ev_widen_bps * mk[ii]
            vb = self.vb
            pnl_now = None
            need_pnl = (self.vb_neg is not None or self.vb_pos is not None or self.vb_safe_mult != 1.0 or
                        self.vb_informed_ramp or self.hitratio_adapt or self.expert_mix)
            if need_pnl:
                try:
                    pnl_now = float(portfolio.get("pnl", 0.0) or 0.0)
                except Exception:
                    pnl_now = 0.0
                if self.vb_neg is not None and pnl_now < 0.0:
                    vb = self.vb_neg
                elif self.vb_pos is not None and pnl_now > self.vb_pos_pnl:
                    vb = self.vb_pos
            Pm = self.pcurve[bk]
            base = self.mu[None, :] - reserve[:, None]
            role = bk // 9
            lb_arr = (bk % 9) // 3
            size_mult = self.vb_size_mult[lb_arr]   # no-op array (1,1,1) by default
            if self.expert_mix:
                # partial-information (bandit-style) adaptation of Hedge mixing (not literal full-information Hedge).
                # Update once per interval boundary
                # using the realized PnL delta since the last boundary as the active expert's reward, then
                # re-sample the active expert from the (renormalized) weight distribution every interval --
                # continued soft exploration, not a hard commit, so it can't freeze onto one flat config either.
                if self.iid != self._expert_last_iid:
                    if self._expert_last_pnl is not None:
                        reward = pnl_now - self._expert_last_pnl
                        nr = float(np.clip(reward / self.expert_reward_scale, -1.0, 1.0))
                        self.expert_weights[self.expert_active] *= math.exp(self.expert_eta * nr)
                        self.expert_weights /= max(float(self.expert_weights.sum()), 1e-12)
                    self._expert_last_pnl = pnl_now
                    self._expert_last_iid = self.iid
                    self.expert_active = int(self.expert_rng.choice(self.expert_n, p=self.expert_weights))
                inf_mult_eff, safe_mult_eff = self.expert_configs[self.expert_active]
                vb_row = np.where(role == 0, vb * inf_mult_eff, vb * safe_mult_eff) * size_mult
                sur = (base + vb_row[:, None]) * Pm
            elif self.hitratio_adapt:
                # quality-adjusted hit-ratio targeting (Niang 2026) -- continuous version of the
                # role split via the existing c_x informedness posterior, plus a single dual variable hr_xi
                # adjusted once per interval boundary by proportional control toward hr_target. The realized
                # hit ratio here mixes this interval's new quotes with wins resolved this interval (which were
                # quoted up to WIN_TICKS earlier) -- a cheap proxy from existing instrumentation, not a precise
                # same-cohort hit rate.
                if self.iid != self._hr_last_iid:
                    won_now, quoted_now = self.stats["won"], self.stats["quoted"]
                    if self._hr_last_iid is not None:
                        dw, dq = won_now - self._hr_prev_won, quoted_now - self._hr_prev_quoted
                        if dq > 0:
                            hr = dw / dq
                            self.hr_xi = float(np.clip(self.hr_xi + self.hr_lr * (self.hr_target - hr),
                                                        self.hr_lo, self.hr_hi))
                    self._hr_prev_won, self._hr_prev_quoted = won_now, quoted_now
                    self._hr_last_iid = self.iid
                cks = np.array([r["ck"] for _, r in oo], int)
                xarr = np.array(self.c_x)[cks] if len(self.c_x) else np.full(len(cks), 0.5)
                chi_res = np.abs(2.0 * xarr - 1.0)
                w_i = np.exp(-self.hr_gamma * chi_res)
                vb_row = vb * self.hr_xi * w_i * size_mult
                sur = (base + vb_row[:, None]) * Pm
            elif self.vb_informed_mult != 1.0 or self.vb_safe_mult != 1.0:
                if self.vb_safe_mult != 1.0:
                    # ramp the non-informed bonus multiplier from 1.0 (no push) up to vb_safe_mult (full push)
                    # as a function of PnL already banked THIS session -- only spend margin we've actually
                    # earned, rather than a flat push regardless of how thin the lead over rivals might be.
                    span = max(self.vb_safe_ramp_pnl - self.vb_safe_floor_pnl, 1e-9)
                    frac = min(1.0, max(0.0, (pnl_now - self.vb_safe_floor_pnl) / span))
                    safe_mult_eff = 1.0 + (self.vb_safe_mult - 1.0) * frac
                else:
                    safe_mult_eff = 1.0
                if self.vb_informed_ramp:
                    # a flat vb_informed_mult was found session-dependent and unsafe (0.7 best on one real
                    # session, 1.0 a clear points loss there; 1.0 the best on another, monotonically). Same
                    # fix as vb_safe_mult: ramp from a conservative floor toward the ceiling as PnL already
                    # banked this session grows, instead of assuming either regime up front.
                    ispan = max(self.vb_informed_ramp_pnl - self.vb_informed_floor_pnl, 1e-9)
                    ifrac = min(1.0, max(0.0, (pnl_now - self.vb_informed_floor_pnl) / ispan))
                    inf_mult_eff = self.vb_informed_lo + (self.vb_informed_mult - self.vb_informed_lo) * ifrac
                else:
                    inf_mult_eff = self.vb_informed_mult
                vb_row = np.where(role == 0, vb * inf_mult_eff, vb * safe_mult_eff) * size_mult
                sur = (base + vb_row[:, None]) * Pm
            else:
                sur = (base + vb * size_mult[:, None]) * Pm
            if self.mu_floor is not None:
                _fl = self.mu[None, :] < self.mu_floor
                self.stats["mu_floored"] += int((np.argmax(sur, axis=1) < int(_fl[0].sum())).sum())
                sur = np.where(_fl, -1e18, sur)
            bi = np.argmax(sur, axis=1)
            mu_star = self.mu[bi]
            val = sur[np.arange(len(bi)), bi]
            cands = []
            for k, (oid, rec) in enumerate(oo):
                if val[k] <= 0.0:
                    self.stats["skipped_nosurplus"] += 1
                    continue
                cands.append((float(val[k] * q[k] * rec["ref"]), oid, rec, float(mu_star[k]), float(s_pos[k])))
            cands.sort(key=lambda c: -c[0])
            acc_up, acc_dn = np.zeros_like(pos), np.zeros_like(pos)
            ghi_w, glo_w = ghi.copy(), glo.copy()
            self.cur_open = {}
            for _, oid, rec, mu, s in cands:
                if _t.perf_counter() - t0 > self.quote_budget_s:   # speed guard: best-value quotes already placed
                    self.stats["time_cut"] = self.stats.get("time_cut", 0) + 1
                    break
                i = rec["i"]
                ok = True
                if s > 0:
                    if up[i] + acc_up[i] + s > self.cap_long[i]:
                        ok = False
                elif dn[i] + acc_dn[i] + s < -self.cap_short[i]:
                    ok = False
                gd = []
                if ok:
                    for kk, w in self.prod_groups[i]:
                        d_hi = w * s if (w > 0) == (s > 0) else 0.0
                        d_lo = w * s if (w > 0) != (s > 0) else 0.0
                        if (d_hi > 0 and ghi_w[kk] + d_hi > self.g_cap[kk]) or (d_lo < 0 and glo_w[kk] + d_lo < -self.g_cap[kk]):
                            ok = False
                            break
                        gd.append((kk, d_hi, d_lo))
                if not ok:
                    self.stats["guard_declined"] += 1
                    continue
                if s > 0:
                    acc_up[i] += s
                else:
                    acc_dn[i] += s
                for kk, d_hi, d_lo in gd:
                    ghi_w[kk] += d_hi
                    glo_w[kk] += d_lo
                sgn = rec["sc"]
                price = rec["ref"] * (1.0 + sgn * mu / 1e4)
                price = _fast_round_quote(price, self.tick[i], "BUY" if sgn > 0 else "SELL")
                if price > 0:
                    out[oid] = float(price)
                    rec["mu"] = sgn * (price / rec["ref"] - 1.0) * 1e4
                    self.cur_open[oid] = (i, s)
                    self.stats["quoted"] += 1
            self.stats["max_quote_ms"] = max(self.stats["max_quote_ms"], (_t.perf_counter() - t0) * 1000.0)
            if self.cur_open and not self._msg_ok():
                self.cur_open = {}
                return {o["order_id"]: None for o in orders}
        except Exception:
            self.stats["errors"] += 1
            return {o["order_id"]: None for o in orders}
        return out

    # ------------------------------------------------------------------ exchange: unwinds + overlay
    def _tick_in_iv(self, market):
        return max(0, self.pv - self.iv_pv0.get(self.iid, self.pv))

    def hedge(self, market, portfolio):
        try:
            t0 = _t.perf_counter()
            self._tick(market)
            if self.last_hedge_pv == self.pv:
                return []
            self.last_hedge_pv = self.pv
            if self._halted(portfolio):
                return []
            self._update_caps(market)
            self.tick_g += 1
            pos = self._vec_pos(portfolio)
            closing = bool(market.get("closing"))
            trades = []
            if closing:
                if self.closing_done:
                    return []
                self.closing_done = True
                trades = self._unwind(pos, 1.0, hard=True)
                trades = trades[:200]
                if self.stale_resubmit and trades:
                    self._pending_trades, self._pending_resubmits = trades, 0
                return trades
            # emergency: beyond an interval limit
            for i in range(len(self.names)):
                if not self.tradable[i]:
                    continue
                p = pos[i]
                tgt = None
                if p > self.int_long[i]:
                    tgt = self.cap_long[i]
                elif p < -self.int_short[i]:
                    tgt = -self.cap_short[i]
                if tgt is not None:
                    qty = round_lot(abs(p - tgt), self.lot[i])
                    if qty > 0:
                        trades.append((self.names[i], "SELL" if p > tgt else "BUY", float(qty)))
                        pos[i] = tgt
            # event pre-flatten: trim existing inventory to the event-shrunk cap too, not just block new quotes.
            # The jump direction is a coin flip, so shedding it ahead of an announced window is ~0 EV cost.
            if self.ev_flatten and self.ev_masks:
                ivn = self.iid or 0
                active = None
                for F, L, mk in self.ev_masks:
                    if F - 1 <= ivn <= L:
                        active = mk if active is None else (active | mk)
                if active is not None:
                    for i in np.nonzero(active)[0]:
                        if not self.tradable[i]:
                            continue
                        p = pos[i]
                        tgt = None
                        if p > self.cap_long[i]:
                            tgt = self.cap_long[i]
                        elif p < -self.cap_short[i]:
                            tgt = -self.cap_short[i]
                        if tgt is not None:
                            qty = round_lot(abs(p - tgt), self.lot[i])
                            if qty > 0:
                                trades.append((self.names[i], "SELL" if p > tgt else "BUY", float(qty)))
                                pos[i] = tgt
            r = self.r_left
            if r is not None and r <= self.tau:
                tk = self._tick_in_iv(market)
                frac = 1.0 / max(1.0, float(r))
                fav_any = tk >= 8 or tk == 1
                if fav_any:
                    trades += self._unwind(pos, frac, hard=False)
            if self.ovl_on and r is not None and r > self.ovl_stop_iv and self.ovl_fast_pv != self.pv:
                _nb = 0
                try:
                    _nb = int(breach_count(portfolio)) if breach_count is not None else 0
                except Exception:
                    _nb = 0
                _fr0 = self.ovl_cap_frac
                if _nb >= self.brake_off:                       # breach brake: no new exchange risk
                    _skip = True
                else:
                    _skip = False
                    if _nb >= self.brake_on:
                        self.ovl_cap_frac = min(_fr0, self.brake_frac)
                if _skip:
                    pass
                elif self.ovl_wc:
                    _up, _dn = pos.copy(), pos.copy()
                    for _, (_i, _s, _) in self.unres.items():
                        if _s > 0:
                            _up[_i] += _s
                        else:
                            _dn[_i] += _s
                    for _oid, (_i, _s) in self.cur_open.items():       # quotes of the current interval not yet resolved
                        if _oid in self.unres:
                            continue
                        if _s > 0:
                            _up[_i] += _s
                        else:
                            _dn[_i] += _s
                    trades += self._overlay(pos, wc=(_up, _dn), limit_tol_bps=self.ovl_limit_bps)
                else:
                    trades += self._overlay(pos, limit_tol_bps=self.ovl_limit_bps)
                self.ovl_cap_frac = _fr0
            if self.arb_dup or self.arb_ratio:
                trades += self._struct_arb(pos)
            self.stats["max_hedge_ms"] = max(self.stats["max_hedge_ms"], (_t.perf_counter() - t0) * 1000.0)
            trades = trades[:200]
            if trades and not self._msg_ok():
                return []
            if self.stale_resubmit and trades:
                self._pending_trades, self._pending_resubmits = trades, 0
            return trades
        except Exception:
            self.stats["errors"] += 1
            return []

    def _struct_arb(self, pos):
        """Exact-duplicate / exact-ratio structural arbitrage.
        Every group in ARB_GROUPS is a set of products whose SETTLEMENT values are exact scalar multiples
        of one another by construction (verified via Fraction-exact linear algebra on RULES, not assumed).
        Their LIVE SCREEN prices can still diverge (independent impact/liquidity per product), which is the
        tradeable mispricing: for the cheapest- and richest-implied member of a group this tick (by
        px[member]/coef, the common "settlement-equivalent" scale), buy the cheap one and sell the rich one
        in a ratio that keeps the PAIR's settlement-equivalent notional exactly flat (zero net exposure to
        the group's own common factor -- the position's PnL is realized by convergence, not by taking a
        directional bet on the underlying). Deliberately conservative: one pair per group per tick, capped
        by remaining per-product capacity on both legs, a per-group cooldown so a persistent gap doesn't
        refire every tick, and no attempt to time an early exit before settlement -- unwinding/entry size is
        the only lever here, matching this project's standing discipline of shipping the simplest version
        first and letting a real backtest reveal whether refinement is actually needed.

        **Budgets are in clock time (intervals), not hedge() calls.** Two earlier versions crashed the real
        simulator (`action rate exceeded (501 messages in a 1 s window)`): every exchange trade -- the bot's
        own included -- mints a new impact price_version (engine.py new_version(clock_move=False)) and
        broadcasts prices, re-triggering quote()+hedge(); a cooldown counted in hedge() calls therefore
        expires after a handful of the bot's OWN impact versions and the arb re-fires on its own impact, a loop
        that fits inside one simulated second. `arb_max_per_iv` pairs per interval in total and
        `arb_cool_iv` intervals per group bound it regardless of how often hedge() is re-entered."""
        iv = self.iid or 0
        if self._arb_iv != iv:
            self._arb_iv, self._arb_iv_n = iv, 0
        budget = self.arb_max_per_iv - self._arb_iv_n
        if budget <= 0:
            return []
        candidates = []
        for gi, g in enumerate(ARB_GROUPS):
            if g["is_dup"] and not (self.arb_dup or self.arb_ratio):
                continue
            if not g["is_dup"] and not self.arb_ratio:
                continue
            if iv - self._arb_cool.get(gi, -10 ** 9) < self.arb_cool_iv:
                continue
            # Strategy A alone trades only the exact-duplicate members (e.g. K075/K176), never the rest of
            # the family (K049/K255); Strategy B trades every member at its exact ratio.
            pool = g["members"] if self.arb_ratio else g["dup_members"]
            members = [(pid, coef) for pid, coef in pool
                       if pid in self.ix and self.tradable[self.ix[pid]]]
            if len(members) < 2:
                continue
            idx = np.array([self.ix[pid] for pid, _ in members])
            coefs = np.array([float(c) for _, c in members])
            norm = self.px[idx] / coefs           # implied common-factor value per member, this tick's screen
            lo, hi = int(np.argmin(norm)), int(np.argmax(norm))
            if lo == hi or norm[lo] <= 0:
                continue
            gap_bps = (norm[hi] - norm[lo]) / norm[lo] * 1e4
            if gap_bps < self.arb_min_edge_bps:
                continue
            candidates.append((gap_bps, gi, idx[lo], idx[hi], coefs[lo] / coefs[hi]))

        trades = []
        candidates.sort(key=lambda c: -c[0])     # largest mispricing first
        for gap_bps, gi, i_lo, i_hi, ratio in candidates[:budget]:
            room_lo = self.cap_long[i_lo] - pos[i_lo]            # buying the cheap-implied leg
            room_hi = self.cap_short[i_hi] + pos[i_hi]           # selling the rich-implied leg
            if room_lo <= 0 or room_hi <= 0:
                continue
            scale = min(1.0, room_lo / self.arb_base_qty, room_hi / (self.arb_base_qty * ratio))
            if scale <= 0:
                continue
            qty_lo = round_lot(self.arb_base_qty * scale, self.lot[i_lo])
            qty_hi = round_lot(self.arb_base_qty * scale * ratio, self.lot[i_hi])
            if qty_lo <= 0 or qty_hi <= 0:
                continue
            trades.append((self.names[i_lo], "BUY", float(qty_lo)))
            trades.append((self.names[i_hi], "SELL", float(qty_hi)))
            pos[i_lo] += qty_lo
            pos[i_hi] -= qty_hi
            self._arb_cool[gi] = iv
            self._arb_iv_n += 1
        return trades

    def _unwind(self, pos, frac, hard):
        """Bring products and groups back inside the SESSION limits (all at once at the close, sliced before)."""
        trades = []
        pos = pos.copy()
        for i in range(len(self.names)):
            if not self.tradable[i]:
                continue
            p = pos[i]
            tgt = None
            if p > self.hard_long[i]:
                tgt = self.hard_long[i]
            elif p < -self.hard_short[i]:
                tgt = -self.hard_short[i]
            if tgt is None:
                continue
            ex = abs(p - tgt)
            qty = round_lot(ex if hard else math.ceil(ex * frac), self.lot[i])
            if qty > 0:
                side = "SELL" if p > tgt else "BUY"
                trades.append((self.names[i], side, float(qty)))
                pos[i] += -qty if side == "SELL" else qty
        gpos = self.G @ pos
        for k in range(len(self.g_hard)):
            lim = self.g_hard[k]
            if abs(gpos[k]) <= lim:
                continue
            ex = (abs(gpos[k]) - lim) * (1.0 if hard else frac)
            sign = 1.0 if gpos[k] > 0 else -1.0
            mem = [(abs(self.G[k, i]), i) for i in range(len(self.names))
                   if self.G[k, i] * sign > 0 and self.tradable[i] and pos[i] * sign > 0]
            mem.sort(reverse=True)
            for w, i in mem:
                qty = round_lot(min(math.ceil(ex / w), abs(pos[i])), self.lot[i])
                if qty > 0:
                    trades.append((self.names[i], "SELL" if sign > 0 else "BUY", float(qty)))
                    pos[i] -= sign * qty
                    ex -= qty * w
                    if ex <= 0:
                        break
        self.stats["unw_trades"] += len(trades)
        return trades

    def on_market(self, market, portfolio, exchange=None):
        """FAST PATH: the exchange is first come, first served, and on_market runs before quote(), the fills and up to
        300 on_customer_result round trips, so fading rivals' impact from here beats bots that trade from hedge().
        Sized against the worst case (every open/unresolved quote filled) with a limit price that never pays a push."""
        if not self.fast_ovl or not self.ovl_on:
            return None
        try:
            if market.get("closing"):
                return None
            self._tick(market)
            if self.ovl_fast_pv == self.pv or self._halted(portfolio):
                return None
            r = self.r_left
            if r is None or r <= self.ovl_stop_iv:
                return None
            self._update_caps(market)
            pos = self._vec_pos(portfolio)
            up, dn = pos.copy(), pos.copy()
            for _, (i, s, _) in self.unres.items():
                if s > 0:
                    up[i] += s
                else:
                    dn[i] += s
            for _, (i, s) in self.cur_open.items():
                if s > 0:
                    up[i] += s
                else:
                    dn[i] += s
            self.ovl_fast_pv = self.pv
            trades = self._overlay(pos, wc=(up, dn), limit_tol_bps=self.fast_tol_bps)
            if not trades:
                return None
            trades = trades[:200]
            if self.stale_resubmit:
                self._pending_trades, self._pending_resubmits = trades, 0
            return [self._mk_trades_action(trades)]      # one batched message (never one per product)
        except Exception:
            self.stats["errors"] += 1
            return None

    @staticmethod
    def _mk_trades_action(trades):
        """Raw (product_id, side, quantity[, limit_price]) tuples -> one wire-ready {"type":"trades",...} action."""
        items = []
        for t in trades:
            it = {"product_id": str(t[0]), "side": t[1], "quantity": float(t[2])}
            if len(t) > 3 and t[3] is not None:
                it["limit_price"] = float(t[3])
            items.append(it)
        return {"type": "trades", "trades": items}

    def on_ack(self, ack):
        """STALE_PRICE is a whole-action reject (engine.py check_price_version,
        called once per trade/trades action before any executions run) -- it never shows up inside ack["executions"]
        the way a per-item BAD_LOT/POSITION_LIMIT error would; it's ack["status"]=="rejected" with
        ack["code"]=="STALE_PRICE" at the top level. The runner re-stamps price_version from its own current market
        cache at send time (sim_r7.py Runner.send_action), so resubmitting is just re-returning the same trade
        content -- no snapshot round trip needed for this path."""
        if not self.stale_resubmit:
            return []
        try:
            if ack.get("status") == "rejected" and ack.get("code") == "STALE_PRICE":
                self.stats["stale_price_rejects"] += 1
                pending = self._pending_trades
                if pending and self._pending_resubmits < self.stale_resubmit_max:
                    self._pending_resubmits += 1
                    self.stats["stale_price_resubmits"] += 1
                    return [self._mk_trades_action(pending)]
                self._pending_trades, self._pending_resubmits = None, 0
            else:
                # accepted, or a different reject code (e.g. BAD_LOT/POSITION_LIMIT): this action is resolved,
                # whether or not it filled -- either way there is nothing to resubmit for it.
                self._pending_trades, self._pending_resubmits = None, 0
        except Exception:
            self.stats["errors"] += 1
        return []

    def _overlay(self, pos, wc=None, limit_tol_bps=None):
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink
        if self.ovl_fade:
            # FADE (v5's G = E - I): everyone's impact on the screen decays, so trade against it even with no customer
            # drift; it replaces the adverse-only premium below
            _x = self.imp * 1e4
            fade = self.ovl_fade * np.sign(_x) * np.clip(np.abs(_x) - self.fade_thr, 0.0, self.fade_cap)
            iv = self.iid or 0
            for jj, v in self.last_ovl_iv.items():      # the bot's own push is still on the screen there: do not fade it
                if iv - v < self.fade_quiet:
                    fade[jj] = 0.0
            f_bps = f_bps - fade
        if self.ovl_skew:
            # inventory-aware signal: the edge on a product is reduced by the share of its cap already held (both ways)
            _cap = np.maximum(np.minimum(self.cap_long, self.cap_short), 1.0)
            f_bps = f_bps - self.ovl_skew * np.asarray(pos, float) / _cap
        thr = self.ovl_buffer + 2.0
        order = np.argsort(-np.abs(f_bps))
        g_pos = self.G @ pos
        fr = self.ovl_cap_frac
        trades = []
        if wc is not None:
            up, dn = wc[0].copy(), wc[1].copy()
            g_hi = self.Gp @ up + self.Gn @ dn
            g_lo = self.Gp @ dn + self.Gn @ up
        t_ovl = _t.perf_counter()
        for j in order:
            if _t.perf_counter() - t_ovl > self.ovl_budget_s:     # speed guard
                break
            fj = float(f_bps[j])
            if abs(fj) < thr:
                break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            side = 1.0 if fj > 0 else -1.0
            prem = 0.0 if self.ovl_fade else float(np.clip(side * self.imp[j] * 1e4, -3.0, 20.0))
            if self.gap_on and not self.is_base[j]:
                gj = side * float(self.imp[j]) * 1e4          # > 0: trading INTO the gap
                if gj >= self.gap_block:
                    self.stats["gap_block"] += 1
                    continue
                if gj <= -self.gap_min:
                    prem -= min(self.gap_credit_cap, self.gap_credit * (-gj))
                    self.stats["gap_boost"] += 1
            k = max(100.0, float(self.liq[j]))
            net = abs(fj) - self.ovl_buffer - prem
            n = math.floor(k * (net / (1.0 + self.ovl_exit) - float(self.fee_bps[j])) / 1e4)
            n = min(n, self.ovl_nmax)
            if side > 0:
                n = min(n, math.floor(fr * self.cap_long[j] - (up[j] if wc is not None else pos[j])))
            else:
                n = min(n, math.floor(fr * self.cap_short[j] + (dn[j] if wc is not None else pos[j])))
            if n < self.ovl_min:
                continue
            ok = True
            for kk, w in self.prod_groups[j]:
                d = w * side * n
                if wc is not None:
                    if (d > 0 and g_hi[kk] + d > fr * self.g_cap[kk]) or (d < 0 and g_lo[kk] + d < -fr * self.g_cap[kk]):
                        ok = False
                        break
                    continue
                g1 = g_pos[kk] + d
                if abs(g1) > fr * self.g_cap[kk] and abs(g1) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok:
                continue
            qty = round_lot(float(n), self.lot[j])
            if qty <= 0:
                continue
            if limit_tol_bps is not None:
                avg = float(self.px[j]) * math.exp(side * (qty / float(self.lot[j]) + 1.0) / (2.0 * k))
                lim = avg * (1.0 + side * limit_tol_bps / 1e4)
                if self.lim_edge:
                    lim_e = float(self.fair[j]) * (1.0 + side * (abs(fj) - self.lim_keep) / 1e4)
                    lim_c = avg * (1.0 + side * self.lim_max / 1e4)
                    new = max(lim, min(lim_e, lim_c)) if side > 0 else min(lim, max(lim_e, lim_c))
                    if new != lim:
                        self.stats["lim_widened"] += 1
                    lim = new
                trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty), float(round(lim, 6))))
                if self.ovl_child and wc is not None:
                    # second child at the same limit: an order fills as a whole at its average, so it only fills while the
                    # price sits at the product's impact cap (no more walk); otherwise it is refused and costs nothing
                    if side > 0:
                        r2 = math.floor(fr * self.cap_long[j] - up[j] - qty)
                    else:
                        r2 = math.floor(fr * self.cap_short[j] + dn[j] - qty)
                    q2 = round_lot(float(min(qty, r2)), self.lot[j])
                    if q2 > 0:
                        for kk, w in self.prod_groups[j]:
                            d2 = w * side * (qty + q2)
                            if (d2 > 0 and g_hi[kk] + d2 > fr * self.g_cap[kk]) or (d2 < 0 and g_lo[kk] + d2 < -fr * self.g_cap[kk]):
                                q2 = 0
                                break
                    if q2 > 0:
                        trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(q2), float(round(lim, 6))))
                        qty = qty + q2
            else:
                trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty)))
            pos[j] += side * qty
            if wc is not None:
                if side > 0:
                    up[j] += qty
                else:
                    dn[j] -= qty
                for kk, w in self.prod_groups[j]:
                    if w * side > 0:
                        g_hi[kk] += w * side * qty
                    else:
                        g_lo[kk] += w * side * qty
            for kk, w in self.prod_groups[j]:
                g_pos[kk] += w * side * qty
            self.last_ovl[int(j)] = self.tick_g
            self.last_ovl_iv[int(j)] = self.iid or 0
            self.stats["ovl_trades"] += 1
            self.stats["ovl_lots"] += int(qty)
            if len(trades) >= self.ovl_max_trades:
                break
        if self.inv_decay:
            trades += self._inv_decay(pos, f_bps, thr, {t[0] for t in trades})
        return trades

    def _inv_decay(self, pos, f_bps, thr, busy):
        """small clips toward zero on positions the overlay signal does not support."""
        out = []
        cand = np.argsort(-np.abs(pos * self.fair))
        for j in cand:
            if len(out) >= self.inv_max:
                break
            j = int(j)
            p = float(pos[j])
            if abs(p) < self.lot[j] or not self.tradable[j] or self.names[j] in busy:
                continue
            side = -1.0 if p > 0 else 1.0                     # trade toward zero
            if float(f_bps[j]) * (-side) >= thr:               # signal still supports holding: keep it
                continue
            if self.tick_g - self.last_dec.get(j, -10 ** 9) < self.inv_every:
                continue
            k = max(100.0, float(self.liq[j]))
            qty = round_lot(min(float(self.inv_clip), abs(p)), self.lot[j])
            if qty <= 0:
                continue
            cost = (qty / float(self.lot[j]) + 1.0) / (2.0 * k) * 1e4 + float(self.fee_bps[j])
            if cost > self.inv_cost_bps:
                continue
            avg = float(self.px[j]) * math.exp(side * (qty / float(self.lot[j]) + 1.0) / (2.0 * k))
            lim = avg * (1.0 + side * self.ovl_limit_bps / 1e4)
            out.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty), float(round(lim, 6))))
            pos[j] += side * qty
            self.last_dec[j] = self.tick_g
            self.stats["dec_trades"] += 1
            self.stats["dec_lots"] += int(qty)
        return out


_JD = {'ovl_nmax': 40, 'inv_bps': 4.0, 'ovl_fade': 1.0, 'ovl_min': 2, 'fade_quiet': 1, 'ovl_cap_frac': 0.95, 'vol_bonus_bps': 5.0, 'vb_size_mult': (2.5, 1.0, 0.5)}
_JB = Dealer


class Dealer(_JB):
    def __init__(self, ovl_wc=True, brake_on=3, brake_off=5, brake_frac=0.7, fade_thr=6.0, ovl_skew=6.0, ovl_child=1, **kw):
        self.fade_thr = float(fade_thr)
        self.ovl_skew = float(ovl_skew)
        self.ovl_child = int(ovl_child)
        super().__init__(**{**_JD, **kw})
        self.ovl_wc = bool(ovl_wc)
        self.brake_on, self.brake_off, self.brake_frac = int(brake_on), int(brake_off), float(brake_frac)
