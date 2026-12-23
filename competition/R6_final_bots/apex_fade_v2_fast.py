"""APEX + FADE v2, fast build (same decisions as v2: gc.freeze, vectorised loops) (13 Nov): apex_fade plus flags taken from v5fast, all OFF by default (defaults = apex_fade):
  ridge        E3 ridge (1e-8 = apex_fade; 0.0 = the bug fix, plain solve, lstsq fallback)
  quote_ref    "e3" = quote around the E3 fair (apex_fade); "stream" = v5's fair: screen minus every dealer's impact read
               off the price stream (trade updates move only the traded products; clock ticks decay it). Keeps the
               formula gap that customers are matched against in the kit engine.
  recycle      free capacity for wrong-way flow: when a quote was refused by the product cap in the last rc_window
               intervals, the position is above rc_soft x cap, and the drift no longer pays for holding it, unwind one
               chunk (walk ~ rc_chunk_bp) into a screen that is not pushed against us (v5's soft-cap chunk unwind).
  skew_bp      v5 quote skew: a fill that moves us toward the overlay's target position is worth skew_bp per lot more
               (saves the exchange trade); skew_away scales the penalty for moving away (0 = discount only).
  own_guard_all  the fade ignores our own push after emergency / glide unwinds too, not only after overlay trades.
  diag         per-customer-group counters (RFQs, quoted, refused by capacity, won, edge $, 5-interval markout $),
               printed once at the close. Never submit with diag=1.

APEX + FADE (r6bots/RIVAL_apex_fade.py, 13 Nov): RIVAL_apex.py with ovl_fade (default 1): the overlay trades against
everyone's impact on the screen (f - fade x imp, imp clipped to fade_cap bp), like v5's G = E - I, skipped for fade_quiet intervals after our own overlay trade there; ovl_fade=0 = apex.

APEX (single best rival for Round 6, team-neutral name).

Built to beat the mainBot family on the two things that decide R6: who prices the customer flow better, and who
reads the same information more exactly.  Everything below is a design choice, not a tuned number.

1. Exact conditional drift (path aware).  A customer side agrees with the sign of the fair move over the 5-interval
   window with probability x.  Given the move already realised since the RFQ's interval start (R) and the Gaussian
   remainder (sd s), the expected remaining move is  P+*E+ + (1-P+)*E-  with closed forms (no fixed taper).  It is
   projected to the 50 independents with volatility-weighted covariances (not unit weights) and summed over every
   live RFQ.  Announced events add variance to the remainder, which captures the pre-event signal leak.
2. Online customer model.  Hit-rate posterior per customer (history prior, 300 pseudo-RFQs); roles can flip live.
3. Counterfactual win curve.  Every RFQ result (also RFQs we never quoted) carries the winning price, so ALL
   markup bins of its bucket are updated, not only the one we quoted.  Learns the field's quotes ~10x faster
   than a curve fed only by our own quotes.  Quote = argmax (markup - reserve + volume bonus) * P(win),
   reserve = -expected drift + inventory shadow + margin.
4. Capacity: worst-case guard over all quotes of the interval (product and group, interval-limit based), glide
   to session limits in the last tau intervals, sliced sign-aware unwinds, breach guard.
5. Exchange overlay: per product, lots sized by the marginal-cost rule  n* = k((|f|-prem-buf)/(1+e)-fee)/1e4
   (walk the book + fee, exit share e), cooled down, inside a fraction of capacity.
Only stdlib, numpy and rfq.sdk. Every callback is wrapped and never raises.
"""
import gc
import math
import re
import time as _t
from collections import deque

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

# RULES-BEGIN
SIG_E_BPS = [
    1.18, 0.85, 3.54, 1.49, 0.98, 1.28, 0.92, 2.02, 1.45, 3.57,
    1.36, 2.65, 2.12, 1.95, 2.01, 1.37, 1.35, 1.41, 1.35, 2.00,
    2.86, 1.48, 1.37, 1.05, 1.21, 1.31, 1.08, 1.59, 1.64, 2.66,
    1.60, 1.25, 1.57, 0.99, 1.88, 1.83, 1.04, 0.86, 1.07, 0.65,
    1.17, 1.52, 1.32, 1.04, 1.03, 0.96, 1.21, 3.56, 1.62, 3.60
]

class FairEstimator:
    """Robust cross-sectional estimate of the 50 base fairs from the 250 formula screens."""

    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=6,
                 ridge=1e-8):
        self.W = W
        self.fm = ~is_base
        self.Wf = W[self.fm]
        self.sig_e = np.asarray(sig_e_bps, float) * 1e-4
        self.tau_sd, self.guard, self.sig_f, self.c, self.iters = float(tau_sd), float(guard), sig_f, c, int(iters)
        self.ridge = float(ridge)
        self.last_frac = 0.0

    def _wls(self, Sf, w):
        sw = np.sqrt(w)
        A = (self.Wf / Sf[:, None]) * sw[:, None]
        ATA = A.T @ A
        if self.ridge > 0.0:
            np.fill_diagonal(ATA, ATA.diagonal() + self.ridge)
        try:
            return np.linalg.solve(ATA, A.T @ sw)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, sw, rcond=None)[0]

    def estimate(self, px, bcol):
        """px: all 300 screens. Returns (fair[300], impact[300]); impact = ln(screen/fair), + means screen too high."""
        Sb, Sf = px[bcol], px[self.fm]
        F = self._wls(Sf, np.ones(len(Sf)))
        for _ in range(self.iters):
            a = np.abs((Sf - self.Wf @ F) / Sf) / self.sig_f
            F = self._wls(Sf, np.where(a <= self.c, 1.0, self.c / np.maximum(a, 1e-12)))
        F = np.maximum(F, 1e-6)
        r = np.log(np.maximum(Sb, 1e-6) / F)
        Ih = np.sign(r) * np.maximum(np.abs(r) - self.tau_sd * self.sig_e, 0.0)
        F3 = Sb * np.exp(-Ih)
        denom = np.maximum(self.Wf @ F, 1e-6)
        self.last_frac = float((np.abs(np.log(np.maximum(Sf, 1e-6) / denom)) > 3 * self.sig_f).mean())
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
    "A001": "LAST_PRICE",
    "A002": "LAST_PRICE",
    "A003": "LAST_PRICE",
    "A004": "LAST_PRICE",
    "A005": "LAST_PRICE",
    "A006": "LAST_PRICE",
    "A007": "LAST_PRICE",
    "A008": "LAST_PRICE",
    "A009": "LAST_PRICE",
    "A010": "LAST_PRICE",
    "A011": "LAST_PRICE",
    "A012": "LAST_PRICE",
    "A013": "LAST_PRICE",
    "A014": "LAST_PRICE",
    "A015": "LAST_PRICE",
    "A016": "LAST_PRICE",
    "A017": "LAST_PRICE",
    "A018": "LAST_PRICE",
    "A019": "LAST_PRICE",
    "A020": "LAST_PRICE",
    "A021": "LAST_PRICE",
    "A022": "LAST_PRICE",
    "A023": "LAST_PRICE",
    "A024": "LAST_PRICE",
    "A025": "LAST_PRICE",
    "A026": "LAST_PRICE",
    "A027": "LAST_PRICE",
    "A028": "LAST_PRICE",
    "A029": "LAST_PRICE",
    "A030": "LAST_PRICE",
    "A031": "LAST_PRICE",
    "A032": "LAST_PRICE",
    "A033": "LAST_PRICE",
    "A034": "LAST_PRICE",
    "A035": "LAST_PRICE",
    "A036": "LAST_PRICE",
    "A037": "LAST_PRICE",
    "A038": "LAST_PRICE",
    "A039": "LAST_PRICE",
    "A040": "LAST_PRICE",
    "A041": "LAST_PRICE",
    "A042": "LAST_PRICE",
    "A043": "LAST_PRICE",
    "A044": "LAST_PRICE",
    "A045": "LAST_PRICE",
    "A046": "LAST_PRICE",
    "A047": "LAST_PRICE",
    "A048": "LAST_PRICE",
    "A049": "LAST_PRICE",
    "A050": "LAST_PRICE",
    "A051": "1.5*A047 + 0.25*A035",
    "A052": "1.5*A041 + 0.5*A028 + 2*A050 + 2*A049",
    "A053": "A049 + 0.25*A047 + 2*A051",
    "A054": "A051 + 2*A050 + 1.5*A019 + 2*A037 + 0.5*A023",
    "A055": "1.5*A043 + 0.25*A045 + 0.5*A054 + 0.25*A044",
    "A056": "3*A034",
    "A057": "0.5*A013 + 0.5*A055 + A038",
    "A058": "A036 + 2*A029 + 1.5*A027",
    "A059": "1.5*A049 + 0.25*A031",
    "A060": "2*A040 + 1.5*A036 + 1.5*A047 + 1.5*A012 + 2*A033",
    "A061": "A013 + 0.5*A025 + A041 + 2*A001 + 2*A036",
    "A062": "2*A059 + 1.5*A011 + 2*A044",
    "A063": "0.5*A014 + 0.5*A025 + 1.5*A021 + 1.5*A052",
    "A064": "1.5*A005",
    "A065": "3*A063",
    "A066": "0.5*A062 + 0.25*A019 + A011 + 1.5*A042 + 0.5*A053",
    "A067": "0.5*A011",
    "A068": "1.5*A048 + A039",
    "A069": "1.5*A004 + 0.5*A019 + 1.5*A067 + 0.5*A040",
    "A070": "0.25*A042 + 0.5*A012 + 0.25*A025 + 0.25*A060 + 1.5*A027",
    "A071": "2*A003 + 0.5*A041 + 1.5*A042 + 1.5*A054",
    "A072": "2*A017 + 0.25*A015",
    "A073": "A045 + 0.25*A018 + 0.25*A038 + 1.5*A015 + 0.5*A030",
    "A074": "2*A004",
    "A075": "3*A037",
    "A076": "0.5*A050 + 1.5*A039 + 0.5*A033",
    "A077": "2*A023 + 1.5*A032 + 0.5*A005 + 0.25*A036",
    "A078": "1.5*A039",
    "A079": "1.5*A078 + 2*A013",
    "A080": "2*A048 + 0.25*A029 + 2*A024 + 0.25*A026",
    "A081": "1.5*A046 + 1.5*A048 + 1.5*A007 + 2*A003",
    "A082": "1.5*A023",
    "A083": "A008 + 2*A064 + 2*A039 + A050 + 0.25*A012",
    "A084": "0.25*A070 + 0.25*A001 + 0.5*A010 + 1.5*A038",
    "A085": "2*A079 + 2*A023 + 0.5*A057",
    "A086": "2*A041 + 2*A011 + 0.25*A005 + 0.25*A069",
    "A087": "0.5*A045",
    "A088": "0.5*A038",
    "A089": "0.5*A064",
    "A090": "2*A024",
    "A091": "2*A001 + A049 + 2*A018 + 0.25*A044 + 0.5*A031",
    "A092": "1.5*A006",
    "A093": "2*A074 + 2*A089 + 1.5*A033 + 2*A057",
    "A094": "1.5*A027 + 0.25*A037",
    "A095": "0.5*A024 + 0.5*A035 + 0.5*A011 + 2*A028 + 2*A031",
    "A096": "1.5*A040",
    "A097": "0.25*A038 + A002 + A016",
    "A098": "2*A046 + A044",
    "A099": "0.5*A023",
    "A100": "0.5*A002",
    "A101": "1.5*A046",
    "A102": "1.5*A007",
    "A103": "0.5*A014 + 0.5*A019",
    "A104": "1.5*A028 + 0.25*A011 + A048 + 2*A002",
    "A105": "1.5*A001",
    "A106": "2*A006",
    "A107": "2*A062 + 0.5*A008",
    "A108": "0.5*A071",
    "A109": "0.5*A037",
    "A110": "0.5*A011 + A045 + 0.25*A035 + 2*A038 + 0.25*A034",
    "A111": "3*A024",
    "A112": "0.5*A061",
    "A113": "0.5*A038 + 0.5*A043 + 0.5*A097 + 2*A039",
    "A114": "2*A028",
    "A115": "2*A032 + 1.5*A002",
    "A116": "2*A039 + 1.5*A026 + 0.25*A096 + 1.5*A033 + 2*A028",
    "A117": "2*A021 + A025 + 1.5*A022 + 0.5*A069 + 0.25*A029",
    "A118": "0.5*A028 + 1.5*A025",
    "A119": "0.5*A039 + 0.25*A043 + 0.5*A009 + 2*A026",
    "A120": "0.25*A014 + 1.5*A013 + 2*A022 + A007 + 0.25*A018",
    "A121": "3*A027",
    "A122": "1.5*A022 + 2*A115 + A013",
    "A123": "2*A060 + 0.25*A034 + 2*A098 + 0.25*A012",
    "A124": "0.5*A008 + 0.5*A042",
    "A125": "1.5*A038",
    "A126": "A030 + 1.5*A031 + 2*A044",
    "A127": "A035 + 0.5*A029",
    "A128": "0.25*A020 + 0.5*A042",
    "A129": "0.25*A114 + A003 + 2*A026",
    "A130": "1.5*A078 + 0.5*A121",
    "A131": "0.5*A041 + 0.25*A013 + A004 + A037 + 0.25*A064",
    "A132": "2*A034",
    "A133": "0.25*A013 + 1.5*A002",
    "A134": "3*A026",
    "A135": "0.5*A036 + A027 + A049 + 2*A046",
    "A136": "1.5*A128",
    "A137": "2*A110",
    "A138": "0.25*A006 + 1.5*A018 + A094",
    "A139": "2*A036",
    "A140": "2*A047 + 0.25*A017 + 2*A005 + 1.5*A030 + 1.5*A033",
    "A141": "2*A007",
    "A142": "0.5*A129",
    "A143": "1.5*A032 + 0.25*A109 + 2*A050 + A027",
    "A144": "0.25*A095 + A029",
    "A145": "A014 + 0.5*A037 + 0.25*A134 + 0.5*A029 + 0.25*A044",
    "A146": "3*A095",
    "A147": "1.5*A011 + 0.5*A038 + 0.25*A009",
    "A148": "0.25*A022 + 1.5*A102 + 0.5*A004",
    "A149": "1.5*A025",
    "A150": "0.25*A002 + 0.5*A013 + 0.25*A068 + 2*A032",
    "A151": "0.5*A081 + 2*A122 + 1.5*A017 + 1.5*A006 + 0.25*A015",
    "A152": "A012 + 1.5*A129 + 0.25*A046 + 2*A014",
    "A153": "2*A005",
    "A154": "A113 + 1.5*A023 + 0.5*A033 + 0.5*A001",
    "A155": "0.25*A109 + A029",
    "A156": "0.25*A022 + A119 + 0.5*A143 + 1.5*A019",
    "A157": "1.5*A019 + 1.5*A032 + 0.25*A012 + 0.25*A040",
    "A158": "1.5*A016",
    "A159": "2*A043",
    "A160": "1.5*A064",
    "A161": "0.5*A028 + A009 + 2*A143 + 1.5*A039 + A044",
    "A162": "1.5*A044",
    "A163": "1.5*A023 + 1.5*A002",
    "A164": "2*A045",
    "A165": "2*A034 + 1.5*A007 + A046",
    "A166": "0.5*A049 + 2*A027 + A019 + 1.5*A034",
    "A167": "1.5*A148 + 2*A045 + 1.5*A141 + 0.5*A019",
    "A168": "0.5*A047 + 0.25*A034 + 0.25*A152 + 0.5*A003 + A041",
    "A169": "1.5*A050 + 2*A043 + 0.25*A086 + 1.5*A031",
    "A170": "3*A040",
    "A171": "0.25*A007 + A020 + 1.5*A016 + A008 + 0.25*A012",
    "A172": "0.25*A018 + 0.25*A042 + 0.25*A040 + 0.25*A067 + 2*A029",
    "A173": "0.5*A100 + 2*A032 + 2*A018 + 2*A027 + 2*A043",
    "A174": "3*A011",
    "A175": "3*A007",
    "A176": "0.25*A107 + 0.5*A008 + 1.5*A103 + A037 + A045",
    "A177": "2*A026 + 0.5*A155 + 0.25*A069 + 0.25*A006",
    "A178": "A019 + 0.5*A048",
    "A179": "A101 + 1.5*A041 + A009",
    "A180": "A009 + 0.25*A131 + A003 + 0.5*A027 + 0.5*A042",
    "A181": "0.25*A036 + 0.5*A015 + 2*A040",
    "A182": "2*A041 + 0.25*A002 + A044",
    "A183": "2*A115",
    "A184": "0.25*A052 + 0.25*A038 + 0.5*A020 + 0.25*A016 + 0.25*A029",
    "A185": "2*A034",
    "A186": "0.5*A002",
    "A187": "1.5*A053 + 1.5*A029",
    "A188": "1.5*A002 + 1.5*A017",
    "A189": "1.5*A018",
    "A190": "0.25*A002 + 0.5*A045",
    "A191": "0.25*A046 + 2*A063",
    "A192": "A004 + 0.5*A039 + 2*A017 + 0.5*A028",
    "A193": "0.5*A022 + 1.5*A028",
    "A194": "0.5*A018 + A044",
    "A195": "0.5*A039 + 2*A021 + A041 + A022 + 0.5*A014",
    "A196": "1.5*A098 + 0.5*A036 + 0.25*A023 + 0.25*A012",
    "A197": "1.5*A045 + 0.25*A002 + 1.5*A016 + 2*A039",
    "A198": "3*A024",
    "A199": "2*A038 + 2*A018 + 2*A045",
    "A200": "2*A040 + 0.25*A061 + 0.5*A007 + 1.5*A080 + 0.25*A043",
    "A201": "A038 + A045 + 0.5*A029",
    "A202": "A046 + 0.25*A045 + 1.5*A031",
    "A203": "0.25*A023 + A006",
    "A204": "1.5*A030 + A021",
    "A205": "0.5*A022 + 2*A020",
    "A206": "0.25*A016 + 2*A018 + A023",
    "A207": "A047 + 1.5*A165 + 0.25*A015 + A180 + 2*A030",
    "A208": "2*A169",
    "A209": "0.25*A163 + A012 + 0.25*A006 + 1.5*A022",
    "A210": "0.25*A036 + 0.25*A020",
    "A211": "A028 + A031 + 0.25*A046 + 0.25*A030 + 1.5*A115",
    "A212": "0.5*A037 + 2*A030 + 1.5*A064",
    "A213": "2*A040",
    "A214": "A045 + 0.5*A025 + 0.25*A033 + 0.5*A011",
    "A215": "0.25*A034 + 1.5*A041",
    "A216": "1.5*A003 + 0.25*A037 + 2*A036 + 0.5*A035 + 2*A015",
    "A217": "0.5*A074",
    "A218": "0.5*A040",
    "A219": "0.5*A027",
    "A220": "1.5*A035",
    "A221": "0.25*A129 + A033 + 0.5*A074 + 0.5*A004",
    "A222": "0.5*A189 + 0.5*A001 + 1.5*A005",
    "A223": "0.5*A177 + A029",
    "A224": "0.5*A036 + 0.5*A017 + 1.5*A025 + 2*A002",
    "A225": "2*A048 + 1.5*A017 + 0.5*A003 + 2*A002",
    "A226": "0.5*A041 + 0.5*A031 + A045 + 0.5*A004",
    "A227": "A040 + 1.5*A022 + A031",
    "A228": "0.25*A064 + 2*A009 + A047 + 0.25*A049",
    "A229": "A008 + 0.25*A016",
    "A230": "A038 + A229 + 1.5*A010 + 0.5*A013 + 2*A179",
    "A231": "0.25*A004 + 0.25*A009 + 0.25*A036 + 2*A114 + A078",
    "A232": "2*A046 + A049 + A035 + 0.5*A212 + A008",
    "A233": "3*A146",
    "A234": "1.5*A015",
    "A235": "0.5*A017 + 1.5*A008 + 0.5*A031 + 2*A034",
    "A236": "2*A009 + A218",
    "A237": "0.25*A079 + 1.5*A132 + 1.5*A037 + 0.5*A024 + 0.25*A018",
    "A238": "0.25*A020 + A032 + 2*A011 + 0.25*A041 + 0.25*A026",
    "A239": "2*A051 + 0.5*A022",
    "A240": "1.5*A039",
    "A241": "A041 + 2*A012 + 1.5*A028",
    "A242": "2*A085",
    "A243": "0.5*A237 + 0.25*A038 + 0.25*A049 + 0.25*A044",
    "A244": "1.5*A193",
    "A245": "A050 + 2*A045",
    "A246": "3*A007",
    "A247": "0.5*A041",
    "A248": "2*A031",
    "A249": "1.5*A001",
    "A250": "2*A040 + 0.25*A034 + 0.25*A041 + A016",
    "A251": "0.25*A035 + 0.5*A007",
    "A252": "A062 + 2*A048",
    "A253": "2*A178",
    "A254": "A038 + 0.5*A050 + 0.5*A065 + 1.5*A120 + 1.5*A099",
    "A255": "A009 + 2*A016 + A057",
    "A256": "1.5*A030 + 0.25*A143 + 1.5*A033 + A027",
    "A257": "2*A127 + 2*A225 + A011",
    "A258": "0.5*A040",
    "A259": "0.25*A045 + 0.25*A073",
    "A260": "0.25*A100 + A076 + 0.25*A037 + A001 + 1.5*A012",
    "A261": "1.5*A046 + 1.5*A230 + 0.25*A020",
    "A262": "1.5*A013 + 0.5*A039 + 0.5*A010 + 0.25*A038 + 0.25*A043",
    "A263": "0.5*A016 + A034",
    "A264": "2*A004 + 0.5*A144 + 1.5*A040 + 0.25*A011 + 1.5*A032",
    "A265": "1.5*A031 + 2*A022",
    "A266": "1.5*A201 + 1.5*A014",
    "A267": "1.5*A033",
    "A268": "0.25*A046 + 0.5*A043",
    "A269": "0.5*A095 + 0.25*A037 + 1.5*A020 + 1.5*A001",
    "A270": "2*A017",
    "A271": "A103 + 2*A255",
    "A272": "2*A047",
    "A273": "0.25*A048 + 0.25*A027 + 0.5*A042 + 2*A022 + 2*A034",
    "A274": "0.25*A005 + 1.5*A048 + 1.5*A004 + 2*A204 + 2*A030",
    "A275": "0.5*A019",
    "A276": "A159 + 2*A167 + A030 + 0.5*A195 + 0.5*A036",
    "A277": "1.5*A150 + A006",
    "A278": "1.5*A028 + A039 + 0.25*A016 + 1.5*A027",
    "A279": "0.25*A140 + 1.5*A036 + 1.5*A238",
    "A280": "1.5*A026 + 0.5*A194",
    "A281": "0.5*A031 + A011",
    "A282": "2*A009",
    "A283": "0.5*A042 + 0.5*A084 + 0.25*A119",
    "A284": "A014 + 0.25*A047 + 1.5*A043 + A206 + 0.25*A024",
    "A285": "3*A025",
    "A286": "3*A222",
    "A287": "0.25*A055 + 1.5*A008 + A136 + 1.5*A030 + 0.5*A001",
    "A288": "0.25*A027 + 2*A040 + A002 + 2*A030",
    "A289": "0.25*A014 + A030",
    "A290": "A034 + 1.5*A036",
    "A291": "0.5*A038",
    "A292": "0.5*A023 + 1.5*A039 + 1.5*A012 + 0.5*A036 + 2*A042",
    "A293": "0.25*A031 + 2*A036 + 0.5*A098",
    "A294": "0.25*A007 + 2*A075 + A043 + 1.5*A017",
    "A295": "A041 + 0.5*A014 + A038",
    "A296": "0.25*A019 + A032 + 2*A015",
    "A297": "A182 + A017",
    "A298": "A003 + 1.5*A049",
    "A299": "0.25*A018 + 0.5*A005 + 0.25*A010 + 0.25*A014 + 1.5*A050",
    "A300": "A008 + A015 + 0.5*A037 + 0.25*A017 + A010",
}
# RULES-END

# Fallback copy of the risk groups (used only if rfq.sdk.risk_groups is unavailable): (weights, session limit, interval limit, max_risk)
GROUPS_FALLBACK = [
    ({'A061': 2.0, 'A091': 2.0, 'A105': 1.5}, 50, 100, 150),
    ({'A151': 6.0, 'A257': 4.0, 'A122': 3.0}, 50, 100, 150),
    ({'A071': 2.0, 'A081': 2.0, 'A152': 1.5}, 50, 100, 150),
    ({'A093': 4.0, 'A074': 2.0, 'A264': 2.0}, 50, 100, 150),
    ({'A286': 4.5, 'A083': 3.0, 'A160': 2.25}, 50, 100, 150),
    ({'A106': 2.0, 'A092': 1.5, 'A151': 1.5}, 50, 100, 150),
    ({'A276': 12.75, 'A167': 6.38, 'A175': 3.0}, 50, 100, 150),
    ({'A235': 1.5, 'A261': 1.5, 'A287': 1.5}, 50, 100, 150),
    ({'A261': 3.0, 'A228': 2.0, 'A230': 2.0}, 50, 100, 150),
    ({'A261': 2.25, 'A230': 1.5, 'A300': 1.0}, 50, 100, 150),
    ({'A233': 4.5, 'A107': 3.0, 'A174': 3.0}, 50, 100, 150),
    ({'A123': 3.25, 'A241': 2.0, 'A060': 1.5}, 50, 100, 150),
    ({'A242': 8.5, 'A085': 4.25, 'A254': 2.25}, 50, 100, 150),
    ({'A152': 2.0, 'A065': 1.5, 'A266': 1.5}, 50, 100, 150),
    ({'A216': 2.0, 'A296': 2.0, 'A073': 1.5}, 50, 100, 150),
    ({'A271': 4.0, 'A255': 2.0, 'A158': 1.5}, 50, 100, 150),
    ({'A257': 3.0, 'A072': 2.0, 'A192': 2.0}, 50, 100, 150),
    ({'A286': 2.25, 'A091': 2.0, 'A173': 2.0}, 50, 100, 150),
    ({'A071': 2.25, 'A253': 2.0, 'A054': 1.5}, 50, 100, 150),
    ({'A205': 2.0, 'A269': 1.5, 'A171': 1.0}, 50, 100, 150),
    ({'A065': 4.5, 'A191': 3.0, 'A254': 2.25}, 50, 100, 150),
    ({'A151': 3.0, 'A254': 3.0, 'A120': 2.0}, 50, 100, 150),
    ({'A242': 4.12, 'A085': 2.06, 'A077': 2.0}, 50, 100, 150),
    ({'A233': 4.5, 'A111': 3.0, 'A198': 3.0}, 50, 100, 150),
    ({'A285': 3.0, 'A065': 1.5, 'A118': 1.5}, 50, 100, 150),
    ({'A134': 3.0, 'A152': 3.0, 'A119': 2.0}, 50, 100, 150),
    ({'A121': 3.0, 'A161': 2.0, 'A166': 2.0}, 50, 100, 150),
    ({'A233': 18.0, 'A146': 6.0, 'A231': 4.0}, 50, 100, 150),
    ({'A058': 2.0, 'A172': 2.0, 'A187': 1.5}, 50, 100, 150),
    ({'A274': 5.0, 'A207': 2.0, 'A212': 2.0}, 50, 100, 150),
    ({'A233': 18.0, 'A146': 6.0, 'A208': 3.0}, 50, 100, 150),
    ({'A151': 8.0, 'A122': 4.0, 'A183': 4.0}, 50, 100, 150),
    ({'A123': 4.0, 'A060': 2.0, 'A093': 1.5}, 50, 100, 150),
    ({'A056': 3.0, 'A207': 3.0, 'A237': 3.0}, 50, 100, 150),
    ({'A233': 4.5, 'A257': 2.0, 'A146': 1.5}, 50, 100, 150),
    ({'A123': 3.0, 'A061': 2.0, 'A139': 2.0}, 50, 100, 150),
    ({'A294': 6.0, 'A071': 3.0, 'A075': 3.0}, 50, 100, 150),
    ({'A137': 4.0, 'A093': 2.0, 'A110': 2.0}, 50, 100, 150),
    ({'A242': 9.0, 'A085': 4.5, 'A079': 2.25}, 50, 100, 150),
    ({'A123': 4.0, 'A170': 3.0, 'A060': 2.0}, 50, 100, 150),
    ({'A065': 6.75, 'A191': 4.5, 'A261': 4.5}, 50, 100, 150),
    ({'A292': 2.0, 'A066': 1.5, 'A071': 1.5}, 50, 100, 150),
    ({'A208': 4.0, 'A159': 2.0, 'A169': 2.0}, 50, 100, 150),
    ({'A107': 4.0, 'A062': 2.0, 'A123': 2.0}, 50, 100, 150),
    ({'A276': 4.0, 'A137': 2.0, 'A164': 2.0}, 50, 100, 150),
    ({'A261': 6.0, 'A123': 4.0, 'A196': 3.0}, 50, 100, 150),
    ({'A187': 4.88, 'A053': 3.25, 'A123': 3.0}, 50, 100, 150),
    ({'A257': 4.0, 'A200': 3.0, 'A080': 2.0}, 50, 100, 150),
    ({'A065': 9.0, 'A107': 6.0, 'A191': 6.0}, 50, 100, 150),
    ({'A065': 9.0, 'A191': 6.0, 'A254': 5.0}, 50, 100, 150),
]

INFORMED = ("UU9Y", "FR3J", "CJ2K")
WRONG_WAY = ("TN8B", "TJ3G", "CE3M")
GROUP_OF = {c: 0 for c in INFORMED}
GROUP_OF.update({c: 1 for c in WRONG_WAY})  # everything else: 2 (noise)

_TERM = re.compile(r"([+-]?)\s*(?:(\d+\.?\d*)\*)?(A\d{3})")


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


# ====================================================================== APEX
TPI_DEFAULT = 10          # ticks per interval
WIN_TICKS = 50            # signal window: 5 intervals
_SQ2PI = math.sqrt(2.0 * math.pi)
NOISE_IDS = ("QH3B", "ZB2X", "WC8J", "AC8U", "VZ2N", "SV6O")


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
        prior_x_inf=0.548, prior_x_wrong=0.446, prior_n=300.0, shrink=0.9,
        vol_bonus_bps=0.4, min_margin_bps=0.5, inv_bps=3.0,
        bin_lo=-30.0, bin_hi=70.0, bin_step=2.0, forget=0.9995, prior_w=3.0,
        use_events=True, event_infl=1.0,
        ovl_on=True, ovl_exit=0.5, ovl_buffer=3.0, ovl_nmax=10, ovl_cap_frac=0.5,
        ovl_cool_ticks=20, ovl_stop_iv=8, ovl_shrink=0.8, ovl_max_trades=30,
        ovl_fade=1.0, fade_cap=20.0, fade_quiet=3,
        ridge=1e-8, quote_ref="e3", detect_indep=45,
        recycle=0, rc_soft=0.6, rc_hard=0.85, rc_chunk_bp=2.0, rc_drift_bps=3.0, rc_window=3, rc_cool_ticks=4,
        rc_need_block=1, rc_imp_tol=1.0,
        skew_bp=0.0, skew_away=0.0, own_guard_all=0, diag=0,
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
        self.last_ovl_iv = {}                  # product -> interval of our last overlay trade (fade skips our own impact)
        self.ridge, self.quote_ref, self.detect_indep = float(ridge), str(quote_ref), int(detect_indep)
        self.recycle, self.rc_soft, self.rc_hard = int(recycle), float(rc_soft), float(rc_hard)
        self.rc_chunk_bp, self.rc_drift_bps, self.rc_window = float(rc_chunk_bp), float(rc_drift_bps), int(rc_window)
        self.rc_cool, self.rc_need_block, self.rc_imp_tol = int(rc_cool_ticks), int(rc_need_block), float(rc_imp_tol)
        self.skew_bp, self.skew_away = float(skew_bp), float(skew_away)
        self.own_guard_all, self.diag = int(own_guard_all), int(diag)
        self.last_px = None
        self.fair_q = None
        self.last_rc = {}
        self.rstats = [{}, {}, {}]               # per customer group: informed, wrong-way, noise
        self.fills = deque()                     # diag: (group, product, our sign, qty, price, price_version)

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
                      "skipped_nosurplus": 0, "hits_done": 0}
        self.stats.update(rc_trades=0, rc_lots=0)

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
        self.est = FairEstimator(self.W, self.is_base, SIG_E_BPS, ridge=self.ridge)
        self.hl_s = np.array([g(p, "impact_half_life", 10.0) for p in names])
        self.dec_tick = 0.5 ** (0.5 / np.maximum(self.hl_s, 0.1))
        self.Ist = np.zeros(n)
        self.det_ind = max(1, min(self.detect_indep, int(0.9 * self.nbase)))
        self.blk_long = np.full(n, -10 ** 9)
        self.blk_short = np.full(n, -10 ** 9)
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
                except Exception:
                    continue
        self._update_caps(market)
        self.ready = True
        try:
            gc.freeze()                       # set-up tables never change: keep them out of every collection
        except Exception:
            pass

    def _update_caps(self, market):
        r = intervals_left(market)
        if r is None:
            r = max(0, 400 - (self.iid or 1))
        gf = 1.0 + (self.cap_mult - 1.0) * (float(r) / max(1.0, float(self.tau))) if r <= self.tau else self.cap_mult
        self.cap_long = self.soft_frac * np.minimum(self.int_long, self.hard_long * gf)
        self.cap_short = self.soft_frac * np.minimum(self.int_short, self.hard_short * gf)
        self.g_cap = self.soft_frac * np.minimum(self.g_int_limit, self.g_hard * gf)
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
        if self.quote_ref == "stream":
            # v5: a clock tick moves ~every independent; a trade update moves only the traded products
            if self.last_px is not None and self.last_px.shape == px.shape:
                ch = px != self.last_px
                if int(ch[self.bcol].sum()) >= self.det_ind:
                    self.Ist *= self.dec_tick
                elif ch.any():
                    self.Ist[ch] += np.log(np.maximum(px[ch], 1e-9) / np.maximum(self.last_px[ch], 1e-9))
                    np.clip(self.Ist, -0.03, 0.03, out=self.Ist)
            self.last_px = px
            self.fair_q = px * np.exp(-self.Ist)
        else:
            self.fair_q = fair
        if self.diag and self.fills:
            self._diag_tick()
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
        s0 = 33.8e-4
        n0 = 300.0
        s2 = (n0 * s0 * s0 + self.s2sum) / (n0 + self.s2n)
        return s2 * WIN_TICKS

    # ------------------------------------------------------------------ customers
    def _cust_idx(self, c):
        k = self.cx.get(c)
        if k is None:
            if c in INFORMED:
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
            self.orec[oid] = {"i": i, "sc": sc, "q": q, "ref": float(self.fair_q[i]), "mu": None, "iid": self.iid or 0,
                              "bucket": bucket}
            self._rs(bucket // 9, "rfq")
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
        nz = M != 0.0
        if nz.any():
            nc = len(self.c_tr)
            tr = np.bincount(cs[nz], minlength=nc)
            ht = np.bincount(cs[nz & ((M > 0) == (sc > 0))], minlength=nc)
            for c in np.nonzero(tr)[0]:
                self.c_tr[c] += float(tr[c])
                self.c_hit[c] += float(ht[c])
        self.stats["hits_done"] += int(done.sum())
        for k in range(len(self.c_m0)):
            self.c_x[k] = (self.c_n0[k] * self.c_m0[k] + self.c_hit[k]) / (self.c_n0[k] + self.c_tr[k])
        keep = ~done
        self.r_A, self.r_j, self.r_sc, self.r_c = self.r_A[keep], self.r_j[keep], self.r_sc[keep], self.r_c[keep]
        self.r_pv0, self.r_iv0, self.r_lf0 = self.r_pv0[keep], self.r_iv0[keep], self.r_lf0[keep]
        self._dr_key = None

    def _drift(self):
        """Base drift vector D (expected log move of each independent over the remaining windows) and product drift."""
        if self._dr_key == self._tk_key and self._dr is not None:
            return self._dr
        self._finish_old()
        D = np.zeros(self.nbase)
        n = len(self.r_j)
        if n:
            X = np.array(self.c_x)[self.r_c]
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
            a0 = self.prior_w * self.p0
            p = (self.wins[b] + a0) / (self.trials[b] + self.prior_w)
            self.pcurve[b] = np.clip(_pava_dec(p, self.trials[b] + self.prior_w), 0.0, 0.995)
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
            grp = b // 9
            if traded:
                self.stats["won"] += 1
                self._rs(grp, "won")
                if self.diag:
                    px_f = w if w else ref * (1.0 + sc * (rec["mu"] or 0.0) / 1e4)
                    i_f = rec["i"]
                    self._rs(grp, "edge_usd", -sc * rec["q"] * (float(self.fair_q[i_f]) - px_f))
                    self.fills.append((grp, i_f, -sc, rec["q"], px_f, self.pv))
                mw = rec["mu"] if rec["mu"] is not None else (sc * (w / ref - 1.0) * 1e4 if w else None)
                if mw is not None:
                    m = mu <= mw + 1e-9
                    self.wins[b][m] += 1.0
                    self.trials[b][m] += 1.0
            elif w is not None and result.get("winner") is not None and ref > 0:
                self.stats["lost"] += 1
                self._rs(grp, "lost")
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
            fair = self.fair_q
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
            s_pos = -q * sc                                    # our position change if filled
            g_bps = -sc * pd[ii] * 1e4                         # expected markout of that change, bps
            cap = np.where(s_pos > 0, self.cap_long[ii], self.cap_short[ii])
            u = np.minimum(np.abs(pos[ii]) / np.maximum(cap, 1e-9), 1.5)
            incr = (np.sign(pos[ii]) * s_pos) >= 0
            c_inv = np.where(incr, self.inv_bps * u * u, -0.5 * self.inv_bps * u * u)
            reserve = -g_bps + c_inv + self.min_margin
            if self.skew_bp:
                # v5 skew: a fill toward the overlay's target saves that exchange trade; away from it costs one
                T = self._target(pd)[ii]
                x0 = pos[ii]
                gain = np.abs(x0 - T) - np.abs(x0 + s_pos - T)
                reserve = reserve - self.skew_bp * gain / np.maximum(q, 1e-9) * np.where(gain > 0, 1.0, self.skew_away)
            Pm = self.pcurve[bk]
            sur = (self.mu[None, :] - reserve[:, None] + self.vb) * Pm
            bi = np.argmax(sur, axis=1)
            mu_star = self.mu[bi]
            val = sur[np.arange(len(bi)), bi]
            cands = []
            for k, (oid, rec) in enumerate(oo):
                if val[k] <= 0.0:
                    self.stats["skipped_nosurplus"] += 1
                    self._rs1(rec, "nosurplus")
                    continue
                cands.append((float(val[k] * q[k] * rec["ref"]), oid, rec, float(mu_star[k]), float(s_pos[k])))
            cands.sort(key=lambda c: -c[0])
            acc_up, acc_dn = np.zeros_like(pos), np.zeros_like(pos)
            ghi_w, glo_w = ghi.copy(), glo.copy()
            self.cur_open = {}
            for _, oid, rec, mu, s in cands:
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
                    if s > 0:
                        self.blk_long[i] = self.iid or 0
                    else:
                        self.blk_short[i] = self.iid or 0
                    self._rs1(rec, "refused_cap")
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
                price = round_quote(price, self.tick[i], "BUY" if sgn > 0 else "SELL")
                if price > 0:
                    out[oid] = float(price)
                    rec["mu"] = sgn * (price / rec["ref"] - 1.0) * 1e4
                    self.cur_open[oid] = (i, s)
                    self.stats["quoted"] += 1
                    self._rs1(rec, "quoted")
            self.stats["max_quote_ms"] = max(self.stats["max_quote_ms"], (_t.perf_counter() - t0) * 1000.0)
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
                if self.diag:
                    self._diag_print()
                return trades[:200]
            # emergency: beyond an interval limit
            for i in np.nonzero(((pos > self.int_long) | (pos < -self.int_short)) & self.tradable)[0]:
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
            if self.own_guard_all and trades:
                self._mark_own(trades)
            trades += self._recycle(pos)
            r = self.r_left
            if r is not None and r <= self.tau:
                tk = self._tick_in_iv(market)
                frac = 1.0 / max(1.0, float(r))
                fav_any = tk >= 8 or tk == 1
                if fav_any:
                    uw = self._unwind(pos, frac, hard=False)
                    if self.own_guard_all and uw:
                        self._mark_own(uw)
                    trades += uw
            if self.ovl_on and r is not None and r > self.ovl_stop_iv:
                trades += self._overlay(pos)
            self.stats["max_hedge_ms"] = max(self.stats["max_hedge_ms"], (_t.perf_counter() - t0) * 1000.0)
            return trades[:200]
        except Exception:
            self.stats["errors"] += 1
            return []

    def _unwind(self, pos, frac, hard):
        """Bring products and groups back inside the SESSION limits (all at once at the close, sliced before)."""
        trades = []
        pos = pos.copy()
        for i in np.nonzero(((pos > self.hard_long) | (pos < -self.hard_short)) & self.tradable)[0]:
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

    def _overlay(self, pos):
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink
        if self.ovl_fade:
            # FADE (v5's G = E - I): everyone's impact on the screen decays, so trade against it even with no customer
            # drift; it replaces the adverse-only premium below
            fade = self.ovl_fade * np.clip(self.imp * 1e4, -self.fade_cap, self.fade_cap)
            iv = self.iid or 0
            for jj, v in self.last_ovl_iv.items():      # our own push is still on the screen there: do not fade it
                if iv - v < self.fade_quiet:
                    fade[jj] = 0.0
            f_bps = f_bps - fade
        thr = self.ovl_buffer + 2.0
        order = np.argsort(-np.abs(f_bps))
        g_pos = self.G @ pos
        fr = self.ovl_cap_frac
        trades = []
        for j in order:
            fj = float(f_bps[j])
            if abs(fj) < thr:
                break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            side = 1.0 if fj > 0 else -1.0
            prem = 0.0 if self.ovl_fade else float(np.clip(side * self.imp[j] * 1e4, -3.0, 20.0))
            k = max(100.0, float(self.liq[j]))
            net = abs(fj) - self.ovl_buffer - prem
            n = math.floor(k * (net / (1.0 + self.ovl_exit) - float(self.fee_bps[j])) / 1e4)
            n = min(n, self.ovl_nmax)
            if side > 0:
                n = min(n, math.floor(fr * self.cap_long[j] - pos[j]))
            else:
                n = min(n, math.floor(fr * self.cap_short[j] + pos[j]))
            if n < 1:
                continue
            ok = True
            for kk, w in self.prod_groups[j]:
                g1 = g_pos[kk] + w * side * n
                if abs(g1) > fr * self.g_cap[kk] and abs(g1) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok:
                continue
            qty = round_lot(float(n), self.lot[j])
            if qty <= 0:
                continue
            trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty)))
            pos[j] += side * qty
            for kk, w in self.prod_groups[j]:
                g_pos[kk] += w * side * qty
            self.last_ovl[int(j)] = self.tick_g
            self.last_ovl_iv[int(j)] = self.iid or 0
            self.stats["ovl_trades"] += 1
            self.stats["ovl_lots"] += int(qty)
            if len(trades) >= self.ovl_max_trades:
                break
        return trades

    # ------------------------------------------------------------------ v2 additions
    def _target(self, pd):
        """Overlay's target position (lots) from the customer drift alone (no fade), same sizing rule as _overlay."""
        f = pd * 1e4 * self.ovl_shrink
        n = np.floor(np.maximum(100.0, self.liq) * ((np.abs(f) - self.ovl_buffer) / (1.0 + self.ovl_exit) - self.fee_bps) / 1e4)
        n = np.clip(n, 0.0, self.ovl_nmax)
        cap = np.where(f > 0, self.cap_long, self.cap_short) * self.ovl_cap_frac
        n = np.minimum(n, np.floor(cap))
        n = np.where(self.tradable, n, 0.0)
        return np.sign(f) * n

    def _mark_own(self, trades):
        iv = self.iid or 0
        for t in trades:
            j = self.ix.get(t[0])
            if j is not None:
                self.last_ovl[int(j)] = self.tick_g
                self.last_ovl_iv[int(j)] = iv

    def _recycle(self, pos):
        """Free product capacity that wrong-way flow was refused for: one chunk per product per rc_cool ticks."""
        if not self.recycle:
            return []
        r = self.r_left
        if r is None or r <= self.tau:
            return []
        iv = self.iid or 0
        if self.rc_need_block:
            m = ((pos > 0) & (iv - self.blk_long <= self.rc_window)) | ((pos < 0) & (iv - self.blk_short <= self.rc_window))
        else:
            m = pos != 0
        cand = np.nonzero(m)[0]
        if len(cand) == 0:
            return []
        D, pd = self._drift()
        fd = pd * 1e4 * self.ovl_shrink
        gpos = self.G @ pos
        out = []
        for i in cand:
            i = int(i)
            if not self.tradable[i]:
                continue
            p = float(pos[i])
            side = 1.0 if p > 0 else -1.0
            cap = self.cap_long[i] if p > 0 else self.cap_short[i]
            excess = abs(p) - self.rc_soft * cap
            if excess < 1.0:
                continue
            if side * fd[i] > self.rc_drift_bps:            # the drift still pays for holding it
                continue
            if self.tick_g - self.last_rc.get(i, -10 ** 9) < self.rc_cool:
                continue
            if side * self.imp[i] * 1e4 < -self.rc_imp_tol and abs(p) < self.rc_hard * cap:
                continue                                    # screen pushed against us: wait unless near the cap
            n = max(1.0, math.floor(self.rc_chunk_bp * 1e-4 * self.liq[i]))
            qty = round_lot(min(n, math.floor(excess)), self.lot[i])
            if qty <= 0:
                continue
            ok = True
            for kk, w in self.prod_groups[i]:
                g1 = gpos[kk] - side * w * qty
                if abs(g1) > self.g_cap[kk] and abs(g1) > abs(gpos[kk]):
                    ok = False
                    break
            if not ok:
                continue
            out.append((self.names[i], "SELL" if side > 0 else "BUY", float(qty)))
            pos[i] -= side * qty
            for kk, w in self.prod_groups[i]:
                gpos[kk] -= side * w * qty
            self.last_rc[i] = self.tick_g
            self.last_ovl[i] = self.tick_g
            self.last_ovl_iv[i] = iv
            self.stats["rc_trades"] += 1
            self.stats["rc_lots"] += int(qty)
        return out

    def _rs(self, grp, key, v=1.0):
        d = self.rstats[int(grp)]
        d[key] = d.get(key, 0.0) + v

    def _rs1(self, rec, key):
        """Count once per RFQ (quote() runs on every price update)."""
        if not rec.get(key):
            rec[key] = 1
            self._rs(rec["bucket"] // 9, key)

    def _diag_tick(self):
        while self.fills and self.pv - self.fills[0][5] >= WIN_TICKS:
            grp, i, sp, q, px_f, _ = self.fills.popleft()
            self._rs(grp, "markout5_usd", sp * q * (float(self.fair_q[i]) - px_f))

    def diag_summary(self):
        return {"groups": dict(zip(("informed", "wrong_way", "noise"), [dict(d) for d in self.rstats])),
                "stats": dict(self.stats)}

    def _diag_print(self):
        try:
            for name, d in zip(("informed", "wrong_way", "noise"), self.rstats):
                n = max(1.0, d.get("rfq", 0.0))
                print("[apex-v2 diag] %-9s rfq %6d quoted %5.1f%% refused_cap %5.1f%% nosurplus %5.1f%% won %6d (%5.1f%% of rfq) "
                      "edge$ %10.0f markout5$ %10.0f" % (
                          name, d.get("rfq", 0), 100 * d.get("quoted", 0) / n, 100 * d.get("refused_cap", 0) / n,
                          100 * d.get("nosurplus", 0) / n, d.get("won", 0), 100 * d.get("won", 0) / n,
                          d.get("edge_usd", 0.0), d.get("markout5_usd", 0.0)), flush=True)
            st = self.stats
            print("[apex-v2 diag] ovl trades %d lots %d | recycle trades %d lots %d | errors %d | max quote %.1f ms hedge %.1f ms"
                  % (st["ovl_trades"], st["ovl_lots"], st["rc_trades"], st["rc_lots"], st["errors"],
                     st["max_quote_ms"], st["max_hedge_ms"]), flush=True)
        except Exception:
            pass
