"""Round 6 dealer, team 1960: stage-3 test build (y).

y = x (the Stage-1 champion) + bug fixes + three new switchable behaviours. With every Stage-3 flag at its
default (fair_mode="screen", fade_on=False, slice_unwind=False, sign_aware=False, e3_use="ref") the trading logic
is identical to x; the only additions are scalar counters in `stats`.
  * slice_unwind / sign_aware: corrected (see the comments in hedge()).
  * e3_use="cost": E3 displacement enters the markup cost, quotes stay on the screen reference.
  * e3_use="hedge": E3 feeds only the fade / sign-aware timing.

Original v0 docstring follows.

Round 6 dealer, team 1960: v0 baseline.

Deliberately small. It keeps the parts of the Round 5 bot that still apply (formula matrix, last-tick quoting,
learning the winning price from on_customer_result, never raising) and adds the one thing Round 6 needs
that Round 5 never had: a worst-case limit guard, because nothing is blocked any more.

What it does
  * Fair value: independents = exchange price; formula products = formula over the independents' prices.
  * Customers are put in three groups from the history: informed (UU9Y FR3J CJ2K), wrong-way (TN8B TJ3G CE3M),
    noise (everyone else). An informed customer's side is followed by a move of about DRIFT_BPS against us
    after the last tick of the interval; a wrong-way customer's by about DRIFT_BPS in our favour.
  * Quote = fair x (1 +/- markup). The markup is a quantile of the winning markups seen so far for that
    customer group and lot size, never below a floor that depends on the group (informed: charge for the
    drift; noise: small margin; wrong-way: give back at most WRONG_WAY_CREDIT of the drift).
  * Re-quotes on every price update, so the last quote of an interval uses the last tick's price, which is the
    price the customer is judged against.
  * Worst-case guard: every quote of the interval is assumed to fill at once. A quote is kept only if no
    product and no risk group can then go beyond SOFT_FRAC of its session limit. Quotes from the previous
    interval that have not reported yet are counted as possible fills.
  * No exchange trading except an emergency unwind of anything beyond a session limit.
  * Stops quoting once breach_count reaches STOP_BREACHES.
"""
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

    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=6):
        self.W = W
        self.fm = ~is_base
        self.Wf = W[self.fm]
        self.sig_e = np.asarray(sig_e_bps, float) * 1e-4
        self.tau_sd, self.guard, self.sig_f, self.c, self.iters = float(tau_sd), float(guard), sig_f, c, int(iters)
        self.last_frac = 0.0

    def _wls(self, Sf, w):
        sw = np.sqrt(w)
        A = (self.Wf / Sf[:, None]) * sw[:, None]
        ATA = A.T @ A
        np.fill_diagonal(ATA, ATA.diagonal() + 1e-8)
        return np.linalg.solve(ATA, A.T @ sw)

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


class Dealer:
    def __init__(
        self,
        cap_mult=1.5,             # multiplier on session limit (from winning Run 2)
        tau=10,                   # glide window in intervals (from winning Run 2)
        soft_frac=0.9,            # soft fraction for ladder arm
        kappa=0.0013,             # directional drift scale (from winning Run 3)
        credit=0.5,               # favourable drift give-back share
        min_margin_bps=2.0,       # smallest margin on a fill
        lam_inv=0.0,              # inventory shadow cost parameter (frozen at 0.0)
        overlay_enabled=True,     # Run 5 exchange overlay
        overlay_n=2,              # trade lots per overlay signal
        overlay_buffer=6.5,       # threshold buffer in bps
        stop_breaches=8,
        # Ablation flags (default OFF)
        diag=False,
        probe_spill=False,
        fair_mode="screen",
        fair_tau_sd=2.5,
        fair_guard=0.35,
        fade_on=False,
        fade_thr_bps=8.0,
        fade_safety_bps=3.0,
        fade_max_lots=2,
        fade_cap_frac=0.4,
        fade_cooldown_iv=4,
        fade_max_per_call=20,
        size_mode="marginal",
        slice_unwind=False,
        sign_aware=False,
        # --- Stage-3 flags (y); every one defaults to the x behaviour ---
        e3_use="ref",             # only with fair_mode="e3": "ref" (x behaviour: E3 fair is the quote reference),
                                  # "cost" (quotes stay anchored to the screen; E3 displacement enters the markup cost),
                                  # "hedge" (quotes identical to control; E3 only feeds fade / sign-aware timing)
        imp_cost_lambda=1.0,      # share of the E3 displacement credited in "cost" mode
        imp_cost_clip_bps=15.0,   # clip on that displacement
        **kwargs
    ):
        self.cap_mult = float(cap_mult)
        self.tau = int(tau)
        self.soft_frac = float(soft_frac)
        self.kappa = float(kappa)
        self.credit = float(credit)
        self.margin = float(min_margin_bps)
        self.lam_inv = float(lam_inv)
        self.overlay_enabled = bool(overlay_enabled)
        self.overlay_n = float(overlay_n)
        self.overlay_buffer = float(overlay_buffer)
        self.last_overlay_iid = {}
        self.diag = bool(diag)
        self.probe_spill = bool(probe_spill)
        self.fair_mode = str(fair_mode).lower()
        self.fair_tau_sd = float(fair_tau_sd)
        self.fair_guard = float(fair_guard)
        self.fade_on = bool(fade_on)
        self.fade_thr_bps = float(fade_thr_bps)
        self.fade_safety_bps = float(fade_safety_bps)
        self.fade_max_lots = int(fade_max_lots)
        self.fade_cap_frac = float(fade_cap_frac)
        self.fade_cooldown_iv = int(fade_cooldown_iv)
        self.fade_max_per_call = int(fade_max_per_call)
        self.size_mode = str(size_mode).lower()
        self.slice_unwind = bool(slice_unwind)
        self.sign_aware = bool(sign_aware)
        self.e3_use = str(e3_use).lower()
        self.imp_cost_lambda = float(imp_cost_lambda)
        self.imp_cost_clip_bps = float(imp_cost_clip_bps)
        self.slice_done = {}          # product index -> interval id of its last planned slice (once per interval)
        self._disp_bps = None         # ln(screen reference / E3 fair) in bps, set by _fair in "cost" mode

        self._last_now = 0.0
        self.tick_g = 0
        self.hedge_calls_in_iv = 0
        self.diag_printed = False
        self.diag_cb_per_iv = {}
        self.diag_pv_per_iv = {}
        self.diag_off_grid = 0
        self.diag_total_cb = 0
        self.diag_fill_fields = []
        self.diag_walk_diffs = []
        self.diag_decay_pairs = []
        self.diag_base_impact_bps = []
        self.diag_form_impact_bps = []
        self.diag_guard_fires = 0
        self.diag_guard_ticks = 0
        self.probe_spill_done = False
        self.probe_spill_results = []
        self.probe_start_tick = None
        self.probe_pb = None
        self.probe_pa = None
        self.probe_f_before = None
        self.last_prod_drift = None
        self.stop_breaches = int(stop_breaches)
        self.ready = False
        self.iid = None
        self.rfq_history = []
        self.seen_rfq_ids = set()

        # Win-curve bins and 27 buckets: (g, lb, kt)
        self.delta_bins = np.arange(-10.0, 42.0, 2.0)
        self.buckets = [(g, lb, kt) for g in range(3) for lb in range(3) for kt in range(3)]
        p0 = 1.0 / (1.0 + np.exp((self.delta_bins - 8.0) / 4.0))
        w0 = 4.0
        self.prior_a = w0 * p0
        self.prior_b = w0 * (1.0 - p0)
        self.win_counts = {B: np.zeros(len(self.delta_bins), float) for B in self.buckets}
        self.quote_counts = {B: np.zeros(len(self.delta_bins), float) for B in self.buckets}

        self.unres = {}
        self.cur_open = {}
        self.refs = {}

        self.stats = {
            "rfq": [0, 0, 0], "quoted": [0, 0, 0], "won": [0, 0, 0], "lost": [0, 0, 0],
            "expired": [0, 0, 0], "guard_declined": 0, "errors": 0, "markup_sum_won": [0.0, 0.0, 0.0],
            "quote_calls": 0, "max_quote_ms": 0.0,
            "noise_markups_by_block": {b: [] for b in range(8)},
            "noise_levels_by_block": {b: [] for b in range(8)},
            "ind_changes_hist": {},
            "sawtooth_by_tick": {t: [] for t in range(10)},
            "tier_rfq": {t: 0 for t in (5, 10, 15, 20, 25, 50)},
            "tier_won": {t: 0 for t in (5, 10, 15, 20, 25, 50)},
            "tier_pos_util": {t: [] for t in (5, 10, 15, 20, 25, 50)},
            "block_rfq": {b: 0 for b in range(8)},
            "block_won": {b: 0 for b in range(8)},
            "block_markup": {b: [] for b in range(8)},
            # Stage-3 mechanism counters (scalars so the harness exports them)
            "n_fade_trades": 0, "n_fade_lots": 0, "n_slice_trades": 0, "n_slice_lots": 0,
            "n_e3_guard_ticks": 0, "n_e3_ticks": 0,
        }
        self.prev_base_px = None

    @staticmethod
    def _pava(y, w):
        n = len(y)
        v = list(y)
        weights = list(w)
        block_len = [1] * n
        i = 0
        while i < len(v) - 1:
            if v[i] < v[i + 1]:
                w_comb = weights[i] + weights[i + 1]
                v[i] = (v[i] * weights[i] + v[i + 1] * weights[i + 1]) / max(1e-9, w_comb)
                weights[i] = w_comb
                block_len[i] += block_len[i + 1]
                v.pop(i + 1)
                weights.pop(i + 1)
                block_len.pop(i + 1)
                while i > 0 and v[i - 1] < v[i]:
                    i -= 1
                    w_comb = weights[i] + weights[i + 1]
                    v[i] = (v[i] * weights[i] + v[i + 1] * weights[i + 1]) / max(1e-9, w_comb)
                    weights[i] = w_comb
                    block_len[i] += block_len[i + 1]
                    v.pop(i + 1)
                    weights.pop(i + 1)
                    block_len.pop(i + 1)
            else:
                i += 1
        out = np.zeros(n)
        idx = 0
        for val, length in zip(v, block_len):
            out[idx:idx + length] = val
            idx += length
        return out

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
        self.W = np.zeros((n, len(bases)))
        for p in names:
            for b, a in res[p].items():
                self.W[self.ix[p], bi[b]] = a
        self.is_base = np.array([rules[p] is None for p in names], bool)
        P = market["products"]
        self.hard_long = np.array([float(P[p]["max_long"]) for p in names])
        self.hard_short = np.array([float(P[p]["max_short"]) for p in names])
        self.int_long = np.array([float(P[p].get("interval_max_long", P[p]["max_long"])) for p in names])
        self.int_short = np.array([float(P[p].get("interval_max_short", P[p]["max_short"])) for p in names])
        self.lot = np.array([float(P[p].get("lot_size", 1) or 1) for p in names])
        self.tick = np.array([float(P[p].get("tick_size", 0.01) or 0.01) for p in names])
        self.tradable = np.array([bool(P[p].get("tradable_against_exchange", True)) for p in names])
        self.liq = np.array([float(P[p].get("liquidity", 10000.0) or 10000.0) for p in names])
        self.kt = np.where(self.liq <= 3500.0, 0, np.where(self.liq <= 8000.0, 1, 2))
        groups = None
        if risk_groups is not None:
            try:
                groups = [(dict(g["weights"]), float(g.get("limit", 50)), float(g.get("interval_limit", 100)),
                           float(g.get("max_risk", 150))) for g in risk_groups(market)]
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
        self.g_hard = np.array([float(g[1]) for g in groups])
        self.g_int_limit = np.array([float(g[2]) for g in groups])
        self.prod_groups = [[(k, self.G[k, i]) for k in range(ng) if self.G[k, i] != 0.0] for i in range(n)]
        self.k = np.array([float(P[p].get("liquidity", 10000.0) or 10000.0) for p in names])
        self.hl = np.array([float(P[p].get("impact_half_life", 10.0) or 10.0) for p in names]) * 0.9     # A3
        self.fee_bps = np.array([1e4 * float(P[p].get("fee_rate", 0.0002) or 0.0002) for p in names])
        self.fm_idx = np.nonzero(~self.is_base)[0]
        self.est = FairEstimator(self.W, self.is_base, SIG_E_BPS, tau_sd=self.fair_tau_sd, guard=self.fair_guard) if self.fair_mode == "e3" else None
        self._diag_est = FairEstimator(self.W, self.is_base, SIG_E_BPS, tau_sd=self.fair_tau_sd, guard=self.fair_guard)
        self.own = [[] for _ in self.names]
        self.cool = np.full(len(self.names), -10**9)
        self._fcache = (None, None, None)
        self.fade_open, self.fade_log = {}, []

        loadings = np.sum(self.W[self.fm_idx, :] != 0, axis=0)
        self.probe_base_col = int(np.argmax(loadings))
        self.probe_base_idx = int(self.bcol[self.probe_base_col])

        self._update_caps(market)
        self.ready = True

    def _update_caps(self, market):
        r = intervals_left(market)
        if r is None:
            r = max(0, 400 - (self.iid or 1))
        if r <= self.tau:
            glide_factor = 1.0 + (self.cap_mult - 1.0) * (float(r) / max(1.0, float(self.tau)))
        else:
            glide_factor = self.cap_mult
            
        self.cap_long = self.soft_frac * np.minimum(self.int_long, self.hard_long * glide_factor)
        self.cap_short = self.soft_frac * np.minimum(self.int_short, self.hard_short * glide_factor)
        self.g_cap = self.soft_frac * np.minimum(self.g_int_limit, self.g_hard * glide_factor)

    def _roll(self, market):
        iid = market.get("interval_id")
        if iid != self.iid:
            for oid, (i, s) in self.cur_open.items():
                self.unres[oid] = (i, s, self.iid)
            self.cur_open = {}
            self.iid = iid
            keep = (iid or 0) - 3
            self.unres = {k: v for k, v in self.unres.items() if (v[2] or 0) >= keep}
            self.refs = {k: v for k, v in self.refs.items() if (v[5] if len(v) > 5 else 0) >= keep}

    def _vec_pos(self, portfolio):
        pos = np.zeros(len(self.names))
        for p, v in portfolio.get("positions", {}).items():
            i = self.ix.get(p)
            if i is not None:
                pos[i] = float(v)
        return pos

    def _halted(self, portfolio):
        if breach_count is None:
            return False
        try:
            return int(breach_count(portfolio)) >= self.stop_breaches
        except Exception:
            return False

    def _now_s(self, market):
        isec = float(market.get("interval_seconds", 5.0) or 5.0)
        tl = market.get("closes_at")
        left = min(max(float(tl) - _t.time(), 0.0), isec) if tl is not None else 0.0
        return float(market.get("interval_id") or 0) * isec + (isec - left)

    def _own_impact(self, now):
        out = np.zeros(len(self.names))
        for i, lst in enumerate(self.own):
            if not lst:
                continue
            h = self.hl[i]
            lst[:] = [(t, j) for t, j in lst if now - t < 6.0 * h]
            out[i] = sum(j * (2.0 ** (-(now - t) / h)) for t, j in lst)
        return out

    def on_fill(self, fill, portfolio, exchange):
        try:
            if fill.get("source") != "exchange":
                return
            i = self.ix.get(fill.get("product_id"))
            pb, pa = fill.get("price_before"), fill.get("price_after")
            if i is None or not pb or not pa:
                return
            pb_f, pa_f = float(pb), float(pa)
            jump = math.log(pa_f / pb_f)
            self.own[i].append((self._last_now, jump))

            fill_px = float(fill.get("price", pa_f))
            qty = float(fill.get("quantity", 1.0))
            walk_bps = abs((fill_px - pb_f) / pb_f * 1e4)
            expected_walk_bps = (qty + 1.0) / (2.0 * self.k[i]) * 1e4
            self.diag_walk_diffs.append((walk_bps, expected_walk_bps))
            if len(self.diag_fill_fields) < 3:
                self.diag_fill_fields.append({
                    "product": self.names[i], "price_before": pb_f, "price_after": pa_f,
                    "price": fill_px, "quantity": qty
                })

            fo = self.fade_open.get(i)
            if fo is not None and fo.get("price") is None:
                fo["price"] = fill_px

            if self.probe_spill and i == self.probe_base_idx and self.probe_pb is None:
                self.probe_pb = pb_f
                self.probe_pa = pa_f
        except Exception:
            self.stats["errors"] += 1

    def _fair(self, px, market):
        ivid = market.get("interval_id", 0)
        v = market.get("price_version")
        key = (ivid, v)
        if self._fcache[0] == key:
            return self._fcache[1], self._fcache[2]
        fair = np.where(self.is_base, px, self.W @ px[self.bcol])
        imp = np.zeros_like(px)
        self._disp_bps = None
        if self.est is not None:
            try:
                fair_scr = fair
                fair_e3, imp = self.est.estimate(px, self.bcol)
                self.stats["n_e3_ticks"] += 1
                if getattr(self.est, "last_frac", 0.0) > self.fair_guard:
                    self.stats["n_e3_guard_ticks"] += 1
                if self.e3_use == "ref":
                    fair = fair_e3                      # x behaviour
                else:
                    fair = fair_scr                     # quotes stay anchored to the screen reference
                    if self.e3_use == "cost":
                        self._disp_bps = np.log(np.maximum(fair_scr, 1e-6) / np.maximum(fair_e3, 1e-6)) * 1e4
                if self.diag:
                    self.diag_guard_ticks += 1
                    if getattr(self.est, "last_frac", 0.0) > self.fair_guard:
                        self.diag_guard_fires += 1
                    self.diag_base_impact_bps.extend(list(np.abs(imp[self.is_base]) * 1e4))
                    self.diag_form_impact_bps.extend(list(np.abs(imp[~self.is_base]) * 1e4))
            except Exception:
                self.stats["errors"] += 1
        elif self.diag:
            try:
                _, d_imp = self._diag_est.estimate(px, self.bcol)
                self.diag_guard_ticks += 1
                if getattr(self._diag_est, "last_frac", 0.0) > self.fair_guard:
                    self.diag_guard_fires += 1
                self.diag_base_impact_bps.extend(list(np.abs(d_imp[self.is_base]) * 1e4))
                self.diag_form_impact_bps.extend(list(np.abs(d_imp[~self.is_base]) * 1e4))
            except Exception:
                pass
        self._fcache = (key, fair, imp)
        return fair, imp

    def _room_ok(self, pos, i, s):
        f = self.fade_cap_frac
        new = pos[i] + s
        if s > 0 and new > f * self.hard_long[i]:
            return False
        if s < 0 and new < -f * self.hard_short[i]:
            return False
        for kk, w in self.prod_groups[i]:
            g0 = float(self.G[kk] @ pos)
            g1 = g0 + w * s
            if abs(g1) > f * self.g_hard[kk] and abs(g1) > abs(g0):
                return False
        return True

    def _fade_trades(self, market, pos, imp, own, closing):
        if not self.fade_on or closing or imp is None:
            return []
        g = (imp - own) * 1e4
        cand = [(abs(g[i]), i) for i in self.fm_idx
                if self.tradable[i] and abs(g[i]) >= self.fade_thr_bps
                and self.tick_g - self.cool[i] >= self.fade_cooldown_iv * 10]
        cand.sort(reverse=True)
        out = []
        is_avg = (self.size_mode == "avg")
        rho_val = 0.5 if self.size_mode == "roundtrip" else None
        for a, i in cand[: self.fade_max_per_call]:
            n = lots_for_edge(a - self.fade_safety_bps, self.k[i], fee_bps=self.fee_bps[i],
                              rho=rho_val, nmax=self.fade_max_lots, avg=is_avg)
            n = int(round_lot(n, self.lot[i]))
            if n < 1:
                continue
            s = -n if g[i] > 0 else +n
            if not self._room_ok(pos, i, s):
                continue
            pos[i] += s
            self.cool[i] = self.tick_g
            entry = {"iid": self.iid, "side": 1 if s > 0 else -1, "n": n, "g": float(g[i]), "price": None, "prod_idx": i}
            self.fade_open[i] = entry
            self.fade_log.append(entry)
            out.append((self.names[i], "BUY" if s > 0 else "SELL", float(n)))
        return out

    def _print_diagnostics(self, fair, px):
        if self.diag_printed:
            return
        self.diag_printed = True
        print("\n" + "=" * 75)
        print("DIAGNOSTICS REPORT (01_R6_1HR_ABLATION_PLAN / Gate G1)")
        print("=" * 75)
        cb_counts = list(self.diag_cb_per_iv.values())
        mean_cb = np.mean(cb_counts) if cb_counts else 0.0
        pv_counts = [len(s) for s in self.diag_pv_per_iv.values()]
        mean_pv = np.mean(pv_counts) if pv_counts else 0.0
        print(f"Update Stream: {mean_cb:.1f} callbacks/iv, {mean_pv:.1f} distinct price_versions/iv")
        print(f"Off-Grid Callbacks: {self.diag_off_grid} / {self.diag_total_cb} ({100.0 * self.diag_off_grid / max(1, self.diag_total_cb):.2f}%)")

        if self.diag_fill_fields:
            print(f"Fill Fields Present: price_before & price_after verified (Example: {self.diag_fill_fields[0]})")
        else:
            print("Fill Fields: no exchange fills recorded yet")

        if self.diag_base_impact_bps:
            b_arr = np.array(self.diag_base_impact_bps)
            f_arr = np.array(self.diag_form_impact_bps)
            b3 = float(np.mean(b_arr > 3.0)) * 100
            b6 = float(np.mean(b_arr > 6.0)) * 100
            b10 = float(np.mean(b_arr > 10.0)) * 100
            f3 = float(np.mean(f_arr > 3.0)) * 100
            f6 = float(np.mean(f_arr > 6.0)) * 100
            f10 = float(np.mean(f_arr > 10.0)) * 100
            print(f"Base Impact Share:   >3 bps: {b3:5.2f}% | >6 bps: {b6:5.2f}% | >10 bps: {b10:5.2f}%")
            print(f"Formula Impact Share: >3 bps: {f3:5.2f}% | >6 bps: {f6:5.2f}% | >10 bps: {f10:5.2f}%")
            guard_rate = (self.diag_guard_fires / max(1, self.diag_guard_ticks)) * 100
            print(f"Guard Firing Rate: {guard_rate:.2f}% ({self.diag_guard_fires}/{self.diag_guard_ticks} ticks)")

        if self.diag_decay_pairs:
            ratios = [r for _, _, r in self.diag_decay_pairs if not np.isnan(r) and not np.isinf(r)]
            if ratios:
                print(f"Decay Check (t+10 / t): mean ratio = {np.mean(ratios):.3f} (samples={len(ratios)})")
            else:
                print("Decay Check: no valid decay pairs")
        else:
            print("Decay Check: no base exceeded tau")

        if self.diag_walk_diffs:
            walk_errs = [abs(w - exp) / max(1e-4, exp) for w, exp in self.diag_walk_diffs]
            print(f"Realised Walk Agreement: mean rel error = {np.mean(walk_errs)*100:.2f}% (n={len(walk_errs)})")

        if self.probe_spill_results:
            alpha = float(np.median(self.probe_spill_results))
            print(f"Spill Probe Alpha: median ratio = {alpha:.4f} (samples={len(self.probe_spill_results)})")

        if self.fade_log:
            filled_fades = [f for f in self.fade_log if f.get("price") is not None]
            print(f"Fade Trades: {len(self.fade_log)} attempted, {len(filled_fades)} filled")
            if filled_fades:
                edges = []
                for f in filled_fades:
                    i = f["prod_idx"]
                    fair_i = fair[i]
                    side = f["side"]
                    px_fill = f["price"]
                    fee = self.fee_bps[i]
                    edge = side * (fair_i - px_fill) / fair_i * 1e4 - fee
                    edges.append(edge)
                pos_share = np.mean([e > 0 for e in edges]) * 100
                print(f"Mean Realised Edge per Fade: {np.mean(edges):.2f} bps | Positive Share: {pos_share:.1f}%")
        print("=" * 75 + "\n")

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            t0 = _t.perf_counter()
            if not self.ready:
                self._setup(market)
            self._roll(market)
            self._update_caps(market)
            if self._halted(portfolio):
                self.cur_open = {}
                return out
            self._last_now = self._now_s(market)
            if self.diag:
                self.diag_total_cb += 1
                iv = self.iid or 0
                self.diag_cb_per_iv[iv] = self.diag_cb_per_iv.get(iv, 0) + 1
                pv = market.get("price_version", 0)
                if iv not in self.diag_pv_per_iv:
                    self.diag_pv_per_iv[iv] = set()
                self.diag_pv_per_iv[iv].add(pv)
                isec = float(market.get("interval_seconds", 5.0) or 5.0)
                tl = market.get("closes_at")
                left = min(max(float(tl) - _t.time(), 0.0), isec) if tl is not None else 0.0
                step = (isec - left) / 0.5
                if abs(step - round(step)) > 0.25:
                    self.diag_off_grid += 1

            px = np.array([market["prices"][p] for p in self.names], float)
            fair, self.imp = self._fair(px, market)
            
            # Diagnostics for Ablation Run 1
            block = min(7, (self.iid or 0) // 50)
            pv = int(market.get("price_version", 0))
            tick = pv % 10
            if self.prev_base_px is not None:
                n_changed = int(np.sum(px[self.bcol] != self.prev_base_px))
                self.stats["ind_changes_hist"][n_changed] = self.stats["ind_changes_hist"].get(n_changed, 0) + 1
            self.prev_base_px = px[self.bcol].copy()
            gap_bps = np.abs(px[~self.is_base] - fair[~self.is_base]) / np.maximum(fair[~self.is_base], 1e-6) * 1e4
            self.stats["sawtooth_by_tick"][tick].append(float(np.mean(gap_bps)))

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
            iid_curr = self.iid or 1
            tick_curr = int(market.get("price_version", 0)) % 10
            P_b = px[self.bcol]

            # Ingest directional RFQs
            for o in orders:
                oid = o["order_id"]
                if oid not in self.seen_rfq_ids:
                    self.seen_rfq_ids.add(oid)
                    cust = o["customer_id"]
                    if cust in ("UU9Y", "FR3J", "CJ2K"):
                        d_k = 1.0
                    elif cust in ("TN8B", "TJ3G", "CE3M"):
                        d_k = -1.0
                    else:
                        d_k = 0.0
                    if d_k != 0.0:
                        sig_k = 1.0 if o["side"] == "BUY" else -1.0
                        m = self.ix.get(o["product_id"])
                        if m is not None:
                            if self.is_base[m]:
                                b_idx = int(np.where(self.bcol == m)[0][0])
                                c_k = np.zeros(len(self.bcol))
                                c_k[b_idx] = 1.0
                            else:
                                W_m = self.W[m, :]
                                a_m = W_m * P_b / max(1e-6, float(fair[m]))
                                denom = float(np.dot(a_m, a_m))
                                c_k = a_m / max(1e-9, denom)
                            self.rfq_history.append((iid_curr, tick_curr, d_k, sig_k, c_k))
            
            # Prune old RFQs beyond 5 intervals
            if len(self.rfq_history) > 600:
                self.rfq_history = [item for item in self.rfq_history if (iid_curr - item[0]) < 5]

            # Aggregate Base Drift D_b = sum mu_k * c_k
            D = np.zeros(len(self.bcol))
            for arr_iid, arr_tick, d_k, sig_k, c_k in self.rfq_history:
                age = float(iid_curr - arr_iid) + float(tick_curr - arr_tick) / 10.0
                if 0.0 <= age < 5.0:
                    mu_k = d_k * sig_k * self.kappa * (1.0 - age / 5.0)
                    D += mu_k * c_k

            # Project to product drift: f_j = a_j . D
            A = self.W * P_b[None, :] / np.maximum(fair[:, None], 1e-6)
            for b_idx, b_col_idx in enumerate(self.bcol):
                A[b_col_idx, :] = 0.0
                A[b_col_idx, b_idx] = 1.0
            prod_drift = A @ D
            self.last_prod_drift = prod_drift.copy()

            p_mono_cache = {}
            cands = []
            for o in orders:
                i = self.ix.get(o["product_id"])
                if i is None:
                    continue
                q = float(o["quantity"])
                sc = 1.0 if o["side"] == "BUY" else -1.0
                g = GROUP_OF.get(o["customer_id"], 2)
                lb = 0 if q <= 2 else (1 if q <= 4 else 2)
                kt = int(self.kt[i])
                bucket = (g, lb, kt)

                if bucket not in p_mono_cache:
                    w = self.quote_counts[bucket] + self.prior_a + self.prior_b
                    p_hat = (self.win_counts[bucket] + self.prior_a) / w
                    p_mono_cache[bucket] = self._pava(p_hat, w)
                p_mono = p_mono_cache[bucket]
                
                # W-projected drift gain
                e = -sc  # customer BUY -> dealer short (e = -1.0)
                g_bps = e * prod_drift[i] * 1e4
                if self._disp_bps is not None:
                    # "cost" mode: we trade at the screen reference but settle at the E3 fair, so a reference
                    # above fair is a gain when we sell (sc = +1) and a loss when we buy.
                    dsp = float(np.clip(self._disp_bps[i], -self.imp_cost_clip_bps, self.imp_cost_clip_bps))
                    g_bps += sc * self.imp_cost_lambda * dsp
                if g_bps < 0.0:
                    floor = self.margin - g_bps               # adverse: charge the drift
                else:
                    floor = self.margin - self.credit * g_bps # favourable: give back credit * g_bps

                # Inventory shadow cost (Run 4b ready)
                d = -sc
                if self.lam_inv > 0.0:
                    q_pos = pos[i]
                    c_lim = max(1.0, float(self.cap_long[i] if q_pos >= 0 else self.cap_short[i]))
                    shadow = d * self.lam_inv * np.sign(q_pos) * ((abs(q_pos) / c_lim) ** 2)
                else:
                    shadow = 0.0
                c = -g_bps + shadow

                surplus = (self.delta_bins - c) * p_mono
                best_idx = int(np.argmax(surplus))
                delta_star = float(self.delta_bins[best_idx])

                # Dither: on 10% of RFQs add U(-1, +1) bps so the slope is identified
                oid_h = hash(str(o["order_id"]))
                if oid_h % 10 == 0:
                    delta_star += ((oid_h // 10) % 2001 - 1000) / 1000.0

                markup = max(delta_star, floor)
                b_idx = int(np.clip(np.round((markup - (-10.0)) / 2.0), 0, len(self.delta_bins) - 1))

                if g == 2:
                    self.stats["noise_markups_by_block"][block].append(markup)
                    self.stats["noise_levels_by_block"][block].append(delta_star)

                exp_bps = markup + g_bps
                ref = float(fair[i])
                tier = int(self.hard_long[i])
                if ref <= 0:
                    continue
                cands.append((exp_bps * q * ref, o["order_id"], i, q, sc, markup, g, ref, bucket, b_idx, tier, block))
            
            cands.sort(key=lambda c: -c[0])
            acc_up = np.zeros_like(pos)
            acc_dn = np.zeros_like(pos)
            ghi_w, glo_w = ghi.copy(), glo.copy()
            self.cur_open = {}
            for _, oid, i, q, sc, markup, g, ref, bucket, b_idx, tier, block in cands:
                s = -q * sc  # customer BUY -> we sell -> short
                ok = True
                if s > 0:
                    if up[i] + acc_up[i] + s > self.cap_long[i]:
                        ok = False
                else:
                    if dn[i] + acc_dn[i] + s < -self.cap_short[i]:
                        ok = False
                gd = []
                if ok:
                    for k, w in self.prod_groups[i]:
                        d_hi = w * s if (w > 0) == (s > 0) else 0.0
                        d_lo = w * s if (w > 0) != (s > 0) else 0.0
                        if d_hi > 0 and ghi_w[k] + d_hi > self.g_cap[k]:
                            ok = False
                            break
                        if d_lo < 0 and glo_w[k] + d_lo < -self.g_cap[k]:
                            ok = False
                            break
                        gd.append((k, d_hi, d_lo))
                if not ok:
                    self.stats["guard_declined"] += 1
                    continue
                if s > 0:
                    acc_up[i] += s
                else:
                    acc_dn[i] += s
                for k, d_hi, d_lo in gd:
                    ghi_w[k] += d_hi
                    glo_w[k] += d_lo
                price = ref * (1.0 + sc * markup / 1e4)
                price = round_quote(price, self.tick[i], "BUY" if sc > 0 else "SELL")
                if price > 0:
                    out[oid] = float(price)
                    self.cur_open[oid] = (i, s)
                    self.refs[oid] = (ref, sc, bucket, b_idx, markup, self.iid or 0, tier, block)
                    self.stats["quoted"][g] += 1

            # count RFQs once per interval (first call of the interval sees them all)
            if self.stats.get("_counted_iid") != self.iid:
                self.stats["_counted_iid"] = self.iid
                for o in orders:
                    g_o = GROUP_OF.get(o["customer_id"], 2)
                    self.stats["rfq"][g_o] += 1
                    i_prod = self.ix.get(o["product_id"])
                    if i_prod is not None:
                        t_prod = int(self.hard_long[i_prod])
                        if t_prod in self.stats["tier_rfq"]:
                            self.stats["tier_rfq"][t_prod] += 1
                    self.stats["block_rfq"][block] += 1
                for t_val in (5, 10, 15, 20, 25, 50):
                    mask = (self.hard_long == t_val)
                    if np.any(mask):
                        u = float(np.mean(np.abs(pos[mask]) / np.maximum(self.cap_long[mask], 1e-6)))
                        self.stats["tier_pos_util"][t_val].append(u)
            self.stats["quote_calls"] += 1
            self.stats["max_quote_ms"] = max(self.stats["max_quote_ms"], (_t.perf_counter() - t0) * 1000.0)
        except Exception:
            self.stats["errors"] += 1
            return {o["order_id"]: None for o in orders}
        return out

    # ------------------------------------------------------------------ hedging (emergency only in v0)
    def hedge(self, market, portfolio):
        try:
            if not self.ready:
                self._setup(market)
            self._roll(market)
            pv = market.get("price_version")
            if pv is not None and getattr(self, "last_hedge_pv", None) == pv:
                return []
            self.last_hedge_pv = pv
            pos = self._vec_pos(portfolio)
            self._last_now = self._now_s(market)
            self.tick_g += 1
            self.hedge_calls_in_iv += 1
            closing = bool(market.get("closing"))
            trades = []
            px = np.array([market["prices"][p] for p in self.names], float)
            fair, imp = self._fair(px, market)
            own_imp = self._own_impact(self._last_now)

            if closing and self.diag:
                self._print_diagnostics(fair, px)
            if closing:
                if getattr(self, "closing_unwound", False):
                    return []
                self.closing_unwound = True
                # 1. Product excess above session hard limit
                for i in range(len(self.names)):
                    if not self.tradable[i]:
                        continue
                    p = pos[i]
                    target = None
                    if p > self.hard_long[i]:
                        target = self.hard_long[i]
                    elif p < -self.hard_short[i]:
                        target = -self.hard_short[i]
                    if target is None:
                        continue
                    qty = round_lot(abs(p - target), self.lot[i])
                    if qty > 0:
                        trades.append((self.names[i], "SELL" if p > target else "BUY", float(qty)))
                        pos[i] = target
                # 2. Group excess above session group limit
                g_pos = self.G @ pos
                for k in range(len(self.g_hard)):
                    lim = self.g_hard[k]
                    if abs(g_pos[k]) > lim:
                        excess = abs(g_pos[k]) - lim
                        sign = 1.0 if g_pos[k] > 0 else -1.0
                        for i in range(len(self.names)):
                            w = self.G[k, i]
                            if w * sign > 0 and self.tradable[i] and abs(pos[i]) > 0:
                                q_unwind = round_lot(min(excess / abs(w), abs(pos[i])), self.lot[i])
                                if q_unwind > 0:
                                    trades.append((self.names[i], "SELL" if sign > 0 else "BUY", float(q_unwind)))
                                    excess -= q_unwind * abs(w)
                                    pos[i] -= q_unwind * sign
                                    if excess <= 0:
                                        break
            else:
                # 1. Emergency unwind of any product exceeding interval limit
                emerg = set()
                for i in range(len(self.names)):
                    if not self.tradable[i]:
                        continue
                    p = pos[i]
                    lim_l = self.int_long[i]
                    lim_s = self.int_short[i]
                    target = None
                    if p > lim_l:
                        target = self.cap_long[i]
                    elif p < -lim_s:
                        target = -self.cap_short[i]
                    if target is None:
                        continue
                    qty = round_lot(abs(p - target), self.lot[i])
                    if qty > 0:
                        trades.append((self.names[i], "SELL" if p > target else "BUY", float(qty)))
                        emerg.add(i)

                # Sliced & Sign-Aware Planned Unwinds (A2, M3).
                # y fixes (x had: short side tested against cap_long; `hedge_calls_in_iv` never reset so the
                # non-sign-aware branch fired once per SESSION (never); sign-aware fired on every favourable
                # tick, so a 10-lot excess went out in about one interval; and the same product could also be
                # in the emergency list above). Now: at most one slice per product per interval, on the
                # correct side's cap, never together with an emergency trade in the same call.
                if self.slice_unwind:
                    r_iv = intervals_left(market) if intervals_left is not None else None
                    if r_iv is None:
                        r_iv = max(0, 400 - (self.iid or 1))
                    if r_iv <= self.tau:
                        isec = float(market.get("interval_seconds", 5.0) or 5.0)
                        tl = market.get("closes_at")
                        left = min(max(float(tl) - _t.time(), 0.0), isec) if tl is not None else 0.0
                        tick_in_iv = int((isec - left) / 0.5 + 1e-9)
                        for i in range(len(self.names)):
                            if not self.tradable[i] or i in emerg:
                                continue
                            if self.slice_done.get(i) == self.iid:
                                continue
                            p = pos[i]
                            cap_i = self.cap_long[i] if p > 0 else self.cap_short[i]
                            ex = max(0.0, abs(p) - cap_i)
                            if ex <= 0.0:
                                continue
                            n_slice = math.ceil(ex / max(1, r_iv))
                            if self.sign_aware:
                                d_imp = (imp[i] - own_imp[i]) if imp is not None else 0.0
                                # screen above fair (d_imp > 0): selling a long is favourable; below: buying a short
                                fav = (d_imp >= 1e-4) if p > 0 else (d_imp <= -1e-4)
                                do_unwind = bool(fav or tick_in_iv >= 8)
                            else:
                                do_unwind = True
                            if do_unwind:
                                qty = round_lot(min(ex, n_slice), self.lot[i])
                                if qty > 0:
                                    side = "SELL" if p > 0 else "BUY"
                                    trades.append((self.names[i], side, float(qty)))
                                    pos[i] += (-qty if p > 0 else qty)
                                    self.slice_done[i] = self.iid
                                    self.stats["n_slice_trades"] += 1
                                    self.stats["n_slice_lots"] += int(qty)

                # M2: Formula-Gap Fade
                if self.fade_on:
                    fade_acts = self._fade_trades(market, pos, imp, own_imp, closing)
                    if fade_acts:
                        trades.extend(fade_acts)
                        self.stats["n_fade_trades"] += len(fade_acts)
                        self.stats["n_fade_lots"] += int(sum(a[2] for a in fade_acts))

                # Spill Probe (probe_spill=True): BUY 10 on base with highest loading at interval 5
                if self.probe_spill and (self.iid or 0) == 5 and not self.probe_spill_done:
                    self.probe_spill_done = True
                    self.probe_start_tick = self.tick_g
                    b_prod = self.names[self.probe_base_idx]
                    self.probe_f_before = px.copy()
                    trades.append((b_prod, "BUY", 10.0))

                if self.probe_spill_done and self.probe_start_tick is not None and self.probe_pb is not None:
                    elapsed = self.tick_g - self.probe_start_tick
                    if 1 <= elapsed <= 10:
                        jump = math.log(self.probe_pa / self.probe_pb)
                        b_col = self.probe_base_col
                        b_idx = self.probe_base_idx
                        S_b = px[b_idx]
                        for j in self.fm_idx:
                            w_jb = self.W[j, b_col]
                            if abs(w_jb) > 1e-6:
                                F_j = fair[j]
                                a_jb = w_jb * S_b / max(1e-6, F_j)
                                ln_move = math.log(px[j] / max(1e-6, self.probe_f_before[j]))
                                ratio = ln_move / max(1e-6, a_jb * jump)
                                self.probe_spill_results.append(ratio)

                # 2. Run 5 Exchange Overlay: gated directional trading
                if self.overlay_enabled and self.last_prod_drift is not None:
                    r = intervals_left(market)
                    if r is not None and r > 10:
                        curr_iid = self.iid or 1
                        n = self.overlay_n
                        g_pos = self.G @ pos
                        for j in range(len(self.names)):
                            if not self.tradable[j]:
                                continue
                            if curr_iid - self.last_overlay_iid.get(j, -999) < 4:
                                continue
                            f_j = self.last_prod_drift[j]
                            k_j = max(100.0, float(self.liq[j]))
                            c_fee = 2.0  # fee_rate 0.0002 * 1e4
                            c_impact = (n + 1.0) / (2.0 * k_j) * 1e4
                            c1 = c_fee + c_impact
                            thresh = 2.0 * c1 + self.overlay_buffer
                            if 0.84 * abs(f_j) * 1e4 > thresh:
                                side = "BUY" if f_j > 0.0 else "SELL"
                                delta = n if side == "BUY" else -n
                                if side == "BUY" and pos[j] + n > self.cap_long[j]:
                                    continue
                                if side == "SELL" and pos[j] - n < -self.cap_short[j]:
                                    continue
                                g_ok = True
                                for k, w in self.prod_groups[j]:
                                    if abs(g_pos[k] + w * delta) > self.g_cap[k]:
                                        g_ok = False
                                        break
                                if not g_ok:
                                    continue
                                qty = round_lot(n, self.lot[j])
                                if qty > 0:
                                    trades.append((self.names[j], side, float(qty)))
                                    self.last_overlay_iid[j] = curr_iid
                                    pos[j] += delta
                                    for k, w in self.prod_groups[j]:
                                        g_pos[k] += w * delta
                                    if len(trades) >= 50:
                                        break
            return trades[:200]
        except Exception:
            self.stats["errors"] += 1
            return []

    # ------------------------------------------------------------------ results
    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            self.unres.pop(oid, None)
            info = self.refs.get(oid)
            price = result.get("price")
            traded = bool(result.get("traded"))
            g = info[2][0] if info else 2
            tier = info[6] if (info and len(info) > 6) else None
            blk = info[7] if (info and len(info) > 7) else None
            if traded:
                self.stats["won"][g] += 1
                if tier is not None and tier in self.stats["tier_won"]:
                    self.stats["tier_won"][tier] += 1
                if blk is not None:
                    self.stats["block_won"][blk] = self.stats["block_won"].get(blk, 0) + 1
            elif price is not None and result.get("winner") is not None:
                self.stats["lost"][g] += 1
            else:
                self.stats["expired"][g] += 1

            if info:
                bucket = info[2]
                b_idx = info[3]
                m = info[4]
                self.quote_counts[bucket][b_idx] += 1.0
                if traded:
                    self.win_counts[bucket][b_idx] += 1.0
                    self.stats["markup_sum_won"][g] += m
                    if blk is not None:
                        self.stats["block_markup"][blk].append(m)
        except Exception:
            self.stats["errors"] += 1

