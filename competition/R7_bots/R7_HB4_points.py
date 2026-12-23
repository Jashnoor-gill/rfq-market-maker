"""R7_HB4_points: HB4. HB2 with the size-tiered volume bonus (4.0 / 3.0 / 2.5 bps by lot band) and vol_bonus 2.5: aims at the customer orders and notional rankings.
Only stdlib, numpy and rfq.sdk. Every callback is wrapped and never raises.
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
    1.64, 2.86, 1.12, 1.75, 1.38, 1.12, 0.80, 1.84, 2.04, 1.50,
    1.11, 1.42, 1.67, 0.97, 1.95, 2.32, 1.02, 1.07, 1.63, 3.54,
    1.39, 1.02, 1.23, 1.23, 3.04, 1.49, 1.66, 1.21, 1.78, 1.04,
    1.72, 1.42, 0.93, 1.33, 3.00, 1.33, 1.27, 1.27, 1.00, 2.96,
    1.97, 4.15, 1.52, 1.23, 1.06, 1.27, 0.94, 1.16, 0.93, 1.54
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
    "K001": "LAST_PRICE",
    "K002": "LAST_PRICE",
    "K003": "LAST_PRICE",
    "K004": "LAST_PRICE",
    "K005": "LAST_PRICE",
    "K006": "LAST_PRICE",
    "K007": "LAST_PRICE",
    "K008": "LAST_PRICE",
    "K009": "LAST_PRICE",
    "K010": "LAST_PRICE",
    "K011": "LAST_PRICE",
    "K012": "LAST_PRICE",
    "K013": "LAST_PRICE",
    "K014": "LAST_PRICE",
    "K015": "LAST_PRICE",
    "K016": "LAST_PRICE",
    "K017": "LAST_PRICE",
    "K018": "LAST_PRICE",
    "K019": "LAST_PRICE",
    "K020": "LAST_PRICE",
    "K021": "LAST_PRICE",
    "K022": "LAST_PRICE",
    "K023": "LAST_PRICE",
    "K024": "LAST_PRICE",
    "K025": "LAST_PRICE",
    "K026": "LAST_PRICE",
    "K027": "LAST_PRICE",
    "K028": "LAST_PRICE",
    "K029": "LAST_PRICE",
    "K030": "LAST_PRICE",
    "K031": "LAST_PRICE",
    "K032": "LAST_PRICE",
    "K033": "LAST_PRICE",
    "K034": "LAST_PRICE",
    "K035": "LAST_PRICE",
    "K036": "LAST_PRICE",
    "K037": "LAST_PRICE",
    "K038": "LAST_PRICE",
    "K039": "LAST_PRICE",
    "K040": "LAST_PRICE",
    "K041": "LAST_PRICE",
    "K042": "LAST_PRICE",
    "K043": "LAST_PRICE",
    "K044": "LAST_PRICE",
    "K045": "LAST_PRICE",
    "K046": "LAST_PRICE",
    "K047": "LAST_PRICE",
    "K048": "LAST_PRICE",
    "K049": "LAST_PRICE",
    "K050": "LAST_PRICE",
    "K051": "2*K033",
    "K052": "2*K014",
    "K053": "0.25*K027 + 0.5*K001 + 2*K051 + 0.25*K028",
    "K054": "K049 + 2*K030",
    "K055": "2*K012 + K024 + 0.25*K045 + 0.25*K051",
    "K056": "2*K052 + 0.25*K027 + 2*K036 + 1.5*K032",
    "K057": "0.5*K028 + 0.5*K041 + 0.25*K051",
    "K058": "2*K050 + 1.5*K048 + 2*K024 + 0.25*K002 + 1.5*K054",
    "K059": "2*K021",
    "K060": "K033 + 1.5*K049",
    "K061": "0.5*K007",
    "K062": "2*K011 + 0.25*K048 + K056 + 1.5*K034 + 1.5*K029",
    "K063": "2*K031 + 1.5*K037 + 1.5*K045",
    "K064": "K037 + K005 + 0.5*K054 + 0.25*K043",
    "K065": "2*K063",
    "K066": "1.5*K049 + 0.5*K040 + 2*K020 + 1.5*K035 + K032",
    "K067": "0.25*K057 + 2*K014 + 0.25*K027 + 2*K011 + 2*K018",
    "K068": "0.5*K017 + 2*K028 + K061",
    "K069": "0.25*K057 + 1.5*K037",
    "K070": "K031 + 0.5*K032 + 0.5*K043 + 1.5*K020 + 1.5*K069",
    "K071": "1.5*K018 + K027 + 0.25*K047 + 1.5*K049 + 0.25*K002",
    "K072": "0.25*K006 + 0.5*K025 + 2*K039 + K062 + 1.5*K005",
    "K073": "1.5*K012",
    "K074": "1.5*K028 + 1.5*K039",
    "K075": "3*K049",
    "K076": "2*K030 + 1.5*K023 + K016 + 0.25*K050 + 0.25*K008",
    "K077": "1.5*K023",
    "K078": "0.5*K028 + 0.5*K017 + 0.25*K001 + K016",
    "K079": "0.5*K035 + 0.5*K033 + 0.25*K031 + 2*K029",
    "K080": "2*K003 + 0.25*K034 + 0.25*K020 + 2*K014 + 0.25*K012",
    "K081": "2*K052 + 1.5*K044 + 0.25*K012 + 0.25*K026 + 1.5*K040",
    "K082": "K043 + 0.25*K024",
    "K083": "0.5*K081 + 0.5*K073",
    "K084": "0.25*K027 + 0.5*K011",
    "K085": "2*K040 + 0.5*K027 + 0.25*K051 + 0.5*K066 + 2*K033",
    "K086": "0.25*K047 + 0.5*K013 + K050 + K042 + 2*K038",
    "K087": "1.5*K038 + 0.5*K023 + 0.5*K076 + 0.5*K007 + K020",
    "K088": "2*K010 + 0.25*K031 + 0.25*K019",
    "K089": "0.25*K042 + 0.25*K051",
    "K090": "1.5*K026",
    "K091": "0.25*K088 + 0.5*K083",
    "K092": "0.5*K013",
    "K093": "K041 + 2*K057",
    "K094": "1.5*K078 + 2*K039 + 1.5*K062 + 0.5*K028",
    "K095": "0.5*K033 + 0.25*K006 + K007 + K005",
    "K096": "2*K047 + 0.5*K005 + 2*K024 + 2*K037 + K043",
    "K097": "0.25*K008 + 2*K036 + 0.5*K012 + 0.25*K024",
    "K098": "K021 + 0.25*K031 + K020",
    "K099": "0.25*K043 + K007 + K050 + 0.5*K026 + 0.5*K039",
    "K100": "3*K018",
    "K101": "0.5*K029 + K027 + K019",
    "K102": "1.5*K041 + 0.5*K087 + 2*K048 + 0.5*K012 + 2*K039",
    "K103": "2*K050 + K010 + 2*K001 + K078 + 2*K026",
    "K104": "2*K096 + 1.5*K012 + 0.25*K054 + 0.5*K018",
    "K105": "2*K069",
    "K106": "1.5*K044",
    "K107": "0.25*K013 + 2*K005",
    "K108": "0.25*K019 + 0.25*K061",
    "K109": "1.5*K002 + 1.5*K026 + 2*K090 + 2*K012 + 0.25*K062",
    "K110": "0.5*K032 + 0.5*K050 + 1.5*K048",
    "K111": "1.5*K004",
    "K112": "K083 + 2*K021 + 1.5*K024",
    "K113": "0.25*K015 + 2*K006 + 0.25*K037 + 0.5*K104 + K036",
    "K114": "0.5*K038 + 2*K002 + 0.5*K027",
    "K115": "0.25*K012 + 2*K017 + 0.25*K032",
    "K116": "0.25*K051 + 0.25*K025",
    "K117": "0.5*K015 + K025 + K006",
    "K118": "3*K022",
    "K119": "0.25*K103 + K037",
    "K120": "0.5*K018 + 0.25*K113 + 0.5*K010 + 1.5*K012 + K088",
    "K121": "0.25*K032 + 1.5*K039 + 2*K001",
    "K122": "1.5*K008",
    "K123": "0.25*K023 + 1.5*K019 + 2*K022",
    "K124": "1.5*K041 + 2*K053 + 0.5*K033 + K018",
    "K125": "3*K003",
    "K126": "0.5*K110 + 2*K047",
    "K127": "3*K045",
    "K128": "1.5*K011 + 2*K049 + 0.25*K045 + 1.5*K047",
    "K129": "1.5*K001 + 0.25*K006 + 0.25*K017 + 0.5*K038",
    "K130": "1.5*K023 + 2*K019",
    "K131": "K037 + 1.5*K032 + 2*K017",
    "K132": "K011 + 2*K015",
    "K133": "K047 + 1.5*K016",
    "K134": "1.5*K032 + 0.25*K020 + 2*K074 + 0.25*K042 + 0.5*K004",
    "K135": "1.5*K025 + 0.25*K005 + 0.5*K094",
    "K136": "0.5*K094",
    "K137": "0.25*K052 + K046",
    "K138": "1.5*K025 + K015 + 0.5*K102 + 0.5*K129",
    "K139": "1.5*K048 + 1.5*K019 + 1.5*K002 + 1.5*K055 + K122",
    "K140": "2*K119 + 2*K030 + 1.5*K011 + 0.25*K103 + K080",
    "K141": "1.5*K010 + 1.5*K111 + 0.5*K108 + 1.5*K033",
    "K142": "1.5*K007 + K046 + 0.25*K047 + 0.5*K013",
    "K143": "2*K034",
    "K144": "1.5*K050 + 1.5*K027 + 0.5*K002 + K010 + 1.5*K036",
    "K145": "3*K039",
    "K146": "K079 + 2*K046 + 1.5*K033 + K065",
    "K147": "3*K030",
    "K148": "1.5*K005",
    "K149": "3*K011",
    "K150": "0.5*K040 + 1.5*K005",
    "K151": "2*K007 + K002",
    "K152": "0.5*K033 + K124 + 2*K015",
    "K153": "K019 + 2*K004 + 0.25*K039 + 0.25*K021",
    "K154": "0.25*K014 + 0.25*K024",
    "K155": "0.5*K035 + 0.5*K118 + 0.25*K029 + 1.5*K039 + 0.25*K016",
    "K156": "3*K093",
    "K157": "2*K047",
    "K158": "0.5*K147",
    "K159": "1.5*K021 + 0.5*K005 + 0.5*K023 + 0.5*K111",
    "K160": "2*K009 + 2*K029 + K043 + 2*K027",
    "K161": "2*K004 + K027 + 0.5*K011 + 0.5*K035",
    "K162": "0.25*K017 + 1.5*K042 + 0.5*K013 + 0.25*K005 + 0.5*K009",
    "K163": "1.5*K061 + 1.5*K021",
    "K164": "K101 + 0.25*K027 + 0.25*K002 + K018 + 0.5*K025",
    "K165": "1.5*K013 + 0.5*K019",
    "K166": "0.5*K064 + K018",
    "K167": "0.5*K012 + 0.5*K037 + 2*K003 + K038 + 1.5*K009",
    "K168": "2*K120 + 0.5*K024 + 0.5*K109",
    "K169": "3*K050",
    "K170": "0.25*K026 + 1.5*K030 + K027 + K041",
    "K171": "K025 + K030 + 0.25*K047",
    "K172": "2*K037",
    "K173": "2*K156 + 0.5*K020 + 1.5*K041 + 0.25*K142 + 0.25*K002",
    "K174": "K035 + 0.5*K032 + 1.5*K001 + 2*K118 + 2*K027",
    "K175": "2*K017 + 2*K022 + 0.25*K163",
    "K176": "3*K049",
    "K177": "0.25*K030 + 0.25*K003 + 1.5*K046 + 0.25*K047",
    "K178": "1.5*K048",
    "K179": "0.25*K022 + 0.5*K044 + 0.25*K001",
    "K180": "3*K031",
    "K181": "0.5*K017 + K030",
    "K182": "1.5*K023 + 2*K037",
    "K183": "1.5*K001 + 0.5*K032 + 0.5*K049",
    "K184": "1.5*K129 + 0.5*K026 + 0.25*K003 + 0.25*K045",
    "K185": "2*K045",
    "K186": "1.5*K007 + K014",
    "K187": "1.5*K024",
    "K188": "K156 + 1.5*K039 + 1.5*K051 + 0.5*K023",
    "K189": "2*K021 + 1.5*K151",
    "K190": "2*K048 + 0.5*K070 + 0.25*K156 + 0.5*K012",
    "K191": "1.5*K077 + 0.5*K020 + 0.25*K102",
    "K192": "K085 + 2*K043",
    "K193": "2*K110 + 2*K040 + 0.25*K035 + 0.5*K001",
    "K194": "3*K044",
    "K195": "0.25*K016 + 1.5*K018",
    "K196": "0.25*K015 + 0.5*K066 + 2*K043 + 0.25*K042 + 1.5*K003",
    "K197": "2*K005 + 0.5*K015 + 0.25*K021 + 1.5*K017",
    "K198": "2*K076 + 0.25*K012 + 0.25*K015 + 0.25*K037 + 0.5*K048",
    "K199": "0.25*K036 + 0.25*K045",
    "K200": "0.5*K072",
    "K201": "0.5*K046",
    "K202": "1.5*K049 + 0.25*K004 + 0.25*K035 + 0.5*K136",
    "K203": "2*K050 + 2*K011 + 0.5*K035 + 0.25*K051",
    "K204": "2*K009 + 0.25*K102 + 1.5*K020 + 0.25*K043 + 1.5*K039",
    "K205": "0.25*K005 + 2*K007 + 0.5*K118 + 2*K013 + 0.25*K046",
    "K206": "2*K049 + K202 + 2*K015",
    "K207": "0.25*K028 + K045 + K174 + 0.25*K027 + 0.5*K020",
    "K208": "2*K161",
    "K209": "1.5*K019 + 1.5*K006 + 1.5*K190",
    "K210": "0.5*K003",
    "K211": "K145 + K037 + 0.25*K022",
    "K212": "K017 + K019 + K038 + 0.25*K010",
    "K213": "1.5*K047 + 0.25*K028 + 0.5*K022 + 1.5*K039",
    "K214": "0.5*K020 + 0.25*K013 + 0.5*K129 + 2*K014 + K048",
    "K215": "1.5*K032",
    "K216": "1.5*K012 + 1.5*K003",
    "K217": "1.5*K063",
    "K218": "K007 + 2*K009",
    "K219": "K044 + K101",
    "K220": "0.25*K049 + 2*K047",
    "K221": "0.5*K052",
    "K222": "K040 + 0.5*K036 + 0.25*K016 + 1.5*K007",
    "K223": "3*K046",
    "K224": "2*K221 + K022 + K025 + 0.5*K039 + K013",
    "K225": "2*K017 + 0.25*K042 + K033 + 0.25*K024",
    "K226": "0.5*K021 + 0.25*K026",
    "K227": "2*K011 + 0.5*K035",
    "K228": "2*K021 + 2*K175",
    "K229": "K033 + 0.5*K018 + 0.5*K030 + 0.25*K046 + 2*K138",
    "K230": "2*K038 + 0.5*K071",
    "K231": "K014 + 0.5*K044 + 1.5*K028 + 1.5*K055",
    "K232": "0.5*K005 + 0.5*K019 + 2*K227 + 2*K012 + 1.5*K027",
    "K233": "0.5*K012 + 0.25*K037 + 1.5*K017 + 0.5*K095 + K129",
    "K234": "K015 + 0.5*K030",
    "K235": "1.5*K007 + 0.5*K200 + 0.25*K049 + K162 + 1.5*K024",
    "K236": "2*K014 + 0.25*K008 + 0.25*K047",
    "K237": "1.5*K114 + 2*K035 + K045",
    "K238": "2*K007",
    "K239": "0.5*K026 + 2*K031 + 0.25*K008 + 2*K045 + 2*K037",
    "K240": "2*K175 + 1.5*K084 + 2*K094",
    "K241": "0.5*K001 + K008 + 0.5*K016 + 2*K044",
    "K242": "0.25*K034 + K119 + 2*K038",
    "K243": "2*K206 + 1.5*K044",
    "K244": "0.5*K038 + 1.5*K039",
    "K245": "1.5*K041",
    "K246": "0.5*K029 + 1.5*K045 + 1.5*K007 + 2*K005 + K071",
    "K247": "1.5*K040 + 2*K003",
    "K248": "K036 + 2*K009 + 0.25*K084",
    "K249": "0.5*K034 + 1.5*K030 + 2*K040 + 2*K133",
    "K250": "2*K048",
    "K251": "3*K029",
    "K252": "1.5*K036 + 1.5*K024 + 0.5*K039",
    "K253": "1.5*K136",
    "K254": "3*K038",
    "K255": "1.5*K049",
    "K256": "0.5*K033",
    "K257": "1.5*K039 + 0.25*K011 + 0.25*K012",
    "K258": "0.5*K008 + K032 + 1.5*K042",
    "K259": "2*K006 + 0.25*K005 + 0.25*K099 + K105 + 0.25*K023",
    "K260": "0.25*K109 + 1.5*K039",
    "K261": "0.25*K023 + 0.25*K005 + 0.5*K013 + 0.25*K046 + 2*K079",
    "K262": "1.5*K050 + 1.5*K016 + K030 + K004 + 0.5*K005",
    "K263": "0.5*K047",
    "K264": "3*K017",
    "K265": "0.5*K001",
    "K266": "0.5*K072 + 0.5*K151 + K219",
    "K267": "0.25*K030 + 0.5*K013 + 0.5*K229 + 1.5*K035 + 1.5*K191",
    "K268": "K046 + K266 + 0.5*K228",
    "K269": "0.5*K175",
    "K270": "1.5*K020 + 1.5*K032",
    "K271": "K076 + K013 + 1.5*K040 + K021 + K042",
    "K272": "0.25*K025 + 0.25*K005 + 0.25*K019 + K004",
    "K273": "1.5*K006",
    "K274": "1.5*K036 + 0.5*K032",
    "K275": "0.5*K049 + 0.5*K023 + 0.5*K027 + K042",
    "K276": "2*K006",
    "K277": "2*K024 + 0.25*K041 + 1.5*K003 + 2*K005",
    "K278": "2*K010",
    "K279": "0.25*K033 + 0.25*K032 + 0.25*K010 + 0.25*K023",
    "K280": "2*K028 + 2*K014",
    "K281": "2*K022",
    "K282": "K006 + 1.5*K108 + 2*K014",
    "K283": "2*K022 + 2*K146 + 2*K040",
    "K284": "K034 + 1.5*K173 + 0.5*K030 + 1.5*K027",
    "K285": "K039 + 0.5*K281 + 1.5*K007 + 2*K085",
    "K286": "2*K015 + 2*K034",
    "K287": "0.5*K049 + 2*K048 + 0.25*K038",
    "K288": "0.25*K001 + 0.25*K002 + 2*K022 + 0.25*K047",
    "K289": "0.5*K035 + 0.5*K036 + 1.5*K014",
    "K290": "2*K017 + 0.5*K207 + 1.5*K009",
    "K291": "0.5*K033 + 0.5*K022 + K006",
    "K292": "2*K034",
    "K293": "0.5*K012 + 2*K015 + 2*K044 + 0.25*K009",
    "K294": "3*K027",
    "K295": "K007 + 0.25*K032 + 0.5*K020",
    "K296": "1.5*K289 + 0.5*K037 + 2*K019 + 0.25*K030",
    "K297": "2*K151",
    "K298": "0.25*K015 + 0.5*K268 + 1.5*K033 + 1.5*K002 + 0.5*K001",
    "K299": "K012 + 2*K017 + 0.5*K039",
    "K300": "2*K043",
}
# RULES-END

# Fallback copy of the risk groups (used only if rfq.sdk.risk_groups is unavailable): (weights, session limit, interval limit, max_risk)
GROUPS_FALLBACK = [
    ({'K103': 2.25, 'K184': 2.25, 'K121': 2.0}, 50, 100, 150),
    ({'K237': 3.0, 'K114': 2.0, 'K297': 2.0}, 50, 100, 150),
    ({'K125': 3.0, 'K080': 2.0, 'K140': 2.0}, 50, 100, 150),
    ({'K208': 4.0, 'K141': 2.25, 'K153': 2.0}, 50, 100, 150),
    ({'K107': 2.0, 'K197': 2.0, 'K246': 2.0}, 50, 100, 150),
    ({'K113': 2.0, 'K259': 2.0, 'K276': 2.0}, 50, 100, 150),
    ({'K297': 4.0, 'K189': 3.0, 'K151': 2.0}, 50, 100, 150),
    ({'K122': 1.5, 'K139': 1.5, 'K241': 1.0}, 50, 100, 150),
    ({'K160': 2.0, 'K204': 2.0, 'K218': 2.0}, 50, 100, 150),
    ({'K168': 5.0, 'K120': 2.5, 'K088': 2.0}, 50, 100, 150),
    ({'K240': 6.75, 'K232': 4.0, 'K094': 3.0}, 50, 100, 150),
    ({'K168': 4.38, 'K139': 3.0, 'K231': 3.0}, 50, 100, 150),
    ({'K205': 2.0, 'K165': 1.5, 'K224': 1.0}, 50, 100, 150),
    ({'K240': 12.0, 'K094': 6.0, 'K253': 4.5}, 50, 100, 150),
    ({'K243': 4.0, 'K132': 2.0, 'K152': 2.0}, 50, 100, 150),
    ({'K240': 3.0, 'K249': 3.0, 'K198': 2.0}, 50, 100, 150),
    ({'K240': 5.5, 'K228': 4.0, 'K264': 3.0}, 50, 100, 150),
    ({'K100': 3.0, 'K067': 2.0, 'K071': 1.5}, 50, 100, 150),
    ({'K130': 2.0, 'K296': 2.0, 'K123': 1.5}, 50, 100, 150),
    ({'K066': 2.0, 'K285': 2.0, 'K204': 1.62}, 50, 100, 150),
    ({'K228': 2.75, 'K059': 2.0, 'K112': 2.0}, 50, 100, 150),
    ({'K174': 6.0, 'K207': 6.0, 'K228': 4.0}, 50, 100, 150),
    ({'K267': 3.92, 'K198': 3.0, 'K191': 2.41}, 50, 100, 150),
    ({'K104': 4.0, 'K058': 2.0, 'K096': 2.0}, 50, 100, 150),
    ({'K229': 3.0, 'K135': 1.5, 'K138': 1.5}, 50, 100, 150),
    ({'K109': 4.5, 'K168': 2.25, 'K103': 2.0}, 50, 100, 150),
    ({'K294': 3.0, 'K207': 2.25, 'K160': 2.0}, 50, 100, 150),
    ({'K284': 9.0, 'K173': 6.0, 'K134': 3.0}, 50, 100, 150),
    ({'K240': 4.5, 'K261': 4.0, 'K283': 4.0}, 50, 100, 150),
    ({'K198': 4.0, 'K058': 3.0, 'K147': 3.0}, 50, 100, 150),
    ({'K283': 8.5, 'K146': 4.25, 'K065': 4.0}, 50, 100, 150),
    ({'K240': 4.5, 'K094': 2.25, 'K253': 1.69}, 50, 100, 150),
    ({'K152': 9.0, 'K284': 9.0, 'K124': 8.5}, 50, 100, 150),
    ({'K240': 4.5, 'K094': 2.25, 'K143': 2.0}, 50, 100, 150),
    ({'K237': 2.0, 'K066': 1.5, 'K267': 1.5}, 50, 100, 150),
    ({'K240': 6.0, 'K094': 3.0, 'K253': 2.25}, 50, 100, 150),
    ({'K283': 6.0, 'K104': 4.0, 'K065': 3.0}, 50, 100, 150),
    ({'K254': 3.0, 'K086': 2.0, 'K230': 2.0}, 50, 100, 150),
    ({'K240': 4.0, 'K134': 3.0, 'K145': 3.0}, 50, 100, 150),
    ({'K285': 4.5, 'K085': 2.25, 'K192': 2.25}, 50, 100, 150),
    ({'K284': 20.25, 'K173': 13.5, 'K156': 6.0}, 50, 100, 150),
    ({'K162': 1.5, 'K235': 1.5, 'K258': 1.5}, 50, 100, 150),
    ({'K104': 2.0, 'K192': 2.0, 'K196': 2.0}, 50, 100, 150),
    ({'K194': 3.0, 'K241': 2.0, 'K293': 2.0}, 50, 100, 150),
    ({'K283': 6.0, 'K065': 3.0, 'K127': 3.0}, 50, 100, 150),
    ({'K283': 4.0, 'K223': 3.0, 'K146': 2.0}, 50, 100, 150),
    ({'K104': 4.0, 'K096': 2.0, 'K113': 2.0}, 50, 100, 150),
    ({'K193': 3.0, 'K209': 3.0, 'K102': 2.0}, 50, 100, 150),
    ({'K243': 7.0, 'K206': 3.5, 'K075': 3.0}, 50, 100, 150),
    ({'K169': 3.0, 'K058': 2.0, 'K103': 2.0}, 50, 100, 150),
]

INFORMED = ("VE4H", "XC0Y", "YW1W")
WRONG_WAY = ("GN9K", "GW3U", "VS9Y")
GROUP_OF = {c: 0 for c in INFORMED}
GROUP_OF.update({c: 1 for c in WRONG_WAY})  # everything else: 2 (noise)

_TERM = re.compile(r"([+-]?)\s*(?:(\d+\.?\d*)\*)?(K\d{3})")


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
NOISE_IDS = ("OY0D", "UA9J", "FO6W", "UK4Z", "LG9T", "TC6O")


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
        soft_frac=1.0, cap_mult=2.0, tau=10, stop_breaches=8,
        prior_x_inf=0.537, prior_x_wrong=0.460, prior_n=1500.0, shrink=0.9,
        vol_bonus_bps=2.5, min_margin_bps=0.0, inv_bps=1.5,
        bin_lo=-30.0, bin_hi=70.0, bin_step=2.0, forget=0.9995, prior_w=3.0,
        use_events=True, event_infl=1.0,
        ovl_on=True, ovl_exit=0.5, ovl_buffer=3.0, ovl_nmax=20, ovl_cap_frac=0.9,
        ovl_cool_ticks=10, ovl_stop_iv=8, ovl_shrink=1.0, ovl_max_trades=60,
        vb_m_inf=1.0, vb_m_wrong=2.0, vb_m_noise=1.0, vb_tier=1, vb_t1=4.0, vb_t2=3.0, vb_t3=2.5,
        pw_floor=0.1, pw_slack=2.0, red_mult=2.0, red_gate=False, inv_group=False, capsort=False,
        ex_a=False, rel_on=False, rel_u=0.6, rel_frac=0.5, rel_hold=1.0, rel_shadow=6.0,
        rf_mode=0, rf_buf=2.0, chase_bps=0.0, prem_hi_mult=1.0, prem_hi_thr=8.0, ovl_size=1.0, ov_scope=0,
        diag=False,
        band=True, band_thr=None, band_nmax=40, band_cool=3, band_hyst=1, lim_margin=1.0,
        early=True, band_cap_early=0.7, gov_bc=4,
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
        self.vb_m = np.array([float(vb_m_inf), float(vb_m_wrong), float(vb_m_noise)])
        self.vb_tier, self.vb_t = int(vb_tier), (float(vb_t1), float(vb_t2), float(vb_t3))
        self.pw_floor, self.pw_slack = float(pw_floor), float(pw_slack)
        self.red_mult, self.red_gate = float(red_mult), bool(red_gate)
        self.inv_group, self.capsort = bool(inv_group), bool(capsort)
        self.ex_a, self.rel_on = bool(ex_a), bool(rel_on)
        self.rel_u, self.rel_frac, self.rel_hold, self.rel_shadow = float(rel_u), float(rel_frac), float(rel_hold), float(rel_shadow)
        self.rf_mode, self.rf_buf = int(rf_mode), float(rf_buf)
        self.chase_bps, self.prem_hi_mult, self.prem_hi_thr = float(chase_bps), float(prem_hi_mult), float(prem_hi_thr)
        self.ovl_size, self.ov_scope, self.diag = float(ovl_size), int(ov_scope), bool(diag)
        self.d32_open, self.d32_last = [], {}
        self.band, self.band_nmax, self.band_cool = bool(band), float(band_nmax), int(band_cool)
        self.band_thr = float(ovl_buffer) + 1.5 if band_thr is None else float(band_thr)
        self.band_hyst, self.lim_margin = float(band_hyst), (None if lim_margin is None else float(lim_margin))
        self.early, self.band_cap_early, self.gov_bc = bool(early), float(band_cap_early), int(gov_bc)
        self.last_band, self._om_iv, self._bc = {}, None, 0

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
                      "skipped_nosurplus": 0, "hits_done": 0, "rf_trades": 0, "rf_lots": 0, "rel_trades": 0, "rel_lots": 0}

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
        self.est = FairEstimator(self.W, self.is_base, SIG_E_BPS)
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
            self.orec[oid] = {"i": i, "sc": sc, "q": q, "ref": float(self.fair[i]), "mu": None, "iid": self.iid or 0,
                              "bucket": bucket}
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
                smax = np.sqrt((2.0 / np.pi) * self._sig2_win())          # tanh saturation
                D = smax * np.tanh(D / smax)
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
            s_pos = -q * sc                                    # our position change if filled
            g_bps = -sc * pd[ii] * 1e4                         # expected markout of that change, bps
            cap = np.where(s_pos > 0, self.cap_long[ii], self.cap_short[ii])
            u = np.minimum(np.abs(pos[ii]) / np.maximum(cap, 1e-9), 1.5)
            incr = (np.sign(pos[ii]) * s_pos) >= 0
            u_in = u
            if self.inv_group:                                 # idea 28: price group utilisation too (increasing side)
                gpos0 = self.G @ pos
                ug = np.zeros(len(ii))
                for kx in range(len(ii)):
                    for kk, w in self.prod_groups[ii[kx]]:
                        gp = float(gpos0[kk])
                        if gp * w * s_pos[kx] >= 0.0:
                            ug[kx] = max(ug[kx], min(abs(gp) / max(float(self.g_cap[kk]), 1e-9), 1.5))
                u_in = np.maximum(u, ug)
            red = self.red_mult                                # idea 25: credit on the reducing side (default 0.5)
            if self.red_gate:
                red = np.where(g_bps >= -2.0, self.red_mult, 0.5)
            c_inv = np.where(incr, self.inv_bps * u_in * u_in, -red * self.inv_bps * u * u)
            reserve = -g_bps + c_inv + self.min_margin
            Pm = self.pcurve[bk]
            if self.vb_tier:                                   # idea 24: bonus by lot size
                vbb = np.where(q <= 2.0, self.vb_t[0], np.where(q <= 4.0, self.vb_t[1], self.vb_t[2]))
            else:
                vbb = np.full(len(q), self.vb)
            vbv = vbb * self.vb_m[bk // 9]                     # idea 27 / 19: bonus by customer role (0 informed, 1 wrong-way, 2 noise)
            gain = self.mu[None, :] - reserve[:, None] + vbv[:, None]
            sur = gain * Pm
            nonin = (bk // 9) != 0
            sur_use = sur
            if self.pw_floor > 0.0:                            # idea 31: win-probability floor on non-informed RFQs
                sur_use = np.where((Pm >= self.pw_floor) | (~nonin)[:, None], sur, -1e18)
            bi = np.argmax(sur_use, axis=1)
            mu_star = self.mu[bi]
            ar = np.arange(len(bi))
            val = sur[ar, bi]
            if self.pw_floor > 0.0:
                sub = nonin & (val <= 0.0) & (gain[ar, bi] >= -self.pw_slack)
                val = np.where(sub, 1e-6, val)
            cands = []
            for k, (oid, rec) in enumerate(oo):
                if val[k] <= 0.0:
                    self.stats["skipped_nosurplus"] += 1
                    continue
                key = float(val[k] * q[k] * rec["ref"])
                if self.capsort:                               # idea 10: rank by value per unit of the scarcest capacity
                    i_ = rec["i"]
                    s_ = float(s_pos[k])
                    room_p = (self.cap_long[i_] - up[i_]) if s_ > 0 else (self.cap_short[i_] + dn[i_])
                    cons = 1.0 / max(float(room_p), 0.05)
                    for kk_, w_ in self.prod_groups[i_]:
                        room_g = (self.g_cap[kk_] - ghi[kk_]) if w_ * s_ > 0 else (self.g_cap[kk_] + glo[kk_])
                        cons = max(cons, abs(w_) / max(float(room_g), 0.05))
                    key = float(val[k] * rec["ref"]) / cons
                cands.append((key, oid, rec, float(mu_star[k]), float(s_pos[k])))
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
            if self.diag:
                self._d32_eval()
            pos = self._vec_pos(portfolio)
            closing = bool(market.get("closing"))
            trades = []
            if closing:
                if self.closing_done:
                    return []
                self.closing_done = True
                trades = self._unwind(pos, 1.0, hard=True)
                return trades[:200]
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
            r = self.r_left
            if r is not None and r <= self.tau:
                tk = self._tick_in_iv(market)
                frac = 1.0 / max(1.0, float(r))
                fav_any = tk >= 8 or tk == 1
                if fav_any:
                    trades += self._unwind(pos, frac, hard=False)
            if self.ovl_on and r is not None and r > self.ovl_stop_iv:
                if self.rf_mode or self.rel_on:
                    trades += self._reduce(pos)
                if self.band:
                    self._bc = self._bc_now(portfolio)
                    trades += self._overlay_band(pos)
                else:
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

    def _reduce(self, pos):
        """Trades that only take |position| toward zero. rf_mode 1/2: reduce-only fade into a screen push (idea 23);
        rel_on: release rule for positions the forecast no longer supports (idea 17 B). Never crosses zero."""
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink
        imp_bps = self.imp * 1e4
        g_pos = self.G @ pos
        fr = self.ovl_cap_frac
        trades = []
        for j in np.argsort(-np.abs(pos)):
            p = float(pos[j])
            if abs(p) < 1.0:
                break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            s = 1.0 if p > 0 else -1.0
            k = max(100.0, float(self.liq[j]))
            fee = float(self.fee_bps[j])
            cap = float(self.cap_long[j] if p > 0 else self.cap_short[j])
            n, kind = 0, 0
            if self.rf_mode:
                edge = s * (imp_bps[j] - f_bps[j]) - self.rf_buf
                n = math.floor(k * (edge - fee) / 1e4)
                if self.rf_mode == 2:
                    lim = float(self.hard_long[j] if p > 0 else self.hard_short[j])
                    if abs(p) > lim:
                        n = max(n, min(math.floor(k * edge / 1e4), int(abs(p) - lim)))
                kind = 1
            if self.rel_on:
                u = abs(p) / max(cap, 1e-9)
                if u >= self.rel_u and s * f_bps[j] < self.rel_hold:
                    lots_t = min(math.ceil(self.rel_frac * (abs(p) - self.rel_u * cap)), int(self.ovl_nmax))
                    # largest clip whose average cost (walk + fee) stays below the capacity shadow price rel_shadow * u^2
                    lots_g = math.floor(2.0 * k * (self.rel_shadow * min(u, 1.5) ** 2 - fee) / 1e4 - 1.0)
                    lots = min(lots_t, lots_g)
                    if lots >= 1 and lots > n:
                        n, kind = lots, 2
            n = min(n, int(abs(p)), int(self.ovl_nmax))
            if n < 1:
                continue
            qty = min(round_lot(float(n), self.lot[j]), abs(p))
            if qty <= 0:
                continue
            side = -s
            ok = True
            for kk, w in self.prod_groups[j]:
                g1 = g_pos[kk] + w * side * qty
                if abs(g1) > fr * self.g_cap[kk] and abs(g1) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok:
                continue
            trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty)))
            pos[j] += side * qty
            for kk, w in self.prod_groups[j]:
                g_pos[kk] += w * side * qty
            self.last_ovl[int(j)] = self.tick_g
            key = "rf" if kind == 1 else "rel"
            self.stats[key + "_trades"] += 1
            self.stats[key + "_lots"] += int(qty)
            if len(trades) >= self.ovl_max_trades:
                break
        return trades

    def _d32_enter(self, j, side, disp):
        """Diagnostics only (idea 32): bin an overlay trade by entry displacement, follow its markout."""
        b = 0 if disp < 0.0 else (1 if disp < 4.0 else (2 if disp < 8.0 else 3))
        iv = self.iid or 0
        st = self.stats
        st["d32_n_b%d" % b] = st.get("d32_n_b%d" % b, 0) + 1
        last = self.d32_last.get(j)
        if last is not None and last[1] != side and iv - last[0] <= 5:
            st["d32_rev5_b%d" % last[2]] = st.get("d32_rev5_b%d" % last[2], 0) + 1
        self.d32_last[j] = (iv, side, b)
        self.d32_open.append([iv, j, side, b, math.log(max(1e-9, float(self.fair[j]))), False])

    def _d32_eval(self):
        iv = self.iid or 0
        st = self.stats
        keep = []
        for rec in self.d32_open:
            iv0, j, side, b, lf0, done4 = rec
            age = iv - iv0
            if age >= 4 and not done4:
                m = side * (math.log(max(1e-9, float(self.fair[j]))) - lf0) * 1e4
                st["d32_m4_b%d" % b] = st.get("d32_m4_b%d" % b, 0.0) + m
                st["d32_n4_b%d" % b] = st.get("d32_n4_b%d" % b, 0) + 1
                rec[5] = True
            if age >= 20:
                m = side * (math.log(max(1e-9, float(self.fair[j]))) - lf0) * 1e4
                st["d32_m20_b%d" % b] = st.get("d32_m20_b%d" % b, 0.0) + m
                st["d32_n20_b%d" % b] = st.get("d32_n20_b%d" % b, 0) + 1
            else:
                keep.append(rec)
        self.d32_open = keep

    # ------------------------------------------------------------------ level-based overlay (band), early execution
    def _bc_now(self, portfolio):
        try:
            return int(breach_count(portfolio)) if breach_count is not None else 0
        except Exception:
            return 0

    def on_market(self, market, portfolio=None, exchange=None):
        """First-mover: trade the fresh RFQ drift signal before quote() and before rivals' hedge() calls, as ONE batch
        (one exchange message, one impact update). Level-based, so hedge() later only tops up. Once per interval."""
        try:
            if not (self.early and self.band and self.ovl_on) or exchange is None:
                return None
            if market.get("closing"):
                return None
            orders = market.get("active_orders") or []
            if not orders:
                return None
            self._tick(market)
            iid = market.get("interval_id")
            if self._om_iv == iid:
                return None
            self._om_iv = iid
            pf = portfolio or {}
            if self._halted(pf):
                return None
            self._bc = self._bc_now(pf)
            self._update_caps(market)
            r = self.r_left
            if r is None or r <= self.ovl_stop_iv:
                return None
            self._ingest(orders)
            pos = self._vec_pos(pf)
            trades = self._overlay_band(pos, early=True)
            if not trades:
                return None
            batch = []
            for t in trades[: int(self.ovl_max_trades)]:
                item = {"product_id": t[0], "side": t[1], "quantity": float(t[2])}
                if len(t) > 3 and t[3] is not None:
                    item["limit_price"] = float(t[3])
                batch.append(item)
            return [{"type": "trades", "trades": batch}]
        except Exception:
            self.stats["errors"] += 1
            return None

    def _overlay_band(self, pos, early=False):
        """Marginal-lot rule on the TOTAL position: the drift forecast f sets a target level
        L = size * k (net / (1 + exit) - fee) / 1e4, net = |f| - buffer - premium (screen already moved our way).
        We only move the position up to L (flip into it if it is on the other side), never trim, so the rule is
        idempotent per price version. Trades carry a limit price at break-even vs the impact-free fair."""
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink
        thr = self.band_thr
        order = np.argsort(-np.abs(f_bps))
        if self._bc >= self.gov_bc:
            return []
        fr = (self.band_cap_early if early else self.ovl_cap_frac) * (0.5 if self._bc >= 2 else 1.0)
        g_pos = self.G @ pos
        trades = []
        pend_up, pend_dn, gp_pos, gp_neg = {}, {}, {}, {}
        for _, (pi_, ps_) in self.cur_open.items():
            if ps_ > 0: pend_up[pi_] = pend_up.get(pi_, 0.0) + ps_
            else: pend_dn[pi_] = pend_dn.get(pi_, 0.0) + ps_
            for kk_, w_ in self.prod_groups[pi_]:
                if w_ * ps_ > 0: gp_pos[kk_] = gp_pos.get(kk_, 0.0) + w_ * ps_
                else: gp_neg[kk_] = gp_neg.get(kk_, 0.0) + w_ * ps_
        for j in order:
            fj = float(f_bps[j])
            if abs(fj) < thr:
                break
            j = int(j)
            if not self.tradable[j] or self.last_ovl.get(j) == self.pv:
                continue
            if self.tick_g - self.last_band.get(j, -10 ** 9) < self.band_cool:
                continue
            side = 1.0 if fj > 0 else -1.0
            prem = float(np.clip(side * float(self.imp[j]) * 1e4, -3.0, 20.0))
            k = max(100.0, float(self.liq[j]))
            fee = float(self.fee_bps[j])
            net = abs(fj) - self.ovl_buffer - prem
            if net <= 0.0:
                continue
            level = math.floor(self.ovl_size * k * (net / (1.0 + self.ovl_exit) - fee) / 1e4)
            if level < 1:
                continue
            n = level - side * float(pos[j])
            if n < max(1.0, self.band_hyst):
                continue
            n = min(n, self.band_nmax)
            cap_side = float(self.cap_long[j] if side > 0 else self.cap_short[j])
            n = min(n, math.floor(fr * cap_side - side * pos[j]))
            if side > 0:
                n = min(n, math.floor(0.9 * 3.0 * self.hard_long[j] - pos[j] - pend_up.get(j, 0.0)))
            else:
                n = min(n, math.floor(0.9 * 3.0 * self.hard_short[j] + pos[j] + pend_dn.get(j, 0.0)))
            if n < 1:
                continue
            ok = True
            for kk, w in self.prod_groups[j]:                      # group max-risk incl. pending quotes
                dg = w * side * n
                worst = g_pos[kk] + dg + (gp_pos.get(kk, 0.0) if dg >= 0 else gp_neg.get(kk, 0.0))
                if abs(worst) > 0.9 * 3.0 * self.g_hard[kk] and abs(worst) > abs(g_pos[kk]):
                    ok = False
                    break
            if ok:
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
            tr = (self.names[j], "BUY" if side > 0 else "SELL", float(qty))
            if self.lim_margin is not None:
                bps = abs(fj) - fee - self.lim_margin
                if bps <= 0.0:
                    continue
                tr = tr + (float(self.fair[j]) * (1.0 + side * bps / 1e4),)
            trades.append(tr)
            pos[j] += side * qty
            for kk, w in self.prod_groups[j]:
                g_pos[kk] += w * side * qty
            self.last_ovl[j] = self.pv
            self.last_band[j] = self.tick_g
            self.stats["ovl_trades"] += 1
            self.stats["ovl_lots"] += int(qty)
            if len(trades) >= self.ovl_max_trades:
                break
        return trades

    def _overlay(self, pos):
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink
        thr = self.ovl_buffer + 2.0
        order = np.argsort(-np.abs(f_bps))
        g_pos = self.G @ pos
        fr = self.ovl_cap_frac
        trades = []
        # pending (standing) quotes, worst case all fill, product and group
        pend_up, pend_dn, gp_pos, gp_neg = {}, {}, {}, {}
        for _, (pi_, ps_) in self.cur_open.items():
            if ps_ > 0: pend_up[pi_] = pend_up.get(pi_, 0.0) + ps_
            else: pend_dn[pi_] = pend_dn.get(pi_, 0.0) + ps_
            for kk_, w_ in self.prod_groups[pi_]:
                if w_ * ps_ > 0: gp_pos[kk_] = gp_pos.get(kk_, 0.0) + w_ * ps_
                else: gp_neg[kk_] = gp_neg.get(kk_, 0.0) + w_ * ps_
        for j in order:
            fj = float(f_bps[j])
            if abs(fj) < thr:
                break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            if self.ov_scope == 1 and not self.is_base[j]:     # idea 34: independents only
                continue
            if self.ov_scope == 2 and self.is_base[j]:         # idea 34: formula products only
                continue
            side = 1.0 if fj > 0 else -1.0
            disp = side * self.imp[j] * 1e4                    # screen already moved our way, bps (positive = chase)
            if self.chase_bps > 0.0 and disp >= self.chase_bps:    # idea 30: chase veto
                continue
            prem = float(np.clip(disp, -3.0, 20.0))
            if disp >= self.prem_hi_thr:                       # idea 30: heavier premium on large displacement
                prem *= self.prem_hi_mult
            k = max(100.0, float(self.liq[j]))
            net = abs(fj) - self.ovl_buffer - prem
            n = math.floor(k * (net / (1.0 + self.ovl_exit) - float(self.fee_bps[j])) / 1e4)
            if self.ex_a and side * pos[j] < 0:                # idea 17 A: lots that reduce |pos| need no exit haircut
                n_close = math.floor(k * (net - float(self.fee_bps[j])) / 1e4)
                n = max(n, min(n_close, int(abs(pos[j]))))
            if self.ovl_size != 1.0:                           # idea 33: bigger overlay clips
                n = math.floor(n * self.ovl_size)
            n = min(n, self.ovl_nmax)
            if side > 0:
                n = min(n, math.floor(fr * self.cap_long[j] - pos[j]))
                n = min(n, math.floor(0.9 * 3.0 * self.hard_long[j] - pos[j] - pend_up.get(int(j), 0.0)))
            else:
                n = min(n, math.floor(fr * self.cap_short[j] + pos[j]))
                n = min(n, math.floor(0.9 * 3.0 * self.hard_short[j] + pos[j] + pend_dn.get(int(j), 0.0)))
            if n < 1:
                continue
            ok = True
            for kk, w in self.prod_groups[j]:                      # group max-risk incl. pending quotes
                dg = w * side * n
                worst = g_pos[kk] + dg + (gp_pos.get(kk, 0.0) if dg >= 0 else gp_neg.get(kk, 0.0))
                if abs(worst) > 0.9 * 3.0 * self.g_hard[kk] and abs(worst) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok:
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
            self.stats["ovl_trades"] += 1
            self.stats["ovl_lots"] += int(qty)
            if self.diag:
                self._d32_enter(int(j), side, disp)
            if len(trades) >= self.ovl_max_trades:
                break
        return trades
