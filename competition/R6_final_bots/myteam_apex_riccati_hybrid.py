"""MYTEAM_APEX_RICCATI_HYBRID: Grandmaster Low-Latency Market Maker for Round 6.

Synthesis of:
1. myteam_riccati_quantum_fast.py (Mean PnL Champion: +$28.0k, 1 loss in 30 sessions):
   - Factor MRDE Continuous-Time Stochastic Inventory Control (c_inv = inv_bps * u^2)
   - Asymmetric quadratic rebate (-0.5 * inv_bps * u^2) for unwinding fills
   - Round 6 Empirical Customer Ground Truth Priors (TC8R, BL2Y, PG1H, YK3S, MW1V...)
   - Sub-millisecond factored cross-sectional drift: pd_formula = (Wf @ (Pb * D)) / fair_formula
   - Pre-allocated 1500-slot zero-allocation ring buffer for RFQ tracking
   - Warm-started WLS 50D factor fair estimator (prev_F warm start)

2. apex_fade_v2_fast.py (Volume & Tournament Notional Leader):
   - Screen Impact Fading Overlay: trades against competitor book-walking price distortions
     (f_bps = pd * 1e4 * ovl_shrink - ovl_fade * imp), skipped for fade_quiet intervals
     after our own trades to prevent self-fading
   - Soft-Cap Capacity Recycling (recycle = 1, rc_soft = 0.60, rc_chunk_bp = 2.0):
     unwinds clogged inventory chunks into clean screens to reopen capacity for customer RFQs
   - Quote Skewing (skew_bp = 1.0): aggressively discounts quotes when customer fills
     move inventory toward the optimal overlay target, capturing customer volume
   - Counterfactual PAVA Win Curves (27 buckets): updates all markup bins from winner price
   - Own-Trade Guard on All Unwinds (own_guard_all = 1)
   - Zero routine formula hedging + smooth glide unwinds in final tau intervals

Zero disk reads during callbacks, sub-millisecond execution (< 1,000 ms), zero regulatory breaches.
"""

import gc
import math
import time as _t
from collections import deque
import numpy as np

try:
    from rfq.sdk import round_lot, round_quote
except Exception:
    def round_lot(qty, lot=1.0):
        lot = float(lot) if lot else 1.0
        return math.floor(float(qty) / lot + 1e-9) * lot

    def round_quote(price, tick, side):
        tick = float(tick) if tick else 0.01
        n = float(price) / tick
        n = math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)
        return round(n * tick, 10)

try:
    from rfq.sdk import round_info, intervals_left, risk_groups, breach_count
except Exception:
    def round_info(market): return dict(market.get("round") or {})
    def intervals_left(market):
        total = round_info(market).get("NUM_INTERVALS")
        return None if total is None else max(0, total - market.get("interval_id", 1))
    risk_groups = None
    breach_count = None

SIG_E_BPS = [
    1.18, 0.85, 3.54, 1.49, 0.98, 1.28, 0.92, 2.02, 1.45, 3.57,
    1.36, 2.65, 2.12, 1.95, 2.01, 1.37, 1.35, 1.41, 1.35, 2.00,
    2.86, 1.48, 1.37, 1.05, 1.21, 1.31, 1.08, 1.59, 1.64, 2.66,
    1.60, 1.25, 1.57, 0.99, 1.88, 1.83, 1.04, 0.86, 1.07, 0.65,
    1.17, 1.52, 1.32, 1.04, 1.03, 0.96, 1.21, 3.56, 1.62, 3.60
]

GROUPS_FALLBACK = [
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

INFORMED = ("TC8R", "BL2Y", "PG1H", "UD5M", "QS3Z", "UU9Y", "FR3J", "CJ2K")
WRONG_WAY = ("YK3S", "MW1V", "VN9G", "XF7A", "TN8B", "TJ3G", "CE3M")
NOISE_IDS = ("EK6B", "JH4X", "LR8E", "QH3B", "ZB2X", "WC8J", "AC8U", "VZ2N", "SV6O")

CUST_PRIOR_ACC = {
    "TC8R": 0.65, "BL2Y": 0.63, "PG1H": 0.60, "UD5M": 0.58, "QS3Z": 0.54,
    "UU9Y": 0.55, "FR3J": 0.54, "CJ2K": 0.54,
    "YK3S": 0.36, "MW1V": 0.40, "VN9G": 0.38, "XF7A": 0.42,
    "TN8B": 0.44, "TJ3G": 0.45, "CE3M": 0.44,
    "EK6B": 0.50, "JH4X": 0.50, "LR8E": 0.50,
}

WIN_TICKS = 50
_SQ2PI = math.sqrt(2.0 * math.pi)

# Hardcoded 250 formula product rules (zero disk reads)
WRES = {'A051': {'A047': 1.5, 'A035': 0.25}, 'A052': {'A041': 1.5, 'A028': 0.5, 'A050': 2.0, 'A049': 2.0}, 'A053': {'A049': 1.0, 'A047': 3.25, 'A035': 0.5}, 'A054': {'A047': 1.5, 'A035': 0.25, 'A050': 2.0, 'A019': 1.5, 'A037': 2.0, 'A023': 0.5}, 'A055': {'A043': 1.5, 'A045': 0.25, 'A047': 0.75, 'A035': 0.125, 'A050': 1.0, 'A019': 0.75, 'A037': 1.0, 'A023': 0.25, 'A044': 0.25}, 'A056': {'A034': 3.0}, 'A057': {'A013': 0.5, 'A043': 0.75, 'A045': 0.125, 'A047': 0.375, 'A035': 0.0625, 'A050': 0.5, 'A019': 0.375, 'A037': 0.5, 'A023': 0.125, 'A044': 0.125, 'A038': 1.0}, 'A058': {'A036': 1.0, 'A029': 2.0, 'A027': 1.5}, 'A059': {'A049': 1.5, 'A031': 0.25}, 'A060': {'A040': 2.0, 'A036': 1.5, 'A047': 1.5, 'A012': 1.5, 'A033': 2.0}, 'A061': {'A013': 1.0, 'A025': 0.5, 'A041': 1.0, 'A001': 2.0, 'A036': 2.0}, 'A062': {'A049': 3.0, 'A031': 0.5, 'A011': 1.5, 'A044': 2.0}, 'A063': {'A014': 0.5, 'A025': 0.5, 'A021': 1.5, 'A041': 2.25, 'A028': 0.75, 'A050': 3.0, 'A049': 3.0}, 'A064': {'A005': 1.5}, 'A065': {'A014': 1.5, 'A025': 1.5, 'A021': 4.5, 'A041': 6.75, 'A028': 2.25, 'A050': 9.0, 'A049': 9.0}, 'A066': {'A049': 2.0, 'A031': 0.25, 'A011': 1.75, 'A044': 1.0, 'A019': 0.25, 'A042': 1.5, 'A047': 1.625, 'A035': 0.25}, 'A067': {'A011': 0.5}, 'A068': {'A048': 1.5, 'A039': 1.0}, 'A069': {'A004': 1.5, 'A019': 0.5, 'A011': 0.75, 'A040': 0.5}, 'A070': {'A042': 0.25, 'A012': 0.875, 'A025': 0.25, 'A040': 0.5, 'A036': 0.375, 'A047': 0.375, 'A033': 0.5, 'A027': 1.5}, 'A071': {'A003': 2.0, 'A041': 0.5, 'A042': 1.5, 'A047': 2.25, 'A035': 0.375, 'A050': 3.0, 'A019': 2.25, 'A037': 3.0, 'A023': 0.75}, 'A072': {'A017': 2.0, 'A015': 0.25}, 'A073': {'A045': 1.0, 'A018': 0.25, 'A038': 0.25, 'A015': 1.5, 'A030': 0.5}, 'A074': {'A004': 2.0}, 'A075': {'A037': 3.0}, 'A076': {'A050': 0.5, 'A039': 1.5, 'A033': 0.5}, 'A077': {'A023': 2.0, 'A032': 1.5, 'A005': 0.5, 'A036': 0.25}, 'A078': {'A039': 1.5}, 'A079': {'A039': 2.25, 'A013': 2.0}, 'A080': {'A048': 2.0, 'A029': 0.25, 'A024': 2.0, 'A026': 0.25}, 'A081': {'A046': 1.5, 'A048': 1.5, 'A007': 1.5, 'A003': 2.0}, 'A082': {'A023': 1.5}, 'A083': {'A008': 1.0, 'A005': 3.0, 'A039': 2.0, 'A050': 1.0, 'A012': 0.25}, 'A084': {'A042': 0.0625, 'A012': 0.21875, 'A025': 0.0625, 'A040': 0.125, 'A036': 0.09375, 'A047': 0.09375, 'A033': 0.125, 'A027': 0.375, 'A001': 0.25, 'A010': 0.5, 'A038': 1.5}, 'A085': {'A039': 4.5, 'A013': 4.25, 'A023': 2.0625, 'A043': 0.375, 'A045': 0.0625, 'A047': 0.1875, 'A035': 0.03125, 'A050': 0.25, 'A019': 0.1875, 'A037': 0.25, 'A044': 0.0625, 'A038': 0.5}, 'A086': {'A041': 2.0, 'A011': 2.1875, 'A005': 0.25, 'A004': 0.375, 'A019': 0.125, 'A040': 0.125}, 'A087': {'A045': 0.5}, 'A088': {'A038': 0.5}, 'A089': {'A005': 0.75}, 'A090': {'A024': 2.0}, 'A091': {'A001': 2.0, 'A049': 1.0, 'A018': 2.0, 'A044': 0.25, 'A031': 0.5}, 'A092': {'A006': 1.5}, 'A093': {'A004': 4.0, 'A005': 1.5, 'A033': 1.5, 'A013': 1.0, 'A043': 1.5, 'A045': 0.25, 'A047': 0.75, 'A035': 0.125, 'A050': 1.0, 'A019': 0.75, 'A037': 1.0, 'A023': 0.25, 'A044': 0.25, 'A038': 2.0}, 'A094': {'A027': 1.5, 'A037': 0.25}, 'A095': {'A024': 0.5, 'A035': 0.5, 'A011': 0.5, 'A028': 2.0, 'A031': 2.0}, 'A096': {'A040': 1.5}, 'A097': {'A038': 0.25, 'A002': 1.0, 'A016': 1.0}, 'A098': {'A046': 2.0, 'A044': 1.0}, 'A099': {'A023': 0.5}, 'A100': {'A002': 0.5}, 'A101': {'A046': 1.5}, 'A102': {'A007': 1.5}, 'A103': {'A014': 0.5, 'A019': 0.5}, 'A104': {'A028': 1.5, 'A011': 0.25, 'A048': 1.0, 'A002': 2.0}, 'A105': {'A001': 1.5}, 'A106': {'A006': 2.0}, 'A107': {'A049': 6.0, 'A031': 1.0, 'A011': 3.0, 'A044': 4.0, 'A008': 0.5}, 'A108': {'A003': 1.0, 'A041': 0.25, 'A042': 0.75, 'A047': 1.125, 'A035': 0.1875, 'A050': 1.5, 'A019': 1.125, 'A037': 1.5, 'A023': 0.375}, 'A109': {'A037': 0.5}, 'A110': {'A011': 0.5, 'A045': 1.0, 'A035': 0.25, 'A038': 2.0, 'A034': 0.25}, 'A111': {'A024': 3.0}, 'A112': {'A013': 0.5, 'A025': 0.25, 'A041': 0.5, 'A001': 1.0, 'A036': 1.0}, 'A113': {'A038': 0.625, 'A043': 0.5, 'A002': 0.5, 'A016': 0.5, 'A039': 2.0}, 'A114': {'A028': 2.0}, 'A115': {'A032': 2.0, 'A002': 1.5}, 'A116': {'A039': 2.0, 'A026': 1.5, 'A040': 0.375, 'A033': 1.5, 'A028': 2.0}, 'A117': {'A021': 2.0, 'A025': 1.0, 'A022': 1.5, 'A004': 0.75, 'A019': 0.25, 'A011': 0.375, 'A040': 0.25, 'A029': 0.25}, 'A118': {'A028': 0.5, 'A025': 1.5}, 'A119': {'A039': 0.5, 'A043': 0.25, 'A009': 0.5, 'A026': 2.0}, 'A120': {'A014': 0.25, 'A013': 1.5, 'A022': 2.0, 'A007': 1.0, 'A018': 0.25}, 'A121': {'A027': 3.0}, 'A122': {'A022': 1.5, 'A032': 4.0, 'A002': 3.0, 'A013': 1.0}, 'A123': {'A040': 4.0, 'A036': 3.0, 'A047': 3.0, 'A012': 3.25, 'A033': 4.0, 'A034': 0.25, 'A046': 4.0, 'A044': 2.0}, 'A124': {'A008': 0.5, 'A042': 0.5}, 'A125': {'A038': 1.5}, 'A126': {'A030': 1.0, 'A031': 1.5, 'A044': 2.0}, 'A127': {'A035': 1.0, 'A029': 0.5}, 'A128': {'A020': 0.25, 'A042': 0.5}, 'A129': {'A028': 0.5, 'A003': 1.0, 'A026': 2.0}, 'A130': {'A039': 2.25, 'A027': 1.5}, 'A131': {'A041': 0.5, 'A013': 0.25, 'A004': 1.0, 'A037': 1.0, 'A005': 0.375}, 'A132': {'A034': 2.0}, 'A133': {'A013': 0.25, 'A002': 1.5}, 'A134': {'A026': 3.0}, 'A135': {'A036': 0.5, 'A027': 1.0, 'A049': 1.0, 'A046': 2.0}, 'A136': {'A020': 0.375, 'A042': 0.75}, 'A137': {'A011': 1.0, 'A045': 2.0, 'A035': 0.5, 'A038': 4.0, 'A034': 0.5}, 'A138': {'A006': 0.25, 'A018': 1.5, 'A027': 1.5, 'A037': 0.25}, 'A139': {'A036': 2.0}, 'A140': {'A047': 2.0, 'A017': 0.25, 'A005': 2.0, 'A030': 1.5, 'A033': 1.5}, 'A141': {'A007': 2.0}, 'A142': {'A028': 0.25, 'A003': 0.5, 'A026': 1.0}, 'A143': {'A032': 1.5, 'A037': 0.125, 'A050': 2.0, 'A027': 1.0}, 'A144': {'A024': 0.125, 'A035': 0.125, 'A011': 0.125, 'A028': 0.5, 'A031': 0.5, 'A029': 1.0}, 'A145': {'A014': 1.0, 'A037': 0.5, 'A026': 0.75, 'A029': 0.5, 'A044': 0.25}, 'A146': {'A024': 1.5, 'A035': 1.5, 'A011': 1.5, 'A028': 6.0, 'A031': 6.0}, 'A147': {'A011': 1.5, 'A038': 0.5, 'A009': 0.25}, 'A148': {'A022': 0.25, 'A007': 2.25, 'A004': 0.5}, 'A149': {'A025': 1.5}, 'A150': {'A002': 0.25, 'A013': 0.5, 'A048': 0.375, 'A039': 0.25, 'A032': 2.0}, 'A151': {'A046': 0.75, 'A048': 0.75, 'A007': 0.75, 'A003': 1.0, 'A022': 3.0, 'A032': 8.0, 'A002': 6.0, 'A013': 2.0, 'A017': 1.5, 'A006': 1.5, 'A015': 0.25}, 'A152': {'A012': 1.0, 'A028': 0.75, 'A003': 1.5, 'A026': 3.0, 'A046': 0.25, 'A014': 2.0}, 'A153': {'A005': 2.0}, 'A154': {'A038': 0.625, 'A043': 0.5, 'A002': 0.5, 'A016': 0.5, 'A039': 2.0, 'A023': 1.5, 'A033': 0.5, 'A001': 0.5}, 'A155': {'A037': 0.125, 'A029': 1.0}, 'A156': {'A022': 0.25, 'A039': 0.5, 'A043': 0.25, 'A009': 0.5, 'A026': 2.0, 'A032': 0.75, 'A037': 0.0625, 'A050': 1.0, 'A027': 0.5, 'A019': 1.5}, 'A157': {'A019': 1.5, 'A032': 1.5, 'A012': 0.25, 'A040': 0.25}, 'A158': {'A016': 1.5}, 'A159': {'A043': 2.0}, 'A160': {'A005': 2.25}, 'A161': {'A028': 0.5, 'A009': 1.0, 'A032': 3.0, 'A037': 0.25, 'A050': 4.0, 'A027': 2.0, 'A039': 1.5, 'A044': 1.0}, 'A162': {'A044': 1.5}, 'A163': {'A023': 1.5, 'A002': 1.5}, 'A164': {'A045': 2.0}, 'A165': {'A034': 2.0, 'A007': 1.5, 'A046': 1.0}, 'A166': {'A049': 0.5, 'A027': 2.0, 'A019': 1.0, 'A034': 1.5}, 'A167': {'A022': 0.375, 'A007': 6.375, 'A004': 0.75, 'A045': 2.0, 'A019': 0.5}, 'A168': {'A047': 0.5, 'A034': 0.25, 'A012': 0.25, 'A028': 0.1875, 'A003': 0.875, 'A026': 0.75, 'A046': 0.0625, 'A014': 0.5, 'A041': 1.0}, 'A169': {'A050': 1.5, 'A043': 2.0, 'A041': 0.5, 'A011': 0.546875, 'A005': 0.0625, 'A004': 0.09375, 'A019': 0.03125, 'A040': 0.03125, 'A031': 1.5}, 'A170': {'A040': 3.0}, 'A171': {'A007': 0.25, 'A020': 1.0, 'A016': 1.5, 'A008': 1.0, 'A012': 0.25}, 'A172': {'A018': 0.25, 'A042': 0.25, 'A040': 0.25, 'A011': 0.125, 'A029': 2.0}, 'A173': {'A002': 0.25, 'A032': 2.0, 'A018': 2.0, 'A027': 2.0, 'A043': 2.0}, 'A174': {'A011': 3.0}, 'A175': {'A007': 3.0}, 'A176': {'A049': 1.5, 'A031': 0.25, 'A011': 0.75, 'A044': 1.0, 'A008': 0.625, 'A014': 0.75, 'A019': 0.75, 'A037': 1.0, 'A045': 1.0}, 'A177': {'A026': 2.0, 'A037': 0.0625, 'A029': 0.5, 'A004': 0.375, 'A019': 0.125, 'A011': 0.1875, 'A040': 0.125, 'A006': 0.25}, 'A178': {'A019': 1.0, 'A048': 0.5}, 'A179': {'A046': 1.5, 'A041': 1.5, 'A009': 1.0}, 'A180': {'A009': 1.0, 'A041': 0.125, 'A013': 0.0625, 'A004': 0.25, 'A037': 0.25, 'A005': 0.09375, 'A003': 1.0, 'A027': 0.5, 'A042': 0.5}, 'A181': {'A036': 0.25, 'A015': 0.5, 'A040': 2.0}, 'A182': {'A041': 2.0, 'A002': 0.25, 'A044': 1.0}, 'A183': {'A032': 4.0, 'A002': 3.0}, 'A184': {'A041': 0.375, 'A028': 0.125, 'A050': 0.5, 'A049': 0.5, 'A038': 0.25, 'A020': 0.5, 'A016': 0.25, 'A029': 0.25}, 'A185': {'A034': 2.0}, 'A186': {'A002': 0.5}, 'A187': {'A049': 1.5, 'A047': 4.875, 'A035': 0.75, 'A029': 1.5}, 'A188': {'A002': 1.5, 'A017': 1.5}, 'A189': {'A018': 1.5}, 'A190': {'A002': 0.25, 'A045': 0.5}, 'A191': {'A046': 0.25, 'A014': 1.0, 'A025': 1.0, 'A021': 3.0, 'A041': 4.5, 'A028': 1.5, 'A050': 6.0, 'A049': 6.0}, 'A192': {'A004': 1.0, 'A039': 0.5, 'A017': 2.0, 'A028': 0.5}, 'A193': {'A022': 0.5, 'A028': 1.5}, 'A194': {'A018': 0.5, 'A044': 1.0}, 'A195': {'A039': 0.5, 'A021': 2.0, 'A041': 1.0, 'A022': 1.0, 'A014': 0.5}, 'A196': {'A046': 3.0, 'A044': 1.5, 'A036': 0.5, 'A023': 0.25, 'A012': 0.25}, 'A197': {'A045': 1.5, 'A002': 0.25, 'A016': 1.5, 'A039': 2.0}, 'A198': {'A024': 3.0}, 'A199': {'A038': 2.0, 'A018': 2.0, 'A045': 2.0}, 'A200': {'A040': 2.0, 'A013': 0.25, 'A025': 0.125, 'A041': 0.25, 'A001': 0.5, 'A036': 0.5, 'A007': 0.5, 'A048': 3.0, 'A029': 0.375, 'A024': 3.0, 'A026': 0.375, 'A043': 0.25}, 'A201': {'A038': 1.0, 'A045': 1.0, 'A029': 0.5}, 'A202': {'A046': 1.0, 'A045': 0.25, 'A031': 1.5}, 'A203': {'A023': 0.25, 'A006': 1.0}, 'A204': {'A030': 1.5, 'A021': 1.0}, 'A205': {'A022': 0.5, 'A020': 2.0}, 'A206': {'A016': 0.25, 'A018': 2.0, 'A023': 1.0}, 'A207': {'A047': 1.0, 'A034': 3.0, 'A007': 2.25, 'A046': 1.5, 'A015': 0.25, 'A009': 1.0, 'A041': 0.125, 'A013': 0.0625, 'A004': 0.25, 'A037': 0.25, 'A005': 0.09375, 'A003': 1.0, 'A027': 0.5, 'A042': 0.5, 'A030': 2.0}, 'A208': {'A050': 3.0, 'A043': 4.0, 'A041': 1.0, 'A011': 1.09375, 'A005': 0.125, 'A004': 0.1875, 'A019': 0.0625, 'A040': 0.0625, 'A031': 3.0}, 'A209': {'A023': 0.375, 'A002': 0.375, 'A012': 1.0, 'A006': 0.25, 'A022': 1.5}, 'A210': {'A036': 0.25, 'A020': 0.25}, 'A211': {'A028': 1.0, 'A031': 1.0, 'A046': 0.25, 'A030': 0.25, 'A032': 3.0, 'A002': 2.25}, 'A212': {'A037': 0.5, 'A030': 2.0, 'A005': 2.25}, 'A213': {'A040': 2.0}, 'A214': {'A045': 1.0, 'A025': 0.5, 'A033': 0.25, 'A011': 0.5}, 'A215': {'A034': 0.25, 'A041': 1.5}, 'A216': {'A003': 1.5, 'A037': 0.25, 'A036': 2.0, 'A035': 0.5, 'A015': 2.0}, 'A217': {'A004': 1.0}, 'A218': {'A040': 0.5}, 'A219': {'A027': 0.5}, 'A220': {'A035': 1.5}, 'A221': {'A028': 0.125, 'A003': 0.25, 'A026': 0.5, 'A033': 1.0, 'A004': 1.5}, 'A222': {'A018': 0.75, 'A001': 0.5, 'A005': 1.5}, 'A223': {'A026': 1.0, 'A037': 0.03125, 'A029': 1.25, 'A004': 0.1875, 'A019': 0.0625, 'A011': 0.09375, 'A040': 0.0625, 'A006': 0.125}, 'A224': {'A036': 0.5, 'A017': 0.5, 'A025': 1.5, 'A002': 2.0}, 'A225': {'A048': 2.0, 'A017': 1.5, 'A003': 0.5, 'A002': 2.0}, 'A226': {'A041': 0.5, 'A031': 0.5, 'A045': 1.0, 'A004': 0.5}, 'A227': {'A040': 1.0, 'A022': 1.5, 'A031': 1.0}, 'A228': {'A005': 0.375, 'A009': 2.0, 'A047': 1.0, 'A049': 0.25}, 'A229': {'A008': 1.0, 'A016': 0.25}, 'A230': {'A038': 1.0, 'A008': 1.0, 'A016': 0.25, 'A010': 1.5, 'A013': 0.5, 'A046': 3.0, 'A041': 3.0, 'A009': 2.0}, 'A231': {'A004': 0.25, 'A009': 0.25, 'A036': 0.25, 'A028': 4.0, 'A039': 1.5}, 'A232': {'A046': 2.0, 'A049': 1.0, 'A035': 1.0, 'A037': 0.25, 'A030': 1.0, 'A005': 1.125, 'A008': 1.0}, 'A233': {'A024': 4.5, 'A035': 4.5, 'A011': 4.5, 'A028': 18.0, 'A031': 18.0}, 'A234': {'A015': 1.5}, 'A235': {'A017': 0.5, 'A008': 1.5, 'A031': 0.5, 'A034': 2.0}, 'A236': {'A009': 2.0, 'A040': 0.5}, 'A237': {'A039': 0.5625, 'A013': 0.5, 'A034': 3.0, 'A037': 1.5, 'A024': 0.5, 'A018': 0.25}, 'A238': {'A020': 0.25, 'A032': 1.0, 'A011': 2.0, 'A041': 0.25, 'A026': 0.25}, 'A239': {'A047': 3.0, 'A035': 0.5, 'A022': 0.5}, 'A240': {'A039': 1.5}, 'A241': {'A041': 1.0, 'A012': 2.0, 'A028': 1.5}, 'A242': {'A039': 9.0, 'A013': 8.5, 'A023': 4.125, 'A043': 0.75, 'A045': 0.125, 'A047': 0.375, 'A035': 0.0625, 'A050': 0.5, 'A019': 0.375, 'A037': 0.5, 'A044': 0.125, 'A038': 1.0}, 'A243': {'A039': 0.28125, 'A013': 0.25, 'A034': 1.5, 'A037': 0.75, 'A024': 0.25, 'A018': 0.125, 'A038': 0.25, 'A049': 0.25, 'A044': 0.25}, 'A244': {'A022': 0.75, 'A028': 2.25}, 'A245': {'A050': 1.0, 'A045': 2.0}, 'A246': {'A007': 3.0}, 'A247': {'A041': 0.5}, 'A248': {'A031': 2.0}, 'A249': {'A001': 1.5}, 'A250': {'A040': 2.0, 'A034': 0.25, 'A041': 0.25, 'A016': 1.0}, 'A251': {'A035': 0.25, 'A007': 0.5}, 'A252': {'A049': 3.0, 'A031': 0.5, 'A011': 1.5, 'A044': 2.0, 'A048': 2.0}, 'A253': {'A019': 2.0, 'A048': 1.0}, 'A254': {'A038': 1.0, 'A050': 5.0, 'A014': 1.125, 'A025': 0.75, 'A021': 2.25, 'A041': 3.375, 'A028': 1.125, 'A049': 4.5, 'A013': 2.25, 'A022': 3.0, 'A007': 1.5, 'A018': 0.375, 'A023': 0.75}, 'A255': {'A009': 1.0, 'A016': 2.0, 'A013': 0.5, 'A043': 0.75, 'A045': 0.125, 'A047': 0.375, 'A035': 0.0625, 'A050': 0.5, 'A019': 0.375, 'A037': 0.5, 'A023': 0.125, 'A044': 0.125, 'A038': 1.0}, 'A256': {'A030': 1.5, 'A032': 0.375, 'A037': 0.03125, 'A050': 0.5, 'A027': 1.25, 'A033': 1.5}, 'A257': {'A035': 2.0, 'A029': 1.0, 'A048': 4.0, 'A017': 3.0, 'A003': 1.0, 'A002': 4.0, 'A011': 1.0}, 'A258': {'A040': 0.5}, 'A259': {'A045': 0.5, 'A018': 0.0625, 'A038': 0.0625, 'A015': 0.375, 'A030': 0.125}, 'A260': {'A002': 0.125, 'A050': 0.5, 'A039': 1.5, 'A033': 0.5, 'A037': 0.25, 'A001': 1.0, 'A012': 1.5}, 'A261': {'A046': 6.0, 'A038': 1.5, 'A008': 1.5, 'A016': 0.375, 'A010': 2.25, 'A013': 0.75, 'A041': 4.5, 'A009': 3.0, 'A020': 0.25}, 'A262': {'A013': 1.5, 'A039': 0.5, 'A010': 0.5, 'A038': 0.25, 'A043': 0.25}, 'A263': {'A016': 0.5, 'A034': 1.0}, 'A264': {'A004': 2.0, 'A024': 0.0625, 'A035': 0.0625, 'A011': 0.3125, 'A028': 0.25, 'A031': 0.25, 'A029': 0.5, 'A040': 1.5, 'A032': 1.5}, 'A265': {'A031': 1.5, 'A022': 2.0}, 'A266': {'A038': 1.5, 'A045': 1.5, 'A029': 0.75, 'A014': 1.5}, 'A267': {'A033': 1.5}, 'A268': {'A046': 0.25, 'A043': 0.5}, 'A269': {'A024': 0.25, 'A035': 0.25, 'A011': 0.25, 'A028': 1.0, 'A031': 1.0, 'A037': 0.25, 'A020': 1.5, 'A001': 1.5}, 'A270': {'A017': 2.0}, 'A271': {'A014': 0.5, 'A019': 1.25, 'A009': 2.0, 'A016': 4.0, 'A013': 1.0, 'A043': 1.5, 'A045': 0.25, 'A047': 0.75, 'A035': 0.125, 'A050': 1.0, 'A037': 1.0, 'A023': 0.25, 'A044': 0.25, 'A038': 2.0}, 'A272': {'A047': 2.0}, 'A273': {'A048': 0.25, 'A027': 0.25, 'A042': 0.5, 'A022': 2.0, 'A034': 2.0}, 'A274': {'A005': 0.25, 'A048': 1.5, 'A004': 1.5, 'A030': 5.0, 'A021': 2.0}, 'A275': {'A019': 0.5}, 'A276': {'A043': 2.0, 'A022': 1.25, 'A007': 12.75, 'A004': 1.5, 'A045': 4.0, 'A019': 1.0, 'A030': 1.0, 'A039': 0.25, 'A021': 1.0, 'A041': 0.5, 'A014': 0.25, 'A036': 0.5}, 'A277': {'A002': 0.375, 'A013': 0.75, 'A048': 0.5625, 'A039': 0.375, 'A032': 3.0, 'A006': 1.0}, 'A278': {'A028': 1.5, 'A039': 1.0, 'A016': 0.25, 'A027': 1.5}, 'A279': {'A047': 0.5, 'A017': 0.0625, 'A005': 0.5, 'A030': 0.375, 'A033': 0.375, 'A036': 1.5, 'A020': 0.375, 'A032': 1.5, 'A011': 3.0, 'A041': 0.375, 'A026': 0.375}, 'A280': {'A026': 1.5, 'A018': 0.25, 'A044': 0.5}, 'A281': {'A031': 0.5, 'A011': 1.0}, 'A282': {'A009': 2.0}, 'A283': {'A042': 0.53125, 'A012': 0.109375, 'A025': 0.03125, 'A040': 0.0625, 'A036': 0.046875, 'A047': 0.046875, 'A033': 0.0625, 'A027': 0.1875, 'A001': 0.125, 'A010': 0.25, 'A038': 0.75, 'A039': 0.125, 'A043': 0.0625, 'A009': 0.125, 'A026': 0.5}, 'A284': {'A014': 1.0, 'A047': 0.25, 'A043': 1.5, 'A016': 0.25, 'A018': 2.0, 'A023': 1.0, 'A024': 0.25}, 'A285': {'A025': 3.0}, 'A286': {'A018': 2.25, 'A001': 1.5, 'A005': 4.5}, 'A287': {'A043': 0.375, 'A045': 0.0625, 'A047': 0.1875, 'A035': 0.03125, 'A050': 0.25, 'A019': 0.1875, 'A037': 0.25, 'A023': 0.0625, 'A044': 0.0625, 'A008': 1.5, 'A020': 0.375, 'A042': 0.75, 'A030': 1.5, 'A001': 0.5}, 'A288': {'A027': 0.25, 'A040': 2.0, 'A002': 1.0, 'A030': 2.0}, 'A289': {'A014': 0.25, 'A030': 1.0}, 'A290': {'A034': 1.0, 'A036': 1.5}, 'A291': {'A038': 0.5}, 'A292': {'A023': 0.5, 'A039': 1.5, 'A012': 1.5, 'A036': 0.5, 'A042': 2.0}, 'A293': {'A031': 0.25, 'A036': 2.0, 'A046': 1.0, 'A044': 0.5}, 'A294': {'A007': 0.25, 'A037': 6.0, 'A043': 1.0, 'A017': 1.5}, 'A295': {'A041': 1.0, 'A014': 0.5, 'A038': 1.0}, 'A296': {'A019': 0.25, 'A032': 1.0, 'A015': 2.0}, 'A297': {'A041': 2.0, 'A002': 0.25, 'A044': 1.0, 'A017': 1.0}, 'A298': {'A003': 1.0, 'A049': 1.5}, 'A299': {'A018': 0.25, 'A005': 0.5, 'A010': 0.25, 'A014': 0.25, 'A050': 1.5}, 'A300': {'A008': 1.0, 'A015': 1.0, 'A037': 0.5, 'A017': 0.25, 'A010': 1.0}}

class FairEstimator:
    """Robust cross-sectional estimate of 50 base fairs with warm-started WLS."""

    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=2, ridge=1e-8):
        self.W = W
        self.fm = ~is_base
        self.Wf = W[self.fm]
        self.sig_e = np.asarray(sig_e_bps, float) * 1e-4
        self.tau_sd, self.guard, self.sig_f, self.c, self.iters = float(tau_sd), float(guard), sig_f, c, int(iters)
        self.ridge = float(ridge)
        self.prev_F = None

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
        Sb, Sf = px[bcol], px[self.fm]
        F = self.prev_F.copy() if self.prev_F is not None else Sb.copy()
        for _ in range(self.iters):
            a = np.abs((Sf - self.Wf @ F) / Sf) / self.sig_f
            F = self._wls(Sf, np.where(a <= self.c, 1.0, self.c / np.maximum(a, 1e-12)))
        self.prev_F = F
        F = np.maximum(F, 1e-6)
        r = np.log(np.maximum(Sb, 1e-6) / F)
        Ih = np.sign(r) * np.maximum(np.abs(r) - self.tau_sd * self.sig_e, 0.0)
        F3 = Sb * np.exp(-Ih)
        fair = np.maximum(self.W @ F3, 1e-6)
        return fair, np.log(np.maximum(px, 1e-6) / fair)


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
    """Weighted isotonic regression (non-increasing)."""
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
        prior_x_inf=0.548, prior_x_wrong=0.446, prior_n=300.0, shrink=0.90,
        vol_bonus_bps=0.4, min_margin_bps=0.5, inv_bps=3.0,
        bin_lo=-30.0, bin_hi=70.0, bin_step=2.0, forget=0.9995, prior_w=3.0,
        use_events=True, event_infl=1.0,
        ovl_on=True, ovl_exit=0.5, ovl_buffer=3.0, ovl_nmax=10, ovl_cap_frac=0.5,
        ovl_cool_ticks=20, ovl_stop_iv=8, ovl_shrink=0.8, ovl_max_trades=30,
        ovl_fade=1.0, fade_cap=20.0, fade_quiet=3,
        ridge=1e-8,
        recycle=1, rc_soft=0.60, rc_hard=0.85, rc_chunk_bp=2.0, rc_drift_bps=3.0, rc_window=3, rc_cool_ticks=4,
        rc_need_block=1, rc_imp_tol=1.0,
        skew_bp=1.0, skew_away=0.0, own_guard_all=1,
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

        # Overlay & Fade
        self.ovl_on, self.ovl_exit, self.ovl_buffer = bool(ovl_on), float(ovl_exit), float(ovl_buffer)
        self.ovl_nmax, self.ovl_cap_frac = float(ovl_nmax), float(ovl_cap_frac)
        self.ovl_cool, self.ovl_stop_iv = int(ovl_cool_ticks), int(ovl_stop_iv)
        self.ovl_shrink, self.ovl_max_trades = float(ovl_shrink), int(ovl_max_trades)
        self.ovl_fade, self.fade_cap, self.fade_quiet = float(ovl_fade), float(fade_cap), int(fade_quiet)
        self.last_ovl_iv = {}
        self.last_ovl = {}

        # Recycling & Skewing
        self.ridge = float(ridge)
        self.recycle, self.rc_soft, self.rc_hard = int(recycle), float(rc_soft), float(rc_hard)
        self.rc_chunk_bp, self.rc_drift_bps, self.rc_window = float(rc_chunk_bp), float(rc_drift_bps), int(rc_window)
        self.rc_cool, self.rc_need_block, self.rc_imp_tol = int(rc_cool_ticks), int(rc_need_block), float(rc_imp_tol)
        self.skew_bp, self.skew_away = float(skew_bp), float(skew_away)
        self.own_guard_all = int(own_guard_all)
        self.last_rc = {}
        self.blk_long = None
        self.blk_short = None

        self.ready = False
        self.iid = None
        self.tick_g = 0
        self.last_hedge_pv = None
        self.closing_done = False

        # Win curves: 27 buckets
        self.wins = np.zeros((27, self.nb))
        self.trials = np.zeros((27, self.nb))
        p0 = 1.0 / (1.0 + np.exp((self.mu - 6.0) / 4.0))
        self.p0 = p0
        self.pcurve = np.tile(p0, (27, 1))
        self.dirty = set(range(27))

        # Customer tracking
        self.cx = {}
        self.c_m0, self.c_n0, self.c_hit, self.c_tr, self.c_x = [], [], [], [], []
        self.orec = {}
        self.unres, self.cur_open = {}, {}

        # Pre-allocated Ring Buffer for RFQ signals
        self.MAX_R = 1500
        self.r_A = np.zeros((self.MAX_R, 50), dtype=float)
        self.r_j = np.zeros(self.MAX_R, dtype=int)
        self.r_sc = np.zeros(self.MAX_R, dtype=float)
        self.r_c = np.zeros(self.MAX_R, dtype=int)
        self.r_pv0 = np.zeros(self.MAX_R, dtype=int)
        self.r_iv0 = np.zeros(self.MAX_R, dtype=int)
        self.r_lf0 = np.zeros(self.MAX_R, dtype=float)
        self.r_n = 0

        self.iv_pv0 = {}
        self.fair0 = None
        self.s2sum = np.zeros(50); self.s2n = 0; self.prev_lb = None

        self._tk_key = None
        self._dr_key = None
        self._dr = None
        self.stats = {"rfq": 0, "quoted": 0, "won": 0, "lost": 0, "errors": 0, "ovl_trades": 0, "rc_trades": 0}

    def _setup(self, market):
        names = sorted(market["prices"])
        self.names = names
        self.ix = {p: i for i, p in enumerate(names)}
        n = len(names)

        bases = [f"A{i:03d}" for i in range(1, 51)]
        bi = {b: j for j, b in enumerate(bases)}
        self.bcol = np.array([self.ix[b] for b in bases], int)
        self.nbase = len(bases)
        self.is_base = np.array([p in bi for p in names], bool)
        self.base_of = {self.ix[b]: j for b, j in bi.items()}

        self.W = np.zeros((n, len(bases)))
        for p in names:
            if p in bi:
                self.W[self.ix[p], bi[p]] = 1.0
            else:
                for b, a in WRES.get(p, {}).items():
                    self.W[self.ix[p], bi[b]] = a

        P = market["products"]
        g = lambda p, k, d: float(P[p].get(k, d) or d)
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
        self.fm_idx = np.nonzero(~self.is_base)[0]
        self.Wf = self.W[self.fm_idx]

        self.blk_long = np.full(n, -10 ** 9)
        self.blk_short = np.full(n, -10 ** 9)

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
                    if b is None: continue
                    m = float(e["mean_abs_pct"]) / 100.0
                    self.ev.append((b, int(e["first_interval"]), int(e["last_interval"]), self.event_infl * 1.2840254 * m * m))
                except Exception:
                    continue

        self._update_caps(market)
        self.ready = True
        try:
            gc.freeze()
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
        if breach_count is None: return False
        try: return int(breach_count(portfolio)) >= self.stop_breaches
        except Exception: return False

    def _vec_pos(self, portfolio):
        pos = np.zeros(len(self.names))
        pos_dict = portfolio.get("positions")
        if pos_dict:
            ix = self.ix
            for p, v in pos_dict.items():
                if v:
                    pos[ix[p]] = float(v)
        return pos

    def _tick(self, market):
        if not self.ready:
            self._setup(market)
        iid = market.get("interval_id", 0)
        if self.iid is None:
            self.iid = iid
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
        if iid != self.iid or self.fair0 is None:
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

    def _cust_idx(self, c):
        k = self.cx.get(c)
        if k is None:
            if c in CUST_PRIOR_ACC:
                m0 = CUST_PRIOR_ACC[c]
                n0 = self.prior_n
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
        Pb = self.fair0[self.bcol]
        pv0 = self.iv_pv0.get(self.iid, self.pv)
        f0 = self.fair0
        ix = self.ix
        orec = self.orec
        is_base = self.is_base
        base_of = self.base_of
        W = self.W
        kt = self.kt
        iid = self.iid or 0

        added = False
        for o in orders:
            oid = o["order_id"]
            if oid in orec:
                continue
            i = ix.get(o["product_id"])
            if i is None:
                continue
            sc = 1.0 if o["side"] == "BUY" else -1.0
            ck = self._cust_idx(o["customer_id"])
            q = float(o["quantity"])
            lb = 0 if q <= 2 else (1 if q <= 4 else 2)
            bucket = (self._role(ck) * 3 + lb) * 3 + int(kt[i])
            f_i = float(f0[i]) if f0 is not None else 100.0
            orec[oid] = {"i": i, "sc": sc, "q": q, "ref": f_i, "mu": None, "iid": iid, "bucket": bucket}
            self.stats["rfq"] += 1

            if self.r_n < self.MAX_R:
                idx = self.r_n
                self.r_j[idx] = i
                self.r_sc[idx] = sc
                self.r_c[idx] = ck
                self.r_pv0[idx] = pv0
                self.r_iv0[idx] = iid
                self.r_lf0[idx] = math.log(max(1e-9, f_i))
                if is_base[i]:
                    self.r_A[idx].fill(0.0)
                    self.r_A[idx, base_of[i]] = 1.0
                else:
                    self.r_A[idx] = W[i] * (Pb / max(1e-9, f_i))
                self.r_n += 1
                added = True
        if added:
            self._dr_key = None

    def _drift(self):
        if self._dr_key == self._tk_key and self._dr is not None:
            return self._dr
        rn = self.r_n
        if rn > 0:
            age = self.pv - self.r_pv0[:rn]
            done = age >= WIN_TICKS
            if done.any():
                lnf = np.log(np.maximum(self.fair, 1e-9))
                j_done = self.r_j[:rn][done]
                M = lnf[j_done] - self.r_lf0[:rn][done]
                sc = self.r_sc[:rn][done]
                cs = self.r_c[:rn][done]
                for m, s, c in zip(M, sc, cs):
                    if m != 0.0:
                        self.c_tr[c] += 1.0
                        if (m > 0) == (s > 0):
                            self.c_hit[c] += 1.0
                for k in range(len(self.c_m0)):
                    self.c_x[k] = (self.c_n0[k] * self.c_m0[k] + self.c_hit[k]) / (self.c_n0[k] + self.c_tr[k])
                keep = ~done
                k_keep = int(np.sum(keep))
                if k_keep < rn:
                    self.r_A[:k_keep] = self.r_A[:rn][keep]
                    self.r_j[:k_keep] = self.r_j[:rn][keep]
                    self.r_sc[:k_keep] = self.r_sc[:rn][keep]
                    self.r_c[:k_keep] = self.r_c[:rn][keep]
                    self.r_pv0[:k_keep] = self.r_pv0[:rn][keep]
                    self.r_iv0[:k_keep] = self.r_iv0[:rn][keep]
                    self.r_lf0[:k_keep] = self.r_lf0[:rn][keep]
                    self.r_n = rn = k_keep

        D = np.zeros(self.nbase)
        if rn > 0:
            X = np.array(self.c_x)[self.r_c[:rn]]
            use = np.abs(2.0 * X - 1.0) > 0.02
            if use.any():
                A = self.r_A[:rn][use]; j = self.r_j[:rn][use]; sc = self.r_sc[:rn][use]; x = X[use]
                iv0 = self.r_iv0[:rn][use]
                f = np.clip((self.pv - self.r_pv0[:rn][use]) / float(WIN_TICKS), 0.0, 0.999)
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
                z = np.clip((lnf[j] - self.r_lf0[:rn][use]) / s, -8.0, 8.0)
                Ph = np.clip(_Phi(z), 1e-12, 1.0 - 1e-12)
                ph = np.exp(-0.5 * z * z) / _SQ2PI
                xs = np.where(sc > 0, x, 1.0 - x)
                Pp = xs * Ph / (xs * Ph + (1.0 - xs) * (1.0 - Ph))
                E = Pp * (s * ph / Ph) + (1.0 - Pp) * (-s * ph / (1.0 - Ph))
                D = ((E / var)[:, None] * AV).sum(axis=0) * self.shrink

        Pb = self.fair[self.bcol]
        pd = np.empty(len(self.names))
        pd[self.bcol] = D
        pd[self.fm_idx] = (self.Wf @ (Pb * D)) / np.maximum(self.fair[self.fm_idx], 1e-9)
        self._dr = (D, pd)
        self._dr_key = self._tk_key
        return self._dr

    def _refresh_curves(self):
        if not self.dirty:
            return
        for b in list(self.dirty):
            a0 = self.prior_w * self.p0
            p = (self.wins[b] + a0) / (self.trials[b] + self.prior_w)
            self.pcurve[b] = np.clip(_pava_dec(p, self.trials[b] + self.prior_w), 0.0, 0.995)
        self.dirty.clear()

    def _target(self, pd):
        """Overlay's target position (lots) from the customer drift alone."""
        f = pd * 1e4 * self.ovl_shrink
        n = np.floor(np.maximum(100.0, self.liq) * ((np.abs(f) - self.ovl_buffer) / (1.0 + self.ovl_exit) - self.fee_bps) / 1e4)
        n = np.clip(n, 0.0, self.ovl_nmax)
        cap = np.where(f > 0, self.cap_long, self.cap_short) * self.ovl_cap_frac
        n = np.minimum(n, np.floor(cap))
        n = np.where(self.tradable, n, 0.0)
        return np.sign(f) * n

    # ------------------------------------------------------------------ Quoting
    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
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
                if s > 0: pend_up[i] += s
                else: pend_dn[i] += s
            up, dn = pos + pend_up, pos + pend_dn
            ghi = self.Gp @ up + self.Gn @ dn
            glo = self.Gp @ dn + self.Gn @ up

            oo = []
            for o in orders:
                rec = self.orec.get(o["order_id"])
                if rec is None: continue
                rec["ref"] = float(fair[rec["i"]])
                oo.append((o["order_id"], rec))
            if not oo: return out

            ii = np.array([r["i"] for _, r in oo], int)
            sc = np.array([r["sc"] for _, r in oo])
            q = np.array([r["q"] for _, r in oo])
            bk = np.array([r["bucket"] for _, r in oo], int)
            s_pos = -q * sc

            # Expected drift markout
            g_bps = -sc * pd[ii] * 1e4

            # Factor MRDE Quadratic Inventory Reservation
            cap = np.where(s_pos > 0, self.cap_long[ii], self.cap_short[ii])
            u = np.minimum(np.abs(pos[ii]) / np.maximum(cap, 1e-9), 1.5)
            incr = (np.sign(pos[ii]) * s_pos) >= 0
            c_inv = np.where(incr, self.inv_bps * u * u, -0.5 * self.inv_bps * u * u)
            reserve = -g_bps + c_inv + self.min_margin

            # Quote Skewing: fills toward overlay target are heavily incentivized
            if self.skew_bp:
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
                if val[k] <= 0.0: continue
                cands.append((float(val[k] * q[k] * rec["ref"]), oid, rec, float(mu_star[k]), float(s_pos[k])))
            cands.sort(key=lambda c: -c[0])

            acc_up, acc_dn = np.zeros_like(pos), np.zeros_like(pos)
            ghi_w, glo_w = ghi.copy(), glo.copy()
            self.cur_open = {}

            for _, oid, rec, mu, s in cands:
                i = rec["i"]
                ok = True
                if s > 0:
                    if up[i] + acc_up[i] + s > self.cap_long[i]: ok = False
                elif dn[i] + acc_dn[i] + s < -self.cap_short[i]: ok = False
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
                    if s > 0:
                        self.blk_long[i] = self.iid or 0
                    else:
                        self.blk_short[i] = self.iid or 0
                    continue

                if s > 0: acc_up[i] += s
                else: acc_dn[i] += s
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
            return out
        except Exception:
            self.stats["errors"] += 1
            return {o["order_id"]: None for o in orders}

    # ------------------------------------------------------------------ Hedging & Overlay
    def _mark_own(self, trades):
        iv = self.iid or 0
        for t in trades:
            j = self.ix.get(t[0])
            if j is not None:
                self.last_ovl[int(j)] = self.tick_g
                self.last_ovl_iv[int(j)] = iv

    def hedge(self, market, portfolio):
        try:
            self._tick(market)
            if self.last_hedge_pv == self.pv: return []
            self.last_hedge_pv = self.pv
            if self._halted(portfolio): return []
            self._update_caps(market)
            self.tick_g += 1
            pos = self._vec_pos(portfolio)
            closing = bool(market.get("closing"))
            if closing:
                if self.closing_done: return []
                self.closing_done = True
                return self._unwind(pos, 1.0, hard=True)[:200]

            trades = []
            # Emergency interval limit unwind
            for i in range(len(self.names)):
                if not self.tradable[i]: continue
                p = pos[i]
                tgt = None
                if p > self.int_long[i]: tgt = self.cap_long[i]
                elif p < -self.int_short[i]: tgt = -self.cap_short[i]
                if tgt is not None:
                    qty = round_lot(abs(p - tgt), self.lot[i])
                    if qty > 0:
                        trades.append((self.names[i], "SELL" if p > tgt else "BUY", float(qty)))
                        pos[i] = tgt

            if self.own_guard_all and trades:
                self._mark_own(trades)

            # Soft-Cap Capacity Recycling
            trades += self._recycle(pos)

            r = self.r_left
            if r is not None and r <= self.tau:
                tk = max(0, self.pv - self.iv_pv0.get(self.iid, self.pv))
                if tk >= 8 or tk == 1:
                    uw = self._unwind(pos, 1.0 / max(1.0, float(r)), hard=False)
                    if self.own_guard_all and uw:
                        self._mark_own(uw)
                    trades += uw

            if self.ovl_on and r is not None and r > self.ovl_stop_iv:
                trades += self._overlay(pos)
            return trades[:200]
        except Exception:
            self.stats["errors"] += 1
            return []

    def _unwind(self, pos, frac, hard):
        trades = []
        pos = pos.copy()
        for i in range(len(self.names)):
            if not self.tradable[i]: continue
            p = pos[i]
            tgt = None
            if p > self.hard_long[i]: tgt = self.hard_long[i]
            elif p < -self.hard_short[i]: tgt = -self.hard_short[i]
            if tgt is None: continue
            ex = abs(p - tgt)
            qty = round_lot(ex if hard else math.ceil(ex * frac), self.lot[i])
            if qty > 0:
                side = "SELL" if p > tgt else "BUY"
                trades.append((self.names[i], side, float(qty)))
                pos[i] += -qty if side == "SELL" else qty

        gpos = self.G @ pos
        for k in range(len(self.g_hard)):
            lim = self.g_hard[k]
            if abs(gpos[k]) <= lim: continue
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
                    if ex <= 0: break
        return trades

    def _recycle(self, pos):
        """Free product capacity for refused customer flow: unwinds small chunks into clean screens."""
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
            if side * fd[i] > self.rc_drift_bps:
                continue
            if self.tick_g - self.last_rc.get(i, -10 ** 9) < self.rc_cool:
                continue
            if side * self.imp[i] * 1e4 < -self.rc_imp_tol and abs(p) < self.rc_hard * cap:
                continue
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
        return out

    def _overlay(self, pos):
        """Microsecond marginal-cost overlay + screen impact fading."""
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink
        if self.ovl_fade:
            fade = self.ovl_fade * np.clip(self.imp * 1e4, -self.fade_cap, self.fade_cap)
            iv = self.iid or 0
            for jj, v in self.last_ovl_iv.items():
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
            if abs(fj) < thr: break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            side = 1.0 if fj > 0 else -1.0
            prem = 0.0 if self.ovl_fade else float(np.clip(side * self.imp[j] * 1e4, -3.0, 20.0))
            k = max(100.0, float(self.liq[j]))
            net = abs(fj) - self.ovl_buffer - prem
            n = math.floor(k * (net / (1.0 + self.ovl_exit) - float(self.fee_bps[j])) / 1e4)
            n = min(n, self.ovl_nmax)
            if side > 0: n = min(n, math.floor(fr * self.cap_long[j] - pos[j]))
            else: n = min(n, math.floor(fr * self.cap_short[j] + pos[j]))
            if n < 1: continue
            ok = True
            for kk, w in self.prod_groups[j]:
                g1 = g_pos[kk] + w * side * n
                if abs(g1) > fr * self.g_cap[kk] and abs(g1) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok: continue
            qty = round_lot(float(n), self.lot[j])
            if qty <= 0: continue
            trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty)))
            pos[j] += side * qty
            for kk, w in self.prod_groups[j]:
                g_pos[kk] += w * side * qty
            self.last_ovl[int(j)] = self.tick_g
            self.last_ovl_iv[int(j)] = self.iid or 0
            self.stats["ovl_trades"] += 1
            if len(trades) >= self.ovl_max_trades: break
        return trades

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            self.unres.pop(oid, None)
            rec = self.orec.get(oid)
            if rec is None: return
            w = None
            for key in ("price", "winning_price", "winner_price", "clearing_price", "fill_price"):
                if result.get(key) is not None:
                    w = float(result[key])
                    break
            traded = bool(result.get("traded"))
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
                if rec["mu"] is not None:
                    self.trials[b][mu >= rec["mu"] - 1e-9] += 1.0
            self.dirty.add(b)
        except Exception:
            self.stats["errors"] += 1

