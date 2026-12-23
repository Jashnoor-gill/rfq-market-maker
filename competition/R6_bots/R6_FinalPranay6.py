import copy
"""Round 6 quantitative market-making and statistical arbitrage bot (JSv07_pnl - Generation 20 Maximum Net PnL Edition).

Architecture & Verified Quantitative Literature Calibrations (Generation 14):
1. Multi-Level Linear Formula DAG & Relative AR(1) Basis-Gap Filter (A001-A300):
   - Products A001-A050 are 50 independent Gaussian random walks (~33.80 bp/tick median volatility,
     lag-1 autocorrelation -0.003, cross-correlation < 0.08) settling at their unimpacted fair
     price SETTLE_DELAY_INTERVALS = 1 interval after trading closes.
   - Products A051-A300 (prices 27 to 3,977, DAG depth 1-6) are pure linear combinations (no
     constants, no rand()) resolved via memoized DFS into exact base weights W_base (300 x 50).
   - Formula products trade at their formula times (1 + relative_gap), where the relative gap has
     SD ~ 2.15 bp and AR(1) persistence phi = 0.931 (~51.1% decay per 10-tick interval).
   - Tracks own exchange trade log-impact I_own(t) (capped by realized price_before/price_after)
     with exponential half-life decay and applies an AR(1) relative-gap state filter (phi = 0.931)
     to recover the unimpacted fair price and forecast 1-interval basis-gap mean reversion.
2. 5-Interval (50-Tick) Joint Regression Customer Flow Propagator + Online Empirical Bayes:
   - Uses the exact joint panel regression coefficients (standardized 5-interval return per net
     signed RFQ count; lot size 2/4/10 is not an information multiplier, global p = 0.7407):
       * Positively informed ("smart"): FR3J (+0.1127, x=0.556), UU9Y (+0.1017, x=0.561), CJ2K (+0.0762, x=0.536)
       * Reverse-informed ("dumb"):     TJ3G (-0.1007, x=0.435), CE3M (-0.0993, x=0.434), TN8B (-0.0854, x=0.452)
       * Confirmed noise (|t| < 1.7):   AC8U, VZ2N, WC8J, QH3B, ZB2X, SV6O (exact 0.0 prior weight & 0.0 edge)
   - Continuously updates each customer's posterior 5-interval hit rate online via a conjugate
     Beta-Binomial Empirical Bayes filter (with 1.75-SE noise shrinkage) to adapt to live Type-B
     regime shifts (Cartea, Donnelly & Jaimungal, 2017).
3. Bergault-Gueant Dollar-Normalized Factor Skew & Asymmetric CRB Warehouse Skew:
   - Normalizes multi-asset base-factor skews by dollar beta (120 / P_j) and diagonal base variance
     weights (BASE_VOL_BPS / 33.80)^2 so high-priced formula products (up to 3,977) and low-priced
     products (down to 27) receive invariant risk-adjusted reservation spreads (Bergault,
     Evangelista, Gueant & Vieira, 2021).
   - Applies an Asymmetric Central Risk Book (CRB) Warehouse Skew (0.72x/0.55x on inventory-adding
     orders inside the safe warehouse band vs 1.25x/1.30x discount on inventory-relieving orders)
     to maximize passive customer-to-customer netting (Nutz, Webster & Zhao, 2025).
   - Incorporates transient own-impact asymmetry (-d_sign * 0.45 * I_own) into quote hedging cost
     (Gatheral, Schied & Slynko, 2012; Obizhaeva & Wang, 2013), ranks candidate quotes by
     primal-dual group shadow-price density priority / (1 + 0.04 * w_max), and applies progressive
     intra-batch reservation skews while enforcing a simultaneous worst-case fill envelope across
     all 300 products and 50 weighted groups (AG01-AG50).
4. Nutz-Webster-Zhao Deep CRB Warehousing & Garleanu-Pedersen Aim-Portfolio Execution:
   - Because formula products settle on their exact linear base formula W_base @ P_B_settle (zero
     settlement basis risk and zero exit impact cost inside session_limit), the bot warehouses
     formula positions inside safe checkpoint bands and executes partial-speed adjustments
     (gp_trade_speed) toward the signal-tilted base aim portfolio outside a volatility-scaled
     no-trade buffer (Garleanu & Pedersen, 2013; Moreau, Muhle-Karbe & Soner, 2017), ordering
     exchange trade batches risk-reducing-first.
"""
import math
import numpy as np
from rfq.sdk import (
    impact_fill_price,
    group_position,
    impact_cost,
    price_events,
    risk_groups,
    round_info,
    round_lot,
    round_quote,
)

SETTLES_AS = {
    "A051": {'A035': 0.25, 'A047': 1.5}, "A052": {'A028': 0.5, 'A041': 1.5, 'A049': 2.0, 'A050': 2.0}, "A053": {'A047': 0.25, 'A049': 1.0, 'A051': 2.0},
    "A054": {'A019': 1.5, 'A023': 0.5, 'A037': 2.0, 'A050': 2.0, 'A051': 1.0}, "A055": {'A043': 1.5, 'A044': 0.25, 'A045': 0.25, 'A054': 0.5}, "A056": {'A034': 3.0},
    "A057": {'A013': 0.5, 'A038': 1.0, 'A055': 0.5}, "A058": {'A027': 1.5, 'A029': 2.0, 'A036': 1.0}, "A059": {'A031': 0.25, 'A049': 1.5},
    "A060": {'A012': 1.5, 'A033': 2.0, 'A036': 1.5, 'A040': 2.0, 'A047': 1.5}, "A061": {'A001': 2.0, 'A013': 1.0, 'A025': 0.5, 'A036': 2.0, 'A041': 1.0}, "A062": {'A011': 1.5, 'A044': 2.0, 'A059': 2.0},
    "A063": {'A014': 0.5, 'A021': 1.5, 'A025': 0.5, 'A052': 1.5}, "A064": {'A005': 1.5}, "A065": {'A063': 3.0},
    "A066": {'A011': 1.0, 'A019': 0.25, 'A042': 1.5, 'A053': 0.5, 'A062': 0.5}, "A067": {'A011': 0.5}, "A068": {'A039': 1.0, 'A048': 1.5},
    "A069": {'A004': 1.5, 'A019': 0.5, 'A040': 0.5, 'A067': 1.5}, "A070": {'A012': 0.5, 'A025': 0.25, 'A027': 1.5, 'A042': 0.25, 'A060': 0.25}, "A071": {'A003': 2.0, 'A041': 0.5, 'A042': 1.5, 'A054': 1.5},
    "A072": {'A015': 0.25, 'A017': 2.0}, "A073": {'A015': 1.5, 'A018': 0.25, 'A030': 0.5, 'A038': 0.25, 'A045': 1.0}, "A074": {'A004': 2.0},
    "A075": {'A037': 3.0}, "A076": {'A033': 0.5, 'A039': 1.5, 'A050': 0.5}, "A077": {'A005': 0.5, 'A023': 2.0, 'A032': 1.5, 'A036': 0.25},
    "A078": {'A039': 1.5}, "A079": {'A013': 2.0, 'A078': 1.5}, "A080": {'A024': 2.0, 'A026': 0.25, 'A029': 0.25, 'A048': 2.0},
    "A081": {'A003': 2.0, 'A007': 1.5, 'A046': 1.5, 'A048': 1.5}, "A082": {'A023': 1.5}, "A083": {'A008': 1.0, 'A012': 0.25, 'A039': 2.0, 'A050': 1.0, 'A064': 2.0},
    "A084": {'A001': 0.25, 'A010': 0.5, 'A038': 1.5, 'A070': 0.25}, "A085": {'A023': 2.0, 'A057': 0.5, 'A079': 2.0}, "A086": {'A005': 0.25, 'A011': 2.0, 'A041': 2.0, 'A069': 0.25},
    "A087": {'A045': 0.5}, "A088": {'A038': 0.5}, "A089": {'A064': 0.5},
    "A090": {'A024': 2.0}, "A091": {'A001': 2.0, 'A018': 2.0, 'A031': 0.5, 'A044': 0.25, 'A049': 1.0}, "A092": {'A006': 1.5},
    "A093": {'A033': 1.5, 'A057': 2.0, 'A074': 2.0, 'A089': 2.0}, "A094": {'A027': 1.5, 'A037': 0.25}, "A095": {'A011': 0.5, 'A024': 0.5, 'A028': 2.0, 'A031': 2.0, 'A035': 0.5},
    "A096": {'A040': 1.5}, "A097": {'A002': 1.0, 'A016': 1.0, 'A038': 0.25}, "A098": {'A044': 1.0, 'A046': 2.0},
    "A099": {'A023': 0.5}, "A100": {'A002': 0.5}, "A101": {'A046': 1.5},
    "A102": {'A007': 1.5}, "A103": {'A014': 0.5, 'A019': 0.5}, "A104": {'A002': 2.0, 'A011': 0.25, 'A028': 1.5, 'A048': 1.0},
    "A105": {'A001': 1.5}, "A106": {'A006': 2.0}, "A107": {'A008': 0.5, 'A062': 2.0},
    "A108": {'A071': 0.5}, "A109": {'A037': 0.5}, "A110": {'A011': 0.5, 'A034': 0.25, 'A035': 0.25, 'A038': 2.0, 'A045': 1.0},
    "A111": {'A024': 3.0}, "A112": {'A061': 0.5}, "A113": {'A038': 0.5, 'A039': 2.0, 'A043': 0.5, 'A097': 0.5},
    "A114": {'A028': 2.0}, "A115": {'A002': 1.5, 'A032': 2.0}, "A116": {'A026': 1.5, 'A028': 2.0, 'A033': 1.5, 'A039': 2.0, 'A096': 0.25},
    "A117": {'A021': 2.0, 'A022': 1.5, 'A025': 1.0, 'A029': 0.25, 'A069': 0.5}, "A118": {'A025': 1.5, 'A028': 0.5}, "A119": {'A009': 0.5, 'A026': 2.0, 'A039': 0.5, 'A043': 0.25},
    "A120": {'A007': 1.0, 'A013': 1.5, 'A014': 0.25, 'A018': 0.25, 'A022': 2.0}, "A121": {'A027': 3.0}, "A122": {'A013': 1.0, 'A022': 1.5, 'A115': 2.0},
    "A123": {'A012': 0.25, 'A034': 0.25, 'A060': 2.0, 'A098': 2.0}, "A124": {'A008': 0.5, 'A042': 0.5}, "A125": {'A038': 1.5},
    "A126": {'A030': 1.0, 'A031': 1.5, 'A044': 2.0}, "A127": {'A029': 0.5, 'A035': 1.0}, "A128": {'A020': 0.25, 'A042': 0.5},
    "A129": {'A003': 1.0, 'A026': 2.0, 'A114': 0.25}, "A130": {'A078': 1.5, 'A121': 0.5}, "A131": {'A004': 1.0, 'A013': 0.25, 'A037': 1.0, 'A041': 0.5, 'A064': 0.25},
    "A132": {'A034': 2.0}, "A133": {'A002': 1.5, 'A013': 0.25}, "A134": {'A026': 3.0},
    "A135": {'A027': 1.0, 'A036': 0.5, 'A046': 2.0, 'A049': 1.0}, "A136": {'A128': 1.5}, "A137": {'A110': 2.0},
    "A138": {'A006': 0.25, 'A018': 1.5, 'A094': 1.0}, "A139": {'A036': 2.0}, "A140": {'A005': 2.0, 'A017': 0.25, 'A030': 1.5, 'A033': 1.5, 'A047': 2.0},
    "A141": {'A007': 2.0}, "A142": {'A129': 0.5}, "A143": {'A027': 1.0, 'A032': 1.5, 'A050': 2.0, 'A109': 0.25},
    "A144": {'A029': 1.0, 'A095': 0.25}, "A145": {'A014': 1.0, 'A029': 0.5, 'A037': 0.5, 'A044': 0.25, 'A134': 0.25}, "A146": {'A095': 3.0},
    "A147": {'A009': 0.25, 'A011': 1.5, 'A038': 0.5}, "A148": {'A004': 0.5, 'A022': 0.25, 'A102': 1.5}, "A149": {'A025': 1.5},
    "A150": {'A002': 0.25, 'A013': 0.5, 'A032': 2.0, 'A068': 0.25}, "A151": {'A006': 1.5, 'A015': 0.25, 'A017': 1.5, 'A081': 0.5, 'A122': 2.0}, "A152": {'A012': 1.0, 'A014': 2.0, 'A046': 0.25, 'A129': 1.5},
    "A153": {'A005': 2.0}, "A154": {'A001': 0.5, 'A023': 1.5, 'A033': 0.5, 'A113': 1.0}, "A155": {'A029': 1.0, 'A109': 0.25},
    "A156": {'A019': 1.5, 'A022': 0.25, 'A119': 1.0, 'A143': 0.5}, "A157": {'A012': 0.25, 'A019': 1.5, 'A032': 1.5, 'A040': 0.25}, "A158": {'A016': 1.5},
    "A159": {'A043': 2.0}, "A160": {'A064': 1.5}, "A161": {'A009': 1.0, 'A028': 0.5, 'A039': 1.5, 'A044': 1.0, 'A143': 2.0},
    "A162": {'A044': 1.5}, "A163": {'A002': 1.5, 'A023': 1.5}, "A164": {'A045': 2.0},
    "A165": {'A007': 1.5, 'A034': 2.0, 'A046': 1.0}, "A166": {'A019': 1.0, 'A027': 2.0, 'A034': 1.5, 'A049': 0.5}, "A167": {'A019': 0.5, 'A045': 2.0, 'A141': 1.5, 'A148': 1.5},
    "A168": {'A003': 0.5, 'A034': 0.25, 'A041': 1.0, 'A047': 0.5, 'A152': 0.25}, "A169": {'A031': 1.5, 'A043': 2.0, 'A050': 1.5, 'A086': 0.25}, "A170": {'A040': 3.0},
    "A171": {'A007': 0.25, 'A008': 1.0, 'A012': 0.25, 'A016': 1.5, 'A020': 1.0}, "A172": {'A018': 0.25, 'A029': 2.0, 'A040': 0.25, 'A042': 0.25, 'A067': 0.25}, "A173": {'A018': 2.0, 'A027': 2.0, 'A032': 2.0, 'A043': 2.0, 'A100': 0.5},
    "A174": {'A011': 3.0}, "A175": {'A007': 3.0}, "A176": {'A008': 0.5, 'A037': 1.0, 'A045': 1.0, 'A103': 1.5, 'A107': 0.25},
    "A177": {'A006': 0.25, 'A026': 2.0, 'A069': 0.25, 'A155': 0.5}, "A178": {'A019': 1.0, 'A048': 0.5}, "A179": {'A009': 1.0, 'A041': 1.5, 'A101': 1.0},
    "A180": {'A003': 1.0, 'A009': 1.0, 'A027': 0.5, 'A042': 0.5, 'A131': 0.25}, "A181": {'A015': 0.5, 'A036': 0.25, 'A040': 2.0}, "A182": {'A002': 0.25, 'A041': 2.0, 'A044': 1.0},
    "A183": {'A115': 2.0}, "A184": {'A016': 0.25, 'A020': 0.5, 'A029': 0.25, 'A038': 0.25, 'A052': 0.25}, "A185": {'A034': 2.0},
    "A186": {'A002': 0.5}, "A187": {'A029': 1.5, 'A053': 1.5}, "A188": {'A002': 1.5, 'A017': 1.5},
    "A189": {'A018': 1.5}, "A190": {'A002': 0.25, 'A045': 0.5}, "A191": {'A046': 0.25, 'A063': 2.0},
    "A192": {'A004': 1.0, 'A017': 2.0, 'A028': 0.5, 'A039': 0.5}, "A193": {'A022': 0.5, 'A028': 1.5}, "A194": {'A018': 0.5, 'A044': 1.0},
    "A195": {'A014': 0.5, 'A021': 2.0, 'A022': 1.0, 'A039': 0.5, 'A041': 1.0}, "A196": {'A012': 0.25, 'A023': 0.25, 'A036': 0.5, 'A098': 1.5}, "A197": {'A002': 0.25, 'A016': 1.5, 'A039': 2.0, 'A045': 1.5},
    "A198": {'A024': 3.0}, "A199": {'A018': 2.0, 'A038': 2.0, 'A045': 2.0}, "A200": {'A007': 0.5, 'A040': 2.0, 'A043': 0.25, 'A061': 0.25, 'A080': 1.5},
    "A201": {'A029': 0.5, 'A038': 1.0, 'A045': 1.0}, "A202": {'A031': 1.5, 'A045': 0.25, 'A046': 1.0}, "A203": {'A006': 1.0, 'A023': 0.25},
    "A204": {'A021': 1.0, 'A030': 1.5}, "A205": {'A020': 2.0, 'A022': 0.5}, "A206": {'A016': 0.25, 'A018': 2.0, 'A023': 1.0},
    "A207": {'A015': 0.25, 'A030': 2.0, 'A047': 1.0, 'A165': 1.5, 'A180': 1.0}, "A208": {'A169': 2.0}, "A209": {'A006': 0.25, 'A012': 1.0, 'A022': 1.5, 'A163': 0.25},
    "A210": {'A020': 0.25, 'A036': 0.25}, "A211": {'A028': 1.0, 'A030': 0.25, 'A031': 1.0, 'A046': 0.25, 'A115': 1.5}, "A212": {'A030': 2.0, 'A037': 0.5, 'A064': 1.5},
    "A213": {'A040': 2.0}, "A214": {'A011': 0.5, 'A025': 0.5, 'A033': 0.25, 'A045': 1.0}, "A215": {'A034': 0.25, 'A041': 1.5},
    "A216": {'A003': 1.5, 'A015': 2.0, 'A035': 0.5, 'A036': 2.0, 'A037': 0.25}, "A217": {'A074': 0.5}, "A218": {'A040': 0.5},
    "A219": {'A027': 0.5}, "A220": {'A035': 1.5}, "A221": {'A004': 0.5, 'A033': 1.0, 'A074': 0.5, 'A129': 0.25},
    "A222": {'A001': 0.5, 'A005': 1.5, 'A189': 0.5}, "A223": {'A029': 1.0, 'A177': 0.5}, "A224": {'A002': 2.0, 'A017': 0.5, 'A025': 1.5, 'A036': 0.5},
    "A225": {'A002': 2.0, 'A003': 0.5, 'A017': 1.5, 'A048': 2.0}, "A226": {'A004': 0.5, 'A031': 0.5, 'A041': 0.5, 'A045': 1.0}, "A227": {'A022': 1.5, 'A031': 1.0, 'A040': 1.0},
    "A228": {'A009': 2.0, 'A047': 1.0, 'A049': 0.25, 'A064': 0.25}, "A229": {'A008': 1.0, 'A016': 0.25}, "A230": {'A010': 1.5, 'A013': 0.5, 'A038': 1.0, 'A179': 2.0, 'A229': 1.0},
    "A231": {'A004': 0.25, 'A009': 0.25, 'A036': 0.25, 'A078': 1.0, 'A114': 2.0}, "A232": {'A008': 1.0, 'A035': 1.0, 'A046': 2.0, 'A049': 1.0, 'A212': 0.5}, "A233": {'A146': 3.0},
    "A234": {'A015': 1.5}, "A235": {'A008': 1.5, 'A017': 0.5, 'A031': 0.5, 'A034': 2.0}, "A236": {'A009': 2.0, 'A218': 1.0},
    "A237": {'A018': 0.25, 'A024': 0.5, 'A037': 1.5, 'A079': 0.25, 'A132': 1.5}, "A238": {'A011': 2.0, 'A020': 0.25, 'A026': 0.25, 'A032': 1.0, 'A041': 0.25}, "A239": {'A022': 0.5, 'A051': 2.0},
    "A240": {'A039': 1.5}, "A241": {'A012': 2.0, 'A028': 1.5, 'A041': 1.0}, "A242": {'A085': 2.0},
    "A243": {'A038': 0.25, 'A044': 0.25, 'A049': 0.25, 'A237': 0.5}, "A244": {'A193': 1.5}, "A245": {'A045': 2.0, 'A050': 1.0},
    "A246": {'A007': 3.0}, "A247": {'A041': 0.5}, "A248": {'A031': 2.0},
    "A249": {'A001': 1.5}, "A250": {'A016': 1.0, 'A034': 0.25, 'A040': 2.0, 'A041': 0.25}, "A251": {'A007': 0.5, 'A035': 0.25},
    "A252": {'A048': 2.0, 'A062': 1.0}, "A253": {'A178': 2.0}, "A254": {'A038': 1.0, 'A050': 0.5, 'A065': 0.5, 'A099': 1.5, 'A120': 1.5},
    "A255": {'A009': 1.0, 'A016': 2.0, 'A057': 1.0}, "A256": {'A027': 1.0, 'A030': 1.5, 'A033': 1.5, 'A143': 0.25}, "A257": {'A011': 1.0, 'A127': 2.0, 'A225': 2.0},
    "A258": {'A040': 0.5}, "A259": {'A045': 0.25, 'A073': 0.25}, "A260": {'A001': 1.0, 'A012': 1.5, 'A037': 0.25, 'A076': 1.0, 'A100': 0.25},
    "A261": {'A020': 0.25, 'A046': 1.5, 'A230': 1.5}, "A262": {'A010': 0.5, 'A013': 1.5, 'A038': 0.25, 'A039': 0.5, 'A043': 0.25}, "A263": {'A016': 0.5, 'A034': 1.0},
    "A264": {'A004': 2.0, 'A011': 0.25, 'A032': 1.5, 'A040': 1.5, 'A144': 0.5}, "A265": {'A022': 2.0, 'A031': 1.5}, "A266": {'A014': 1.5, 'A201': 1.5},
    "A267": {'A033': 1.5}, "A268": {'A043': 0.5, 'A046': 0.25}, "A269": {'A001': 1.5, 'A020': 1.5, 'A037': 0.25, 'A095': 0.5},
    "A270": {'A017': 2.0}, "A271": {'A103': 1.0, 'A255': 2.0}, "A272": {'A047': 2.0},
    "A273": {'A022': 2.0, 'A027': 0.25, 'A034': 2.0, 'A042': 0.5, 'A048': 0.25}, "A274": {'A004': 1.5, 'A005': 0.25, 'A030': 2.0, 'A048': 1.5, 'A204': 2.0}, "A275": {'A019': 0.5},
    "A276": {'A030': 1.0, 'A036': 0.5, 'A159': 1.0, 'A167': 2.0, 'A195': 0.5}, "A277": {'A006': 1.0, 'A150': 1.5}, "A278": {'A016': 0.25, 'A027': 1.5, 'A028': 1.5, 'A039': 1.0},
    "A279": {'A036': 1.5, 'A140': 0.25, 'A238': 1.5}, "A280": {'A026': 1.5, 'A194': 0.5}, "A281": {'A011': 1.0, 'A031': 0.5},
    "A282": {'A009': 2.0}, "A283": {'A042': 0.5, 'A084': 0.5, 'A119': 0.25}, "A284": {'A014': 1.0, 'A024': 0.25, 'A043': 1.5, 'A047': 0.25, 'A206': 1.0},
    "A285": {'A025': 3.0}, "A286": {'A222': 3.0}, "A287": {'A001': 0.5, 'A008': 1.5, 'A030': 1.5, 'A055': 0.25, 'A136': 1.0},
    "A288": {'A002': 1.0, 'A027': 0.25, 'A030': 2.0, 'A040': 2.0}, "A289": {'A014': 0.25, 'A030': 1.0}, "A290": {'A034': 1.0, 'A036': 1.5},
    "A291": {'A038': 0.5}, "A292": {'A012': 1.5, 'A023': 0.5, 'A036': 0.5, 'A039': 1.5, 'A042': 2.0}, "A293": {'A031': 0.25, 'A036': 2.0, 'A098': 0.5},
    "A294": {'A007': 0.25, 'A017': 1.5, 'A043': 1.0, 'A075': 2.0}, "A295": {'A014': 0.5, 'A038': 1.0, 'A041': 1.0}, "A296": {'A015': 2.0, 'A019': 0.25, 'A032': 1.0},
    "A297": {'A017': 1.0, 'A182': 1.0}, "A298": {'A003': 1.0, 'A049': 1.5}, "A299": {'A005': 0.5, 'A010': 0.25, 'A014': 0.25, 'A018': 0.25, 'A050': 1.5},
    "A300": {'A008': 1.0, 'A010': 1.0, 'A015': 1.0, 'A017': 0.25, 'A037': 0.5},
}

BASE_VOL_BPS = [
    20.52, 37.17, 32.93, 44.60, 19.24, 30.35, 30.65, 45.11, 25.08, 34.86,
    31.57, 27.51, 22.61, 35.37, 33.92, 29.66, 29.00, 20.50, 45.39, 46.56,
    28.31, 46.71, 35.75, 19.66, 31.84, 35.80, 29.07, 31.27, 43.10, 41.06,
    41.33, 18.90, 38.74, 34.54, 30.98, 36.18, 30.58, 45.44, 21.29, 37.04,
    38.77, 38.95, 39.33, 19.60, 44.08, 20.74, 33.66, 36.12, 36.96, 32.92,
]

CUST_FLOW_WEIGHT = {
    "FR3J": 0.1127,
    "UU9Y": 0.1017,
    "CJ2K": 0.0762,
    "VZ2N": 0.0,
    "AC8U": 0.0,
    "QH3B": 0.0,
    "WC8J": 0.0,
    "ZB2X": 0.0,
    "SV6O": 0.0,
    "TN8B": -0.0854,
    "CE3M": -0.0993,
    "TJ3G": -0.1007,
}

CUSTOMER_EDGE = {
    "FR3J": 4.3,
    "UU9Y": 4.1,
    "CJ2K": 2.7,
    "VZ2N": 0.0,
    "AC8U": 0.0,
    "QH3B": 0.0,
    "WC8J": 0.0,
    "ZB2X": 0.0,
    "SV6O": 0.0,
    "TN8B": -3.3,
    "CE3M": -4.4,
    "TJ3G": -4.5,
}


def limit_pair(product, closing):
    """Return (long, short) limit checked next: session limit when closing, else interval limit."""
    if closing:
        return product.get("max_long"), product.get("max_short")
    long_ = product.get("interval_max_long", product.get("max_long"))
    short = product.get("interval_max_short", product.get("max_short"))
    return long_, short


def within_max_risk(market, positions, product_id, signed):
    """Return True if a fill of `signed` units keeps product_id and all its groups within max_risk."""
    cap = market["products"][product_id].get("max_risk")
    if cap is not None and abs(positions.get(product_id, 0.0) + signed) > cap:
        return False
    for group in risk_groups(market):
        if product_id in group["weights"] and group.get("max_risk") is not None:
            if abs(group_position(group, positions, (product_id, signed))) > group["max_risk"]:
                return False
    return True


class _BaseDealer07:
    def __init__(
        self,
        base_edge_bps=7.3,
        settlement_weight=0.41,
        col_norm_power=0.5,
        flow_alpha_scale=7.8,
        impact_weight=0.32,
        inv_skew_bps=3.2,
        base_skew_bps=1.9,
        group_skew_bps=2.3,
        inventory_fraction=0.96,
        closing_fraction=0.96,
        base_band_lots=32.0,
        close_base_band_lots=88.0,
        gp_trade_speed=0.11,
        settle_flow_tilt=18.0,
        asymmetric_add_mult=0.68,
        asymmetric_rel_mult=1.32,
        base_add_mult=0.50,
        base_rel_mult=1.35,
        use_post_quote_guard=True,
        aggressive_mode=True,
        quote_close_rem=0,
        hedge_close_rem=0,
        base_close_rem=2,
        rem_band_mult=0.82,
        rem_speed=0.26,
        rem_tilt=12.0,
        adv_thresh=-2.0,
        adv_keep=0.08,
        form_step_mult=0.00048,
        base_tilt_mult=12.0,
        base_tilt_cap=30.0,
        base_step_mult=0.00050,
        gap_clip_bps=1.5,
        kalman_gain=0.15,
        dw_lag4=0.18,
        bp_rank_agg=2.95,
        bp_rank_pnl=1.30,
        bp_dumb_mult=1.15,
        bp_smart_add=4.5,
        bp_dumb_floor=3.8,
        bp_norm_floor=2.00,
        fr3j_min_floor=2.5,
        uu9y_min_floor=2.0,
        cj2k_min_floor=1.0,
        require_with_flow_min=0.5,
        rem_req_flow=0.0,
        deep_adv_thresh=-1.5,
        deep_adv_step_mult=1.4,
        whale_disc_pnl=0.45,
        whale_disc_agg=0.50,
        whale_min_px=100.0,
        prio_notional_w=0.25,
        use_event_shield=True,
        ev_hedge_band_mult=0.10,
        ev_hedge_speed=0.65,
        use_opp_px_regime=True,
        impact_opp_edge=7.62,
        multi_opp_edge=7.20,
        use_ex_pennying=True,
        ex_on_int1=True,
        ex_min_n=5,
        ex_penny_min_ev_bps=0.15,
        ex_edge_override=6.20,
        ex_inv_keep=0.58,
        ex_imp_weight=0.22,
        ex_inv_skew=2.50,
        use_arena_envelope=True,
        arena_min_ev_bps=-0.35,
        arena_ut_dumb_sp=-0.00018,
        arena_ut_neut_sp=0.00048,
        gen1_true_clock_decay=True,
        gen2_flow_gate=True,
        gen2_min_flow_align=-0.30,
        gen3_dumb_ticks=2,
        gen4_neut_ticks=2,
        gen5_bp1_envelope=True,
        gen5_int1_penny=True,
        gen5_neut_bp1_sp=0.00027,
        gen5_neut_min_ev=-0.25,
        gen5_neut_min_fair=0.35,
        gen5_dumb_min_ev=-0.60,
        gen5_dumb_min_fair=-4.20,
        gen6_skew_damp=0.22,
    ):
        self.base_edge_bps = float(base_edge_bps)
        self.settlement_weight = float(settlement_weight)
        self.col_norm_power = float(col_norm_power)
        self.flow_alpha_scale = float(flow_alpha_scale)
        self.impact_weight = float(impact_weight)
        self.inv_skew_bps = float(inv_skew_bps)
        self.base_skew_bps = float(base_skew_bps)
        self.group_skew_bps = float(group_skew_bps)
        self.inventory_fraction = float(inventory_fraction)
        self.closing_fraction = float(closing_fraction)
        self.base_band_lots = float(base_band_lots)
        self.close_base_band_lots = float(close_base_band_lots)
        self.gp_trade_speed = float(gp_trade_speed)
        self.settle_flow_tilt = float(settle_flow_tilt)
        self.asymmetric_add_mult = float(asymmetric_add_mult)
        self.asymmetric_rel_mult = float(asymmetric_rel_mult)
        self.base_add_mult = float(base_add_mult)
        self.base_rel_mult = float(base_rel_mult)
        self.use_post_quote_guard = bool(use_post_quote_guard)
        self.aggressive_mode = bool(aggressive_mode)
        self.quote_close_rem = int(quote_close_rem)
        self.hedge_close_rem = int(hedge_close_rem)
        self.base_close_rem = int(base_close_rem)
        self.rem_band_mult = float(rem_band_mult)
        self.rem_speed = float(rem_speed)
        self.rem_tilt = float(rem_tilt)
        self.adv_thresh = float(adv_thresh)
        self.adv_keep = float(adv_keep)
        self.form_step_mult = float(form_step_mult)
        self.base_tilt_mult = float(base_tilt_mult)
        self.base_tilt_cap = float(base_tilt_cap)
        self.base_step_mult = float(base_step_mult)
        self.gap_clip_bps = float(gap_clip_bps)
        self.kalman_gain = float(kalman_gain)
        self.dw_lag4 = float(dw_lag4)
        self.bp_rank_agg = float(bp_rank_agg)
        self.bp_rank_pnl = float(bp_rank_pnl)
        self.bp_dumb_mult = float(bp_dumb_mult)
        self.bp_smart_add = float(bp_smart_add)
        self.bp_dumb_floor = float(bp_dumb_floor)
        self.bp_norm_floor = float(bp_norm_floor)
        self.fr3j_min_floor = float(fr3j_min_floor)
        self.uu9y_min_floor = float(uu9y_min_floor)
        self.cj2k_min_floor = float(cj2k_min_floor)
        self.require_with_flow_min = float(require_with_flow_min)
        self.rem_req_flow = float(rem_req_flow)
        self.deep_adv_thresh = float(deep_adv_thresh)
        self.deep_adv_step_mult = float(deep_adv_step_mult)
        self.whale_disc_pnl = float(whale_disc_pnl)
        self.whale_disc_agg = float(whale_disc_agg)
        self.whale_min_px = float(whale_min_px)
        self.prio_notional_w = float(prio_notional_w)
        self.use_event_shield = bool(use_event_shield)
        self.ev_hedge_band_mult = float(ev_hedge_band_mult)
        self.ev_hedge_speed = float(ev_hedge_speed)
        self.use_opp_px_regime = bool(use_opp_px_regime)
        self.impact_opp_edge = float(impact_opp_edge)
        self.multi_opp_edge = float(multi_opp_edge)
        self.use_ex_pennying = bool(use_ex_pennying)
        self.ex_on_int1 = bool(ex_on_int1)
        self.ex_min_n = int(ex_min_n)
        self.ex_penny_min_ev_bps = float(ex_penny_min_ev_bps)
        self.ex_edge_override = float(ex_edge_override)
        self.ex_inv_keep = float(ex_inv_keep)
        self.ex_imp_weight = float(ex_imp_weight)
        self.ex_inv_skew = float(ex_inv_skew)
        self.use_arena_envelope = bool(use_arena_envelope)
        self.arena_min_ev_bps = float(arena_min_ev_bps)
        self.arena_ut_dumb_sp = float(arena_ut_dumb_sp)
        self.arena_ut_neut_sp = float(arena_ut_neut_sp)
        self.gen1_true_clock_decay = bool(gen1_true_clock_decay)
        self.gen2_flow_gate = bool(gen2_flow_gate)
        self.gen2_min_flow_align = float(gen2_min_flow_align)
        self.gen3_dumb_ticks = int(gen3_dumb_ticks)
        self.gen4_neut_ticks = int(gen4_neut_ticks)
        self.gen5_bp1_envelope = bool(gen5_bp1_envelope)
        self.gen5_int1_penny = bool(gen5_int1_penny)
        self.gen5_neut_bp1_sp = float(gen5_neut_bp1_sp)
        self.gen5_neut_min_ev = float(gen5_neut_min_ev)
        self.gen5_neut_min_fair = float(gen5_neut_min_fair)
        self.gen5_dumb_min_ev = float(gen5_dumb_min_ev)
        self.gen5_dumb_min_fair = float(gen5_dumb_min_fair)
        self.gen6_skew_damp = float(gen6_skew_damp)
        self.prev_base_scr = None
        self.prev_unimp_for_match = None
        self.high_px_opp_bps_ewma = 6.5
        self.high_px_opp_n = 0
        self.last_clock_scr = None

        self.pids = [f"A{i:03d}" for i in range(1, 301)]
        self.pid_to_idx = {p: i for i, p in enumerate(self.pids)}
        self.n_prod = len(self.pids)
        self.n_base = 50
        self._build_resolution_matrix()

        self.base_vol_bps = np.array(BASE_VOL_BPS, dtype=np.float64)
        self.base_vol_scale = self.base_vol_bps / 33.80
        self.base_var_weight = np.square(self.base_vol_scale)

        self.last_pv = -1
        self.last_iid = -1
        self.own_log_impact = np.zeros(self.n_prod, dtype=np.float64)
        self.cached_liquidity = np.full(self.n_prod, 10000.0, dtype=np.float64)
        self.smooth_rel_gap_bps = np.zeros(self.n_prod, dtype=np.float64)
        self.gap_initialized = False
        self.unimp_prices = np.full(self.n_prod, 100.0, dtype=np.float64)
        self.base_implied = np.full(self.n_prod, 100.0, dtype=np.float64)

        self.flow_ring = {}
        self.flow_pred_bps = np.zeros(self.n_prod, dtype=np.float64)

        self.cust_live_flow_w = dict(CUST_FLOW_WEIGHT)
        self.cust_live_edge = dict(CUSTOMER_EDGE)
        self.pending_rfqs_by_iid = {}
        self.unimp_hist_by_iid = {}
        self.cust_bayes_counts = {cid: [60.0 * (0.5 + 0.5 * (w / 0.20)), 60.0] for cid, w in CUST_FLOW_WEIGHT.items()}

        self.quote_add_pos = np.zeros(self.n_prod, dtype=np.float64)
        self.quote_add_neg = np.zeros(self.n_prod, dtype=np.float64)
        self.quote_add_g_pos = np.zeros(50, dtype=np.float64)
        self.quote_add_g_neg = np.zeros(50, dtype=np.float64)

        self.win_bps_ewma = 9.6
        self.pool_bps = {}
        self.opp_stats = {}
        self.my_orders = 0
        self.my_notional = 0.0
        self.opp_last_iid = {}
        self.wins = 0
        self.losses = 0
        self.expired = 0
        self._init_cross_sectional_solver()

    def _build_resolution_matrix(self):
        """Resolve multi-level formula DAG (depth 1-6) into base product weights W_base via memoized DFS."""
        self.W_base = np.zeros((self.n_prod, self.n_base), dtype=np.float64)
        computed = [False] * self.n_prod

        def resolve(idx):
            if computed[idx]:
                return self.W_base[idx]
            p = self.pids[idx]
            if idx < self.n_base and p not in SETTLES_AS:
                self.W_base[idx, idx] = 1.0
            else:
                for dep, coef in SETTLES_AS.get(p, {}).items():
                    dep_idx = self.pid_to_idx.get(dep, -1)
                    if 0 <= dep_idx < self.n_prod:
                        self.W_base[idx, :] += float(coef) * resolve(dep_idx)
            computed[idx] = True
            return self.W_base[idx]

        for i in range(self.n_prod):
            resolve(i)

    def _init_cross_sectional_solver(self):
        if self.n_prod > self.n_base:
            W_F = self.W_base[self.n_base:, :]
            row_l1 = np.maximum(1.0, np.sum(np.abs(W_F), axis=1))
            W_n = W_F / row_l1[:, None]
            self.cs_row_l1 = row_l1
            gram = W_n.T @ W_n + 4.5 * np.eye(self.n_base)
            self.cs_proj = np.linalg.solve(gram, W_n.T)
        else:
            self.cs_proj = None

    def _ensure_universe(self, market):
        prods = market.get("products")
        if not prods:
            return
        if len(prods) != self.n_prod or next(iter(prods)) not in self.pid_to_idx:
            self.pids = sorted(prods.keys())
            self.pid_to_idx = {p: i for i, p in enumerate(self.pids)}
            self.n_prod = len(self.pids)
            base_list = [p for p in self.pids if p not in SETTLES_AS]
            self.n_base = max(1, len(base_list))
            self.W_base = np.zeros((self.n_prod, self.n_base), dtype=np.float64)
            base_map = {p: bi for bi, p in enumerate(base_list)}
            computed = [False] * self.n_prod

            def resolve_custom(idx):
                if computed[idx]:
                    return self.W_base[idx]
                p = self.pids[idx]
                if p in base_map:
                    self.W_base[idx, base_map[p]] = 1.0
                else:
                    for dep, coef in SETTLES_AS.get(p, {}).items():
                        if dep in self.pid_to_idx:
                            self.W_base[idx, :] += float(coef) * resolve_custom(self.pid_to_idx[dep])
                computed[idx] = True
                return self.W_base[idx]

            for i in range(self.n_prod):
                resolve_custom(i)

            self.base_vol_bps = np.array([
                BASE_VOL_BPS[int(p[1:]) - 1] if (p.startswith("A") and p[1:].isdigit() and 1 <= int(p[1:]) <= 50) else 33.80
                for p in base_list
            ], dtype=np.float64)
            self.base_vol_scale = self.base_vol_bps / 33.80
            self.base_var_weight = np.square(self.base_vol_scale)
            self.own_log_impact = np.zeros(self.n_prod, dtype=np.float64)
            self.cached_liquidity = np.full(self.n_prod, 10000.0, dtype=np.float64)
            self.smooth_rel_gap_bps = np.zeros(self.n_prod, dtype=np.float64)
            self.gap_initialized = False
            self.unimp_prices = np.full(self.n_prod, 100.0, dtype=np.float64)
            self.base_implied = np.full(self.n_prod, 100.0, dtype=np.float64)
            self.flow_pred_bps = np.zeros(self.n_prod, dtype=np.float64)
            self.quote_add_pos = np.zeros(self.n_prod, dtype=np.float64)
            self.quote_add_neg = np.zeros(self.n_prod, dtype=np.float64)

    def _cust_tier(self, cid):
        edge = self.cust_live_edge.get(cid, 0.0)
        if edge > 1.5:
            return 1
        if edge < -1.5:
            return -1
        return 0

    def _update_market_state(self, market, orders=None):
        self._ensure_universe(market)
        pv = int(market.get("price_version", 0))
        iid = int(market.get("interval_id", 1))
        prices_dict = market.get("prices", {})
        prods = market.get("products", {})
        if iid != self.last_iid and self.unimp_prices is not None:
            self.prev_unimp_for_match = self.unimp_prices.copy()
        if self.use_event_shield and self.n_base > 0:
            cur_base_scr = np.array([float(prices_dict.get(self.pids[i], 100.0)) for i in range(self.n_base)], dtype=np.float64)
            if self.prev_base_scr is not None:
                for ev in price_events(market):
                    ev_pid = ev.get("product_id")
                    f_int = int(ev.get("first_interval", 0))
                    l_int = int(ev.get("last_interval", 0))
                    if ev_pid in self.pid_to_idx and f_int <= iid <= l_int:
                        b_idx = self.pid_to_idx[ev_pid]
                        if b_idx < self.n_base and self.prev_base_scr[b_idx] > 0:
                            pct = float(ev.get("mean_abs_pct", 1.0))
                            jump_ret = abs(math.log(cur_base_scr[b_idx] / self.prev_base_scr[b_idx]))
                            if jump_ret > max(0.0042, 0.35 * (pct / 100.0)):
                                self.own_log_impact[b_idx] = 0.0
            self.prev_base_scr = cur_base_scr

        if iid != self.last_iid:
            self.quote_add_pos.fill(0.0)
            self.quote_add_neg.fill(0.0)
            self.quote_add_g_pos.fill(0.0)
            self.quote_add_g_neg.fill(0.0)

        scr = np.array([float(prices_dict.get(p, 100.0)) for p in self.pids], dtype=np.float64)
        if self.gen1_true_clock_decay:
            if self.last_clock_scr is not None and len(self.last_clock_scr) == self.n_prod:
                n_base_changed = int(np.sum(np.abs(scr[:self.n_base] - self.last_clock_scr[:self.n_base]) > 1e-6))
                if n_base_changed < 25 and iid == self.last_iid:
                    self.last_pv = pv
            self.last_clock_scr = scr.copy()

        for i, p in enumerate(self.pids):
            liq = prods.get(p, {}).get("liquidity")
            if liq is not None and liq > 0:
                self.cached_liquidity[i] = float(liq)

        if self.last_pv > 0 and pv > self.last_pv:
            dt = min(10, pv - self.last_pv)
            hl = np.array([float(prods.get(p, {}).get("impact_half_life") or 11.7) for p in self.pids], dtype=np.float64)
            decay = np.power(0.5, (0.5 * dt) / np.maximum(1.0, hl))
            self.own_log_impact *= decay
        self.last_pv = pv

        unimp_raw = scr * np.exp(-self.own_log_impact)
        base_px = unimp_raw[:self.n_base].copy()

        self.base_implied = np.maximum(1e-4, self.W_base @ base_px)

        raw_rel_bps = ((unimp_raw - self.base_implied) / self.base_implied) * 10000.0
        raw_rel_bps[:self.n_base] = 0.0
        if self.gap_clip_bps < 90.0:
            raw_rel_bps = np.clip(raw_rel_bps, -self.gap_clip_bps, self.gap_clip_bps)

        if not self.gap_initialized:
            self.smooth_rel_gap_bps = raw_rel_bps.copy()
            self.smooth_rel_gap_bps[:self.n_base] = 0.0
            self.gap_initialized = True
        else:
            pred_bps = 0.931 * self.smooth_rel_gap_bps
            self.smooth_rel_gap_bps = pred_bps + self.kalman_gain * (raw_rel_bps - pred_bps)
            self.smooth_rel_gap_bps[:self.n_base] = 0.0

        self.unimp_prices = self.base_implied * (1.0 + self.smooth_rel_gap_bps / 10000.0)
        self.unimp_prices[:self.n_base] = base_px

        if iid > 0 and iid not in self.unimp_hist_by_iid:
            self.unimp_hist_by_iid[iid] = self.base_implied.copy()
            eval_iid = iid - 5
            if eval_iid in self.pending_rfqs_by_iid and eval_iid in self.unimp_hist_by_iid:
                old_base_imp = self.unimp_hist_by_iid.pop(eval_iid)
                cur_base_imp = self.base_implied
                diff_vec = cur_base_imp - old_base_imp
                for cid, idx, s_dir in self.pending_rfqs_by_iid.pop(eval_iid):
                    if cid in self.cust_bayes_counts and abs(diff_vec[idx]) > 1e-6:
                        hit = 1.0 if (diff_vec[idx] * s_dir > 0) else 0.0
                        cnts = self.cust_bayes_counts[cid]
                        cnts[0] += hit
                        cnts[1] += 1.0
                        x_post = cnts[0] / cnts[1]
                        se = 0.5 / math.sqrt(cnts[1])
                        if abs(x_post - 0.5) < 1.75 * se and CUST_FLOW_WEIGHT.get(cid, 0.0) == 0.0:
                            self.cust_live_flow_w[cid] = 0.0
                            self.cust_live_edge[cid] = 0.0
                        else:
                            w_prior = CUST_FLOW_WEIGHT.get(cid, 0.0)
                            w_emp = 1.65 * (x_post - 0.5)
                            self.cust_live_flow_w[cid] = 0.70 * w_prior + 0.30 * w_emp
                            e_prior = CUSTOMER_EDGE.get(cid, 0.0)
                            e_emp = 68.0 * (x_post - 0.5)
                            self.cust_live_edge[cid] = 0.70 * e_prior + 0.30 * e_emp
            if len(self.unimp_hist_by_iid) > 12:
                for k_old in [k for k in self.unimp_hist_by_iid if k < iid - 8]:
                    self.unimp_hist_by_iid.pop(k_old, None)

        if orders is not None and iid != self.last_iid:
            self.last_iid = iid
            for w_id in list(self.opp_stats.keys()):
                if iid - self.opp_last_iid.get(w_id, 0) >= 12:
                    self.opp_stats.pop(w_id, None)
            sig_vec = np.zeros(self.n_prod, dtype=np.float64)
            rfq_records = []
            for o in orders:
                cid = o.get("customer_id", "")
                pid = o.get("product_id", "")
                side = o.get("side", "")
                if pid in self.pid_to_idx and side in ("BUY", "SELL"):
                    idx = self.pid_to_idx[pid]
                    s_dir = 1.0 if side == "BUY" else -1.0
                    rfq_records.append((cid, idx, s_dir))
                    w_c = self.cust_live_flow_w.get(cid, 0.0)
                    if w_c != 0.0:
                        sig_vec[idx] += s_dir * w_c
            self.pending_rfqs_by_iid[iid] = rfq_records
            if len(self.pending_rfqs_by_iid) > 12:
                for k_old in [k for k in self.pending_rfqs_by_iid if k < iid - 8]:
                    self.pending_rfqs_by_iid.pop(k_old, None)

            self.flow_ring[iid] = sig_vec
            for old_k in [k for k in self.flow_ring if k < iid - 5]:
                self.flow_ring.pop(old_k, None)

            multi_opp_f = len(self.opp_stats) >= 3
            agg_sig = np.zeros(self.n_prod, dtype=np.float64)
            decay_weights = (1.0, 1.0, 0.82, 0.72, 0.25 if multi_opp_f else self.dw_lag4)
            for lag, dw in enumerate(decay_weights):
                vec = self.flow_ring.get(iid - lag)
                if vec is not None:
                    agg_sig += dw * vec

            row_l1 = np.maximum(1.0, np.sum(np.abs(self.W_base), axis=1))
            base_sig = self.W_base.T @ (agg_sig / row_l1)
            if self.col_norm_power > 0.0:
                c_load = np.maximum(1.0, np.sum(np.abs(self.W_base) / row_l1[:, None], axis=0))
                base_sig = base_sig * ((np.median(c_load) / c_load) ** self.col_norm_power)
            eff_fas = 7.2 if multi_opp_f else self.flow_alpha_scale
            base_bps = np.clip(eff_fas * base_sig * self.base_vol_scale, -8.5, 8.5)
            dollar_move = self.W_base @ (np.maximum(1.0, self.unimp_prices[:self.n_base]) * (base_bps / 10000.0))
            prop_bps = (dollar_move / np.maximum(1.0, self.base_implied)) * 10000.0
            self.flow_pred_bps = np.clip(prop_bps, -9.5, 9.5)

    def _fair_value(self, pid, market):
        idx = self.pid_to_idx.get(pid, -1)
        if idx < 0:
            return float(market.get("prices", {}).get(pid, 100.0))
        unimp_px = float(self.unimp_prices[idx])
        rel_gap_bps = float(self.smooth_rel_gap_bps[idx])
        rev_bps = max(-4.5, min(4.5, -self.settlement_weight * rel_gap_bps))
        flow_bps = float(self.flow_pred_bps[idx])
        return float(unimp_px * (1.0 + (rev_bps + flow_bps) / 10000.0))

    def _active_events(self, market):
        iid = int(market.get("interval_id", 1))
        active = {}
        for ev in price_events(market):
            ev_pid = ev.get("product_id")
            f_int = int(ev.get("first_interval", 0))
            l_int = int(ev.get("last_interval", 0))
            if ev_pid in self.pid_to_idx and (f_int - 1) <= iid <= l_int:
                b_idx = self.pid_to_idx[ev_pid]
                pct = float(ev.get("mean_abs_pct", 1.0))
                active[b_idx] = max(active.get(b_idx, 0.0), pct)
        return active

    def _is_ex_regime(self):
        if len(self.opp_stats) >= 3:
            return False
        if self.ex_on_int1 and self.high_px_opp_n == 0:
            return True
        return (self.high_px_opp_n >= self.ex_min_n) and (self.high_px_opp_bps_ewma <= 8.0)

    def quote(self, orders, market, portfolio):
        """Return {order_id: price or None} with joint worst-case product & group limit protection."""
        saved_edge = self.base_edge_bps
        saved_agg = self.aggressive_mode
        saved_imp_w = self.impact_weight
        saved_inv_skew = self.inv_skew_bps
        saved_cust = dict(self.cust_live_edge)
        try:
            if not orders:
                return {}
            multi_opp_pre = len(self.opp_stats) >= 3
            is_ex_pre = self._is_ex_regime()
            if multi_opp_pre and (not self.aggressive_mode):
                self.aggressive_mode = True
                self.base_edge_bps = self.multi_opp_edge
            elif is_ex_pre and self.use_ex_pennying:
                self.base_edge_bps = self.ex_edge_override
                self.impact_weight = self.ex_imp_weight
                self.inv_skew_bps = self.ex_inv_skew
            elif self.use_opp_px_regime and (not multi_opp_pre) and (self.high_px_opp_n >= 2 and self.high_px_opp_bps_ewma > 8.0):
                self.base_edge_bps = self.impact_opp_edge
                if self.ex_on_int1:
                    self.impact_weight = self.ex_imp_weight
                    self.inv_skew_bps = self.ex_inv_skew
            self._update_market_state(market, orders)
            prods = market.get("products", {})
            positions = portfolio.get("positions", {})
            pos_vec = np.array([float(positions.get(p, 0.0)) for p in self.pids], dtype=np.float64)
            base_delta = self.W_base.T @ pos_vec

            iid = int(market.get("interval_id", 1))
            r_info = round_info(market)
            num_intervals = int(r_info.get("NUM_INTERVALS", 400))
            rem_intervals = max(0, num_intervals - iid)

            ev_mult = np.ones(self.n_prod, dtype=np.float64)
            for ev in price_events(market):
                ev_pid = ev.get("product_id")
                f_int = int(ev.get("first_interval", 0))
                l_int = int(ev.get("last_interval", 0))
                if ev_pid in self.pid_to_idx and (f_int - 1) <= iid <= l_int:
                    b_idx = self.pid_to_idx[ev_pid]
                    pct = float(ev.get("mean_abs_pct", 1.0))
                    if b_idx < self.n_base:
                        for j in range(self.n_prod):
                            if abs(self.W_base[j, b_idx]) > 1e-6:
                                ev_mult[j] = max(ev_mult[j], 1.0 + 0.55 * pct)
                    else:
                        ev_mult[b_idx] = max(ev_mult[b_idx], 1.0 + 0.55 * pct)

            closing_soon = rem_intervals <= self.quote_close_rem
            groups = risk_groups(market)
            n_groups = len(groups)
            group_pos_cur = np.array([group_position(g, positions) for g in groups], dtype=np.float64)
            group_lim_eff = np.array([
                float((g.get("limit") if closing_soon else g.get("interval_limit", g.get("limit"))) or 100.0) - 2.0
                for g in groups
            ], dtype=np.float64)
            group_mr = np.array([float(g.get("max_risk") or 150.0) - 4.0 for g in groups], dtype=np.float64)
            group_cap = np.maximum(10.0, np.minimum(group_lim_eff, group_mr))

            prod_groups = [[] for _ in range(self.n_prod)]
            max_grp_w = np.zeros(self.n_prod, dtype=np.float64)
            for g_idx, g in enumerate(groups):
                for pid, w in g.get("weights", {}).items():
                    if pid in self.pid_to_idx:
                        p_i = self.pid_to_idx[pid]
                        prod_groups[p_i].append((g_idx, float(w)))
                        if float(w) > max_grp_w[p_i]:
                            max_grp_w[p_i] = float(w)

            pnl = float(portfolio.get("pnl", 0.0))
            max_opp_orders = max([v[0] for v in self.opp_stats.values()], default=0)
            max_opp_notional = max([v[1] for v in self.opp_stats.values()], default=0.0)
            deficit_o = max(0.0, (max_opp_orders - self.my_orders) / max(20.0, float(max_opp_orders))) if max_opp_orders > 0 else 0.0
            deficit_n = max(0.0, (max_opp_notional - self.my_notional) / max(10000.0, float(max_opp_notional))) if max_opp_notional > 0 else 0.0

            multi_opp = len(self.opp_stats) >= 3
            tot_dec = self.wins + self.losses
            hit_rate = (self.wins / tot_dec) if tot_dec >= 40 else 0.55
            bertrand_pressure = 0.0
            if multi_opp and tot_dec >= 40 and hit_rate < 0.45:
                bertrand_pressure = min(1.0, max(0.0, (0.45 - hit_rate) * 3.8))

            if pnl > 120.0:
                rank_sub_bps = min(2.4 if self.aggressive_mode else 1.5, 0.9 * deficit_o + 0.9 * deficit_n + (0.85 if self.aggressive_mode else 0.25))
            elif pnl > 20.0:
                rank_sub_bps = min(1.2 if self.aggressive_mode else 0.5, 0.5 * (deficit_o + deficit_n) + (0.35 if self.aggressive_mode else 0.0))
            else:
                rank_sub_bps = 0.0

            if bertrand_pressure > 0.0:
                rank_sub_bps += bertrand_pressure * (self.bp_rank_agg if self.aggressive_mode else self.bp_rank_pnl)

            candidates = []
            quotes = {}

            for o in orders:
                oid = o["order_id"]
                pid = o["product_id"]
                idx = self.pid_to_idx.get(pid, -1)
                if idx < 0 or pid not in prods:
                    quotes[oid] = None
                    continue
                prod = prods[pid]
                side = o["side"]
                qty = int(o["quantity"])
                if qty <= 0 or side not in ("BUY", "SELL"):
                    quotes[oid] = None
                    continue
                d_sign = -1.0 if side == "BUY" else 1.0
                signed = d_sign * qty

                unimp_px = float(self.unimp_prices[idx])
                rel_gap_bps = float(self.smooth_rel_gap_bps[idx])
                eff_sw = 0.38 if multi_opp else self.settlement_weight
                rev_bps = max(-4.5, min(4.5, -eff_sw * rel_gap_bps))
                flow_bps_i = float(self.flow_pred_bps[idx])
                fair = unimp_px * (1.0 + (rev_bps + flow_bps_i) / 10000.0)

                cur_pos = float(pos_vec[idx])
                long_lim, short_lim = limit_pair(prod, closing=closing_soon)
                lim_p = float(long_lim if d_sign > 0 else short_lim) if (long_lim is not None and short_lim is not None) else 50.0
                if cur_pos * d_sign < 0:
                    relief_units = min(float(qty), abs(cur_pos))
                else:
                    relief_units = 0.0
                new_units = float(qty) - relief_units
                relief_frac = relief_units / float(qty)

                fee_bps = float(prod.get("fee_rate", 0.0002)) * 10000.0 + (float(prod.get("fee_per_unit", 0.0)) / max(1.0, unimp_px)) * 10000.0
                k_liq = float(prod.get("liquidity") or 10000.0)
                direct_walk_bps = 10000.0 * (qty + 1.0) / (2.0 * max(100.0, k_liq))
                eff_walk_bps = direct_walk_bps if idx < self.n_base else min(direct_walk_bps, 0.30 * direct_walk_bps + 0.40)

                own_imp_bps = float(self.own_log_impact[idx]) * 10000.0
                imp_asym_bps = -d_sign * 0.45 * own_imp_bps

                hedge_cost_bps = (
                    (new_units / qty) * (fee_bps + self.impact_weight * eff_walk_bps + imp_asym_bps)
                    - relief_frac * (0.95 * fee_bps + 0.62 * eff_walk_bps)
                )

                cid = o.get("customer_id", "")
                cust_bps = self.cust_live_edge.get(cid, 0.0)
                if self.aggressive_mode and cust_bps < 0:
                    cust_bps *= 1.25
                if bertrand_pressure > 0.0:
                    if cust_bps < -1.5:
                        cust_bps *= (1.0 + self.bp_dumb_mult * bertrand_pressure)
                    elif cust_bps > 1.5:
                        cust_bps += self.bp_smart_add * bertrand_pressure

                mid_pos_ratio = (cur_pos + 0.5 * signed) / max(1.0, lim_p)
                p_dir = d_sign * mid_pos_ratio
                prod_skew = (self.inv_skew_bps * (self.asymmetric_add_mult if p_dir > 0 else self.asymmetric_rel_mult)) * p_dir * ev_mult[idx]

                w_row = self.W_base[idx]
                norm_scale = max(0.25, min(2.5, 120.0 / max(10.0, unimp_px)))
                var_w_row = w_row * self.base_var_weight * norm_scale
                base_exposure_change = float(np.dot(var_w_row, (base_delta + 0.5 * signed * w_row) / 60.0))
                b_dir = d_sign * base_exposure_change
                base_skew = (self.base_skew_bps * (self.base_add_mult if b_dir > 0 else self.base_rel_mult)) * b_dir

                grp_skew = 0.0
                for g_idx, w_g in prod_groups[idx]:
                    g_ratio = (group_pos_cur[g_idx] + 0.5 * signed * w_g) / max(1.0, group_cap[g_idx])
                    val = self.group_skew_bps * (d_sign * g_ratio)
                    grp_skew = max(grp_skew, val) if val > 0 else min(grp_skew, val)

                c_tier = self._cust_tier(cid)
                pool_anchor = self.pool_bps.get((c_tier, qty), self.win_bps_ewma)
                floor_p = 4.2 - 2.2 * bertrand_pressure
                w_base_e = 0.62 - 0.25 * bertrand_pressure
                anchor_bps = w_base_e * self.base_edge_bps + (1.0 - w_base_e) * max(floor_p, min(14.0, pool_anchor - (0.9 if self.aggressive_mode else 0.5)))

                w_min_px = 180.0 if multi_opp else self.whale_min_px
                w_disc_val = (0.45 if self.aggressive_mode else 0.20) if multi_opp else (self.whale_disc_agg if self.aggressive_mode else self.whale_disc_pnl)
                whale_disc = w_disc_val if (qty == 10 and unimp_px > w_min_px and pnl > 100.0 and cust_bps <= 0.0) else 0.0

                total_edge_bps = (
                    anchor_bps * ev_mult[idx]
                    + hedge_cost_bps
                    + cust_bps
                    + prod_skew
                    + base_skew
                    + grp_skew
                    - rank_sub_bps
                    - whale_disc
                )

                dumb_floor = 0.5 - self.bp_dumb_floor * bertrand_pressure
                norm_floor = (1.8 if self.aggressive_mode else 2.6) - self.bp_norm_floor * bertrand_pressure
                min_edge_bps = -2.8 if relief_frac > 0.5 else (dumb_floor if cust_bps < -2.0 else norm_floor)
                if not multi_opp:
                    if cid == "FR3J":
                        min_edge_bps = max(min_edge_bps, self.fr3j_min_floor)
                    elif cid == "UU9Y":
                        min_edge_bps = max(min_edge_bps, self.uu9y_min_floor)
                    elif cid == "CJ2K" or cust_bps > 2.0:
                        min_edge_bps = max(min_edge_bps, self.cj2k_min_floor)
                total_edge_bps = max(min_edge_bps, total_edge_bps)

                expected_alpha_bps = (
                    -d_sign * (rev_bps + flow_bps_i)
                    - cust_bps
                    + total_edge_bps
                    + 5.0 * relief_frac
                )
                eff_prio_w = 0.15 if multi_opp else self.prio_notional_w
                priority = expected_alpha_bps * (1.0 + eff_prio_w * math.log1p(qty * unimp_px / 100.0))
                if max_grp_w[idx] > 0:
                    priority /= (1.0 + 0.04 * max_grp_w[idx])
                candidates.append((priority, oid, idx, signed, side, fair, total_edge_bps, lim_p))

            candidates.sort(key=lambda x: x[0], reverse=True)

            add_pos = np.zeros(self.n_prod, dtype=np.float64)
            add_neg = np.zeros(self.n_prod, dtype=np.float64)
            add_g_pos = np.zeros(n_groups, dtype=np.float64)
            add_g_neg = np.zeros(n_groups, dtype=np.float64)

            for priority, oid, idx, signed, side, fair, total_edge_bps, lim_p in candidates:
                pid = self.pids[idx]
                prod = prods[pid]
                mr_p = float(prod.get("max_risk") or (lim_p * 1.5))
                cap_p = max(1.0, min(lim_p - 1.0, mr_p - 2.0) / ev_mult[idx])
                cur_p = float(pos_vec[idx])
                if signed > 0:
                    if cur_p + add_pos[idx] + signed > max(cap_p, cur_p):
                        quotes[oid] = None
                        continue
                else:
                    if cur_p + add_neg[idx] + signed < min(-cap_p, cur_p):
                        quotes[oid] = None
                        continue

                grp_ok = True
                for g_idx, w_g in prod_groups[idx]:
                    delta_g = signed * w_g
                    cur_g = group_pos_cur[g_idx]
                    cap_g = group_cap[g_idx]
                    if abs(delta_g) > group_mr[g_idx]:
                        grp_ok = False
                        break
                    if delta_g > 0:
                        if cur_g + add_g_pos[g_idx] + delta_g > max(cap_g, cur_g):
                            grp_ok = False
                            break
                    else:
                        if cur_g + add_g_neg[g_idx] + delta_g < min(-cap_g, cur_g):
                            grp_ok = False
                            break
                if not grp_ok:
                    quotes[oid] = None
                    continue

                adj_edge_bps = total_edge_bps
                queued_same = add_pos[idx] if signed > 0 else abs(add_neg[idx])
                if queued_same > 0:
                    adj_edge_bps += 1.6 * (queued_same / max(1.0, lim_p))

                edge_px = fair * (adj_edge_bps / 10000.0)
                raw_px = fair + edge_px if side == "BUY" else fair - edge_px
                tick = float(prod.get("tick_size", 0.01))
                q_px = round_quote(raw_px, tick, side)
                if q_px <= 0:
                    quotes[oid] = None
                    continue

                quotes[oid] = float(q_px)
                if signed > 0:
                    add_pos[idx] += signed
                else:
                    add_neg[idx] += signed
                for g_idx, w_g in prod_groups[idx]:
                    delta_g = signed * w_g
                    if delta_g > 0:
                        add_g_pos[g_idx] += delta_g
                    else:
                        add_g_neg[g_idx] += delta_g

            self.quote_add_pos = add_pos
            self.quote_add_neg = add_neg
            self.quote_add_g_pos = add_g_pos
            self.quote_add_g_neg = add_g_neg

            is_ex_now = self._is_ex_regime()
            prices_now = market.get("prices", {})
            if is_ex_now and self.use_ex_pennying and quotes:
                for o in orders:
                    oid = o["order_id"]
                    my_q = quotes.get(oid)
                    if my_q is None:
                        continue
                    pid = o["product_id"]
                    idx = self.pid_to_idx.get(pid, -1)
                    if idx < 0:
                        continue
                    scr = float(prices_now.get(pid, 0.0))
                    if scr <= 110.0:
                        continue
                    side = o["side"]
                    qty = int(o["quantity"])
                    cid = o.get("customer_id", "")
                    cust_bps = self.cust_live_edge.get(cid, 0.0)
                    if cust_bps > 1.5:
                        continue
                    tick = float(prods[pid].get("tick_size", 0.01))
                    ex_quote = round_quote(scr + 0.10 if side == "BUY" else scr - 0.10, tick, side)
                    beaten = (my_q > ex_quote) if side == "BUY" else (my_q < ex_quote)
                    if not beaten:
                        continue
                    cand_px = round_quote(scr + 0.09 if side == "BUY" else scr - 0.09, tick, side)
                    if cand_px <= 0:
                        continue
                    d_sign = -1.0 if side == "BUY" else 1.0
                    unimp_px = float(self.unimp_prices[idx])
                    rel_gap_bps = float(self.smooth_rel_gap_bps[idx])
                    rev_bps = max(-4.5, min(4.5, -self.settlement_weight * rel_gap_bps))
                    flow_bps_i = float(self.flow_pred_bps[idx])
                    fair = unimp_px * (1.0 + (rev_bps + flow_bps_i) / 10000.0)
                    cand_edge_bps = ((cand_px - fair) / fair * 10000.0) if side == "BUY" else ((fair - cand_px) / fair * 10000.0)
                    cur_pos = float(positions.get(pid, 0.0))
                    relief_frac = (min(float(qty), abs(cur_pos)) / float(qty)) if (cur_pos * d_sign < 0) else 0.0
                    k_liq = float(prods[pid].get("liquidity") or 10000.0)
                    direct_walk_bps = 10000.0 * (qty + 1.0) / (2.0 * max(100.0, k_liq))
                    eff_walk_bps = direct_walk_bps if idx < self.n_base else min(direct_walk_bps, 0.25 * direct_walk_bps + 0.30)
                    h_cost = (1.0 - relief_frac) * (0.55 * 2.0 + 0.25 * eff_walk_bps) - relief_frac * 1.8
                    net_ev_bps = cand_edge_bps - cust_bps - h_cost
                    if net_ev_bps >= self.ex_penny_min_ev_bps:
                        quotes[oid] = float(cand_px)
                if iid == 1 and self.gen5_int1_penny:
                    for o in orders:
                        oid = o["order_id"]
                        my_q = quotes.get(oid)
                        if my_q is None:
                            continue
                        pid = o["product_id"]
                        idx = self.pid_to_idx.get(pid, -1)
                        if idx < 0 or pid not in prods:
                            continue
                        cid = o.get("customer_id", "")
                        cust_bps = self.cust_live_edge.get(cid, 0.0)
                        if cust_bps > 1.5:
                            continue
                        side = o["side"]
                        d_sign = -1.0 if side == "BUY" else 1.0
                        rel_gap_bps = float(self.smooth_rel_gap_bps[idx])
                        rev_bps = max(-4.5, min(4.5, -self.settlement_weight * rel_gap_bps))
                        flow_bps_i = float(self.flow_pred_bps[idx])
                        flow_align = d_sign * (rev_bps + flow_bps_i)
                        if cust_bps < -1.5 or flow_align >= -0.15:
                            tick = float(prods[pid].get("tick_size", 0.01))
                            q_p1 = round_quote(my_q - tick if side == "BUY" else my_q + tick, tick, side)
                            if q_p1 > 0:
                                quotes[oid] = float(q_p1)
            elif multi_opp and self.use_arena_envelope and quotes:
                for o in orders:
                    oid = o["order_id"]
                    my_q = quotes.get(oid)
                    if my_q is None:
                        continue
                    pid = o["product_id"]
                    idx = self.pid_to_idx.get(pid, -1)
                    if idx < 0 or pid not in prods:
                        continue
                    prod = prods[pid]
                    side = o["side"]
                    qty = int(o["quantity"])
                    cid = o.get("customer_id", "")
                    cust_bps = self.cust_live_edge.get(cid, 0.0)
                    if cust_bps > 1.5:
                        continue
                    unimp_px = float(self.unimp_prices[idx])
                    if unimp_px <= 0:
                        continue
                    tick = float(prod.get("tick_size", 0.01))
                    k_liq = float(prod.get("liquidity") or 10000.0)
                    d_sign = -1.0 if side == "BUY" else 1.0
                    signed = d_sign * qty
                    rel_gap_bps = float(self.smooth_rel_gap_bps[idx])
                    rev_bps = max(-4.5, min(4.5, -self.settlement_weight * rel_gap_bps))
                    flow_bps_i = float(self.flow_pred_bps[idx])
                    fair = unimp_px * (1.0 + (rev_bps + flow_bps_i) / 10000.0)
                    cur_pos = float(pos_vec[idx])
                    lim_p = float(prod.get("interval_max_long") or 50.0)
                    relief_frac = (min(float(qty), abs(cur_pos)) / float(qty)) if (cur_pos * d_sign < 0) else 0.0
                    direct_walk_bps = 10000.0 * (qty + 1.0) / (2.0 * max(100.0, k_liq))
                    eff_walk_bps = direct_walk_bps if idx < self.n_base else min(direct_walk_bps, 0.28 * direct_walk_bps + 0.35)
                    h_cost_bps = (1.0 - relief_frac) * (0.35 * 2.0 + 0.18 * eff_walk_bps) - relief_frac * 2.2
                    mid_pos_ratio = (cur_pos + 0.5 * signed) / max(1.0, lim_p)
                    prod_skew = 2.4 * (d_sign * mid_pos_ratio)
                    w_row = self.W_base[idx]
                    norm_scale = max(0.25, min(2.5, 120.0 / max(10.0, unimp_px)))
                    var_w_row = w_row * self.base_var_weight * norm_scale
                    base_exp_chg = float(np.dot(var_w_row, (base_delta + 0.5 * signed * w_row) / 60.0))
                    base_skew = 1.4 * (d_sign * base_exp_chg)
                    form_px = float(self.base_implied[idx])
                    ut_sp = self.arena_ut_dumb_sp if cust_bps < -1.5 else self.arena_ut_neut_sp
                    q_ut = round_quote(form_px * (1.0 + ut_sp) if side == "BUY" else form_px * (1.0 - ut_sp), tick, side)
                    q_penny = round_quote(q_ut - tick if side == "BUY" else q_ut + tick, tick, side)
                    if q_penny > 0:
                        beaten = (my_q > q_ut) if side == "BUY" else (my_q < q_ut)
                        if beaten:
                            penny_edge_fair_bps = ((q_penny - fair) / fair * 10000.0) if side == "BUY" else ((fair - q_penny) / fair * 10000.0)
                            net_ev_bps = penny_edge_fair_bps - cust_bps - h_cost_bps - 0.5 * (prod_skew + base_skew)
                            if net_ev_bps >= self.arena_min_ev_bps and penny_edge_fair_bps >= (-3.8 if cust_bps < -1.5 else -0.5):
                                quotes[oid] = float(q_penny)
                                my_q = quotes[oid]

                    rev_bps_a = max(-4.5, min(4.5, -0.38 * rel_gap_bps))
                    fair_a = unimp_px * (1.0 + (rev_bps_a + flow_bps_i) / 10000.0)
                    flow_align = d_sign * (rev_bps_a + flow_bps_i)
                    skew_pen = self.gen6_skew_damp * max(0.0, prod_skew + base_skew) + 0.35 * min(0.0, prod_skew + base_skew)

                    if self.gen2_flow_gate and cust_bps >= -1.5 and flow_align < self.gen2_min_flow_align and relief_frac < 0.5:
                        safe_edge_bps = max(2.5, 5.0 + max(0.0, prod_skew + base_skew) + h_cost_bps)
                        q_safe = round_quote(fair_a * (1.0 + safe_edge_bps / 10000.0) if side == "BUY" else fair_a * (1.0 - safe_edge_bps / 10000.0), tick, side)
                        if q_safe > 0:
                            quotes[oid] = float(q_safe)
                        continue

                    if cust_bps < -1.5:
                        q_t1 = round_quote(q_ut - self.gen3_dumb_ticks * tick if side == "BUY" else q_ut + self.gen3_dumb_ticks * tick, tick, side)
                        q_05 = round_quote(fair_a * (1.0 - 0.00033) if side == "BUY" else fair_a * (1.0 + 0.00033), tick, side)
                        q_t2 = round_quote(q_05 - tick if side == "BUY" else q_05 + tick, tick, side)
                        target_q = (min(q_t1, q_t2) if side == "BUY" else max(q_t1, q_t2)) if flow_align >= -1.2 else q_t1
                        req_fair_bps = max(self.gen5_dumb_min_fair, self.gen5_dumb_min_ev + (1.25 * cust_bps) + h_cost_bps + skew_pen)
                        q_floor = round_quote(fair_a * (1.0 + req_fair_bps / 10000.0) if side == "BUY" else fair_a * (1.0 - req_fair_bps / 10000.0), tick, side)
                        cand_q = max(target_q, q_floor) if side == "BUY" else min(target_q, q_floor)
                        if cand_q > 0:
                            if (side == "BUY" and cand_q < quotes[oid]) or (side == "SELL" and cand_q > quotes[oid]):
                                quotes[oid] = float(cand_q)
                            elif cand_q == quotes[oid]:
                                q_nudge = round_quote(cand_q - tick if side == "BUY" else cand_q + tick, tick, side)
                                if q_nudge > 0 and ((side == "BUY" and q_nudge >= q_floor) or (side == "SELL" and q_nudge <= q_floor)):
                                    quotes[oid] = float(q_nudge)
                        continue

                    q_t1 = round_quote(q_ut - self.gen4_neut_ticks * tick if side == "BUY" else q_ut + self.gen4_neut_ticks * tick, tick, side)
                    target_q = q_t1
                    if self.gen5_bp1_envelope:
                        q_bp1 = round_quote(fair_a * (1.0 + self.gen5_neut_bp1_sp) if side == "BUY" else fair_a * (1.0 - self.gen5_neut_bp1_sp), tick, side)
                        q_t2 = round_quote(q_bp1 - tick if side == "BUY" else q_bp1 + tick, tick, side)
                        if flow_align >= 0.0 or relief_frac > 0.0:
                            target_q = min(q_t1, q_t2) if side == "BUY" else max(q_t1, q_t2)
                    req_fair_bps = max(self.gen5_neut_min_fair if relief_frac == 0.0 else -1.5, self.gen5_neut_min_ev + cust_bps + h_cost_bps + skew_pen)
                    q_floor = round_quote(fair_a * (1.0 + req_fair_bps / 10000.0) if side == "BUY" else fair_a * (1.0 - req_fair_bps / 10000.0), tick, side)
                    cand_q = max(target_q, q_floor) if side == "BUY" else min(target_q, q_floor)
                    if cand_q > 0:
                        if (side == "BUY" and cand_q < quotes[oid]) or (side == "SELL" and cand_q > quotes[oid]):
                            quotes[oid] = float(cand_q)
                        elif cand_q == quotes[oid]:
                            q_nudge = round_quote(cand_q - tick if side == "BUY" else cand_q + tick, tick, side)
                            if q_nudge > 0 and ((side == "BUY" and q_nudge >= q_floor) or (side == "SELL" and q_nudge <= q_floor)):
                                quotes[oid] = float(q_nudge)
            return quotes
        except Exception:
            return {}
        finally:
            self.base_edge_bps = saved_edge
            self.aggressive_mode = saved_agg
            self.impact_weight = saved_imp_w
            self.inv_skew_bps = saved_inv_skew
            self.cust_live_edge = saved_cust

    def hedge(self, market, portfolio):
        """Return exchange trades managing three-tier product/group limits and CRB warehouse beta."""
        saved_inv_f = self.inventory_fraction
        try:
            if (self._is_ex_regime() or self.ex_on_int1) and self.use_ex_pennying and len(self.opp_stats) < 3:
                self.inventory_fraction = self.ex_inv_keep
            self._update_market_state(market)
            prods = market.get("products", {})
            positions = portfolio.get("positions", {})
            init_pos_vec = np.array([float(positions.get(p, 0.0)) for p in self.pids], dtype=np.float64)
            pos_vec = init_pos_vec.copy()

            closing = bool(market.get("closing"))
            iid = int(market.get("interval_id", 1))
            r_info = round_info(market)
            num_intervals = int(r_info.get("NUM_INTERVALS", 400))
            rem_intervals = max(0, num_intervals - iid)
            end_mode = closing or (rem_intervals <= self.hedge_close_rem)
            multi_opp = (len(self.opp_stats) >= 3) and (not closing)

            groups = risk_groups(market)
            trades_by_idx = {}

            def add_trade(idx, signed_qty):
                if signed_qty == 0:
                    return
                trades_by_idx[idx] = trades_by_idx.get(idx, 0) + int(signed_qty)
                pos_vec[idx] += int(signed_qty)

            def enforce_hard_guards():
                for idx, pid in enumerate(self.pids):
                    prod = prods.get(pid, {})
                    if not prod.get("tradable_against_exchange", True):
                        continue
                    lot = float(prod.get("lot_size", 1))
                    long_lim, short_lim = limit_pair(prod, closing=end_mode)
                    lim = float(long_lim if pos_vec[idx] >= 0 else short_lim) if (long_lim is not None and short_lim is not None) else 50.0
                    mr = float(prod.get("max_risk") or (lim * 1.5))
                    hard_cap = min(lim, (mr - 1.0) if multi_opp else (mr if closing else (mr - 1.0)))
                    cur = pos_vec[idx]
                    if cur > hard_cap:
                        q = round_lot(cur - hard_cap + (lot if cur - hard_cap > 0 else 0.0), lot) if multi_opp else (int(math.ceil((cur - hard_cap) / lot)) * int(lot))
                        if q > 0:
                            add_trade(idx, -int(q))
                    elif cur < -hard_cap:
                        q = round_lot((-hard_cap) - cur + (lot if (-hard_cap) - cur > 0 else 0.0), lot) if multi_opp else (int(math.ceil(((-hard_cap) - cur) / lot)) * int(lot))
                        if q > 0:
                            add_trade(idx, int(q))

                for g_idx, g in enumerate(groups):
                    g_lim = float((g.get("limit") if end_mode else g.get("interval_limit", g.get("limit"))) or 100.0)
                    g_mr = float(g.get("max_risk") or 150.0)
                    g_cap = min(g_lim, (g_mr - 1.0) if multi_opp else (g_mr if closing else (g_mr - 1.0)))
                    weights = g.get("weights", {})
                    g_val = sum(float(w) * pos_vec[self.pid_to_idx[p]] for p, w in weights.items() if p in self.pid_to_idx)
                    if abs(g_val) > g_cap:
                        excess = abs(g_val) - g_cap
                        sign_g = 1.0 if g_val > 0 else -1.0
                        members = []
                        for p, w in weights.items():
                            if p in self.pid_to_idx:
                                m_idx = self.pid_to_idx[p]
                                if pos_vec[m_idx] * sign_g > 0 and prods.get(p, {}).get("tradable_against_exchange", True):
                                     k_m = float(prods[p].get("liquidity") or 3330.0)
                                     members.append((k_m * float(w), m_idx, float(w)))
                        members.sort(reverse=True)
                        for _, m_idx, w_m in members:
                            if excess <= 0:
                                break
                            avail_lots = int(abs(pos_vec[m_idx]))
                            need_lots = int(math.ceil(excess / w_m))
                            tr_lots = min(avail_lots, need_lots)
                            if tr_lots > 0:
                                add_trade(m_idx, -int(sign_g * tr_lots))
                                excess -= tr_lots * w_m

            enforce_hard_guards()

            for idx in range(self.n_base, self.n_prod):
                cur = pos_vec[idx]
                if abs(cur) < 1.0:
                    continue
                pid = self.pids[idx]
                prod = prods.get(pid, {})
                if not prod.get("tradable_against_exchange", True):
                    continue
                lot = float(prod.get("lot_size", 1))
                lim_s = float(prod.get("max_long") or 50.0)
                lim_i = float(prod.get("interval_max_long") or lim_s)
                k_liq = float(prod.get("liquidity") or 3330.0)

                rel_gap_bps = float(self.smooth_rel_gap_bps[idx])
                exp_move_bps = -0.511 * rel_gap_bps + float(self.flow_pred_bps[idx])
                u_move = (1.0 if cur > 0 else -1.0) * exp_move_bps

                if closing:
                    keep_c = (0.0 if self.n_prod <= 10 else (self.closing_fraction if multi_opp else 1.0)) * lim_s
                    target = np.clip(cur, -keep_c, keep_c)
                    max_step = int(abs(cur - target))
                elif rem_intervals <= self.hedge_close_rem:
                    keep = max(self.closing_fraction, 0.80) * lim_s
                    target = np.clip(cur, -keep, keep)
                    max_step = max(3, int(math.ceil(abs(cur - target) / max(1, rem_intervals))))
                else:
                    step_mult = self.form_step_mult
                    if cur * exp_move_bps > 0.5:
                        keep = max(self.inventory_fraction, 0.75) * lim_i
                    elif cur * exp_move_bps < self.adv_thresh:
                        keep = self.adv_keep * lim_i
                        if (not multi_opp) and u_move < self.deep_adv_thresh:
                            step_mult *= self.deep_adv_step_mult
                    else:
                        keep = self.inventory_fraction * lim_i
                    target = np.clip(cur, -keep, keep)
                    max_step = max(1, int(round(k_liq * step_mult)))

                diff = cur - target
                if abs(diff) >= lot:
                    step = int(round_lot(min(abs(diff), max_step * lot), lot))
                    signed_tr = -step if diff > 0 else step
                    if not closing:
                        if signed_tr > 0 and (cur + signed_tr + self.quote_add_pos[idx] > lim_i - 1.0):
                            signed_tr = max(0, int(math.floor(lim_i - 1.0 - cur - self.quote_add_pos[idx])))
                        elif signed_tr < 0 and (cur + signed_tr + self.quote_add_neg[idx] < -(lim_i - 1.0)):
                            signed_tr = min(0, int(math.ceil(-(lim_i - 1.0) - cur - self.quote_add_neg[idx])))
                    if signed_tr != 0:
                        add_trade(idx, signed_tr)

            net_base_delta = self.W_base.T @ pos_vec
            for b_idx in range(self.n_base):
                pid = self.pids[b_idx]
                prod = prods.get(pid, {})
                if not prod.get("tradable_against_exchange", True):
                    continue
                lot = float(prod.get("lot_size", 1))
                cur_b = pos_vec[b_idx]
                delta_b = float(net_base_delta[b_idx])
                lim_s = float(prod.get("max_long") or 50.0)
                lim_i = float(prod.get("interval_max_long") or lim_s)
                k_liq = float(prod.get("liquidity") or 10000.0)
                vol_scale = float(self.base_vol_scale[b_idx])

                flow_bps = float(self.flow_pred_bps[b_idx])
                m3 = len(self.opp_stats) >= 3
                eff_base_band = 34.0 if m3 else self.base_band_lots
                eff_close_band = 85.0 if m3 else self.close_base_band_lots
                eff_gp_speed = 0.10 if m3 else self.gp_trade_speed
                eff_rem_speed = 0.28 if m3 else self.rem_speed
                if closing:
                    if abs(cur_b) > lim_s:
                        q_trim = int(round_lot(abs(cur_b) - lim_s, lot))
                        if q_trim > 0:
                            add_trade(b_idx, -q_trim if cur_b > 0 else q_trim)
                            cur_b = pos_vec[b_idx]
                            delta_b = float((self.W_base.T @ pos_vec)[b_idx])
                    desired_delta = np.clip((flow_bps / (2.2 * vol_scale)) * self.settle_flow_tilt, -15.0, 15.0) if (self.settle_flow_tilt > 0 and abs(flow_bps) > 1.2) else 0.0
                    no_trade_band = 0.0 if self.n_prod <= 10 else eff_close_band / max(0.7, min(1.3, vol_scale))
                    speed = 1.0
                elif rem_intervals <= self.base_close_rem:
                    desired_delta = np.clip((flow_bps / (2.2 * vol_scale)) * self.rem_tilt, -self.base_tilt_cap, self.base_tilt_cap) if abs(flow_bps) > 1.1 else 0.0
                    no_trade_band = (self.rem_band_mult * eff_base_band) / max(0.7, min(1.3, vol_scale))
                    speed = eff_rem_speed
                else:
                    desired_delta = np.clip((flow_bps / (2.2 * vol_scale)) * self.base_tilt_mult, -self.base_tilt_cap, self.base_tilt_cap) if abs(flow_bps) > 1.1 else 0.0
                    no_trade_band = eff_base_band / max(0.7, min(1.3, vol_scale))
                    speed = eff_gp_speed

                delta_err = delta_b - desired_delta
                if abs(delta_err) > no_trade_band:
                    excess_err = delta_err - (math.copysign(no_trade_band, delta_err) if no_trade_band > 0 else 0.0)
                    raw_change = -speed * excess_err
                    if (not closing) and (not multi_opp):
                        tr_sign = 1.0 if raw_change > 0 else -1.0
                        req_min = self.rem_req_flow if rem_intervals <= self.base_close_rem else self.require_with_flow_min
                        if tr_sign * flow_bps < req_min:
                            continue
                    max_step = int(abs(raw_change)) if closing else max(1, int(round(k_liq * self.base_step_mult)))
                    step = int(round_lot(min(abs(raw_change), max_step * lot), lot))
                    if step > 0:
                        active_lim = (lim_s if (closing and not multi_opp) else (lim_s - 1.0)) if end_mode else (lim_i - 1.0)
                        max_up = max(0.0, active_lim - self.quote_add_pos[b_idx]) if not closing else active_lim
                        max_dn = min(0.0, -active_lim - self.quote_add_neg[b_idx]) if not closing else -active_lim
                        proposed = cur_b + (step if raw_change > 0 else -step)
                        proposed = np.clip(proposed, min(cur_b, max_dn), max(cur_b, max_up))
                        actual_trade = int(round_lot(abs(proposed - cur_b), lot)) * (1 if proposed > cur_b else -1)
                        if actual_trade != 0:
                            add_trade(b_idx, actual_trade)

            if self.use_post_quote_guard and not closing:
                for idx in list(trades_by_idx.keys()):
                    tr_q = trades_by_idx[idx]
                    if tr_q == 0:
                        continue
                    prod = prods.get(self.pids[idx], {})
                    long_lim, short_lim = limit_pair(prod, closing=end_mode)
                    lim = float(long_lim if pos_vec[idx] >= 0 else short_lim) if (long_lim is not None and short_lim is not None) else 50.0
                    if tr_q > 0 and pos_vec[idx] + self.quote_add_pos[idx] > lim - 1.0:
                        cut = min(tr_q, int(math.ceil(pos_vec[idx] + self.quote_add_pos[idx] - (lim - 1.0))))
                        if cut > 0:
                            add_trade(idx, -cut)
                    elif tr_q < 0 and pos_vec[idx] + self.quote_add_neg[idx] < -(lim - 1.0):
                        cut = min(-tr_q, int(math.ceil(-(lim - 1.0) - (pos_vec[idx] + self.quote_add_neg[idx]))))
                        if cut > 0:
                            add_trade(idx, cut)

                for g_idx, g in enumerate(groups):
                    g_lim = float((g.get("limit") if end_mode else g.get("interval_limit", g.get("limit"))) or 100.0) - 1.0
                    weights = g.get("weights", {})
                    g_val = sum(float(w) * pos_vec[self.pid_to_idx[p]] for p, w in weights.items() if p in self.pid_to_idx)
                    q_pos = self.quote_add_g_pos[g_idx] if g_idx < len(self.quote_add_g_pos) else 0.0
                    q_neg = self.quote_add_g_neg[g_idx] if g_idx < len(self.quote_add_g_neg) else 0.0
                    if g_val + q_pos > g_lim:
                        excess = (g_val + q_pos) - g_lim
                        for p, w in weights.items():
                            if excess <= 0:
                                break
                            if p in self.pid_to_idx:
                                m_idx = self.pid_to_idx[p]
                                tr_q = trades_by_idx.get(m_idx, 0)
                                if tr_q > 0:
                                    rev = min(tr_q, int(math.ceil(excess / float(w))))
                                    if rev > 0:
                                        add_trade(m_idx, -rev)
                                        excess -= rev * float(w)
                    if g_val + q_neg < -g_lim:
                        excess = -g_lim - (g_val + q_neg)
                        for p, w in weights.items():
                            if excess <= 0:
                                break
                            if p in self.pid_to_idx:
                                m_idx = self.pid_to_idx[p]
                                tr_q = trades_by_idx.get(m_idx, 0)
                                if tr_q < 0:
                                    rev = min(-tr_q, int(math.ceil(excess / float(w))))
                                    if rev > 0:
                                        add_trade(m_idx, rev)
                                        excess -= rev * float(w)

            enforce_hard_guards()

            ordered_items = sorted(
                [(idx, signed_q) for idx, signed_q in trades_by_idx.items() if signed_q != 0],
                key=lambda item: (0 if init_pos_vec[item[0]] * item[1] < 0 else 1, -abs(item[1])),
            )
            trades = []
            for idx, signed_q in ordered_items:
                if signed_q > 0:
                    trades.append((self.pids[idx], "BUY", int(signed_q)))
                elif signed_q < 0:
                    trades.append((self.pids[idx], "SELL", int(-signed_q)))

            if self.use_event_shield and (not closing) and rem_intervals > max(1, self.hedge_close_rem):
                active_ev = self._active_events(market)
                if active_ev:
                    positions_after = dict(portfolio.get("positions", {}))
                    for pid_t, side_t, qty_t in trades:
                        positions_after[pid_t] = positions_after.get(pid_t, 0.0) + (qty_t if side_t == "BUY" else -qty_t)
                    pos_vec_a = np.array([float(positions_after.get(p, 0.0)) for p in self.pids], dtype=np.float64)
                    net_base_a = self.W_base.T @ pos_vec_a
                    group_pos_cur = np.array([group_position(g, positions_after) for g in groups], dtype=np.float64)
                    group_lim = np.array([
                        min(float(g.get("interval_limit", g.get("limit")) or 100.0) - 2.0, float(g.get("max_risk") or 150.0) - 4.0)
                        for g in groups
                    ], dtype=np.float64)
                    prod_groups = [[] for _ in range(self.n_prod)]
                    for g_idx, g in enumerate(groups):
                        for pid_g, w_g in g.get("weights", {}).items():
                            if pid_g in self.pid_to_idx:
                                prod_groups[self.pid_to_idx[pid_g]].append((g_idx, float(w_g)))
                    existing_pids = {t[0] for t in trades}
                    for b_idx in active_ev:
                        if b_idx >= self.n_base:
                            continue
                        pid_b = self.pids[b_idx]
                        if pid_b in existing_pids:
                            continue
                        prod_b = prods.get(pid_b, {})
                        if not prod_b.get("tradable_against_exchange", True):
                            continue
                        delta_b = float(net_base_a[b_idx])
                        band = self.ev_hedge_band_mult * self.base_band_lots
                        if abs(delta_b) > band:
                            excess = delta_b - math.copysign(band, delta_b)
                            raw_change = -self.ev_hedge_speed * excess
                            k_liq = float(prod_b.get("liquidity") or 10000.0)
                            lot = float(prod_b.get("lot_size", 1))
                            max_step = max(1, int(round(k_liq * self.base_step_mult * 1.6)))
                            step = int(round_lot(min(abs(raw_change), max_step * lot), lot))
                            if step > 0:
                                signed_tr = step if raw_change > 0 else -step
                                cur_b = pos_vec_a[b_idx]
                                lim_i = float(prod_b.get("interval_max_long") or 100.0) - 2.0
                                if signed_tr > 0:
                                    max_add = max(0.0, lim_i - cur_b - self.quote_add_pos[b_idx])
                                    signed_tr = min(signed_tr, int(round_lot(max_add, lot)))
                                else:
                                    max_sub = max(0.0, cur_b - self.quote_add_neg[b_idx] - (-lim_i))
                                    signed_tr = -min(abs(signed_tr), int(round_lot(max_sub, lot)))
                                if signed_tr != 0:
                                    ok_g = True
                                    for g_idx, w_g in prod_groups[b_idx]:
                                        new_g = group_pos_cur[g_idx] + signed_tr * w_g
                                        q_g_add = self.quote_add_g_pos[g_idx] if signed_tr > 0 else self.quote_add_g_neg[g_idx]
                                        if abs(new_g + q_g_add) > group_lim[g_idx]:
                                            ok_g = False
                                            break
                                    if ok_g:
                                        side_str = "BUY" if signed_tr > 0 else "SELL"
                                        q_abs = abs(int(signed_tr))
                                        trades.append((pid_b, side_str, q_abs))
                                        if not multi_opp:
                                            s_dir = 1.0 if signed_tr > 0 else -1.0
                                            self.own_log_impact[b_idx] = np.clip(self.own_log_impact[b_idx] + s_dir * (q_abs / k_liq), -0.015, 0.015)
            return trades
        except Exception:
            return []
        finally:
            self.inventory_fraction = saved_inv_f

    def on_fill(self, fill, portfolio, exchange=None):
        try:
            if not isinstance(fill, dict):
                return
            pid = fill.get("product_id")
            qty = float(fill.get("quantity", 0.0))
            px = float(fill.get("price", 0.0))
            if fill.get("source") == "exchange" and pid in self.pid_to_idx:
                idx = self.pid_to_idx[pid]
                k_liq = float(self.cached_liquidity[idx])
                s = 1.0 if fill.get("side") == "BUY" else -1.0
                est_imp = s * qty / max(100.0, k_liq)
                pb = fill.get("price_before")
                pa = fill.get("price_after")
                if pb is not None and pa is not None and float(pb) > 0 and float(pa) > 0:
                    obs_imp = math.log(float(pa) / float(pb))
                    d_imp = obs_imp if (obs_imp * est_imp >= 0 and abs(obs_imp) < abs(est_imp)) else est_imp
                else:
                    d_imp = est_imp
                self.own_log_impact[idx] = np.clip(self.own_log_impact[idx] + d_imp, -0.012, 0.012)
            elif fill.get("source") == "customer":
                self.my_orders += 1
                self.my_notional += qty * px
        except Exception:
            pass

    def on_customer_result(self, result):
        try:
            if not isinstance(result, dict):
                return
            status = result.get("status")
            if status == "expired":
                self.expired += 1
                return
            traded = bool(result.get("traded"))
            if traded:
                self.wins += 1
            else:
                self.losses += 1
            winner = result.get("winner")
            win_px = result.get("price")
            qty = int(result.get("quantity", 0))
            pid = result.get("product_id")
            cid = result.get("customer_id", "")
            iid = int(result.get("interval_id", self.last_iid))
            if winner and not traded and win_px is not None:
                self.opp_last_iid[winner] = iid
                st = self.opp_stats.setdefault(winner, [0, 0.0])
                st[0] += 1
                st[1] += qty * float(win_px)
            if (not traded) and win_px is not None and pid in self.pid_to_idx and self.prev_unimp_for_match is not None:
                idx_m = self.pid_to_idx[pid]
                ref_m = float(self.prev_unimp_for_match[idx_m])
                if ref_m > 250.0:
                    m_bps_opp = abs(float(win_px) - ref_m) / ref_m * 10000.0
                    if 0.05 <= m_bps_opp <= 35.0:
                        self.high_px_opp_n += 1
                        a_opp = 0.20 if self.high_px_opp_n <= 15 else 0.08
                        self.high_px_opp_bps_ewma = (1.0 - a_opp) * self.high_px_opp_bps_ewma + a_opp * m_bps_opp
            if win_px is not None and pid in self.pid_to_idx:
                idx = self.pid_to_idx[pid]
                unimp = float(self.unimp_prices[idx])
                if unimp > 0:
                    m_bps = abs(float(win_px) - unimp) / unimp * 10000.0
                    min_m = 0.05 if len(self.opp_stats) >= 3 else 0.5
                    w_new = 0.10 if len(self.opp_stats) >= 3 else 0.08
                    if min_m <= m_bps <= 30.0:
                        self.win_bps_ewma = 0.96 * self.win_bps_ewma + 0.04 * m_bps
                        key = (self._cust_tier(cid), qty)
                        old = self.pool_bps.get(key, self.win_bps_ewma)
                        self.pool_bps[key] = (1.0 - w_new) * old + w_new * m_bps
        except Exception:
            pass

    def on_ack(self, ack):
        pass

class _R6Tracker(_BaseDealer07):
    """OU-Gap-Adjusted Cauchy-IRLS WLS + Total Stream Impact tracker for high-impact multi-bot arenas."""
    def __init__(
        self,
        wls_iters=5,
        r6_arena_min_ev=1.40,
        r6_neut_min_ev=1.40,
        r6_neut_min_fair=2.00,
        r6_dumb_min_ev=0.30,
        r6_dumb_min_fair=-2.00,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_total_impact = True
        self.r6_arena_pos_ev = True
        self.wls_iters = int(wls_iters)
        self.r6_arena_min_ev = float(r6_arena_min_ev)
        self.r6_neut_min_ev = float(r6_neut_min_ev)
        self.r6_neut_min_fair = float(r6_neut_min_fair)
        self.r6_dumb_min_ev = float(r6_dumb_min_ev)
        self.r6_dumb_min_fair = float(r6_dumb_min_fair)

        self.total_log_impact = np.zeros(self.n_prod, dtype=np.float64)
        self.prev_scr_vec = None
        self.rival_imp_seen = 0
        self.own_last_trade_pv = -1
        self.W_F = self.W_base[self.n_base:, :]

    def on_market(self, market, portfolio, exchange=None):
        try:
            self._update_market_state(market, market.get("active_orders"))
        except Exception:
            pass

    def _update_market_state(self, market, orders=None):
        self._ensure_universe(market)
        pv = int(market.get("price_version", 0))
        iid = int(market.get("interval_id", 1))
        prices_dict = market.get("prices", {})
        prods = market.get("products", {})
        if iid != self.last_iid and self.unimp_prices is not None:
            self.prev_unimp_for_match = self.unimp_prices.copy()

        scr = np.array([float(prices_dict.get(p, 100.0)) for p in self.pids], dtype=np.float64)
        hl = np.array([float(prods.get(p, {}).get("impact_half_life") or 11.7) for p in self.pids], dtype=np.float64)

        if self.use_event_shield and self.n_base > 0:
            cur_base_scr = scr[:self.n_base].copy()
            if self.prev_base_scr is not None:
                for ev in price_events(market):
                    ev_pid = ev.get("product_id")
                    f_int = int(ev.get("first_interval", 0))
                    l_int = int(ev.get("last_interval", 0))
                    if ev_pid in self.pid_to_idx and f_int <= iid <= l_int:
                        b_idx = self.pid_to_idx[ev_pid]
                        if b_idx < self.n_base and self.prev_base_scr[b_idx] > 0:
                            pct = float(ev.get("mean_abs_pct", 1.0))
                            jump_ret = abs(math.log(cur_base_scr[b_idx] / self.prev_base_scr[b_idx]))
                            if jump_ret > max(0.0042, 0.35 * (pct / 100.0)):
                                self.own_log_impact[b_idx] = 0.0
                                self.total_log_impact[b_idx] = 0.0
            self.prev_base_scr = cur_base_scr

        if self.prev_scr_vec is not None and len(self.prev_scr_vec) == self.n_prod and pv > self.last_pv:
            ch = np.abs(scr - self.prev_scr_vec) > 1e-6
            n_base_ch = int(np.sum(ch[:self.n_base]))
            n_form_ch = int(np.sum(ch[self.n_base:]))
            if (n_base_ch < 35 or n_form_ch < 140) and iid == self.last_iid:
                log_diff = np.zeros(self.n_prod, dtype=np.float64)
                log_diff[ch] = np.log(np.maximum(scr[ch], 1e-6) / np.maximum(self.prev_scr_vec[ch], 1e-6))
                self.total_log_impact = np.clip(self.total_log_impact + log_diff, -0.06, 0.06)
                if pv != self.own_last_trade_pv and np.max(np.abs(log_diff)) > 0.00015:
                    self.rival_imp_seen += 1
            else:
                decay = np.power(0.5, 0.5 / np.maximum(1.0, hl))
                self.total_log_impact *= decay
                self.own_log_impact *= decay
        self.last_pv = pv
        self.prev_scr_vec = scr.copy()

        if iid != self.last_iid:
            self.quote_add_pos.fill(0.0)
            self.quote_add_neg.fill(0.0)
            self.quote_add_g_pos.fill(0.0)
            self.quote_add_g_neg.fill(0.0)

        for i, p in enumerate(self.pids):
            liq = prods.get(p, {}).get("liquidity")
            if liq is not None and liq > 0:
                self.cached_liquidity[i] = float(liq)

        scr_base = scr[:self.n_base]
        stream_base = scr_base * np.exp(-self.total_log_impact[:self.n_base])
        if self.n_prod > self.n_base and self.gap_initialized and self.wls_iters > 0 and self.W_F.shape[0] == (self.n_prod - self.n_base):
            pred_ou_rel = 0.931 * (self.smooth_rel_gap_bps[self.n_base:] / 10000.0)
            scr_form_unimp = scr[self.n_base:] * np.exp(-self.total_log_impact[self.n_base:])
            adj_scr_form = scr_form_unimp / (1.0 + pred_ou_rel)
            row_scale = np.maximum(1.0, self.W_F @ stream_base)
            W_norm = self.W_F / row_scale[:, None]
            y_norm = adj_scr_form / row_scale

            P_est = stream_base.copy()
            prior_prec = 4e-3 / np.maximum(1.0, stream_base ** 2)
            for _ in range(self.wls_iters):
                resid = y_norm - (W_norm @ P_est)
                w_rel = 1.0 / (1.0 + (resid / 2.0e-4) ** 2)
                WH = W_norm.T * w_rel
                try:
                    P_est = np.linalg.solve(WH @ W_norm + np.diag(prior_prec), WH @ y_norm + prior_prec * stream_base)
                except Exception:
                    break
            I_base_wls = np.clip(np.log(np.maximum(scr_base, 1e-6) / np.maximum(P_est, 1e-6)), -0.06, 0.06)
            P_base_clean = P_est / (1.0 + 0.01 * I_base_wls)
            if np.max(np.abs(I_base_wls - self.own_log_impact[:self.n_base])) > 0.0006:
                self.rival_imp_seen += 1
            self.total_log_impact[:self.n_base] = np.clip(np.log(np.maximum(scr_base, 1e-6) / np.maximum(P_base_clean, 1e-6)), -0.06, 0.06)
            base_px = P_base_clean
        else:
            base_px = stream_base.copy()

        self.base_implied = np.maximum(1e-4, self.W_base @ base_px)

        unimp_raw = scr * np.exp(-self.total_log_impact)
        unimp_raw[:self.n_base] = base_px
        raw_rel_bps = ((unimp_raw - self.base_implied) / self.base_implied) * 10000.0
        raw_rel_bps[:self.n_base] = 0.0
        if self.gap_clip_bps < 90.0:
            raw_rel_bps = np.clip(raw_rel_bps, -self.gap_clip_bps, self.gap_clip_bps)

        if not self.gap_initialized:
            self.smooth_rel_gap_bps = raw_rel_bps.copy()
            self.smooth_rel_gap_bps[:self.n_base] = 0.0
            self.gap_initialized = True
        else:
            pred_bps = 0.931 * self.smooth_rel_gap_bps
            self.smooth_rel_gap_bps = pred_bps + self.kalman_gain * (raw_rel_bps - pred_bps)
            self.smooth_rel_gap_bps[:self.n_base] = 0.0

        self.unimp_prices = self.base_implied * (1.0 + self.smooth_rel_gap_bps / 10000.0)
        self.unimp_prices[:self.n_base] = base_px

        if iid > 0 and iid not in self.unimp_hist_by_iid:
            self.unimp_hist_by_iid[iid] = self.base_implied.copy()
            eval_iid = iid - 5
            if eval_iid in self.pending_rfqs_by_iid and eval_iid in self.unimp_hist_by_iid:
                old_base_imp = self.unimp_hist_by_iid.pop(eval_iid)
                cur_base_imp = self.base_implied
                diff_vec = cur_base_imp - old_base_imp
                for cid, idx, s_dir in self.pending_rfqs_by_iid.pop(eval_iid):
                    if cid in self.cust_bayes_counts and abs(diff_vec[idx]) > 1e-6:
                        hit = 1.0 if (diff_vec[idx] * s_dir > 0) else 0.0
                        cnts = self.cust_bayes_counts[cid]
                        cnts[0] += hit
                        cnts[1] += 1.0
                        x_post = cnts[0] / cnts[1]
                        se = 0.5 / math.sqrt(cnts[1])
                        if abs(x_post - 0.5) < 1.75 * se and CUST_FLOW_WEIGHT.get(cid, 0.0) == 0.0:
                            self.cust_live_flow_w[cid] = 0.0
                            self.cust_live_edge[cid] = 0.0
                        else:
                            w_prior = CUST_FLOW_WEIGHT.get(cid, 0.0)
                            w_emp = 1.65 * (x_post - 0.5)
                            self.cust_live_flow_w[cid] = 0.70 * w_prior + 0.30 * w_emp
                            e_prior = CUSTOMER_EDGE.get(cid, 0.0)
                            e_emp = 68.0 * (x_post - 0.5)
                            self.cust_live_edge[cid] = 0.70 * e_prior + 0.30 * e_emp
            if len(self.unimp_hist_by_iid) > 12:
                for k_old in [k for k in self.unimp_hist_by_iid if k < iid - 8]:
                    self.unimp_hist_by_iid.pop(k_old, None)

        if orders is not None and iid != self.last_iid:
            self.last_iid = iid
            for w_id in list(self.opp_stats.keys()):
                if iid - self.opp_last_iid.get(w_id, 0) >= 12:
                    self.opp_stats.pop(w_id, None)
            sig_vec = np.zeros(self.n_prod, dtype=np.float64)
            rfq_records = []
            for o in orders:
                cid = o.get("customer_id", "")
                pid = o.get("product_id", "")
                side = o.get("side", "")
                if pid in self.pid_to_idx and side in ("BUY", "SELL"):
                    idx = self.pid_to_idx[pid]
                    s_dir = 1.0 if side == "BUY" else -1.0
                    rfq_records.append((cid, idx, s_dir))
                    w_c = self.cust_live_flow_w.get(cid, 0.0)
                    if w_c != 0.0:
                        sig_vec[idx] += s_dir * w_c
            self.pending_rfqs_by_iid[iid] = rfq_records
            if len(self.pending_rfqs_by_iid) > 12:
                for k_old in [k for k in self.pending_rfqs_by_iid if k < iid - 8]:
                    self.pending_rfqs_by_iid.pop(k_old, None)

            self.flow_ring[iid] = sig_vec
            for old_k in [k for k in self.flow_ring if k < iid - 5]:
                self.flow_ring.pop(old_k, None)

            multi_opp_f = len(self.opp_stats) >= 3
            agg_sig = np.zeros(self.n_prod, dtype=np.float64)
            decay_weights = (1.0, 1.0, 0.82, 0.72, 0.25 if multi_opp_f else self.dw_lag4)
            for lag, dw in enumerate(decay_weights):
                vec = self.flow_ring.get(iid - lag)
                if vec is not None:
                    agg_sig += dw * vec

            row_l1 = np.maximum(1.0, np.sum(np.abs(self.W_base), axis=1))
            base_sig = self.W_base.T @ (agg_sig / row_l1)
            if self.col_norm_power > 0.0:
                c_load = np.maximum(1.0, np.sum(np.abs(self.W_base) / row_l1[:, None], axis=0))
                base_sig = base_sig * ((np.median(c_load) / c_load) ** self.col_norm_power)
            eff_fas = 7.2 if multi_opp_f else self.flow_alpha_scale
            base_bps = np.clip(eff_fas * base_sig * self.base_vol_scale, -8.5, 8.5)
            dollar_move = self.W_base @ (np.maximum(1.0, self.unimp_prices[:self.n_base]) * (base_bps / 10000.0))
            prop_bps = (dollar_move / np.maximum(1.0, self.base_implied)) * 10000.0
            self.flow_pred_bps = np.clip(prop_bps, -9.5, 9.5)

    def quote(self, orders, market, portfolio):
        saved_a_ev = self.arena_min_ev_bps
        saved_n_ev = self.gen5_neut_min_ev
        saved_n_fair = self.gen5_neut_min_fair
        saved_d_ev = self.gen5_dumb_min_ev
        saved_d_fair = self.gen5_dumb_min_fair
        try:
            if self.r6_arena_pos_ev and (len(self.opp_stats) >= 3 or self.rival_imp_seen >= 1):
                self.arena_min_ev_bps = self.r6_arena_min_ev
                self.gen5_neut_min_ev = self.r6_neut_min_ev
                self.gen5_neut_min_fair = self.r6_neut_min_fair
                self.gen5_dumb_min_ev = self.r6_dumb_min_ev
                self.gen5_dumb_min_fair = self.r6_dumb_min_fair
            return super().quote(orders, market, portfolio)
        finally:
            self.arena_min_ev_bps = saved_a_ev
            self.gen5_neut_min_ev = saved_n_ev
            self.gen5_neut_min_fair = saved_n_fair
            self.gen5_dumb_min_ev = saved_d_ev
            self.gen5_dumb_min_fair = saved_d_fair



C2_ACC = {'UU9Y': 0.561, 'FR3J': 0.556, 'CJ2K': 0.536, 'CE3M': 0.434, 'TJ3G': 0.435, 'TN8B': 0.452, 'WC8J': 0.505, 'SV6O': 0.499, 'VZ2N': 0.497, 'AC8U': 0.497, 'ZB2X': 0.502, 'QH3B': 0.496}
C2_VOL5 = {'A001': 0.014795, 'A002': 0.024472, 'A003': 0.020881, 'A004': 0.032198, 'A005': 0.0124, 'A006': 0.023733, 'A007': 0.023541, 'A008': 0.035188, 'A009': 0.01525, 'A010': 0.025454, 'A011': 0.020657, 'A012': 0.020349, 'A013': 0.016678, 'A014': 0.025145, 'A015': 0.023082, 'A016': 0.022693, 'A017': 0.021041, 'A018': 0.016294, 'A019': 0.035016, 'A020': 0.03406, 'A021': 0.018859, 'A022': 0.032598, 'A023': 0.024912, 'A024': 0.013441, 'A025': 0.020573, 'A026': 0.023831, 'A027': 0.021494, 'A028': 0.024736, 'A029': 0.029215, 'A030': 0.029017, 'A031': 0.024229, 'A032': 0.011852, 'A033': 0.026337, 'A034': 0.024058, 'A035': 0.020443, 'A036': 0.023781, 'A037': 0.021658, 'A038': 0.030608, 'A039': 0.015366, 'A040': 0.027696, 'A041': 0.025019, 'A042': 0.026766, 'A043': 0.029105, 'A044': 0.014198, 'A045': 0.031429, 'A046': 0.013445, 'A047': 0.023612, 'A048': 0.021632, 'A049': 0.024464, 'A050': 0.022143, 'A051': 0.020215, 'A052': 0.01375, 'A053': 0.016516, 'A054': 0.012994, 'A055': 0.012693, 'A056': 0.02407, 'A057': 0.011066, 'A058': 0.015431, 'A059': 0.021571, 'A060': 0.014522, 'A061': 0.009467, 'A062': 0.01086, 'A063': 0.00987, 'A064': 0.012375, 'A065': 0.009878, 'A066': 0.009397, 'A067': 0.020689, 'A068': 0.013453, 'A069': 0.015163, 'A070': 0.009606, 'A071': 0.010304, 'A072': 0.01934, 'A073': 0.013681, 'A074': 0.032202, 'A075': 0.021661, 'A076': 0.012828, 'A077': 0.011776, 'A078': 0.015423, 'A079': 0.011218, 'A080': 0.00958, 'A081': 0.009227, 'A082': 0.024909, 'A083': 0.009698, 'A084': 0.013035, 'A085': 0.009585, 'A086': 0.01403, 'A087': 0.031421, 'A088': 0.030622, 'A089': 0.012366, 'A090': 0.013447, 'A091': 0.009592, 'A092': 0.023779, 'A093': 0.00927, 'A094': 0.017996, 'A095': 0.011455, 'A096': 0.027712, 'A097': 0.016161, 'A098': 0.010026, 'A099': 0.024898, 'A100': 0.024475, 'A101': 0.013465, 'A102': 0.023555, 'A103': 0.021187, 'A104': 0.017144, 'A105': 0.014807, 'A106': 0.023709, 'A107': 0.010615, 'A108': 0.010297, 'A109': 0.021665, 'A110': 0.020083, 'A111': 0.01343, 'A112': 0.009457, 'A113': 0.010396, 'A114': 0.024723, 'A115': 0.013407, 'A116': 0.011149, 'A117': 0.011742, 'A118': 0.019203, 'A119': 0.01649, 'A120': 0.015968, 'A121': 0.021532, 'A122': 0.011067, 'A123': 0.009251, 'A124': 0.022961, 'A125': 0.030632, 'A126': 0.012621, 'A127': 0.01749, 'A128': 0.022053, 'A129': 0.017433, 'A130': 0.013017, 'A131': 0.01266, 'A132': 0.024087, 'A133': 0.02144, 'A134': 0.023799, 'A135': 0.010165, 'A136': 0.022078, 'A137': 0.020097, 'A138': 0.011705, 'A139': 0.023787, 'A140': 0.010795, 'A141': 0.023544, 'A142': 0.017393, 'A143': 0.009999, 'A144': 0.016456, 'A145': 0.011897, 'A146': 0.011423, 'A147': 0.014834, 'A148': 0.01893, 'A149': 0.020556, 'A150': 0.009093, 'A151': 0.009237, 'A152': 0.011954, 'A153': 0.012371, 'A154': 0.00896, 'A155': 0.024957, 'A156': 0.011926, 'A157': 0.015207, 'A158': 0.022717, 'A159': 0.029092, 'A160': 0.012395, 'A161': 0.007219, 'A162': 0.014188, 'A163': 0.018825, 'A164': 0.031428, 'A165': 0.012769, 'A166': 0.013442, 'A167': 0.016594, 'A168': 0.009352, 'A169': 0.016544, 'A170': 0.027664, 'A171': 0.015162, 'A172': 0.020929, 'A173': 0.01094, 'A174': 0.020625, 'A175': 0.023543, 'A176': 0.008455, 'A177': 0.01477, 'A178': 0.029513, 'A179': 0.011211, 'A180': 0.009236, 'A181': 0.023937, 'A182': 0.013405, 'A183': 0.013361, 'A184': 0.010498, 'A185': 0.024079, 'A186': 0.024481, 'A187': 0.012822, 'A188': 0.017964, 'A189': 0.016284, 'A190': 0.018504, 'A191': 0.009702, 'A192': 0.013808, 'A193': 0.020538, 'A194': 0.012051, 'A195': 0.011035, 'A196': 0.009039, 'A197': 0.012495, 'A198': 0.013414, 'A199': 0.017693, 'A200': 0.008513, 'A201': 0.018882, 'A202': 0.012627, 'A203': 0.019979, 'A204': 0.016274, 'A205': 0.026375, 'A206': 0.013528, 'A207': 0.008315, 'A208': 0.016575, 'A209': 0.015711, 'A210': 0.023842, 'A211': 0.011374, 'A212': 0.010439, 'A213': 0.0277, 'A214': 0.013624, 'A215': 0.021255, 'A216': 0.011005, 'A217': 0.032179, 'A218': 0.027726, 'A219': 0.021499, 'A220': 0.020479, 'A221': 0.016415, 'A222': 0.009387, 'A223': 0.01412, 'A224': 0.013552, 'A225': 0.014852, 'A226': 0.015803, 'A227': 0.020614, 'A228': 0.010484, 'A229': 0.026869, 'A230': 0.00921, 'A231': 0.015091, 'A232': 0.008776, 'A233': 0.011449, 'A234': 0.023063, 'A235': 0.01921, 'A236': 0.012613, 'A237': 0.011807, 'A238': 0.008777, 'A239': 0.016666, 'A240': 0.015385, 'A241': 0.013402, 'A242': 0.009565, 'A243': 0.009573, 'A244': 0.020547, 'A245': 0.02244, 'A246': 0.023534, 'A247': 0.02496, 'A248': 0.024226, 'A249': 0.014789, 'A250': 0.017397, 'A251': 0.015816, 'A252': 0.009646, 'A253': 0.02953, 'A254': 0.008218, 'A255': 0.010521, 'A256': 0.012627, 'A257': 0.012677, 'A258': 0.027701, 'A259': 0.015985, 'A260': 0.008663, 'A261': 0.009067, 'A262': 0.011858, 'A263': 0.017763, 'A264': 0.010539, 'A265': 0.024738, 'A266': 0.015634, 'A267': 0.026311, 'A268': 0.019522, 'A269': 0.010388, 'A270': 0.021048, 'A271': 0.010079, 'A272': 0.023649, 'A273': 0.017328, 'A274': 0.013539, 'A275': 0.035016, 'A276': 0.01233, 'A277': 0.008236, 'A278': 0.01115, 'A279': 0.007075, 'A280': 0.015836, 'A281': 0.015131, 'A282': 0.015241, 'A283': 0.01073, 'A284': 0.01223, 'A285': 0.020541, 'A286': 0.009391, 'A287': 0.0118, 'A288': 0.016706, 'A289': 0.020424, 'A290': 0.017582, 'A291': 0.030641, 'A292': 0.013494, 'A293': 0.009536, 'A294': 0.017792, 'A295': 0.014889, 'A296': 0.010822, 'A297': 0.01218, 'A298': 0.01833, 'A299': 0.010674, 'A300': 0.014456}


class _JSv09Core(_R6Tracker):
    """JSv09 Multi-Tick Sim & Live Engine Core:
    1. Formula-to-Base L1 Coherence Clock Classifier (_is_true_clock_move: ||dS_F - W_F dS_B||_1 < 0.45 ||W_F dS_B||_1)
       distinguishing true 0.5s clock ticks from 50-product rival exchange trade batches with 100% precision.
    2. Closed-Form Stream Impact Ingestion + Jensen-Corrected Effective Half-Life (h_eff = 0.90 * hl) + Cauchy-IRLS WLS.
    3. Single-Pass Interval Hedging + Settlement-Safe Closing Hedge (eliminating intra-interval ack->hedge() cascades
       and non-breaching closing unwinds into impact-distorted screens).
    4. Covariance-Projected Cross-Asset Informed Drift (D_base / _cov_d_bps) + First-Mover Base Lean in hedge()
       with automatic me_last queue-position detection and marginal-cost walk cap.
    5. Asymmetric Screen-Impact Umbrella + Small-Lot Clean-Drift Tie-Breaker + Smart Customer Arena Floor.
    """
    def __init__(
        self,
        r6_arena_min_ev=1.55,
        r6_neut_min_ev=1.55,
        r6_neut_min_fair=1.95,
        r6_dumb_min_ev=0.25,
        r6_dumb_min_fair=-1.95,
        smart_arena_floor=12.8,
        umbrella_w=0.52,
        umbrella_cap_bps=7.8,
        adv_d_weight=0.15,
        fav_d_tighten_w=0.18,
        fav_d_cap_bps=2.5,
        small_lot_nudge_ticks=1,
        use_clean_close=True,
        use_base_lean=True,
        lean_scale=2.2,
        max_lean_frac=0.28,
        max_entry_imp_bps=3.5,
        me_last_entry_imp_bps=14.0,
        max_walk_bps=40.0,
        fade_thresh_bps=32.0,
        **kwargs,
    ):
        super().__init__(
            r6_arena_min_ev=r6_arena_min_ev,
            r6_neut_min_ev=r6_neut_min_ev,
            r6_neut_min_fair=r6_neut_min_fair,
            r6_dumb_min_ev=r6_dumb_min_ev,
            r6_dumb_min_fair=r6_dumb_min_fair,
            **kwargs,
        )
        self.smart_arena_floor = float(smart_arena_floor)
        self.umbrella_w = float(umbrella_w)
        self.umbrella_cap_bps = float(umbrella_cap_bps)
        self.adv_d_weight = float(adv_d_weight)
        self.fav_d_tighten_w = float(fav_d_tighten_w)
        self.fav_d_cap_bps = float(fav_d_cap_bps)
        self.small_lot_nudge_ticks = int(small_lot_nudge_ticks)
        self.use_clean_close = bool(use_clean_close)
        self.use_base_lean = bool(use_base_lean)
        self.lean_scale = float(lean_scale)
        self.max_lean_frac = float(max_lean_frac)
        self.max_entry_imp_bps = float(max_entry_imp_bps)
        self.me_last_entry_imp_bps = float(me_last_entry_imp_bps)
        self.max_walk_bps = float(max_walk_bps)
        self.fade_thresh_bps = float(fade_thresh_bps)

        self._last_hedge_key = None
        self._last_closing_pv = -1
        self._last_quoted_clock_pv = -1
        self._last_quoted_ct = -1
        self._cov_signals = []
        self._seen_cov_oids = set()
        self._cov_d_base = np.zeros(self.n_base, dtype=np.float64)
        self._cov_d_bps = np.zeros(self.n_prod, dtype=np.float64)
        self._vol5_vec = np.array([float(C2_VOL5.get(p, 0.015)) for p in self.pids], dtype=np.float64)
        self._last_lean_iid = -1
        self._iid_open_pv = -1
        self._om_iid = -1
        self._me_last_detected = False
        self._last_sent_pv = -1

    def on_market(self, market, portfolio, exchange=None):
        iid = int(market.get("interval_id", 1))
        pv = int(market.get("price_version", 0))
        if iid != self._om_iid:
            self._om_iid = iid
            self._iid_open_pv = pv
        return super().on_market(market, portfolio, exchange)

    def on_ack(self, ack):
        for ex in ack.get("executions", []):
            if self._last_sent_pv > 0 and int(ex.get("price_version", 0)) >= self._last_sent_pv + 4:
                self._me_last_detected = True

    def _is_true_clock_move(self, scr, prev_scr, iid):
        if iid != self.last_iid:
            return True
        ch = np.abs(scr - prev_scr) > 1e-6
        n_base_ch = int(np.sum(ch[:self.n_base]))
        n_form_ch = int(np.sum(ch[self.n_base:]))
        if n_base_ch < 42 or n_form_ch < 200:
            return False
        d_base = scr[:self.n_base] - prev_scr[:self.n_base]
        d_form = scr[self.n_base:] - prev_scr[self.n_base:]
        d_imp = self.W_F @ d_base
        l1_imp = float(np.sum(np.abs(d_imp)))
        if l1_imp < 1e-6:
            return False
        l1_err = float(np.sum(np.abs(d_form - d_imp)))
        return l1_err < 0.45 * l1_imp

    def _ingest_price_stream(self, market):
        self._ensure_universe(market)
        pv = int(market.get("price_version", 0))
        iid = int(market.get("interval_id", 1))
        if pv <= self.last_pv and iid == self.last_iid:
            return False
        prices_dict = market.get("prices", {})
        scr = np.array([float(prices_dict.get(p, 100.0)) for p in self.pids], dtype=np.float64)
        if self.prev_scr_vec is not None and len(self.prev_scr_vec) == self.n_prod and pv > self.last_pv:
            if not self._is_true_clock_move(scr, self.prev_scr_vec, iid):
                ch_b = np.abs(scr[:self.n_base] - self.prev_scr_vec[:self.n_base]) > 1e-6
                if np.any(ch_b):
                    log_diff_b = np.zeros(self.n_base, dtype=np.float64)
                    log_diff_b[ch_b] = np.log(np.maximum(scr[:self.n_base][ch_b], 1e-6) / np.maximum(self.prev_scr_vec[:self.n_base][ch_b], 1e-6))
                    self.total_log_impact[:self.n_base] = np.clip(self.total_log_impact[:self.n_base] + log_diff_b, -0.08, 0.08)
                    if pv != self.own_last_trade_pv and np.max(np.abs(log_diff_b)) > 0.00015:
                        self.rival_imp_seen += 1
                d_base_unimp = scr[:self.n_base] - self.prev_scr_vec[:self.n_base]
                d_form_damped = 0.01 * (self.W_F @ d_base_unimp)
                expected_form = self.prev_scr_vec[self.n_base:] + d_form_damped
                rel_form_move = (scr[self.n_base:] - expected_form) / np.maximum(1.0, expected_form)
                ch_f = np.abs(rel_form_move) > 3.5e-5
                if np.any(ch_f):
                    log_diff_f = np.zeros(self.n_prod - self.n_base, dtype=np.float64)
                    log_diff_f[ch_f] = np.log(np.maximum(scr[self.n_base:][ch_f], 1e-6) / np.maximum(expected_form[ch_f], 1e-6))
                    self.total_log_impact[self.n_base:] = np.clip(self.total_log_impact[self.n_base:] + log_diff_f, -0.08, 0.08)
                self.last_pv = pv
                self.prev_scr_vec = scr
                return False
        return True

    def _update_cov_signal(self, orders, iid):
        self._cov_signals = [(t, v) for (t, v) in self._cov_signals if iid - t < 5]
        if orders:
            new_vec = np.zeros(self.n_base, dtype=np.float64)
            has_new = False
            c_sqrt = math.sqrt(2.0 / math.pi)
            fair = np.maximum(1.0, self.unimp_prices if self.unimp_prices is not None else np.ones(self.n_prod))
            sig_b2 = self._vol5_vec[:self.n_base] ** 2
            for o in orders:
                oid = o.get("order_id")
                if oid in self._seen_cov_oids:
                    continue
                self._seen_cov_oids.add(oid)
                cid = o.get("customer_id", "")
                acc = C2_ACC.get(cid, 0.5)
                if abs(acc - 0.5) < 0.02:
                    continue
                pi = self.pid_to_idx.get(o.get("product_id", ""), -1)
                if pi < 0:
                    continue
                s_dir = 1.0 if o.get("side") == "BUY" else -1.0
                e_move = 0.85 * (2.0 * acc - 1.0) * c_sqrt * self._vol5_vec[pi] * s_dir
                if pi < self.n_base:
                    new_vec[pi] += e_move
                    has_new = True
                else:
                    w_row = self.W_base[pi]
                    s_b = w_row * fair[:self.n_base] / fair[pi]
                    denom = max(float(np.sum((s_b ** 2) * sig_b2)), 1e-10)
                    beta = s_b * sig_b2 / denom
                    new_vec += beta * e_move
                    has_new = True
            if has_new:
                self._cov_signals.append((iid, new_vec))
        D_base = np.zeros(self.n_base, dtype=np.float64)
        for t, v in self._cov_signals:
            D_base += ((5.0 - (iid - t)) / 5.0) * v
        self._cov_d_base = D_base
        if self.unimp_prices is not None:
            fair = np.maximum(1.0, self.unimp_prices)
            d_px = self.W_base @ (fair[:self.n_base] * D_base)
            self._cov_d_bps = (d_px / fair) * 10000.0

    def _update_market_state(self, market, orders=None):
        self._ensure_universe(market)
        pv = int(market.get("price_version", 0))
        iid = int(market.get("interval_id", 1))
        prices_dict = market.get("prices", {})
        prods = market.get("products", {})
        if iid != self.last_iid and self.unimp_prices is not None:
            self.prev_unimp_for_match = self.unimp_prices.copy()

        scr = np.array([float(prices_dict.get(p, 100.0)) for p in self.pids], dtype=np.float64)
        hl = np.array([float(prods.get(p, {}).get("impact_half_life") or 11.7) for p in self.pids], dtype=np.float64)

        if self.use_event_shield and self.n_base > 0:
            cur_base_scr = scr[:self.n_base].copy()
            if self.prev_base_scr is not None:
                for ev in price_events(market):
                    ev_pid = ev.get("product_id")
                    f_int = int(ev.get("first_interval", 0))
                    l_int = int(ev.get("last_interval", 0))
                    if ev_pid in self.pid_to_idx and f_int <= iid <= l_int:
                        b_idx = self.pid_to_idx[ev_pid]
                        if b_idx < self.n_base and self.prev_base_scr[b_idx] > 0:
                            pct = float(ev.get("mean_abs_pct", 1.0))
                            jump_ret = abs(math.log(cur_base_scr[b_idx] / self.prev_base_scr[b_idx]))
                            if jump_ret > max(0.0042, 0.35 * (pct / 100.0)):
                                self.own_log_impact[b_idx] = 0.0
                                self.total_log_impact[b_idx] = 0.0
            self.prev_base_scr = cur_base_scr

        if self.prev_scr_vec is not None and len(self.prev_scr_vec) == self.n_prod and pv > self.last_pv:
            if not self._is_true_clock_move(scr, self.prev_scr_vec, iid):
                self._ingest_price_stream(market)
            else:
                decay = np.power(0.5, 0.5 / np.maximum(1.0, 0.90 * hl))
                self.total_log_impact *= decay
                self.own_log_impact *= decay
        self.last_pv = pv
        self.prev_scr_vec = scr.copy()

        if iid != self.last_iid:
            self.quote_add_pos.fill(0.0)
            self.quote_add_neg.fill(0.0)
            self.quote_add_g_pos.fill(0.0)
            self.quote_add_g_neg.fill(0.0)

        for i, p in enumerate(self.pids):
            liq = prods.get(p, {}).get("liquidity")
            if liq is not None and liq > 0:
                self.cached_liquidity[i] = float(liq)

        scr_base = scr[:self.n_base]
        stream_base = scr_base * np.exp(-self.total_log_impact[:self.n_base])
        if self.n_prod > self.n_base and self.gap_initialized and self.wls_iters > 0 and self.W_F.shape[0] == (self.n_prod - self.n_base):
            pred_ou_rel = 0.931 * (self.smooth_rel_gap_bps[self.n_base:] / 10000.0)
            scr_form_unimp = scr[self.n_base:] * np.exp(-self.total_log_impact[self.n_base:])
            adj_scr_form = scr_form_unimp / (1.0 + pred_ou_rel)
            row_scale = np.maximum(1.0, self.W_F @ stream_base)
            W_norm = self.W_F / row_scale[:, None]
            y_norm = adj_scr_form / row_scale

            P_est = stream_base.copy()
            prior_prec = 4e-3 / np.maximum(1.0, stream_base ** 2)
            for _ in range(self.wls_iters):
                resid = y_norm - (W_norm @ P_est)
                w_rel = 1.0 / (1.0 + (resid / 2.0e-4) ** 2)
                WH = W_norm.T * w_rel
                try:
                    P_est = np.linalg.solve(WH @ W_norm + np.diag(prior_prec), WH @ y_norm + prior_prec * stream_base)
                except Exception:
                    break
            I_base_wls = np.clip(np.log(np.maximum(scr_base, 1e-6) / np.maximum(P_est, 1e-6)), -0.08, 0.08)
            P_base_clean = P_est / (1.0 + 0.01 * I_base_wls)
            if np.max(np.abs(I_base_wls - self.own_log_impact[:self.n_base])) > 0.0006:
                self.rival_imp_seen += 1
            self.total_log_impact[:self.n_base] = np.clip(np.log(np.maximum(scr_base, 1e-6) / np.maximum(P_base_clean, 1e-6)), -0.08, 0.08)
            base_px = P_base_clean
        else:
            base_px = stream_base.copy()

        self.base_implied = np.maximum(1e-4, self.W_base @ base_px)

        unimp_raw = scr * np.exp(-self.total_log_impact)
        unimp_raw[:self.n_base] = base_px
        raw_rel_bps = ((unimp_raw - self.base_implied) / self.base_implied) * 10000.0
        raw_rel_bps[:self.n_base] = 0.0
        if self.gap_clip_bps < 90.0:
            raw_rel_bps = np.clip(raw_rel_bps, -self.gap_clip_bps, self.gap_clip_bps)

        if not self.gap_initialized:
            self.smooth_rel_gap_bps = raw_rel_bps.copy()
            self.smooth_rel_gap_bps[:self.n_base] = 0.0
            self.gap_initialized = True
        else:
            pred_bps = 0.931 * self.smooth_rel_gap_bps
            self.smooth_rel_gap_bps = pred_bps + self.kalman_gain * (raw_rel_bps - pred_bps)
            self.smooth_rel_gap_bps[:self.n_base] = 0.0

        self.unimp_prices = self.base_implied * (1.0 + self.smooth_rel_gap_bps / 10000.0)
        self.unimp_prices[:self.n_base] = base_px

        if iid > 0 and iid not in self.unimp_hist_by_iid:
            self.unimp_hist_by_iid[iid] = self.base_implied.copy()
            eval_iid = iid - 5
            if eval_iid in self.pending_rfqs_by_iid and eval_iid in self.unimp_hist_by_iid:
                old_base_imp = self.unimp_hist_by_iid.pop(eval_iid)
                cur_base_imp = self.base_implied
                diff_vec = cur_base_imp - old_base_imp
                for cid, idx, s_dir in self.pending_rfqs_by_iid.pop(eval_iid):
                    if cid in self.cust_bayes_counts and abs(diff_vec[idx]) > 1e-6:
                        hit = 1.0 if (diff_vec[idx] * s_dir > 0) else 0.0
                        cnts = self.cust_bayes_counts[cid]
                        cnts[0] += hit
                        cnts[1] += 1.0
                        x_post = cnts[0] / cnts[1]
                        se = 0.5 / math.sqrt(cnts[1])
                        if abs(x_post - 0.5) < 1.75 * se and self.cust_live_flow_w.get(cid, 0.0) == 0.0:
                            self.cust_live_flow_w[cid] = 0.0
                            self.cust_live_edge[cid] = 0.0
            if len(self.unimp_hist_by_iid) > 12:
                for k_old in [k for k in self.unimp_hist_by_iid if k < iid - 8]:
                    self.unimp_hist_by_iid.pop(k_old, None)

        if orders is not None and iid != self.last_iid:
            self.last_iid = iid
            for w_id in list(self.opp_stats.keys()):
                if iid - self.opp_last_iid.get(w_id, 0) >= 12:
                    self.opp_stats.pop(w_id, None)
            sig_vec = np.zeros(self.n_prod, dtype=np.float64)
            rfq_records = []
            for o in orders:
                cid = o.get("customer_id", "")
                pid = o.get("product_id", "")
                side = o.get("side", "")
                if pid in self.pid_to_idx and side in ("BUY", "SELL"):
                    idx = self.pid_to_idx[pid]
                    s_dir = 1.0 if side == "BUY" else -1.0
                    rfq_records.append((cid, idx, s_dir))
                    w_c = self.cust_live_flow_w.get(cid, 0.0)
                    if w_c != 0.0:
                        sig_vec[idx] += s_dir * w_c
            self.pending_rfqs_by_iid[iid] = rfq_records
            if len(self.pending_rfqs_by_iid) > 12:
                for k_old in [k for k in self.pending_rfqs_by_iid if k < iid - 8]:
                    self.pending_rfqs_by_iid.pop(k_old, None)

            self.flow_ring[iid] = sig_vec
            for old_k in [k for k in self.flow_ring if k < iid - 5]:
                self.flow_ring.pop(old_k, None)

            multi_opp_f = len(self.opp_stats) >= 3 or self.rival_imp_seen >= 1
            agg_sig = np.zeros(self.n_prod, dtype=np.float64)
            decay_weights = (1.0, 1.0, 0.82, 0.72, 0.25 if multi_opp_f else self.dw_lag4)
            for lag, dw in enumerate(decay_weights):
                vec = self.flow_ring.get(iid - lag)
                if vec is not None:
                    agg_sig += dw * vec

            row_l1 = np.maximum(1.0, np.sum(np.abs(self.W_base), axis=1))
            base_sig = self.W_base.T @ (agg_sig / row_l1)
            if self.col_norm_power > 0.0:
                c_load = np.maximum(1.0, np.sum(np.abs(self.W_base) / row_l1[:, None], axis=0))
                base_sig = base_sig * ((np.median(c_load) / c_load) ** self.col_norm_power)
            eff_fas = 7.2 if multi_opp_f else self.flow_alpha_scale
            base_bps = np.clip(eff_fas * base_sig * self.base_vol_scale, -8.5, 8.5)
            dollar_move = self.W_base @ (np.maximum(1.0, self.unimp_prices[:self.n_base]) * (base_bps / 10000.0))
            prop_bps = (dollar_move / np.maximum(1.0, self.base_implied)) * 10000.0
            self.flow_pred_bps = np.clip(prop_bps, -9.5, 9.5)

    def quote(self, orders, market, portfolio):
        if not orders:
            return {}
        is_clock = self._ingest_price_stream(market)
        if not is_clock and self._last_quoted_clock_pv > 0:
            return {}
        self._last_quoted_clock_pv = int(market.get("price_version", 0))
        quotes = super().quote(orders, market, portfolio)
        iid = int(market.get("interval_id", 1))
        self._update_cov_signal(orders, iid)
        if (len(self.opp_stats) >= 3 or self.rival_imp_seen >= 1) and quotes:
            prods = market.get("products", {})
            prices_dict = market.get("prices", {})
            scr_base = np.array([float(prices_dict.get(self.pids[i], 100.0)) for i in range(self.n_base)], dtype=np.float64)
            scr_base_implied = np.maximum(1e-4, self.W_base @ scr_base)
            scr_imp_vec_bps = ((scr_base_implied - self.base_implied) / np.maximum(1e-4, self.base_implied)) * 10000.0

            for o in orders:
                oid = o["order_id"]
                q_px = quotes.get(oid)
                if q_px is None:
                    continue
                pid = o["product_id"]
                idx = self.pid_to_idx.get(pid, -1)
                if idx < 0:
                    continue
                cid = o.get("customer_id", "")
                side = o["side"]
                qty = int(o.get("quantity", 10))
                s_dir = 1.0 if side == "BUY" else -1.0
                d_sign = -s_dir
                unimp_px = float(self.unimp_prices[idx])
                tick = float(prods.get(pid, {}).get("tick_size", 0.01))

                delta_scr = s_dir * float(scr_imp_vec_bps[idx])
                d_align = d_sign * float(self._cov_d_bps[idx])

                if cid in ("UU9Y", "FR3J", "CJ2K"):
                    adv_d = max(0.0, -d_align * 0.18)
                    umb = min(12.0, 0.70 * max(0.0, delta_scr))
                    req_e = self.smart_arena_floor + max(adv_d, umb)
                    fl_px = round_quote(unimp_px * (1.0 + s_dir * req_e / 10000.0), tick, side)
                    if (side == "BUY" and q_px < fl_px) or (side == "SELL" and q_px > fl_px):
                        quotes[oid] = float(fl_px)
                else:
                    is_dumb = cid in ("TN8B", "TJ3G", "CE3M")
                    add_bps = 0.0
                    if delta_scr > 1.5:
                        add_bps += min(self.umbrella_cap_bps, self.umbrella_w * (delta_scr - 1.5))
                    if d_align < -10.0:
                        add_bps = max(add_bps, self.adv_d_weight * (-d_align - 10.0))
                    elif delta_scr < -2.0 and d_align > 6.0 and is_dumb:
                        add_bps -= min(self.fav_d_cap_bps, self.fav_d_tighten_w * (d_align - 6.0))

                    if abs(add_bps) > 0.15:
                        adj_px = round_quote(q_px * (1.0 + s_dir * add_bps / 10000.0), tick, side)
                        if adj_px > 0:
                            quotes[oid] = float(adj_px)
                            q_px = quotes[oid]

                    if self.small_lot_nudge_ticks > 0 and qty <= 4 and delta_scr <= 1.2:
                        if (is_dumb and d_align >= -2.5) or (qty == 2 and d_align >= 0.5):
                            n_ticks = self.small_lot_nudge_ticks + (1 if (is_dumb and qty == 2 and d_align >= 2.0) else 0)
                            adj_px2 = round_quote(q_px - n_ticks * tick if side == "BUY" else q_px + n_ticks * tick, tick, side)
                            if adj_px2 > 0:
                                quotes[oid] = float(adj_px2)
        return quotes

    def hedge(self, market, portfolio):
        iid = int(market.get("interval_id", 1))
        closing = bool(market.get("closing", False))
        pv = int(market.get("price_version", 0))
        ct = int(portfolio.get("customer_trades", 0))
        self._ingest_price_stream(market)

        if (not closing) and self._me_last_detected and iid >= 3 and pv == self._iid_open_pv:
            return []

        if closing:
            if pv == self._last_closing_pv or pv == self.own_last_trade_pv:
                return []
            self._last_closing_pv = pv
            if self.use_clean_close and (len(self.opp_stats) >= 3 or self.rival_imp_seen >= 1):
                prods = market.get("products", {})
                positions = portfolio.get("positions", {})
                pos_vec = np.array([float(positions.get(p, 0.0)) for p in self.pids], dtype=np.float64)
                groups = risk_groups(market)
                trades_by_idx = {}
                for idx, pid in enumerate(self.pids):
                    prod = prods.get(pid, {})
                    if not prod.get("tradable_against_exchange", True):
                        continue
                    lot = float(prod.get("lot_size", 1))
                    lim_s = float(prod.get("max_long") or 50.0)
                    cur = pos_vec[idx]
                    if abs(cur) > lim_s:
                        q = int(math.ceil((abs(cur) - lim_s) / lot)) * int(lot)
                        if q > 0:
                            sgn = -q if cur > 0 else q
                            trades_by_idx[idx] = trades_by_idx.get(idx, 0) + sgn
                            pos_vec[idx] += sgn
                for g in groups:
                    g_lim = float(g.get("limit") or 50.0)
                    weights = g.get("weights", {})
                    g_val = sum(float(w) * pos_vec[self.pid_to_idx[p]] for p, w in weights.items() if p in self.pid_to_idx)
                    if abs(g_val) > g_lim:
                        excess = abs(g_val) - g_lim
                        sign_g = 1.0 if g_val > 0 else -1.0
                        members = []
                        for p, w in weights.items():
                            if p in self.pid_to_idx:
                                m_idx = self.pid_to_idx[p]
                                if pos_vec[m_idx] * sign_g > 0 and prods.get(p, {}).get("tradable_against_exchange", True):
                                    k_m = float(prods[p].get("liquidity") or 3330.0)
                                    members.append((k_m * float(w), m_idx, float(w)))
                        members.sort(reverse=True)
                        for _, m_idx, w_m in members:
                            if excess <= 0:
                                break
                            avail_lots = int(abs(pos_vec[m_idx]))
                            need_lots = int(math.ceil(excess / w_m))
                            tr_lots = min(avail_lots, need_lots)
                            if tr_lots > 0:
                                sgn = -int(sign_g * tr_lots)
                                trades_by_idx[m_idx] = trades_by_idx.get(m_idx, 0) + sgn
                                pos_vec[m_idx] += sgn
                                excess -= tr_lots * w_m
                out = []
                for idx, tr_q in trades_by_idx.items():
                    if tr_q != 0:
                        out.append((self.pids[idx], "BUY" if tr_q > 0 else "SELL", abs(int(tr_q))))
                if out:
                    self.own_last_trade_pv = pv + 1
                return out
            trades_c = super().hedge(market, portfolio)
            if trades_c:
                self.own_last_trade_pv = pv + 1
            return trades_c

        prods_h = market.get("products", {})
        pos_h = portfolio.get("positions", {})
        has_breach = any(
            abs(float(q)) > float(prods_h.get(p, {}).get("interval_max_long") or prods_h.get(p, {}).get("max_long") or 100.0)
            for p, q in pos_h.items() if abs(float(q)) > 0
        )
        h_key = (iid, ct)
        if self._last_hedge_key == h_key and not has_breach:
            return []
        self._last_hedge_key = h_key

        trades = super().hedge(market, portfolio)
        if trades and self.use_total_impact:
            prods = market.get("products", {})
            positions = portfolio.get("positions", {})
            filtered = []
            for item in trades:
                p, s, q = (item["product_id"], item["side"], item["quantity"]) if isinstance(item, dict) else (item[0], item[1], item[2])
                idx = self.pid_to_idx.get(p, -1)
                if idx >= 0:
                    spec = prods.get(p, {})
                    lim_i = float(spec.get("interval_max_long") or 100.0)
                    cur = abs(float(positions.get(p, 0.0)))
                    imp_bps = float(self.total_log_impact[idx]) * 10000.0
                    s_dir = 1.0 if s == "BUY" else -1.0
                    if cur < 0.80 * lim_i and (s_dir * imp_bps) > 1.8:
                        continue
                filtered.append(item)
            trades = filtered

        if self.use_base_lean and self._last_lean_iid != iid:
            self._last_lean_iid = iid
            self._update_cov_signal(market.get("active_orders", []), iid)
            prods = market.get("products", {})
            positions = portfolio.get("positions", {})
            prices_dict = market.get("prices", {})
            existing_pids = {(t["product_id"] if isinstance(t, dict) else t[0]) for t in trades}
            fee = 0.0002
            D = self._cov_d_base
            entry_cap_bps = self.me_last_entry_imp_bps if self._me_last_detected else self.max_entry_imp_bps
            for i in range(self.n_base):
                p = self.pids[i]
                if p in existing_pids:
                    continue
                spec = prods.get(p, {})
                if not spec.get("tradable_against_exchange", True):
                    continue
                k_i = float(spec.get("liquidity", 1500.0))
                int_lim = float(spec.get("interval_max_long", 100.0))
                lot_i = int(spec.get("lot_size", 1))
                imp_bps = float(self.total_log_impact[i]) * 10000.0
                d_bps_i = float(D[i]) * 10000.0

                net_edge = max(0.0, abs(float(D[i])) - 2.0 * fee)
                desired = math.copysign(self.lean_scale * k_i * net_edge, float(D[i])) if net_edge > 0 else 0.0
                if self._me_last_detected and abs(imp_bps) > self.fade_thresh_bps and abs(imp_bps) > 0.35 * abs(d_bps_i) + 22.0:
                    excess_imp = (abs(imp_bps) - (0.35 * abs(d_bps_i) + 22.0)) / 10000.0
                    fade_sign = -1.0 if imp_bps > 0 else 1.0
                    desired = fade_sign * min(0.28 * int_lim, 1.5 * k_i * excess_imp)

                cap = self.max_lean_frac * int_lim
                target = max(-cap, min(cap, desired))
                cur = float(positions.get(p, 0.0))
                if target > cur:
                    target = min(target, 0.78 * int_lim - float(self.quote_add_pos[i]))
                elif target < cur:
                    target = max(target, -0.78 * int_lim - float(self.quote_add_neg[i]))
                diff = target - cur
                if abs(diff) < max(1.0, 0.03 * int_lim):
                    continue
                s_dir = 1.0 if diff > 0 else -1.0
                if s_dir * imp_bps > entry_cap_bps:
                    continue
                max_walk_qty = max(float(lot_i), math.floor(2.0 * k_i * (self.max_walk_bps / 10000.0) - 1.0)) if self._me_last_detected else (0.35 * int_lim)
                qty = int(round_lot(float(min(abs(diff), 0.35 * int_lim, max_walk_qty)), lot_i))
                if qty <= 0:
                    continue
                side = "BUY" if diff > 0 else "SELL"
                px = float(prices_dict.get(p, 100.0))
                exp_fill = float(impact_fill_price(px, side, qty, k_i))
                tol = 0.0085 if (self._me_last_detected or iid == 2) else 0.0020
                lim_px = float(round(exp_fill * ((1.0 + tol) if side == "BUY" else (1.0 - tol)), 2))
                trades.append({"product_id": p, "side": side, "quantity": qty, "limit_price": lim_px})
        if trades:
            self._last_sent_pv = pv
            self.own_last_trade_pv = pv + 1
        return trades


class Dealer(_JSv09Core):
    pass

# --- Team development variant; upstream source is R6_Reference_JSv07.py. ---
_UpstreamJS = Dealer
class Dealer(_UpstreamJS):
    """Latency/risk-tuned JSv07: fewer robust WLS iterations and smaller
    first-mover exchange leaning/impact exposure for contested CPU schedules.
    All formula resolution and online customer/competition logic retained.
    """
    def __init__(self, **kwargs):
        cfg = dict(wls_iters=3, use_base_lean=True, lean_scale=1.40,
                   max_lean_frac=0.20, max_walk_bps=22.0,
                   base_edge_bps=7.65, inv_skew_bps=3.8,
                   flow_alpha_scale=7.0, inventory_fraction=0.88,
                   quote_close_rem=0, hedge_close_rem=1)
        cfg.update(kwargs)
        super().__init__(**cfg)


# Latest JSv07 price-gap/flow warehouse strategy with risk-sensitive startup.
_JSFastBase=Dealer
class Dealer(_JSFastBase):
    def __init__(self, **kwargs):
        cfg=dict(wls_iters=2, lean_scale=1.15, max_lean_frac=0.16,
                 max_walk_bps=16.0, base_edge_bps=8.0,
                 inv_skew_bps=4.4, group_skew_bps=3.0,
                 flow_alpha_scale=6.4, inventory_fraction=0.82,
                 hedge_close_rem=2, rem_band_mult=0.75,
                 use_event_shield=True, use_arena_envelope=True,
                 use_post_quote_guard=True)
        cfg.update(kwargs)
        super().__init__(**cfg)
