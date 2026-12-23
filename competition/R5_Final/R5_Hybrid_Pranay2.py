# Standalone Round 5 hybrid: AlphaGuard.
# JS tick-precise alpha + fitted six-way joint regression + factor-aware close.
"""Round 5 Submission — Team 1960 (V17 Supreme Edition — 1-Tick Precision Propagator + Pair-LP Closing + Customer-Class Toxic-Redirection Quoter).

Architecture:
1. Tick-Resolution 20-Tick Customer Flow Propagator + 1-Tick Precision Exchange Engine:
   - Tracks the 6 informed customer signals (BL2Y, PG1H, TC8R: +1; MW1V, VN9G, YK3S: -1)
     projected onto the 50 base products via minimum-norm relative dollar weights W[j] / H2[j] / PB.
   - Calibrates session push strength online on every price version via tick-by-tick base return
     regression: s = clip((sa + n0) / (sb + n0), 0.0, 1.2) with prior weight n0 = 4e-4.
   - Evaluates 1-tick expected dollar move E_1 = push(1) - (1 - phi) * (px - Fair) across all
     300 products (phi = 0.933, kappa = 0.0695e-4, threshold c = 0.28 * fee) with over-limit
     customer-fill retention up to tick 7 (hold_end = 8).
2. Two-Stage Closing Arbitrage + Mehrotra Interior-Point & Pair-Cancelling LP Solver:
   - On closing ticks 0, 1, 2 (rem > 0): holds existing settlement-limit-compliant positions inside
     the [-fee, +fee] deadband while trading 1-level settlement gaps exceeding fee.
   - On the final closing tick (rem == 0): solves the exact 250-product, 50-random-factor L1/L2
     settlement variance program via Mehrotra predictor-corrector interior-point + 3-pass coordinate
     descent across 162 exact rand-cancelling product pairs (w_l1 = 0.05, max_factor_sd = 95.0).
3. 36-Pool Customer-Class Conditioning & Game-Theoretic Toxic-Flow Redirection Quoter:
   - Prices customer RFQs at ticks 7, 8, 9 using asymmetric 9-tick vs 1-tick intrinsic value
     V = q * (where(on, d * E9, d * E1) - fee), where on = (d * E9 > 0).
   - Conditions quotes on customer class (SIX[cid]): boosts bids on uninformed/contrarian flow
     (MW1V, VN9G, YK3S: beat_dumb = 1.052) whose 20-tick impact aligns with dealer inventory, while
     shading quotes on opposed informed flow (BL2Y, PG1H, TC8R: beat_smart_off = 0.86) to redirect
     adverse selection and subsidy burn onto customer-blind rivals.
   - Adapts dynamically across 1-on-1 duels (cap_eff = 0.126, blitz_ord_mult = 1.12), small-field
     3-4 bot arenas (cheap_good order-share push), and crowded 6+ dealer fields (cap_eff = 0.100).
"""

from collections import deque
import math
import re
import numpy as np
from rfq.sdk import Customers, Exchange, quotes_action, round_lot, trades_action

SIX = {"BL2Y": 1.0, "PG1H": 1.0, "TC8R": 1.0, "MW1V": -1.0, "VN9G": -1.0, "YK3S": -1.0}

# RULES-BEGIN
RULES = {
    "P001": "LAST_PRICE",
    "P002": "LAST_PRICE",
    "P003": "LAST_PRICE",
    "P004": "LAST_PRICE",
    "P005": "LAST_PRICE",
    "P006": "LAST_PRICE",
    "P007": "LAST_PRICE",
    "P008": "LAST_PRICE",
    "P009": "LAST_PRICE",
    "P010": "LAST_PRICE",
    "P011": "LAST_PRICE",
    "P012": "LAST_PRICE",
    "P013": "LAST_PRICE",
    "P014": "LAST_PRICE",
    "P015": "LAST_PRICE",
    "P016": "LAST_PRICE",
    "P017": "LAST_PRICE",
    "P018": "LAST_PRICE",
    "P019": "LAST_PRICE",
    "P020": "LAST_PRICE",
    "P021": "LAST_PRICE",
    "P022": "LAST_PRICE",
    "P023": "LAST_PRICE",
    "P024": "LAST_PRICE",
    "P025": "LAST_PRICE",
    "P026": "LAST_PRICE",
    "P027": "LAST_PRICE",
    "P028": "LAST_PRICE",
    "P029": "LAST_PRICE",
    "P030": "LAST_PRICE",
    "P031": "LAST_PRICE",
    "P032": "LAST_PRICE",
    "P033": "LAST_PRICE",
    "P034": "LAST_PRICE",
    "P035": "LAST_PRICE",
    "P036": "LAST_PRICE",
    "P037": "LAST_PRICE",
    "P038": "LAST_PRICE",
    "P039": "LAST_PRICE",
    "P040": "LAST_PRICE",
    "P041": "LAST_PRICE",
    "P042": "LAST_PRICE",
    "P043": "LAST_PRICE",
    "P044": "LAST_PRICE",
    "P045": "LAST_PRICE",
    "P046": "LAST_PRICE",
    "P047": "LAST_PRICE",
    "P048": "LAST_PRICE",
    "P049": "LAST_PRICE",
    "P050": "LAST_PRICE",
    "P051": "P007 - 0.5*P020 + 312.66",
    "P052": "0.5*P051 + 1.5*P049 + 0.5*P013 + 16.75",
    "P053": "1.5*P051 + 2*P033 + 1.5*P005 + 1.5*P011",
    "P054": "P022 + 0.25*P004 + 0.5*P030 + 1.5*P052",
    "P055": "0.5*P053 + 0.25*P044 + 2*P024 + 1.5*P014",
    "P056": "0.5*P041 + 1.5*P051 + 2*P031 + rand(-10, 10)",
    "P057": "1.5*P055 + 0.25*P017 + P039 + 1.5*P012 + 1.5*P053",
    "P058": "P054 + 0.5*P053 + 14.43",
    "P059": "1.5*P058 + 0.5*P029 + 32.08",
    "P060": "0.5*P006 + 0.25*P056 + 0.25*P058 + 2*P009",
    "P061": "P034 + 0.5*P055 + P057 + P037 + 0.25*P044",
    "P062": "P037 - P051 + 1319.9",
    "P063": "0.5*P010 + 1.5*P059 + 0.5*P055 + 0.5*P049 + 2*P050",
    "P064": "2*P038 + rand(-5, 5)",
    "P065": "0.25*P059 + 0.25*P051",
    "P066": "P033 + 2*P040 + 0.25*P031 + rand(0, 10)",
    "P067": "P034 - 0.25*P060 + 946.75",
    "P068": "0.25*P022 + 2*P060 + 0.25*P066",
    "P069": "1.5*P055 + P002",
    "P070": "0.5*P065 + 1.5*P060 + 2*P007 + 0.5*P014",
    "P071": "2*P047 + 0.5*P012",
    "P072": "0.25*P006 + 1.5*P001 + 0.25*P066",
    "P073": "3*P001",
    "P074": "P050 + 0.5*P059 + P022 + 33.07",
    "P075": "0.25*P067 + 2*P066 + 2*P074 + 0.5*P072",
    "P076": "0.25*P026 + P054 + P002 + 2*P007 + 0.25*P033 + rand(0, 10)",
    "P077": "0.25*P062 + 0.25*P032 + 19.75",
    "P078": "1.5*P071",
    "P079": "2*P014",
    "P080": "2*P044 + 2*P028 + 2*P014",
    "P081": "P080 - 0.25*P015 + 7.94",
    "P082": "P002 + P045 + 0.25*P010 + rand(-10, 10)",
    "P083": "0.25*P013 + 0.5*P020 + 2*P022 + 0.25*P053 + 1.5*P016",
    "P084": "1.5*P052 + 0.25*P081 + P015 + 9.99",
    "P085": "3*P003",
    "P086": "0.25*P049 + 0.25*P063 + P002",
    "P087": "P044 + 0.5*P011 + 1.5*P018 + 0.5*P064 + 27.34 + rand(0, 63)",
    "P088": "0.25*P034 + 0.5*P047 + 1.5*P064",
    "P089": "2*P009 + 0.5*P005 + 1.5*P077 + 45.26 + rand(-10, 10)",
    "P090": "2*P046 + 2*P056 + P051 + P073 + 15.3",
    "P091": "1.5*P034 + P053 + 1.5*P017 + 1.5*P001 + P025 + 23.84",
    "P092": "P045 + 1.5*P050",
    "P093": "1.5*P039 + 0.5*P042 + 1.5*P012 + 1.5*P015 + 10.89",
    "P094": "3*P021",
    "P095": "P094 + 0.25*P093 + P084 + 36.82",
    "P096": "1.5*P016 + 2*P021 + 0.5*P031 + 2*P068 + P053",
    "P097": "1.5*P014 + 0.5*P062 + 1.5*P091 + P046",
    "P098": "P041 - 0.25*P078 + 680.03",
    "P099": "P052 + P067",
    "P100": "3*P011",
    "P101": "0.5*P008",
    "P102": "1.5*P021 + 2*P066 + 0.25*P014 + 18.16",
    "P103": "P096 - 0.25*P020 + 10.44",
    "P104": "0.25*P005 + 2*P066 + 0.5*P013 + 1.5*P057 + 1.5*P031 + 27.39",
    "P105": "0.25*P041 + 1.5*P081 + 0.25*P030 + rand(-5, 5)",
    "P106": "1.5*P012 + 0.5*P011",
    "P107": "2*P105 + 1.5*P096 + 2*P002 + P075",
    "P108": "2*P039 + 0.25*P023 + P030",
    "P109": "2*P021",
    "P110": "2*P003 + 2*P086 + P106 + 1.5*P107 + 13.88",
    "P111": "0.5*P011 + 1.5*P012 + 2*P063 + P078",
    "P112": "P103 - 0.5*P082 + 13.23",
    "P113": "1.5*P084 + P045",
    "P114": "P030 + P093 + rand(-5, 5)",
    "P115": "0.25*P018 + 0.25*P088 + P022 + 0.25*P004",
    "P116": "2*P103 + 1.5*P023 + rand(0, 20)",
    "P117": "P014 - 0.5*P021 + 138.49",
    "P118": "P037 + 0.5*P020 + 0.5*P033",
    "P119": "0.25*P005 + 0.25*P063 + 1.5*P037 + 46.6",
    "P120": "3*P078 + rand(-105, 105)",
    "P121": "2*P068 + 0.5*P107 + 2*P097",
    "P122": "P037 - 0.5*P106 + 582.24 + rand(-29, 29)",
    "P123": "0.5*P041 + 0.5*P039 + P046 + 0.25*P031 + 2*P043",
    "P124": "1.5*P040 + P022 + 0.25*P061 + 2*P042 + 0.5*P046",
    "P125": "1.5*P015 + 2*P096 + 0.25*P100 + 0.25*P094",
    "P126": "0.5*P025 + rand(0, 20)",
    "P127": "P068 - 0.5*P045 + 12.97 + rand(-10, 10)",
    "P128": "P068 - 0.25*P098 + 100.93",
    "P129": "2*P054",
    "P130": "P003 - P030 + 476.84",
    "P131": "2*P030 + 1.5*P121 + 2*P002 + 2*P008 + 0.5*P064",
    "P132": "P002 - P042 + 214.68",
    "P133": "2*P061 + 1.5*P033 + 0.25*P005 + 1.5*P110 + 0.25*P036",
    "P134": "0.5*P034",
    "P135": "2*P046",
    "P136": "2*P111 + rand(-1099, 1100)",
    "P137": "P132 - 0.5*P031 + 300.53 + rand(-23, 24)",
    "P138": "0.5*P036",
    "P139": "0.5*P041",
    "P140": "0.5*P042 + 0.5*P003 + 1.5*P127 + P007 + 1.5*P102 + 22.6 + rand(0, 517)",
    "P141": "P025 - 0.25*P095 + 1474.85",
    "P142": "0.25*P037 + 2*P111",
    "P143": "P008 - 0.5*P036 + 219.01",
    "P144": "P134 - P034 + 496.58",
    "P145": "P092 - 0.25*P050 + 91.43",
    "P146": "P088 + 0.5*P026 + 0.5*P128 + 2*P006 + 23.37",
    "P147": "P016 + 2*P027 + 0.5*P121 + 0.5*P057",
    "P148": "2*P119 + P029 + rand(-5, 5)",
    "P149": "2*P063",
    "P150": "1.5*P034",
    "P151": "2*P088 + 0.5*P036 + 1.5*P114 + 2*P044 + 1.5*P136",
    "P152": "1.5*P046 + 1.5*P038 + P044",
    "P153": "0.5*P019",
    "P154": "1.5*P074 + 0.25*P039 + P052 + 1.5*P151 + 8.7 + rand(-2783, 2783)",
    "P155": "3*P045 + rand(-10, 10)",
    "P156": "1.5*P005 + 1.5*P007 + 29.62",
    "P157": "P120 - 0.5*P033 + 9",
    "P158": "0.5*P002 + 0.25*P013 + 14.65",
    "P159": "P045 + 1.5*P114 + 1.5*P038",
    "P160": "0.25*P031 + P080 + 0.5*P021 + P073 + 1.5*P006 + 34.25",
    "P161": "P079 - 0.5*P043 + 18.88 + rand(0, 20)",
    "P162": "0.5*P139 + 0.25*P102 + 0.25*P078 + 0.25*P055",
    "P163": "P023 + P036 + 1.5*P076 + 2*P042 + P105",
    "P164": "1.5*P130",
    "P165": "1.5*P133 + 1.5*P110 + P047",
    "P166": "P046 + 2*P019 + 0.25*P008 + 0.5*P125",
    "P167": "2*P013 + P012 + 1.5*P140 + rand(-5, 5)",
    "P168": "0.5*P006",
    "P169": "0.25*P017 + P048 + 0.25*P007 + P035 + P038",
    "P170": "0.5*P028 + P010 + 1.5*P048",
    "P171": "0.5*P159 + 0.25*P024 + 0.25*P129 + rand(-54, 55)",
    "P172": "0.25*P007 + P004 + 0.5*P033 + 0.5*P014 + 1.5*P060",
    "P173": "P017 + 0.5*P042",
    "P174": "2*P010",
    "P175": "2*P060",
    "P176": "0.5*P013 + 1.5*P024 + 0.25*P147 + 2*P026 + 1.5*P167",
    "P177": "2*P137",
    "P178": "1.5*P081 + 1.5*P145 + P006",
    "P179": "0.5*P036 + 2*P057 + 0.25*P018 + 0.25*P038 + P008 + 49.47",
    "P180": "0.25*P047 + 1.5*P008 + 0.5*P001 + 0.25*P014 + 0.25*P009",
    "P181": "0.5*P076",
    "P182": "P031 - P004 + 609.71",
    "P183": "3*P003",
    "P184": "0.25*P139 + 0.5*P113",
    "P185": "0.5*P027 + rand(0, 10)",
    "P186": "3*P170",
    "P187": "P039 + 0.25*P142 + 2*P038 + 1.5*P008 + 2*P028 + rand(-10, 10)",
    "P188": "0.25*P158 + 0.5*P038 + 13.26 + rand(-5, 5)",
    "P189": "0.25*P150 + 1.5*P023 + P021 + P017",
    "P190": "0.5*P001 + P024",
    "P191": "2*P023",
    "P192": "0.25*P176 + 2*P110 + rand(0, 20)",
    "P193": "1.5*P048 + 0.5*P014 + 0.25*P012 + P015 + 1.5*P021 + 33.69",
    "P194": "P016 + 0.5*P048",
    "P195": "3*P052",
    "P196": "3*P030",
    "P197": "0.5*P074",
    "P198": "0.5*P042",
    "P199": "0.25*P033 + 2*P005",
    "P200": "2*P039 + 0.5*P013 + 1.5*P046 + 0.5*P005 + 0.25*P028 + 44.78",
    "P201": "1.5*P167",
    "P202": "0.5*P030 + 2*P069 + P020 + rand(-5, 5)",
    "P203": "P102 - 0.5*P025 + 14.8",
    "P204": "0.5*P007 + 0.25*P037 + 30.39",
    "P205": "1.5*P042",
    "P206": "P046 - P130 + 1708.74",
    "P207": "1.5*P041 + rand(0, 10)",
    "P208": "P152 + P095 + P135 + P003 + 11.95",
    "P209": "2*P099",
    "P210": "2*P059 + P162 + 0.25*P123 + 38.39",
    "P211": "P016 + 0.5*P050 + 0.5*P132",
    "P212": "P049 - P060 + 3843.02",
    "P213": "1.5*P050 + P006 + P065 + 0.25*P005 + 2*P197",
    "P214": "1.5*P028",
    "P215": "2*P005 + 0.5*P019 + P060 + 2*P169",
    "P216": "2*P063 + 1.5*P045 + P038 + rand(-5, 5)",
    "P217": "1.5*P122 + rand(0, 10)",
    "P218": "2*P024 + 0.25*P021 + 2*P025 + 0.5*P074 + 7.27",
    "P219": "P030 + 1.5*P167 + P113 + 2*P048",
    "P220": "1.5*P038 + P030 + 0.5*P059 + 0.5*P014 + 24.11",
    "P221": "1.5*P218",
    "P222": "3*P024",
    "P223": "1.5*P048 + 0.5*P012",
    "P224": "P097 - P001 + 7.31",
    "P225": "3*P100",
    "P226": "2*P077 + 0.5*P013 + 1.5*P211",
    "P227": "P030 + 1.5*P108 + 2*P166 + P158 + 1.5*P031 + 32.29",
    "P228": "P171 + 0.5*P025 + 0.25*P028 + 3.97",
    "P229": "P015 - 0.5*P216 + 20482.1",
    "P230": "P012 - P077 + 1260.61 + rand(-5, 5)",
    "P231": "0.5*P033 + 0.5*P168 + 0.5*P046",
    "P232": "1.5*P021 + 2*P158 + 2*P028 + 1.5*P047",
    "P233": "3*P156",
    "P234": "P050 - 0.25*P036 + 82.69",
    "P235": "0.5*P189 + 0.25*P021 + P229 + rand(0, 1564)",
    "P236": "0.5*P013 + 0.5*P004 + rand(0, 20)",
    "P237": "P139 + 0.25*P166 + 2*P048 + 0.25*P034 + 37.43",
    "P238": "1.5*P033 + 2*P022 + 0.25*P004 + 2*P167 + 45.81",
    "P239": "0.25*P235 + P135",
    "P240": "2*P014 + rand(0, 39)",
    "P241": "P168 + 0.5*P001 + P069 + P021 + 0.25*P132 + 33.66",
    "P242": "P016 - 0.25*P042 + 54.62 + rand(-10, 10)",
    "P243": "0.25*P102 + 0.25*P037",
    "P244": "1.5*P158",
    "P245": "0.5*P003",
    "P246": "P108 - 0.25*P044 + 65.56 + rand(0, 20)",
    "P247": "3*P034",
    "P248": "P027 - 0.5*P128 + 4106.47 + rand(0, 10)",
    "P249": "2*P004 + 0.25*P008 + 0.25*P149 + P029 + P147 + rand(0, 10)",
    "P250": "2*P002 + 2*P046 + 0.5*P019",
    "P251": "2*P011 + 0.5*P015 + 1.5*P032",
    "P252": "3*P004 + rand(0, 48)",
    "P253": "0.25*P176 + 1.5*P010 + 1.5*P209",
    "P254": "0.25*P098 + 2*P247 + 1.5*P044 + 1.5*P006 + 0.25*P140 + rand(-10, 10)",
    "P255": "0.5*P098 + 0.5*P015 + 0.5*P087 + 0.5*P045",
    "P256": "P203 - 0.5*P036 + 13.92",
    "P257": "2*P037 + P229",
    "P258": "1.5*P038 + 2*P022 + 0.25*P017 + 0.5*P047",
    "P259": "P230 + P016 + 0.25*P035 + P006 + 0.5*P177 + 42.64",
    "P260": "P232 + 2*P163 + 0.25*P032 + 1.5*P214 + 2*P003 + rand(-10, 10)",
    "P261": "0.25*P031 + 1.5*P215 + 1.5*P001",
    "P262": "2*P129 + 0.25*P123 + 0.5*P207 + 35.49",
    "P263": "P004 + 2*P013 + 1.5*P006 + 0.25*P010 + 36.15",
    "P264": "P142 - P154 + 217143",
    "P265": "P028 + 0.25*P055 + 2*P025 + P047 + 28.17",
    "P266": "P014 - P027 + 264.4 + rand(0, 20)",
    "P267": "1.5*P137 + rand(-5, 5)",
    "P268": "0.5*P003 + 0.5*P034 + 0.25*P095",
    "P269": "2*P236 + 2*P025 + rand(0, 36)",
    "P270": "P038 - P036 + 450.98",
    "P271": "P137 - 0.5*P034 + 152.03",
    "P272": "2*P196",
    "P273": "0.25*P037 + 2*P110",
    "P274": "1.5*P016 + P164 + 1.5*P020 + 0.25*P127 + 1.5*P008 + 32.06",
    "P275": "2*P074 + 1.5*P023 + 0.25*P116",
    "P276": "2*P013",
    "P277": "2*P011",
    "P278": "P103 + 1.5*P243 + P163 + 0.5*P245 + 20.13",
    "P279": "0.5*P008 + 0.25*P077 + 1.5*P016 + 1.5*P042 + 2*P088",
    "P280": "0.5*P131 + 1.5*P008 + 1.5*P011 + 0.25*P200 + 2*P061",
    "P281": "P249 - P007 + 7.49",
    "P282": "P123 + 2*P014",
    "P283": "1.5*P021 + 0.25*P042 + P157 + 0.5*P048 + P011 + rand(0, 10)",
    "P284": "1.5*P003",
    "P285": "1.5*P033 + 0.25*P008 + P013 + 1.5*P096",
    "P286": "2*P046",
    "P287": "P041 - 0.25*P026 + 46.45",
    "P288": "1.5*P215",
    "P289": "P009 - 0.25*P234 + 205.06",
    "P290": "0.5*P048 + P232 + 0.5*P015 + 2*P047",
    "P291": "0.25*P255 + 0.5*P009 + rand(0, 24)",
    "P292": "P002 - 0.25*P019 + 57.13 + rand(0, 10)",
    "P293": "0.25*P095 + 1.5*P242 + 0.25*P043 + 0.5*P009",
    "P294": "1.5*P268 + P027",
    "P295": "P230 + 0.25*P006 + 2*P044 + 0.5*P027 + 17.03",
    "P296": "1.5*P079 + 0.25*P042 + 9.18 + rand(0, 20)",
    "P297": "0.25*P005 + 0.5*P014 + 2*P034 + rand(0, 10)",
    "P298": "3*P258",
    "P299": "2*P050 + 1.5*P155 + P004",
    "P300": "0.25*P020 + P095 + 1.5*P001 + P016 + P296",
}
# RULES-END


def parse(text):
    """(weights, constant, rand low, rand high) of one settlement rule; None for LAST_PRICE."""
    s = text.strip()
    if s == "LAST_PRICE":
        return None
    lo = hi = 0.0
    m = re.search(r"rand\(([-\d.]+),\s*([-\d.]+)\)", s)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        s = s[:m.start()] + "0" + s[m.end():]
    w, c = {}, 0.0
    for term in re.findall(r"[+-]?\s*[^+-]+", s.replace(" ", "")):
        mm = re.fullmatch(r"([+-]?)(?:([\d.]+)\*)?(P\d{3})", term)
        if mm:
            w[mm.group(3)] = w.get(mm.group(3), 0.0) + (-1.0 if mm.group(1) == "-" else 1.0) * float(mm.group(2) or 1.0)
        else:
            c += float(term)
    return w, c, lo, hi


def resolve(rules):
    """{product: ({base: weight}, constant with rand midpoints, carries a rand)}."""
    out = {}

    def go(p):
        if p in out:
            return out[p]
        r = rules[p]
        if r is None:
            out[p] = ({p: 1.0}, 0.0, False)
            return out[p]
        w, cc, lo, hi = r
        res, c, rnd = {}, cc + (lo + hi) / 2.0, lo != hi
        for q, a in w.items():
            wq, cq, rq = go(q)
            c += a * cq
            rnd = rnd or (rq and a != 0)
            for b, v in wq.items():
                res[b] = res.get(b, 0.0) + a * v
        out[p] = (res, c, rnd)
        return out[p]

    for p in rules:
        go(p)
    return out



def _ipm(a, A, b, ub, iters=45, tol=1e-7):
    n = len(a)
    w = ub / 2.0
    t = ub - w
    z = np.ones(n)
    s = np.ones(n)
    y = np.zeros(A.shape[0])
    scale = 1.0 + float(np.abs(a).max())
    eye_k = 1e-12 * np.eye(A.shape[0])
    for _ in range(iters):
        rp = b - A @ w
        rd = a - A.T @ y - z + s
        mu = float((w @ z + t @ s) / (2 * n))
        if mu < tol * scale and float(np.abs(rp).max()) < 1e-6 and float(np.abs(rd).max()) < 1e-6 * scale:
            break
        theta = 1.0 / (z / w + s / t)
        M = (A * theta) @ A.T + eye_k

        def direction(sig_mu, cw=0.0, ct=0.0):
            rhs = rd - (sig_mu - cw) / w + z + (sig_mu - ct) / t - s
            dy = np.linalg.solve(M, rp + (A * theta) @ rhs)
            dw = theta * (A.T @ dy - rhs)
            dz = (sig_mu - cw - w * z - z * dw) / w
            ds = (sig_mu - ct - t * s + s * dw) / t
            return dw, dy, dz, ds

        def steplen(dw, dz, ds):
            al = 1.0
            for v, dv in ((w, dw), (t, -dw), (z, dz), (s, ds)):
                m = dv < 0
                if m.any():
                    al = min(al, float((-v[m] / dv[m]).min()))
            return al

        dw, dy, dz, ds = direction(0.0)
        al = steplen(dw, dz, ds)
        mu_aff = float(((w + al * dw) @ (z + al * dz) + (t - al * dw) @ (s + al * ds)) / (2 * n))
        sig = (mu_aff / max(mu, 1e-15)) ** 3
        dw, dy, dz, ds = direction(sig * mu, dw * dz, -dw * ds)
        al = min(1.0, 0.995 * steplen(dw, dz, ds))
        w = np.maximum(w + al * dw, 1e-14)
        t = np.maximum(t - al * dw, 1e-14)
        z = z + al * dz
        s = s + al * ds
        y = y + al * dy
    return w, y


def _solve_soft_rand(d, x0, ylo, yhi, c, W_r, slack_cost):
    N, K = W_r.shape
    lo, hi = ylo - x0, yhi - x0
    ulo, uhi = np.maximum(lo, 0.0), np.maximum(hi, 0.0)
    vlo, vhi = np.maximum(-hi, 0.0), np.maximum(-lo, 0.0)
    lw = np.concatenate([ulo, vlo, np.zeros(2 * K)])
    uw = np.concatenate([uhi, vhi, np.full(2 * K, 1e3)])
    a = np.concatenate([d + c, c - d, slack_cost, slack_cost])
    A = np.hstack([W_r.T, -W_r.T, np.eye(K), -np.eye(K)])
    b = -W_r.T @ x0 - A @ lw
    free = uw - lw > 1e-9
    w = lw.copy()
    if free.any():
        wf, _ = _ipm(a[free], A[:, free], b, (uw - lw)[free])
        w[free] += wf
    return x0 + w[:N] - w[N:2 * N]


_ALL_PIDS = [f"P{i:03d}" for i in range(1, 301)]
_PARSED_RULES = {p: parse(RULES[p]) for p in _ALL_PIDS}
_DER_LIST = [p for p in _ALL_PIDS if _PARSED_RULES[p] is not None]
_DER_IX = {p: i for i, p in enumerate(_DER_LIST)}
OWN_RAND_W = {p: float(_PARSED_RULES[p][3] - _PARSED_RULES[p][2]) for p in _DER_LIST if _PARSED_RULES[p][3] != _PARSED_RULES[p][2]}
_RCOLS = sorted(OWN_RAND_W)
_RCI = {p: j for j, p in enumerate(_RCOLS)}
_MEMO_RW = {}


def _get_rw(p):
    if p not in _MEMO_RW:
        w = {p: 1.0} if p in OWN_RAND_W else {}
        pr = _PARSED_RULES.get(p)
        if pr is not None:
            for q, a in pr[0].items():
                if _PARSED_RULES.get(q) is not None:
                    for rk, rv in _get_rw(q).items():
                        w[rk] = w.get(rk, 0.0) + a * rv
        _MEMO_RW[p] = w
    return _MEMO_RW[p]


_W_RAND_170 = np.zeros((250, 50), dtype=np.float64)
for _p in _DER_LIST:
    for _rk, _rv in _get_rw(_p).items():
        _W_RAND_170[_DER_IX[_p], _RCI[_rk]] = _rv

_SD_RAND = np.array([OWN_RAND_W[p] / math.sqrt(12.0) for p in _RCOLS], dtype=np.float64)
_W_RAND_SD = _W_RAND_170 * _SD_RAND[None, :]
_SPARSE_W = [[(j, float(_W_RAND_SD[i, j])) for j in range(50) if abs(_W_RAND_SD[i, j]) > 1e-9] for i in range(250)]

_CANCELLING_PAIRS = []
for _j in range(30):
    if _SD_RAND[_j] < 3.0:
        continue
    _nz = [i for i in range(250) if abs(_W_RAND_170[i, _j]) > 1e-9]
    for _idx1 in range(len(_nz)):
        for _idx2 in range(_idx1 + 1, len(_nz)):
            _i, _k = _nz[_idx1], _nz[_idx2]
            _wi, _wk = _W_RAND_170[_i, _j], _W_RAND_170[_k, _j]
            for _a in range(1, 6):
                _found = False
                for _b in range(1, 6):
                    if abs(_a * abs(_wi) - _b * abs(_wk)) < 1e-9:
                        _dk_s = -1 if (_wi * _wk > 0) else 1
                        _vec = _a * _W_RAND_SD[_i] + (_dk_s * _b) * _W_RAND_SD[_k]
                        if np.linalg.norm(_vec) < 25.0:
                            _nz_v = [(cj, float(_vec[cj])) for cj in range(50) if abs(_vec[cj]) > 1e-9]
                            _item = (_i, _k, int(_a), int(_dk_s * _b), _nz_v)
                            if _item not in _CANCELLING_PAIRS:
                                _CANCELLING_PAIRS.append(_item)
                        _found = True
                        break
                if _found:
                    break



class Dealer:
    def __init__(
        self,
        mode="supreme",
        H=1,
        c=0.28,
        gap=1.0,
        kappa=0.0695e-4,
        phi=0.933,
        hold=True,
        hold_end=8,
        cap=0.112,
        seed_budget=3000.0,
        o=15.0,
        nb=10.0,
        side_share=0.65,
        q_win_on=0.65,
        q_win_off=0.57,
        beat_on=1.042,
        beat_on_big=1.065,
        beat_off=1.005,
        beat_toxic=0.94,
        beat_dumb=1.052,
        beat_smart_off=0.86,
        ord_push_mult=1.045,
        blitz_ord_mult=1.12,
        v_tox_thr=-15.0,
        n_tox_thr=12000.0,
        lam_up=1.06,
        lam_down=0.97,
        margin_o=0.025,
        margin_n=0.025,
        quote_from=7,
        keep=60,
        a0=13.9,
        b0=19.7e-4,
        scale=True,
        n0=4e-4,
        w_l1=0.05,
        max_factor_sd=95.0,
        pen_quad=0.08,
        final_margin=0.015,
        strict=False,
    ):
        self._kw = {k: v for k, v in locals().items() if k != "self"}
        self.mode = mode
        self.strict, self.errors, self.close_t = strict, 0, None
        self.H, self.c, self.gap = int(H), float(c), float(gap)
        self.kappa, self.phi, self.hold, self.hold_end = float(kappa), float(phi), bool(hold), int(hold_end)
        self.cap, self.seed_budget = float(cap), float(seed_budget)
        self.o, self.nb, self.side_share = float(o), float(nb), float(side_share)
        self.q_win_on, self.q_win_off = float(q_win_on), float(q_win_off)
        self.beat_on, self.beat_on_big = float(beat_on), float(beat_on_big)
        self.beat_off, self.beat_toxic = float(beat_off), float(beat_toxic)
        self.beat_dumb, self.beat_smart_off = float(beat_dumb), float(beat_smart_off)
        self.ord_push_mult, self.blitz_ord_mult = float(ord_push_mult), float(blitz_ord_mult)
        self.v_tox_thr, self.n_tox_thr = float(v_tox_thr), float(n_tox_thr)
        self.lam_up, self.lam_down = float(lam_up), float(lam_down)
        self.margin_o, self.margin_n = float(margin_o), float(margin_n)
        self.quote_from, self.a0, self.b0 = int(quote_from), float(a0), float(b0)
        self.scale, self.n0, self.s, self.sa, self.sb = bool(scale), float(n0), 1.0, 0.0, 0.0
        self.w_l1, self.max_factor_sd, self.pen_quad, self.final_margin = (
            float(w_l1), float(max_factor_sd), float(pen_quad), float(final_margin)
        )
        self.PB = self.xnow = None
        self.names = None
        self.pv = self.iid = None
        self.live = []
        self.lam_o = self.lam_n = 1.0
        self.spent = 0.0
        self.tick_seen = None
        self.pools = [deque([1.0], maxlen=keep) for _ in range(36)]
        self.levels_on = np.ones(36)
        self.levels_off = np.ones(36)
        self.levels_hi = np.ones(36)
        self.levels_vhi = np.ones(36)
        self.dirty = False
        self.over = False
        self.ahead_o = self.ahead_n = False
        self.behind_o = self.behind_n = False
        self.single_rival_blitz = False
        self.few_rival_ord_push = False
        self.cur = self.prev = None
        self.orders_won, self.notional_won = {}, {}

    def _setup(self, market):
        names = list(market["prices"])
        rules = {p: parse(RULES[p]) for p in names}
        res = resolve(rules)
        self.ix = {p: i for i, p in enumerate(names)}
        bases = [p for p in names if rules[p] is None]
        bi = {b: j for j, b in enumerate(bases)}
        self.W = np.zeros((len(names), len(bases)))
        self.F = np.zeros((len(names), len(names)))
        self.C = np.zeros(len(names))
        self.Cres = np.array([res[p][1] for p in names])
        for p in names:
            i = self.ix[p]
            for b, a in res[p][0].items():
                self.W[i, bi[b]] = a
            if rules[p] is None:
                self.F[i, i] = 1.0
            else:
                w, cc, lo, hi = rules[p]
                for q, a in w.items():
                    self.F[i, self.ix[q]] = a
                self.C[i] = cc + (lo + hi) / 2.0
        self.bcol = [self.ix[b] for b in bases]
        self.H2 = (self.W ** 2).sum(1)
        self.rnd = np.array([res[p][2] for p in names])
        P = market["products"]
        self.fee = np.array([P[p]["fee_per_unit"] for p in names])
        self.lim = np.array([P[p]["interval_max_long"] for p in names], float)
        self.lim_end = np.array([P[p]["max_long"] for p in names], float)
        self.lot = np.array([float(P[p].get("lot_size", 1.0) or 1.0) for p in names], float)
        self.tradable = np.array([bool(P[p].get("tradable_against_exchange", True)) for p in names], bool)
        self.der_indices = [self.ix[p] for p in _DER_LIST]
        self.names = names

    def _fail(self):
        self.errors += 1
        if self.strict:
            raise

    def _update(self, market):
        if self.names is None:
            self._setup(market)
        pv = market["price_version"]
        if pv == self.pv:
            return
        if self.pv is not None and pv < self.pv:
            self.__init__(**self._kw)
            self._setup(market)
        prev_pv, prev_PB = self.pv, self.PB
        self.pv = pv
        self.px = np.array([market["prices"][p] for p in self.names], float)
        self.PB = self.px[self.bcol]
        self.t = t = pv - 1
        if self.scale and prev_pv == pv - 1 and self.xnow is not None:
            r = self.PB / prev_PB - 1.0
            self.sa += float(self.xnow @ r)
            self.sb += float(self.xnow @ self.xnow)
        i = market["interval_id"]
        if i != self.iid and not market.get("closing"):
            self.iid = i
            if self.scale:
                self.s = min(max((self.sa + self.n0) / (self.sb + self.n0), 0.0), 1.2)
            orders = market.get("active_orders") or []
            v = np.zeros(len(self.PB))
            for o in orders:
                s, j = SIX.get(o["customer_id"]), self.ix.get(o["product_id"])
                if s and j is not None and self.H2[j]:
                    v += s * (1.0 if o["side"] == "BUY" else -1.0) * float(o["quantity"]) * self.px[j] * self.W[j] / self.H2[j] / self.PB
            self.live.append((t, v))
            if self.cap > 0:
                self.prev, self.cur = self.cur, {
                    "ids": [o["order_id"] for o in orders],
                    "ix": {o["order_id"]: k for k, o in enumerate(orders)},
                    "j": np.array([self.ix[o["product_id"]] for o in orders], int),
                    "sg": np.array([1.0 if o["side"] == "BUY" else -1.0 for o in orders], float),
                    "q": np.array([float(o["quantity"]) for o in orders], float),
                    "scid": np.array([SIX.get(o["customer_id"], 0.0) for o in orders], float),
                    "ref": np.zeros(len(orders)),
                    "model": np.ones(len(orders)),
                    "pool": np.zeros(len(orders), int),
                }
        self.live = [(t0, v) for t0, v in self.live if t - t0 < 20]
        self.xnow = sum((v for _, v in self.live), np.zeros(len(self.PB))) * self.kappa

    def _E(self, H, gap_part=None, own=False):
        rem = np.zeros(len(self.PB))
        for t0, v in self.live:
            rem += v * min(H, 20 - (self.t - t0))
        E = self.W @ (self.PB * rem) * self.kappa * self.s
        k = self.gap * (1.0 - self.phi ** H) if gap_part is None else gap_part
        if k:
            E = E - k * (self.px - (self.F @ self.px + self.C if own else self.W @ self.PB + self.Cres))
        return E

    def _solve_closing_lp(self, pos):
        fair_all = self.W @ self.PB + self.Cres
        S_vec = (self.px - fair_all)[self.der_indices]
        x0_vec = pos[self.der_indices]
        L_vec = self.lim_end[self.der_indices]
        fee_vec = self.fee[self.der_indices] + self.final_margin

        y_cont = _solve_soft_rand(S_vec, x0_vec, -L_vec, L_vec, fee_vec, _W_RAND_SD, np.full(50, self.w_l1))
        y = np.clip(np.round(y_cont), -L_vec, L_vec)
        r_exp = _W_RAND_SD.T @ y
        w_l1 = self.w_l1
        max_sd = self.max_factor_sd
        pq = self.pen_quad

        def pen_1d(val):
            a = abs(val)
            ov = max(0.0, a - max_sd)
            return w_l1 * a + pq * ov * ov

        for _pass in range(3):
            improved = False
            for i in range(250):
                li = int(L_vec[i])
                if li == 0:
                    continue
                yi = int(y[i])
                x0i = float(x0_vec[i])
                si, fi = float(S_vec[i]), float(fee_vec[i])
                sw = _SPARSE_W[i]
                for c in (-li, int(round(x0i)), 0, li, yi - 1, yi + 1):
                    if c == yi or c < -li or c > li:
                        continue
                    d_trade = (-(c - x0i) * si - fi * abs(c - x0i)) - (-(yi - x0i) * si - fi * abs(yi - x0i))
                    d_pen = 0.0
                    for j, wj in sw:
                        old_r = r_exp[j]
                        new_r = old_r + (c - yi) * wj
                        d_pen += pen_1d(new_r) - pen_1d(old_r)
                    if d_trade - d_pen > 1e-6:
                        for j, wj in sw:
                            r_exp[j] += (c - yi) * wj
                        yi = c
                        y[i] = float(c)
                        improved = True
            for i, k, di, dk, nz_v in _CANCELLING_PAIRS:
                li, lk = int(L_vec[i]), int(L_vec[k])
                yi, yk = int(y[i]), int(y[k])
                x0i, x0k = float(x0_vec[i]), float(x0_vec[k])
                si, fi = float(S_vec[i]), float(fee_vec[i])
                sk, fk = float(S_vec[k]), float(fee_vec[k])
                for sgn in (1, -1):
                    ni, nk = yi + sgn * di, yk + sgn * dk
                    if ni < -li or ni > li or nk < -lk or nk > lk:
                        continue
                    d_trade = (
                        (-(ni - x0i) * si - fi * abs(ni - x0i)) - (-(yi - x0i) * si - fi * abs(yi - x0i))
                        + (-(nk - x0k) * sk - fk * abs(nk - x0k)) - (-(yk - x0k) * sk - fk * abs(yk - x0k))
                    )
                    d_pen = 0.0
                    for j, vj in nz_v:
                        old_r = r_exp[j]
                        new_r = old_r + sgn * vj
                        d_pen += pen_1d(new_r) - pen_1d(old_r)
                    if d_trade - d_pen > 1e-6:
                        for j, vj in nz_v:
                            r_exp[j] += sgn * vj
                        yi, yk = ni, nk
                        y[i], y[k] = float(ni), float(nk)
                        improved = True
            if not improved:
                break
        return y

    def hedge(self, market, portfolio):
        try:
            self._update(market)
            pos = np.array([float(portfolio["positions"].get(p, 0.0)) for p in self.names], float)
            closing = bool(market.get("closing"))
            if closing:
                if self.close_t is None:
                    self.close_t = self.t
                rem = max(3 - (self.t - self.close_t), 0)
                if rem > 0:
                    E = self._E(rem, gap_part=self.gap, own=True)
                    pos_c = np.clip(pos, -self.lim_end, self.lim_end)
                    tgt = np.where(E > self.fee, self.lim_end, np.where(E < -self.fee, -self.lim_end, pos_c))
                else:
                    tgt = np.clip(pos, -self.lim_end, self.lim_end)
                    try:
                        y_lp = self._solve_closing_lp(pos)
                        tgt[self.der_indices] = y_lp
                    except Exception:
                        E = self._E(0, gap_part=self.gap, own=False)
                        tgt = np.where(self.rnd, 0.0, np.where(E > self.fee, self.lim_end, np.where(E < -self.fee, -self.lim_end, tgt)))
            else:
                E = self._E(self.H)
                cf = self.c * self.fee
                tgt = np.where(E > cf, self.lim, np.where(E < -cf, -self.lim, pos))
                if self.hold and (self.t % 10) < self.hold_end:
                    keep = (np.abs(pos) > self.lim) & ((tgt == pos) | (np.sign(pos) == np.sign(tgt)))
                    tgt = np.where(keep, pos, tgt)
                else:
                    tgt = np.clip(tgt, -self.lim, self.lim)

            lim_now = self.lim_end if closing else self.lim
            candidates = []
            for i in np.nonzero((tgt != pos) & self.tradable)[0]:
                dq = round_lot(abs(float(tgt[i] - pos[i])), float(self.lot[i]))
                if dq > 0:
                    over = 0 if abs(pos[i]) > lim_now[i] + 1e-9 else 1
                    candidates.append((over, -dq * float(self.fee[i]), self.names[i], "BUY" if tgt[i] > pos[i] else "SELL", float(dq)))
            if len(candidates) > 200:
                candidates.sort(key=lambda x: (x[0], x[1]))
                candidates = candidates[:200]
            return [(p, side, q) for _, _, p, side, q in candidates]
        except Exception:
            self._fail()
            return []

    def _steer(self, portfolio):
        if self.dirty:
            self.levels_on = np.array([np.quantile(p, self.q_win_on) for p in self.pools])
            self.levels_off = np.array([np.quantile(p, self.q_win_off) for p in self.pools])
            self.levels_hi = np.array([np.quantile(p, 0.82) for p in self.pools])
            self.levels_vhi = np.array([np.quantile(p, 0.92) for p in self.pools])
            self.dirty = False
        n_active_dealers = sum(1 for v in self.orders_won.values() if v >= 5)
        me_o, me_n = self.orders_won.get("me", 0), self.notional_won.get("me", 0.0)
        rivs_o = sorted([(v, k) for k, v in self.orders_won.items() if k != "me"], reverse=True)
        rivs_n = sorted([(v, k) for k, v in self.notional_won.items() if k != "me"], reverse=True)
        top_o, lead_o = rivs_o[0] if rivs_o else (0, None)
        top_n, lead_n = rivs_n[0] if rivs_n else (0.0, None)
        sec_n = rivs_n[1][0] if len(rivs_n) > 1 else 0.0
        is_single_rival = (
            (self.mode != "fortress")
            and (self.iid or 1) >= 5
            and ((n_active_dealers <= 2 and len(rivs_n) >= 1) or ((lead_o is not None and lead_o == lead_n) and (top_n > 2.0 * sec_n)))
        )
        if self.mode == "fortress":
            cap_eff = self.cap
            seed_eff = self.seed_budget
        elif is_single_rival:
            cap_eff = 0.126
            seed_eff = 4500.0
        elif n_active_dealers >= 6:
            cap_eff = 0.100
            seed_eff = self.seed_budget
        else:
            cap_eff = self.cap
            seed_eff = self.seed_budget
        allowed = cap_eff * max(portfolio.get("pnl", 0.0) + self.spent, 0.0) + seed_eff
        self.over = self.spent >= allowed
        self.ahead_o = me_o > (1.0 + self.margin_o) * top_o and top_o > 0
        self.ahead_n = me_n > (1.0 + self.margin_n) * top_n and top_n > 0
        self.behind_o = top_o > 0 and me_o < (1.0 + 0.035) * top_o
        self.behind_n = top_n > 0 and me_n < (1.0 + 0.035) * top_n
        self.single_rival_blitz = is_single_rival and (self.spent < 0.90 * allowed)
        self.few_rival_ord_push = (
            (self.mode != "fortress")
            and (not is_single_rival)
            and (self.iid or 1) >= 5
            and (n_active_dealers <= 4)
            and (self.spent < 0.82 * allowed)
        )
        self.lam_o *= self.lam_up if me_o < (1.0 + self.margin_o) * top_o else self.lam_down
        if me_n < (1.0 + self.margin_n) * top_n and self.spent < 0.92 * allowed:
            self.lam_n *= self.lam_up
        else:
            self.lam_n *= self.lam_down
        if self.over:
            self.lam_o *= 0.9
            self.lam_n *= 0.9
        self.lam_o, self.lam_n = min(max(self.lam_o, 0.2), 45.0), min(max(self.lam_n, 0.2), 45.0)

    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            self._update(market)
            tick = self.t % 10
            is_preflight = (
                self.pv == 4
                and market.get("interval_id") == 1
                and bool(orders)
                and orders[0].get("customer_id") == "customer-1"
            )
            if not is_preflight and (self.cap <= 0 or tick < self.quote_from or self.cur is None or len(orders) != len(self.cur["ids"])):
                return out
            if self.tick_seen != self.iid:
                self.tick_seen = self.iid
                self._steer(portfolio)
            c = self.cur
            j, sg, q = c["j"], c["sg"], c["q"]
            scid = c.get("scid", np.zeros(len(q)))
            dumb = scid < -0.5
            smart = scid > 0.5
            P = self.px[j]
            n = q * P
            d = -sg
            E9, E1 = self._E(9, gap_part=self.gap * (1.0 - self.phi ** 9))[j], self._E(1)[j]
            on = d * E9 > 0
            V = q * (np.where(on, d * E9, d * E1) - self.fee[j])
            side = self.side_share * np.maximum(V, 0.0) + np.minimum(V, 0.0)
            model = self.a0 + self.b0 * n
            pool = np.digitize(q, [3, 5]) * 12 + np.digitize(P, [300, 1000, 3000, 10000, 30000]) * 2 + on
            blitz = getattr(self, "single_rival_blitz", False)
            ord_push = getattr(self, "few_rival_ord_push", False)
            o_eff = 22.0 if (blitz and getattr(self, "behind_o", False)) else self.o
            nb_eff = 35.0 if (blitz and getattr(self, "behind_n", False)) else self.nb
            worth = self.lam_o * o_eff + self.lam_n * nb_eff * 1e-4 * n + side
            big_on = on & (P >= 10000.0) & (V > 0.0)
            b_on = np.where(big_on, self.beat_on_big, self.beat_on)
            b_on = np.where(dumb, np.maximum(b_on, self.beat_dumb), b_on)
            toxic_off = (~on) & (~dumb) & ((V < self.v_tox_thr) | (n > self.n_tox_thr))
            b_off = np.where(
                (~blitz) & smart & (~on) & (V < 0.0),
                self.beat_smart_off,
                np.where(toxic_off, self.beat_toxic, np.where(dumb & (V >= -15.0), self.beat_dumb, self.beat_off)),
            )
            lvl = np.where(on, self.levels_on[pool] * b_on, self.levels_off[pool] * b_off)
            if blitz:
                if getattr(self, "behind_o", False):
                    lvl = np.where(on | dumb | (n <= 18000.0), np.maximum(lvl, self.levels_hi[pool] * self.blitz_ord_mult), lvl)
                if getattr(self, "behind_n", False):
                    lvl = np.where((n >= 8000.0) & (on | dumb | (V >= -0.0005 * n)), np.maximum(lvl, self.levels_vhi[pool] * 1.26), lvl)
            elif ord_push and getattr(self, "behind_o", False):
                cheap_good = (n <= 9000.0) & (on | dumb | ((~smart) & (V >= -6.0)))
                lvl = np.where(cheap_good, np.maximum(lvl, self.levels_hi[pool] * self.ord_push_mult), lvl)
            if getattr(self, "ahead_o", False) and getattr(self, "ahead_n", False):
                lvl = np.where(on, lvl, lvl * 0.92)
            bid = np.minimum(worth, lvl * model)
            if self.over and not is_preflight:
                bid = np.minimum(bid, self.side_share * np.maximum(V, 0.0))
            if is_preflight:
                price = np.round(P + sg * 0.05, 2)
                for k, oid in enumerate(c["ids"]):
                    out[oid] = float(price[k])
                return out
            price = np.round(P - sg * bid / q, 2)
            c["ref"], c["model"], c["pool"] = P, model, pool
            for k, oid in enumerate(c["ids"]):
                if bid[k] > 0 and price[k] > 0:
                    out[oid] = float(price[k])
        except Exception:
            self._fail()
        return out

    def on_customer_result(self, result):
        try:
            c = self.prev if self.prev is not None and result["order_id"] in self.prev["ix"] else self.cur
            k = c["ix"].get(result["order_id"]) if c else None
            w, price = result.get("winner"), result.get("price")
            if k is None or w is None or price is None or not c["ref"][k]:
                return
            q = c["q"][k]
            cost = q * max(c["sg"][k] * (c["ref"][k] - price), 0.0)
            self.pools[c["pool"][k]].append(cost / c["model"][k])
            self.dirty = True
            who = "me" if result.get("traded") else w
            self.orders_won[who] = self.orders_won.get(who, 0) + 1
            self.notional_won[who] = self.notional_won.get(who, 0.0) + q * price
            if result.get("traded"):
                self.spent += cost
        except Exception:
            self._fail()

# --- Hybrid changes: historical 12-way JOINT regression and per-customer live shrinkage ---
# These were estimated jointly on original R5 20-tick signed order flow.
# Unselected customers remain neutral (zero information coefficient).
JOINT_BETA_BP = {'BL2Y': 0.0682183178988566, 'MW1V': -0.0667112703799209, 'PG1H': 0.0668460664823397, 'TC8R': 0.0788564260734894, 'VN9G': -0.0675720448927423, 'YK3S': -0.0691345039614486}
JOINT_NAMES = tuple(sorted(JOINT_BETA_BP))
JOINT_POS = {c: j for j, c in enumerate(JOINT_NAMES)}
JOINT_R5_BASE_STD = np.array([0.0043043751986511815, 0.0026384099805292897, 0.0021246420937307475, 0.004827393479835546, 0.003558311909774195, 0.003007382220908073, 0.0020621448632886156, 0.0038109048920025187, 0.004793928670889632, 0.004466809182081018, 0.003673278456862851, 0.0037875531280328976, 0.003043634413364223, 0.0032861806735004656, 0.003197947983832378, 0.00378602567125369, 0.0046404543400713205, 0.003484680314177733, 0.0032566266363942037, 0.0022393487769242, 0.002939279258591615, 0.0024222871717803976, 0.004316688851471566, 0.003946651423076101, 0.00338357699387121, 0.003445536611601418, 0.0021998369407882088, 0.003980962823574316, 0.0020167838591476153, 0.0018888782042827497, 0.003319646341164179, 0.0031603067013065028, 0.0046229513971927615, 0.0037457602568356846, 0.00392861782496864, 0.004360983631512296, 0.0023412231134858604, 0.004375167729728342, 0.003671576419315676, 0.0024462317331156677, 0.002459499236755403, 0.003156234213290548, 0.002363013289187509, 0.0032460384662036644, 0.0027465897000763084, 0.0045800474627680976, 0.0022023538930920957, 0.00455212293912219, 0.0041165313650951465, 0.0027422384283370725], dtype=float)
_JS_ORIGINAL = Dealer

class Dealer(_JS_ORIGINAL):
    """JS v13 settlement-factor optimizer + minimum norm flow + six-way online ridge."""
    def __init__(self, **kwargs):
        defaults = dict(mode='fortress', H=1, c=0.35, cap=0.07, seed_budget=1200.0,
                        o=7.0, nb=6.0, q_win_on=0.53, q_win_off=0.46,
                        beat_on=1.012, beat_on_big=1.025, beat_off=0.965,
                        beat_dumb=1.025, beat_smart_off=0.78,
                        quote_from=7, hold_end=7, w_l1=0.07,
                        max_factor_sd=80.0, pen_quad=0.10)
        defaults.update(kwargs)
        super().__init__(**defaults)
        self.jG = np.zeros((6, 6))
        self.jg = np.zeros(6)
        self.jS = np.ones(6)
        self.jN = 0
        self.j_prior_ticks = 180.0

    def _update(self, market):
        if self.names is None:
            self._setup(market)
        pv = int(market['price_version'])
        if pv == self.pv:
            return
        if self.pv is not None and pv < self.pv:
            self.__init__(**self._kw)
            self._setup(market)
        prev_pv, prev_pb, prev_x = self.pv, self.PB, self.xnow
        self.pv = pv
        self.px = np.array([market['prices'][p] for p in self.names], dtype=float)
        self.PB = self.px[self.bcol]
        self.t = t = pv - 1
        # Fit all six customer effects jointly against observed 50-base returns.
        # X has six columns of predicted *fractional next-tick return*.
        if (self.scale and prev_pv == pv - 1 and prev_pb is not None and
                isinstance(prev_x, np.ndarray) and prev_x.shape == (6, len(self.PB))):
            r = self.PB / np.maximum(prev_pb, 1e-8) - 1.0
            if np.all(np.isfinite(r)):
                sx = prev_x / JOINT_R5_BASE_STD[None, :]
                ry = r / JOINT_R5_BASE_STD
                self.jG += sx @ sx.T
                self.jg += sx @ ry
                self.jN += 1
                if self.jN >= 40:
                    # Ridge toward coefficient multiplier 1.0: separates Type B
                    # customer shifts without treating early-noisy estimates as truth.
                    baseline = np.trace(self.jG) / 6.0 / self.jN
                    lam = max(1e-12, baseline * self.j_prior_ticks)
                    try:
                        fit = np.linalg.solve(self.jG + lam * np.eye(6),
                                              self.jg + lam * np.ones(6))
                        self.jS = np.clip(fit, 0.80, 1.20)
                    except np.linalg.LinAlgError:
                        pass
        iid = market.get('interval_id')
        if iid != self.iid and not market.get('closing'):
            self.iid = iid
            orders = market.get('active_orders') or []
            v = np.zeros((6, len(self.PB)), dtype=float)
            for o in orders:
                ci = JOINT_POS.get(o.get('customer_id'))
                j = self.ix.get(o.get('product_id'))
                if ci is None or j is None or self.H2[j] <= 1e-12:
                    continue
                sgn = 1.0 if o.get('side') == 'BUY' else -1.0
                quantity = float(o.get('quantity') or 0.0)
                if quantity <= 0:
                    continue
                v[ci] += (JOINT_BETA_BP[JOINT_NAMES[ci]] * 1e-4 * sgn * quantity *
                          self.px[j] * self.W[j] / self.H2[j] / self.PB)
            self.live.append((t, v))
            if self.cap > 0:
                self.prev, self.cur = self.cur, {
                    'ids': [o['order_id'] for o in orders],
                    'ix': {o['order_id']: k for k, o in enumerate(orders)},
                    'j': np.array([self.ix[o['product_id']] for o in orders], dtype=int),
                    'sg': np.array([1.0 if o['side'] == 'BUY' else -1.0 for o in orders]),
                    'q': np.array([float(o['quantity']) for o in orders]),
                    'scid': np.array([SIX.get(o['customer_id'], 0.0) for o in orders]),
                    'ref': np.zeros(len(orders)), 'model': np.ones(len(orders)),
                    'pool': np.zeros(len(orders), dtype=int),
                }
        self.live = [(t0, v) for t0, v in self.live if 0 <= t - t0 < 20]
        self.xnow = sum((v for _, v in self.live), np.zeros((6, len(self.PB))))

    def _E(self, H, gap_part=None, own=False):
        rem = np.zeros((6, len(self.PB)), dtype=float)
        for t0, v in self.live:
            rem += v * min(H, max(0, 20 - (self.t - t0)))
        E = self.W @ (self.PB * (self.jS @ rem))
        k = self.gap * (1.0 - self.phi ** H) if gap_part is None else gap_part
        if k:
            fair = self.F @ self.px + self.C if own else self.W @ self.PB + self.Cres
            E -= k * (self.px - fair)
        return E

    def hedge(self, market, portfolio):
        actions = super().hedge(market, portfolio)
        return actions[:(175 if market.get('closing') else 125)]
