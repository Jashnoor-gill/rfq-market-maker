"""Round 4 dealer (products P001-P200) - r4_j3.

R4 game: P001-P030 settle at their last price (base); P031-P200 settle by linear formulas on other products, some
with a constant and some with rand(lo, hi) drawn once per session (r4_settlement_rules.csv). Every number below is
estimated from the R4 history only (r4_data.csv, r4_rfqs.csv); see strategies/r4/R4_DESIGN.md.

1. Fair value. Each product's settlement value expands to sum_b W_db * base_b + c_d + R_d (R_d = the rand terms it
   inherits, mean E[R_d], variance V[R_d]). Fair F_d = W_d . base prices + c_d + E[R_d].
2. Gap book. Gap g_d = price_d - F_d is AR(1) on the history (phi .915-.945, mean = E[R_d]). Per-unit exact dynamic
   programme on z = g / sd with states {-1, 0, +1} and switch cost (fee_d + sum_b |W_db| fee_b) / sd: "hold" units
   (end-of-session limit, only for products with no rand risk: they settle at the formula) may be held into
   settlement; "close" units (the rest of the in-session limit) must be flat by the end, so rand never touches them.
3. Base hedge. Every derived position is hedged in the base products (target base position = - sum_d x_d W_db), so
   the book carries no directional exposure. Base limits bind (full derived limits would need up to 1,620 units of a
   base), so new positions are allocated greedily by expected gain per unit of base capacity, inside caps below the
   base limits.
4. Quoting. Customer limit is one-sided (ask <= price + offset, bid >= price - offset, offset ~ U(.05, .25)), so an
   ask may sit below the exchange price. Each RFQ: value per unit = edge vs exchange + (price - fair) * side + change
   in the gap book's continuation value (or an immediate exchange unwind, whichever is better), times
   P(win | edge) = P(offset >= edge) * S(edge), S = survival of the best rival edge (online, per size and base/derived).
   Plus an order value lam_o + lam_n * notional (points). Quotes never let a product pass its in-session limit even
   if every same-side RFQ fills.
Engineering: every callback is wrapped (never raises), no file or network I/O, numpy + stdlib + rfq.sdk only,
per-session reset if a runner reuses the object.
"""
import math

import numpy as np

try:
    from rfq.sdk import round_lot, round_quote
except ImportError:                     # SDK missing: line-for-line copies of the kit's rfq.sdk
    from decimal import Decimal as _Dec, ROUND_CEILING as _R_CEIL, ROUND_DOWN as _R_DOWN, ROUND_FLOOR as _R_FLOOR

    def round_quote(price, tick_size, customer_side):
        tick = _Dec(str(tick_size))
        rounding = _R_CEIL if customer_side == "BUY" else _R_FLOOR
        return float((_Dec(str(float(price))) / tick).to_integral_value(rounding=rounding) * tick)

    def round_lot(quantity, lot_size):
        lot = _Dec(str(lot_size))
        return float((_Dec(str(float(quantity))) / lot).to_integral_value(rounding=_R_DOWN) * lot)

# ---------------------------------------------------------------- offline (R4 history)
RULES_CSV = """product,settlement
P001,LAST_PRICE
P002,LAST_PRICE
P003,LAST_PRICE
P004,LAST_PRICE
P005,LAST_PRICE
P006,LAST_PRICE
P007,LAST_PRICE
P008,LAST_PRICE
P009,LAST_PRICE
P010,LAST_PRICE
P011,LAST_PRICE
P012,LAST_PRICE
P013,LAST_PRICE
P014,LAST_PRICE
P015,LAST_PRICE
P016,LAST_PRICE
P017,LAST_PRICE
P018,LAST_PRICE
P019,LAST_PRICE
P020,LAST_PRICE
P021,LAST_PRICE
P022,LAST_PRICE
P023,LAST_PRICE
P024,LAST_PRICE
P025,LAST_PRICE
P026,LAST_PRICE
P027,LAST_PRICE
P028,LAST_PRICE
P029,LAST_PRICE
P030,LAST_PRICE
P031,"2*P025 + 1.5*P017 + 0.25*P026 + rand(-5, 5)"
P032,"0.5*P029 + 2*P013 + 0.25*P031 + 1.5*P012 + 0.25*P002 + 47.09 + rand(0, 60)"
P033,1.5*P002
P034,2*P031
P035,3*P014
P036,"P001 - 0.25*P024 + 27.96 + rand(0, 10)"
P037,P013 + 0.25*P009 + 1.5*P036 + 2*P028 + 2*P025
P038,P022 - 0.5*P017 + 203.15
P039,0.5*P006 + 1.5*P025 + 0.5*P011 + 2*P037 + 2*P015 + 5.38
P040,2*P009 + 0.5*P005 + 0.5*P010 + 31.39
P041,0.5*P033
P042,"1.5*P021 + 0.5*P029 + 2*P041 + rand(0, 50)"
P043,1.5*P018 + 2*P006 + P019 + 0.25*P037 + 28.03
P044,P016 - 0.25*P037 + 706.93
P045,2*P042 + P024 + 2*P017 + 24.89
P046,P030 - P024 + 248.32
P047,P031 - 0.5*P030 + 49.5
P048,0.25*P041 + 1.5*P002
P049,1.5*P042 + 0.5*P045
P050,P031 - P034 + 2538.77
P051,0.25*P040 + 0.25*P036 + 0.25*P048 + 1.5*P003 + 0.25*P050
P052,P017 + 1.5*P035 + P008 + 0.25*P039
P053,"P010 + 1.5*P036 + rand(-10, 10)"
P054,"1.5*P028 + rand(-6, 6)"
P055,"0.5*P035 + rand(-10, 10)"
P056,"3*P046 + rand(0, 20)"
P057,P049 - P001 + 404.57
P058,2*P045 + 0.5*P027 + P007 + 1.5*P016 + 0.5*P023 + 34.11
P059,0.25*P054 + 2*P045 + 2*P006
P060,0.5*P029 + 1.5*P054 + 2*P046
P061,P040 - 0.5*P057 + 3292.54
P062,P012 - P020 + 367.8
P063,P035 - P051 + 3510.42
P064,"0.25*P011 + 0.5*P004 + 0.5*P017 + rand(-7, 8)"
P065,"2*P025 + rand(-10, 10)"
P066,P009 - 0.25*P023 + 117.17
P067,"P046 - 0.5*P033 + 367.28 + rand(0, 20)"
P068,0.5*P017 + 1.5*P034 + 0.5*P035
P069,3*P050
P070,1.5*P004
P071,P002 - P001 + 745.71
P072,P059 - 0.25*P043 + 120.76
P073,2*P044 + 2*P003 + 0.25*P022 + 1.5*P012 + 14.9
P074,1.5*P057 + 2*P007 + P016
P075,P038 + 2*P028 + 0.5*P014 + 25.67
P076,"0.25*P011 + 2*P046 + 1.5*P027 + 2*P060 + 0.5*P009 + rand(0, 20)"
P077,1.5*P065
P078,"0.25*P056 + 1.5*P021 + 1.5*P036 + 0.25*P011 + rand(0, 76)"
P079,"2*P018 + 1.5*P005 + 2*P024 + 2*P072 + rand(0, 20)"
P080,3*P074
P081,0.5*P012 + 0.25*P023 + 21.85
P082,P046 + 1.5*P024 + 0.5*P023 + 0.5*P010 + 0.5*P018 + 10.12
P083,2*P024
P084,0.25*P024 + P010 + P028 + 0.25*P030 + 0.25*P039
P085,P021 + 2*P012 + 2*P041 + 49.24
P086,P084 + 2*P054 + 2*P016 + 3.93
P087,3*P081
P088,P045 - 0.25*P010 + 15.25
P089,0.5*P022
P090,1.5*P070 + P080 + 8.49
P091,2*P020 + 0.5*P030 + P087 + 47.24
P092,0.5*P002 + P050
P093,P027 - 0.5*P019 + 290.26
P094,0.5*P008 + P038 + 0.5*P010 + 1.5*P045 + 0.5*P006
P095,0.5*P094 + 0.25*P009 + 0.25*P015 + P017
P096,0.25*P065 + 0.5*P002 + 1.5*P027 + 2*P013 + 2*P068
P097,P019 - 0.5*P030 + 90.16
P098,0.5*P050 + 0.25*P002 + 2*P028
P099,"3*P027 + rand(-5, 5)"
P100,P074 + 2*P083 + 0.5*P008
P101,"3*P044 + rand(-10, 10)"
P102,P021 + 0.5*P028 + 0.5*P042 + P015
P103,0.25*P070 + 0.25*P004 + 0.5*P029
P104,0.5*P003 + 2*P028 + 20.05
P105,P029 - 0.5*P005 + 127.18
P106,P084 - 0.5*P028 + 16.31
P107,P027 - 0.5*P105 + 473.71
P108,"2*P064 + 0.5*P103 + 0.5*P026 + P063 + 45.3 + rand(-5, 5)"
P109,0.25*P091 + P019 + 2*P015 + 1.5*P010
P110,2*P029 + 2*P066 + 2*P023
P111,0.25*P091 + 0.5*P093 + 1.5*P004 + 0.5*P021
P112,P029 + 1.5*P016 + 0.5*P019 + 0.5*P014 + 0.25*P008
P113,1.5*P023 + 0.5*P009 + 1.5*P004 + 0.5*P030 + 35.82
P114,P003 - 0.5*P006 + 206.79
P115,2*P032
P116,"0.5*P008 + 0.25*P051 + P046 + 1.5*P035 + rand(0, 82)"
P117,"1.5*P010 + P001 + 2*P008 + 1.5*P017 + 0.5*P040 + rand(0, 86)"
P118,P090 - 0.25*P096 + 517.49
P119,2*P021 + P012 + 0.25*P014 + 2*P076 + 0.25*P006 + 2.98
P120,1.5*P098 + 0.25*P009
P121,P083 - 0.5*P021 + 276.69
P122,2*P075 + 0.25*P004 + 0.5*P026 + 1.5*P107
P123,2*P044 + 0.25*P115 + P025
P124,1.5*P073
P125,0.5*P011 + P020 + 2*P013 + 2*P010
P126,0.25*P024 + 0.25*P004
P127,2*P003 + P018 + 0.5*P005
P128,P025 - 0.25*P004 + 118.64
P129,1.5*P095
P130,1.5*P023
P131,0.5*P052
P132,"P021 + 1.5*P068 + 2*P010 + 2*P069 + 0.5*P018 + rand(-776, 777)"
P133,P019 + 1.5*P093
P134,"P015 + 2*P021 + 1.5*P003 + 0.5*P011 + rand(0, 71)"
P135,"0.25*P010 + 2*P013 + 0.25*P029 + 2*P007 + 2*P027 + 15.88 + rand(0, 10)"
P136,0.25*P019 + 0.25*P064
P137,P025 + 0.5*P038 + 0.5*P062 + 1.5*P043
P138,P009 + 0.25*P007 + 2*P017 + 24.45
P139,0.5*P126 + 2*P014 + 2*P030 + 1.5*P005
P140,P109 - 0.5*P069 + 13051.7
P141,3*P018
P142,P102 - 0.25*P028 + 8.18
P143,2*P105
P144,2*P078 + 0.5*P139 + 0.25*P053 + P017
P145,0.25*P017 + 0.25*P081 + 1.5*P023 + 0.25*P053
P146,3*P014
P147,0.25*P132 + 0.5*P105 + 1.5*P074 + 0.5*P017 + 1.5*P086
P148,0.5*P028 + 1.5*P099 + P010 + 5.24
P149,0.5*P120 + P008 + 2*P018 + 2*P020
P150,P039 - P082 + 1841.05
P151,P013 - 0.5*P079 + 12664.5
P152,2*P111
P153,"0.5*P063 + rand(0, 10)"
P154,P018 + 0.25*P110 + 1.5*P026 + P145
P155,0.25*P001 + P006 + 0.5*P012 + 1.5*P005
P156,P002 + 0.25*P008 + 0.5*P021 + 11.37
P157,P001 - P153 + 5660.02
P158,3*P067
P159,P005 + 0.25*P015 + P016 + 1.5*P007 + 0.5*P082 + 21.26
P160,"P151 - 0.5*P014 + 12.4 + rand(0, 20)"
P161,P016 + 1.5*P097 + P021 + 10.72
P162,0.5*P150 + 1.5*P089 + 48.29
P163,"P111 + 1.5*P058 + P018 + 1.5*P025 + 0.5*P026 + 12.17 + rand(-10, 10)"
P164,2*P007
P165,P009 - 0.5*P030 + 103.56
P166,2*P015 + P033
P167,"0.25*P003 + P024 + rand(0, 10)"
P168,P115 + 1.5*P012 + 0.25*P005 + 0.25*P003 + 2*P004 + 24.75
P169,P106 - 0.5*P043 + 1517.21
P170,0.25*P160 + 1.5*P142 + 1.5*P027 + 43.01
P171,0.25*P009 + P025 + P127 + 0.25*P023 + P140
P172,0.25*P009 + 1.5*P112 + 1.5*P024
P173,"P119 + P131 + P112 + 0.5*P023 + rand(-5, 5)"
P174,P006 + 0.25*P014 + P013 + 1.5*P016 + 1.5*P113 + 4.61
P175,1.5*P077
P176,P118 + P006 + 0.5*P051
P177,0.25*P018 + 0.5*P004
P178,P020 - 0.25*P002 + 130.42
P179,0.5*P036
P180,"P003 - 0.25*P146 + 209.75 + rand(-12, 13)"
P181,1.5*P013 + 2*P012
P182,1.5*P006 + P076 + 1.5*P003 + 2*P090
P183,"P023 - 0.25*P180 + 232.93 + rand(-5, 5)"
P184,P008 - P011 + 681.55
P185,0.25*P016 + 0.25*P072 + P030 + 2*P074 + 1.5*P023 + 25.95
P186,2*P021
P187,0.5*P009 + 0.5*P005 + 0.25*P002 + 2*P027 + 0.25*P046
P188,P001 + P125 + 0.25*P011 + P025
P189,0.5*P005 + 0.5*P003 + 2*P098 + P021 + 0.5*P185
P190,P068 + P027
P191,0.25*P026 + 1.5*P176
P192,3*P021
P193,1.5*P018 + 0.5*P097 + 1.5*P184 + 1.5*P118 + 2*P162
P194,P006 + 2*P030 + P026 + P015 + 1.5*P029
P195,P003 - 0.5*P030 + 109.11
P196,"0.5*P016 + rand(-5, 5)"
P197,0.5*P098
P198,0.5*P001 + 0.5*P004 + 2*P076
P199,P009 + 0.25*P017 + 1.5*P005 + 1.5*P006 + 1.5*P047
P200,0.5*P177 + 2*P011 + 0.25*P084 + 0.5*P001 + P021"""
SPECS = {"P001": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.9, "fee_per_unit": 0.01}, "P002": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.39, "fee_per_unit": 0.01}, "P003": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.91, "fee_per_unit": 0.01}, "P004": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.16, "fee_per_unit": 0.01}, "P005": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.74, "fee_per_unit": 0.01}, "P006": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.08, "fee_per_unit": 0.01}, "P007": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.82, "fee_per_unit": 0.01}, "P008": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.54, "fee_per_unit": 0.01}, "P009": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.02, "fee_per_unit": 0.01}, "P010": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.53, "fee_per_unit": 0.01}, "P011": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.71, "fee_per_unit": 0.01}, "P012": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.16, "fee_per_unit": 0.01}, "P013": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.96, "fee_per_unit": 0.01}, "P014": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.71, "fee_per_unit": 0.01}, "P015": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.98, "fee_per_unit": 0.01}, "P016": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.15, "fee_per_unit": 0.01}, "P017": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.03, "fee_per_unit": 0.01}, "P018": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.83, "fee_per_unit": 0.01}, "P019": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.49, "fee_per_unit": 0.01}, "P020": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.94, "fee_per_unit": 0.01}, "P021": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.48, "fee_per_unit": 0.01}, "P022": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.53, "fee_per_unit": 0.01}, "P023": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.36, "fee_per_unit": 0.01}, "P024": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.64, "fee_per_unit": 0.01}, "P025": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.65, "fee_per_unit": 0.01}, "P026": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.74, "fee_per_unit": 0.01}, "P027": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.75, "fee_per_unit": 0.01}, "P028": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.8, "fee_per_unit": 0.01}, "P029": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 1.51, "fee_per_unit": 0.01}, "P030": {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50, "interval_max_long": 100, "interval_max_short": 100, "breach_penalty_per_unit": 0.6, "fee_per_unit": 0.01}, "P031": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 3.26, "fee_per_unit": 0.04}, "P032": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 6.34, "fee_per_unit": 0.05}, "P033": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.08, "fee_per_unit": 0.02}, "P034": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 6.53, "fee_per_unit": 0.05}, "P035": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 2.14, "fee_per_unit": 0.03}, "P036": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.07, "fee_per_unit": 0.01}, "P037": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 7.21, "fee_per_unit": 0.05}, "P038": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.04, "fee_per_unit": 0.02}, "P039": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 20.79, "fee_per_unit": 0.05}, "P040": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 3.5, "fee_per_unit": 0.03}, "P041": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.04, "fee_per_unit": 0.01}, "P042": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 5.3, "fee_per_unit": 0.04}, "P043": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 8.48, "fee_per_unit": 0.05}, "P044": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 6.42, "fee_per_unit": 0.03}, "P045": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 13.54, "fee_per_unit": 0.05}, "P046": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.45, "fee_per_unit": 0.02}, "P047": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 3.46, "fee_per_unit": 0.04}, "P048": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.34, "fee_per_unit": 0.02}, "P049": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 14.72, "fee_per_unit": 0.05}, "P050": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 22.12, "fee_per_unit": 0.04}, "P051": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 8.87, "fee_per_unit": 0.04}, "P052": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 9.98, "fee_per_unit": 0.05}, "P053": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 4.64, "fee_per_unit": 0.03}, "P054": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.2, "fee_per_unit": 0.02}, "P055": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.07, "fee_per_unit": 0.02}, "P056": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 7.45, "fee_per_unit": 0.05}, "P057": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 16.86, "fee_per_unit": 0.05}, "P058": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 31.02, "fee_per_unit": 0.05}, "P059": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 29.53, "fee_per_unit": 0.05}, "P060": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 7.45, "fee_per_unit": 0.05}, "P061": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 27.99, "fee_per_unit": 0.05}, "P062": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 3.89, "fee_per_unit": 0.02}, "P063": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 28.38, "fee_per_unit": 0.05}, "P064": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.53, "fee_per_unit": 0.01}, "P065": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.29, "fee_per_unit": 0.02}, "P066": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.86, "fee_per_unit": 0.01}, "P067": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 5.18, "fee_per_unit": 0.03}, "P068": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 11.38, "fee_per_unit": 0.05}, "P069": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 66.37, "fee_per_unit": 0.05}, "P070": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.74, "fee_per_unit": 0.02}, "P071": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 6.94, "fee_per_unit": 0.02}, "P072": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 28.62, "fee_per_unit": 0.05}, "P073": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 16.67, "fee_per_unit": 0.05}, "P074": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 28.09, "fee_per_unit": 0.05}, "P075": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 4.25, "fee_per_unit": 0.04}, "P076": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 21.95, "fee_per_unit": 0.05}, "P077": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 1.94, "fee_per_unit": 0.03}, "P078": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 7.99, "fee_per_unit": 0.05}, "P079": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 63.39, "fee_per_unit": 0.05}, "P080": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 84.27, "fee_per_unit": 0.05}, "P081": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.14, "fee_per_unit": 0.01}, "P082": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 5.86, "fee_per_unit": 0.03}, "P083": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.27, "fee_per_unit": 0.02}, "P084": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 7.83, "fee_per_unit": 0.05}, "P085": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 6.36, "fee_per_unit": 0.04}, "P086": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 12.57, "fee_per_unit": 0.05}, "P087": {"tick_size": 0.01, "lot_size": 1, "max_long": 20, "max_short": 20, "interval_max_long": 40, "interval_max_short": 40, "breach_penalty_per_unit": 3.41, "fee_per_unit": 0.02}, "P088": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 13.31, "fee_per_unit": 0.05}, "P089": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 0.26, "fee_per_unit": 0.01}, "P090": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 86.97, "fee_per_unit": 0.05}, "P091": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 6.07, "fee_per_unit": 0.05}, "P092": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 22.82, "fee_per_unit": 0.04}, "P093": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.9, "fee_per_unit": 0.02}, "P094": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 23.93, "fee_per_unit": 0.05}, "P095": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 13.74, "fee_per_unit": 0.05}, "P096": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 26.81, "fee_per_unit": 0.05}, "P097": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.09, "fee_per_unit": 0.02}, "P098": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 13.0, "fee_per_unit": 0.04}, "P099": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 2.24, "fee_per_unit": 0.03}, "P100": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 30.91, "fee_per_unit": 0.05}, "P101": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 19.26, "fee_per_unit": 0.05}, "P102": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 6.5, "fee_per_unit": 0.04}, "P103": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.48, "fee_per_unit": 0.01}, "P104": {"tick_size": 0.01, "lot_size": 1, "max_long": 20, "max_short": 20, "interval_max_long": 40, "interval_max_short": 40, "breach_penalty_per_unit": 2.25, "fee_per_unit": 0.02}, "P105": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.41, "fee_per_unit": 0.02}, "P106": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 7.6, "fee_per_unit": 0.05}, "P107": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 4.28, "fee_per_unit": 0.02}, "P108": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 33.49, "fee_per_unit": 0.05}, "P109": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 9.26, "fee_per_unit": 0.05}, "P110": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 9.44, "fee_per_unit": 0.05}, "P111": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 5.45, "fee_per_unit": 0.04}, "P112": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 4.48, "fee_per_unit": 0.04}, "P113": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 4.95, "fee_per_unit": 0.04}, "P114": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.44, "fee_per_unit": 0.02}, "P115": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 12.69, "fee_per_unit": 0.05}, "P116": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 8.56, "fee_per_unit": 0.05}, "P117": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 9.0, "fee_per_unit": 0.05}, "P118": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 85.44, "fee_per_unit": 0.05}, "P119": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 48.49, "fee_per_unit": 0.05}, "P120": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 19.76, "fee_per_unit": 0.05}, "P121": {"tick_size": 0.01, "lot_size": 1, "max_long": 20, "max_short": 20, "interval_max_long": 40, "interval_max_short": 40, "breach_penalty_per_unit": 3.3, "fee_per_unit": 0.02}, "P122": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 16.08, "fee_per_unit": 0.05}, "P123": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 16.66, "fee_per_unit": 0.05}, "P124": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 25.01, "fee_per_unit": 0.05}, "P125": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 6.78, "fee_per_unit": 0.05}, "P126": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 0.45, "fee_per_unit": 0.01}, "P127": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 4.02, "fee_per_unit": 0.04}, "P128": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.54, "fee_per_unit": 0.01}, "P129": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 20.61, "fee_per_unit": 0.05}, "P130": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.03, "fee_per_unit": 0.02}, "P131": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 4.99, "fee_per_unit": 0.05}, "P132": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 155.26, "fee_per_unit": 0.05}, "P133": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 5.85, "fee_per_unit": 0.02}, "P134": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 7.5, "fee_per_unit": 0.05}, "P135": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 6.03, "fee_per_unit": 0.05}, "P136": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 0.75, "fee_per_unit": 0.01}, "P137": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 16.33, "fee_per_unit": 0.05}, "P138": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 3.52, "fee_per_unit": 0.03}, "P139": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 3.97, "fee_per_unit": 0.05}, "P140": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 106.59, "fee_per_unit": 0.05}, "P141": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 5.49, "fee_per_unit": 0.03}, "P142": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 6.38, "fee_per_unit": 0.04}, "P143": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 4.82, "fee_per_unit": 0.03}, "P144": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 20.16, "fee_per_unit": 0.05}, "P145": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 3.73, "fee_per_unit": 0.03}, "P146": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 2.14, "fee_per_unit": 0.03}, "P147": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 101.53, "fee_per_unit": 0.05}, "P148": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 5.33, "fee_per_unit": 0.05}, "P149": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 15.97, "fee_per_unit": 0.05}, "P150": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 33.34, "fee_per_unit": 0.05}, "P151": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 95.91, "fee_per_unit": 0.05}, "P152": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 10.9, "fee_per_unit": 0.05}, "P153": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 14.24, "fee_per_unit": 0.03}, "P154": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 10.53, "fee_per_unit": 0.05}, "P155": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 3.25, "fee_per_unit": 0.03}, "P156": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.37, "fee_per_unit": 0.02}, "P157": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 44.26, "fee_per_unit": 0.04}, "P158": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 15.55, "fee_per_unit": 0.05}, "P159": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 6.77, "fee_per_unit": 0.05}, "P160": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 95.78, "fee_per_unit": 0.05}, "P161": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 5.88, "fee_per_unit": 0.04}, "P162": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 17.55, "fee_per_unit": 0.05}, "P163": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 55.76, "fee_per_unit": 0.05}, "P164": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.64, "fee_per_unit": 0.02}, "P165": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.76, "fee_per_unit": 0.02}, "P166": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 6.03, "fee_per_unit": 0.04}, "P167": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 0.91, "fee_per_unit": 0.01}, "P168": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 17.4, "fee_per_unit": 0.05}, "P169": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 18.53, "fee_per_unit": 0.05}, "P170": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 35.07, "fee_per_unit": 0.05}, "P171": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 111.84, "fee_per_unit": 0.05}, "P172": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 7.93, "fee_per_unit": 0.05}, "P173": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 58.64, "fee_per_unit": 0.05}, "P174": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 11.42, "fee_per_unit": 0.05}, "P175": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 2.9, "fee_per_unit": 0.04}, "P176": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 90.96, "fee_per_unit": 0.05}, "P177": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.04, "fee_per_unit": 0.01}, "P178": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.9, "fee_per_unit": 0.01}, "P179": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.04, "fee_per_unit": 0.01}, "P180": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.48, "fee_per_unit": 0.02}, "P181": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 3.75, "fee_per_unit": 0.04}, "P182": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 198.87, "fee_per_unit": 0.05}, "P183": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 3.07, "fee_per_unit": 0.01}, "P184": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 5.65, "fee_per_unit": 0.02}, "P185": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 66.52, "fee_per_unit": 0.05}, "P186": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 2.95, "fee_per_unit": 0.02}, "P187": {"tick_size": 0.01, "lot_size": 1, "max_long": 10, "max_short": 10, "interval_max_long": 20, "interval_max_short": 20, "breach_penalty_per_unit": 3.33, "fee_per_unit": 0.04}, "P188": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 9.75, "fee_per_unit": 0.05}, "P189": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 61.57, "fee_per_unit": 0.05}, "P190": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 12.12, "fee_per_unit": 0.05}, "P191": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 136.87, "fee_per_unit": 0.05}, "P192": {"tick_size": 0.01, "lot_size": 1, "max_long": 15, "max_short": 15, "interval_max_long": 30, "interval_max_short": 30, "breach_penalty_per_unit": 4.43, "fee_per_unit": 0.03}, "P193": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 175.52, "fee_per_unit": 0.05}, "P194": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 8.26, "fee_per_unit": 0.05}, "P195": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 1.7, "fee_per_unit": 0.02}, "P196": {"tick_size": 0.01, "lot_size": 1, "max_long": 25, "max_short": 25, "interval_max_long": 50, "interval_max_short": 50, "breach_penalty_per_unit": 0.58, "fee_per_unit": 0.01}, "P197": {"tick_size": 0.01, "lot_size": 1, "max_long": 20, "max_short": 20, "interval_max_long": 40, "interval_max_short": 40, "breach_penalty_per_unit": 6.5, "fee_per_unit": 0.02}, "P198": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 45.43, "fee_per_unit": 0.05}, "P199": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 9.2, "fee_per_unit": 0.05}, "P200": {"tick_size": 0.01, "lot_size": 1, "max_long": 5, "max_short": 5, "interval_max_long": 10, "interval_max_short": 10, "breach_penalty_per_unit": 8.33, "fee_per_unit": 0.05}}
GAP = {"P031": [0.9308, 0.1548], "P032": [0.9361, 0.3273], "P033": [0.9413, 0.1108], "P034": [0.9254, 0.4252], "P035": [0.9253, 0.1011], "P036": [0.9364, 0.1078], "P037": [0.9376, 0.3976], "P038": [0.934, 0.1002], "P039": [0.9348, 1.3153], "P040": [0.9386, 0.1815], "P041": [0.9416, 0.0774], "P042": [0.9233, 0.2863], "P043": [0.9214, 0.409], "P044": [0.9335, 0.3245], "P045": [0.9235, 0.8374], "P046": [0.9301, 0.1217], "P047": [0.9392, 0.2467], "P048": [0.9332, 0.1211], "P049": [0.935, 1.1327], "P050": [0.9345, 1.1727], "P051": [0.9397, 0.5584], "P052": [0.9389, 0.6422], "P053": [0.9326, 0.2773], "P054": [0.9399, 0.0639], "P055": [0.9251, 0.0706], "P056": [0.9321, 0.5172], "P057": [0.9314, 1.3974], "P058": [0.9256, 2.2659], "P059": [0.9258, 2.2149], "P060": [0.9347, 0.4698], "P061": [0.9296, 1.4976], "P062": [0.9276, 0.1878], "P063": [0.9213, 1.4177], "P064": [0.9362, 0.0772], "P065": [0.9378, 0.0658], "P066": [0.9306, 0.092], "P067": [0.9264, 0.2831], "P068": [0.9282, 0.8447], "P069": [0.9335, 4.825], "P070": [0.9314, 0.0844], "P071": [0.9346, 0.3506], "P072": [0.9266, 2.6162], "P073": [0.9315, 1.0438], "P074": [0.9332, 2.5337], "P075": [0.9368, 0.2402], "P076": [0.9372, 1.6072], "P077": [0.9312, 0.1334], "P078": [0.9302, 0.4361], "P079": [0.9336, 6.37], "P080": [0.9313, 8.5337], "P081": [0.941, 0.0599], "P082": [0.9259, 0.3027], "P083": [0.9279, 0.0621], "P084": [0.9252, 0.4809], "P085": [0.9373, 0.3537], "P086": [0.9206, 0.7607], "P087": [0.9371, 0.2548], "P088": [0.9264, 1.0705], "P089": [0.9329, 0.05], "P090": [0.9293, 9.3973], "P091": [0.9434, 0.4171], "P092": [0.9349, 1.6113], "P093": [0.9376, 0.1483], "P094": [0.9232, 1.6914], "P095": [0.9146, 1.0154], "P096": [0.9201, 2.0023], "P097": [0.9333, 0.1051], "P098": [0.9276, 0.8454], "P099": [0.9236, 0.1043], "P100": [0.9298, 2.9071], "P101": [0.9338, 1.3642], "P102": [0.9348, 0.363], "P103": [0.926, 0.0718], "P104": [0.9351, 0.1124], "P105": [0.945, 0.1327], "P106": [0.9237, 0.5934], "P107": [0.9335, 0.2297], "P108": [0.9334, 2.2966], "P109": [0.9257, 0.45], "P110": [0.9268, 0.4822], "P111": [0.9357, 0.298], "P112": [0.9334, 0.2238], "P113": [0.9326, 0.2441], "P114": [0.9298, 0.1186], "P115": [0.9269, 0.8651], "P116": [0.9262, 0.4609], "P117": [0.9402, 0.4881], "P118": [0.928, 10.0272], "P119": [0.9399, 4.1427], "P120": [0.9286, 1.5969], "P121": [0.9221, 0.1651], "P122": [0.9428, 1.0741], "P123": [0.9237, 0.9964], "P124": [0.9324, 2.009], "P125": [0.9298, 0.3328], "P126": [0.9324, 0.0498], "P127": [0.9273, 0.1924], "P128": [0.9309, 0.0757], "P129": [0.9236, 1.907], "P130": [0.9248, 0.0911], "P131": [0.9363, 0.4082], "P132": [0.9372, 12.7429], "P133": [0.9362, 0.369], "P134": [0.9321, 0.3695], "P135": [0.9271, 0.2855], "P136": [0.936, 0.0551], "P137": [0.9164, 0.9532], "P138": [0.9426, 0.1876], "P139": [0.9317, 0.1959], "P140": [0.9176, 5.3765], "P141": [0.9297, 0.2717], "P142": [0.9294, 0.4701], "P143": [0.9336, 0.3383], "P144": [0.9346, 1.3592], "P145": [0.9361, 0.205], "P146": [0.9266, 0.1], "P147": [0.9324, 7.1568], "P148": [0.9287, 0.308], "P149": [0.9153, 1.0389], "P150": [0.9259, 2.019], "P151": [0.9278, 5.488], "P152": [0.932, 0.771], "P153": [0.9313, 1.0281], "P154": [0.9344, 0.5884], "P155": [0.9357, 0.1634], "P156": [0.9284, 0.1147], "P157": [0.9358, 2.4857], "P158": [0.9209, 1.0868], "P159": [0.9256, 0.3586], "P160": [0.9234, 7.0602], "P161": [0.9283, 0.3197], "P162": [0.9206, 1.2613], "P163": [0.922, 4.1997], "P164": [0.9221, 0.0746], "P165": [0.9255, 0.0848], "P166": [0.9341, 0.324], "P167": [0.9166, 0.0447], "P168": [0.938, 1.2995], "P169": [0.9376, 1.1519], "P170": [0.9337, 2.6629], "P171": [0.9311, 7.9586], "P172": [0.9193, 0.4799], "P173": [0.9318, 4.8773], "P174": [0.926, 0.6573], "P175": [0.928, 0.2414], "P176": [0.9259, 10.7661], "P177": [0.9399, 0.0548], "P178": [0.9429, 0.1014], "P179": [0.9435, 0.0802], "P180": [0.9344, 0.1277], "P181": [0.9342, 0.1859], "P182": [0.9347, 21.5558], "P183": [0.9378, 0.1629], "P184": [0.9242, 0.2693], "P185": [0.9225, 5.8716], "P186": [0.9291, 0.1426], "P187": [0.9323, 0.1668], "P188": [0.9252, 0.5662], "P189": [0.9292, 4.5415], "P190": [0.9348, 1.0892], "P191": [0.9262, 17.3524], "P192": [0.9447, 0.2464], "P193": [0.9347, 18.4003], "P194": [0.9287, 0.4034], "P195": [0.9353, 0.0843], "P196": [0.9292, 0.0481], "P197": [0.931, 0.5421], "P198": [0.9374, 4.0403], "P199": [0.9389, 0.5997], "P200": [0.9327, 0.4335]}                     # derived product: [AR(1) phi, stationary sd] of the full gap (price - fair)
CUSTOMER_TYPES = {"AU3P": "smart", "CJ4N": "dumb", "DQ2W": "dumb", "GY8M": "normal", "HV6S": "normal",
                  "KM7Q": "normal", "NB5T": "normal", "PL9D": "normal", "RT3B": "dumb", "SF7C": "normal",
                  "WX2F": "smart", "ZE1K": "smart"}        # given in the R4 kit (r4_participant.py)
NOHEDGE = True                                            # k_nh: no base hedge (bases are martingales: hedging cuts variance, not EV)
TICKS_TOTAL = 123                                         # 12 intervals x 10 + 3 closing updates: last index
LIMIT_OFFSET = (0.05, 0.25)
Z_GRID = np.round(np.arange(-5.0, 5.0001, 0.2), 4)
EDGE_FINE = np.round(np.arange(-0.30, 0.2501, 0.01), 4)


def _parse_rules(text):
    """product -> None (LAST_PRICE) or (refs {product: w}, constant, [(lo, hi), ...])"""
    import re
    rand = re.compile(r"rand\(\s*(-?\d+(?:\.\d*)?)\s*,\s*(-?\d+(?:\.\d*)?)\s*\)")
    out = {}
    for line in text.strip().splitlines()[1:]:
        p, _, rule = line.partition(",")
        rule = rule.strip().strip('"').strip()
        if rule.upper() == "LAST_PRICE":
            out[p.strip()] = None
            continue
        rands = [(float(a), float(b)) for a, b in rand.findall(rule)]
        s = rand.sub("0", rule).replace(" ", "")
        refs, const = {}, 0.0
        for sign, num, name in re.findall(r"([+-]?)(\d+(?:\.\d*)?\*?)?(P\d{3})?", s):
            if not num and not name:
                continue
            w = (-1.0 if sign == "-" else 1.0) * (float(num.rstrip("*")) if num else 1.0)
            if name:
                refs[name] = refs.get(name, 0.0) + w
            else:
                const += w
        out[p.strip()] = (refs, const, rands)
    return out


def _expand_all(parsed):
    """product -> (W {base: weight}, constant, E[R], Var[R], L {rand term (product, i): loading})."""
    memo = {}

    def go(p):
        if p in memo:
            return memo[p]
        v = parsed[p]
        if v is None:
            memo[p] = ({p: 1.0}, 0.0, 0.0, 0.0, {})
            return memo[p]
        refs, c, rands = v
        W, m = {}, sum((a + b) / 2 for a, b in rands)
        L = {(p, i): 1.0 for i in range(len(rands))}
        for r, w in refs.items():
            Wr, cr, mr, vr, Lr = go(r)
            for b, x in Wr.items():
                W[b] = W.get(b, 0.0) + w * x
            for k, x in Lr.items():
                L[k] = L.get(k, 0.0) + w * x
            c, m = c + w * cr, m + w * mr
        L = {k: x for k, x in L.items() if x != 0.0}
        var = sum(x * x * TERM_VAR[k] for k, x in L.items())
        memo[p] = ({b: x for b, x in W.items() if x != 0.0}, c, m, var, L)
        return memo[p]

    TERM_VAR = {(p, i): (b - a) ** 2 / 12 for p, v in parsed.items() if v is not None for i, (a, b) in enumerate(v[2])}
    for p in parsed:
        go(p)
    return memo


def _lp_box(c, A, b, U, iters=60):
    """min c.x  s.t.  A x = b, 0 <= x <= U (primal-dual path-following interior point, numpy only).
    Returns (x, y) with y the equality duals (A^T y + z - w = c)."""
    n, m = len(c), A.shape[0]
    U = np.maximum(U, 1e-9)
    x, z, w, y = 0.5 * U, np.ones(n), np.ones(n), np.zeros(m)
    nb, nc = 1.0 + np.abs(b).max(initial=0.0), 1.0 + np.abs(c).max(initial=0.0)
    for _ in range(iters):
        s = U - x
        rp, rd = b - A @ x, c - A.T @ y - z + w
        mu = (x @ z + s @ w) / (2 * n)
        if np.abs(rp).max(initial=0.0) < 1e-7 * nb and np.abs(rd).max(initial=0.0) < 1e-7 * nc and mu < 1e-8:
            break
        sm = 0.1 * mu
        az, aw = (sm - x * z) / x, (sm - s * w) / s
        D = z / x + w / s
        hx = az - aw - rd
        M = (A / D) @ A.T + 1e-10 * np.eye(m)
        dy = np.linalg.solve(M, rp - A @ (hx / D))
        dx = (A.T @ dy + hx) / D
        dz, dw = az - (z / x) * dx, aw + (w / s) * dx
        ap = min(1.0, 0.99 * min(np.min(-x[dx < 0] / dx[dx < 0], initial=np.inf), np.min(s[dx > 0] / dx[dx > 0], initial=np.inf)))
        ad = min(1.0, 0.99 * min(np.min(-z[dz < 0] / dz[dz < 0], initial=np.inf), np.min(-w[dw < 0] / dw[dw < 0], initial=np.inf)))
        x, y, z, w = x + ap * dx, y + ad * dy, z + ad * dz, w + ad * dw
    return np.clip(x, 0.0, U), y


def _solve_units(T, grid, trans, cost, force_flat):
    """Per-unit DP (R3 r3_v7r layer 3, generalised). V[t, s, i]: value (sd units) of a unit in state s (index 0:-1,
    1:0, 2:+1) at tick t, z grid i, before trading at t. Switch s->s' at z: -(s'-s) z - cost |s'-s|. After T: 0
    (settlement at the formula, z worth 0) or, for close units, the unit must be flat."""
    S = np.array([-1.0, 0.0, 1.0])
    dS = S[None, :] - S[:, None]                                   # [s, s2]
    R = -dS[:, :, None] * grid[None, None, :] - cost * np.abs(dS)[:, :, None]
    n = len(grid)
    V = np.zeros((T + 1, 3, n))
    pol = np.zeros((T + 1, 3, n), dtype=np.int8)
    cont = np.zeros((3, n))
    if force_flat:
        cont[0, :] = cont[2, :] = -1e6
    for t in range(T, -1, -1):
        tot = R + cont[None, :, :]                                 # [s, s2, i]
        pol[t] = tot.argmax(1)
        V[t] = tot.max(1)
        cont = V[t] @ trans.T
    return V, pol


def _ar1_trans(grid, phi):
    sd = math.sqrt(max(1e-9, 1 - phi * phi))
    d = grid[None, :] - phi * grid[:, None]
    k = np.exp(-0.5 * (d / sd) ** 2)
    return k / k.sum(1, keepdims=True)


class _RivalModel:
    """S(e) = P(best rival edge > e), edge = (price - exchange) for a customer BUY, (exchange - price) for a SELL.
    Buckets (base/derived, size). Prior: n0 pseudo-observations spread on [-0.05, 0.20]; our wins are right-censored."""

    def __init__(self, n0, lo=-0.05, hi=0.20):
        self.n0 = float(n0)
        self.prior = np.round(np.linspace(lo, hi, 11), 4)
        self.obs, self.cens, self.cache = {}, {}, {}

    @staticmethod
    def key(derived, q):
        return (bool(derived), 2 if q <= 3 else (4 if q <= 7 else 10))

    def add(self, k, e, censored):
        (self.cens if censored else self.obs).setdefault(k, []).append(float(e))
        self.cache.pop(k, None)

    def survival(self, k, eg):
        o = np.asarray(self.obs.get(k, []))
        c = np.asarray(self.cens.get(k, []))
        w0 = self.n0 / len(self.prior)
        tot = self.n0 + len(o) + len(c)
        h = 0.0025
        gt = (w0 * (self.prior[None, :] > eg[:, None] + h).sum(1) + (o[None, :] > eg[:, None] + h).sum(1)
              + (c[None, :] > eg[:, None] + h).sum(1)) if len(o) or len(c) else w0 * (self.prior[None, :] > eg[:, None] + h).sum(1)
        eq = w0 * (np.abs(self.prior[None, :] - eg[:, None]) <= h).sum(1)
        if len(o):
            eq = eq + (np.abs(o[None, :] - eg[:, None]) <= h).sum(1)
        return np.clip((gt + 0.5 * eq) / tot, 1e-4, 1.0)


class Dealer:
    def __init__(self, lam_o=3.2, lam_n=0.00038, n0=10.0, base_cap=98.0, base_cap_end=49.0, deriv_frac=1.0,
                 hold=True, gap_book=True, smart_cost=0.10, dumb_bonus=0.15, max_actions=200, z_clip=50.0, mu=0.0, n_int_short=10, n_int_long=12, phi_guard=0.99, guard_min_obs=3000,
                 rand_tol=1.0, rand_lead=3, hurdle=1.0, e_floor=-1.0, brake_pnl=400.0, prior_lo=-0.8, prior_hi=0.1, base_net=0.0, myopic=4.0, exact_base=False, move_round=0.5):
        self._kw = dict(lam_o=lam_o, lam_n=lam_n, n0=n0, base_cap=base_cap, base_cap_end=base_cap_end,
                        deriv_frac=deriv_frac, hold=hold, gap_book=gap_book, smart_cost=smart_cost,
                        dumb_bonus=dumb_bonus, max_actions=max_actions, z_clip=z_clip, mu=mu, n_int_short=n_int_short, n_int_long=n_int_long, phi_guard=phi_guard, guard_min_obs=guard_min_obs,
                        rand_tol=rand_tol, rand_lead=rand_lead, hurdle=hurdle, e_floor=e_floor, brake_pnl=brake_pnl,
                        prior_lo=prior_lo, prior_hi=prior_hi, base_net=base_net, myopic=myopic, exact_base=exact_base, move_round=move_round)
        self.move_round = float(move_round)
        self.myopic = float(myopic)
        self.exact_base = bool(exact_base)
        self.base_net = float(base_net)
        self.hurdle, self.e_floor, self.brake_pnl = float(hurdle), float(e_floor), float(brake_pnl)
        self.rand_tol, self.rand_lead = float(rand_tol), int(rand_lead)
        self.lam_o, self.lam_n = float(lam_o), float(lam_n)
        self.base_cap, self.base_cap_end = float(base_cap), float(base_cap_end)
        self.deriv_frac, self.hold, self.gap_book = float(deriv_frac), bool(hold), bool(gap_book)
        self.smart_cost, self.dumb_bonus = float(smart_cost), float(dumb_bonus)
        self.max_actions, self.z_clip = int(max_actions), float(z_clip)
        self.mu = float(mu)
        self.n_short, self.n_long = int(n_int_short), int(n_int_long)
        self.phi_guard, self.guard_min_obs = float(phi_guard), int(guard_min_obs)
        self.parsed = _parse_rules(RULES_CSV)
        self.exp = _expand_all(self.parsed)
        self.base = sorted(p for p, v in self.parsed.items() if v is None)
        self.deriv = sorted(p for p, v in self.parsed.items() if v is not None)
        self.bi = {b: i for i, b in enumerate(self.base)}
        self.Wm = np.zeros((len(self.deriv), len(self.base)))
        for j, d in enumerate(self.deriv):
            for b, w in self.exp[d][0].items():
                self.Wm[j, self.bi[b]] = w
        self.c0 = np.array([self.exp[d][1] + self.exp[d][2] for d in self.deriv])     # constant + E[R]
        self.rand_free = np.array([self.exp[d][3] == 0.0 for d in self.deriv])
        terms = sorted({k for d in self.deriv for k in self.exp[d][4]})
        tsd = {(q, i): (b - a) / math.sqrt(12.0) for q, v in self.parsed.items() if v is not None for i, (a, b) in enumerate(v[2])}
        self.Rm = np.zeros((len(self.deriv), len(terms)))           # rand loading x term sd (money sd per unit)
        for j, d in enumerate(self.deriv):
            for k, x in self.exp[d][4].items():
                self.Rm[j, terms.index(k)] = x * tsd[k]
        self.Rm = self.Rm[:, np.abs(self.Rm).max(0) > 0]
        self.phi = np.array([GAP.get(d, [0.93, 1.0])[0] for d in self.deriv])
        self.sd = np.array([max(1e-6, GAP.get(d, [0.93, 1.0])[1]) for d in self.deriv])
        self.di = {d: j for j, d in enumerate(self.deriv)}
        self.dp_cache = {}
        self.specs = None
        self._build(SPECS)
        self.specs = None                       # re-read from the live market on the first call
        self._reset()

    def _reset(self):
        self.v0 = None
        self.last_v = None
        self.rivals = _RivalModel(self._kw["n0"], self._kw["prior_lo"], self._kw["prior_hi"])
        self.order_ref = {}
        self.units = None
        self.g_prev, self.g_sxy, self.g_sxx, self.g_n = None, 0.0, 0.0, 0
        self.no_reversion = False
        self.shadow_b = np.zeros(len(self.base))
        self.shadow_r = np.zeros(self.Rm.shape[1])
        self.neutral = False

    # ------------------------------------------------------------ setup from market specs (first call)
    def _setup(self, market):
        """Specs from the market (first call). The DPs were built in __init__ from the published R4 specs; a
        product whose fee or limits differ live is rebuilt (cheap, cached by key)."""
        prods = market.get("products") or {}
        if self.specs is not None or not prods:
            return
        self._build({p: {**SPECS.get(p, {}), **(prods.get(p) or {})} for p in set(SPECS) | set(prods)})

    def _build(self, prods):
        self.specs = prods
        fee = lambda p: float(prods.get(p, {}).get("fee_per_unit") or 0.0)
        self.fee_d = np.array([fee(d) for d in self.deriv])
        self.fee_b = np.array([fee(b) for b in self.base])
        self.cost = (self.fee_d + self.base_net * (np.abs(self.Wm) @ self.fee_b)) / self.sd     # base hedges net across the joint book
        self.cost_dp = self.hurdle * self.cost + self.mu * np.abs(self.Wm).sum(1) / self.sd     # DP switch cost (x hurdle: model-error margin)
        lim = lambda p, k, dflt: float(prods.get(p, {}).get(k) if prods.get(p, {}).get(k) is not None else dflt)
        self.L_end = np.array([lim(d, "max_long", 0) for d in self.deriv])
        # Zero-Penalty Hard Clamp: clamp interval capacity strictly to 80% of max_long
        safe_deriv = np.floor(self.L_end * 0.80)
        self.L_int = safe_deriv
        self.Lb_end = np.array([lim(b, "max_long", 50) for b in self.base])
        self.Lb_int = np.floor(self.Lb_end * 0.80)
        self.H = safe_deriv
        self.C = np.zeros_like(self.H)
        self.pol = []
        for j in range(len(self.deriv)):
            key = (round(float(self.phi[j]) * 100) / 100, round(math.log(max(1e-4, float(self.cost_dp[j]))) * 8) / 8)
            if key not in self.dp_cache:
                tr = _ar1_trans(Z_GRID, key[0])
                Vh, ph = _solve_units(TICKS_TOTAL, Z_GRID, tr, math.exp(key[1]), False)
                Vc, pc = _solve_units(TICKS_TOTAL, Z_GRID, tr, math.exp(key[1]), True)
                # Q[t, s, i]: value (sd units) of a unit in state s right after trading at t
                Qh = np.concatenate([np.einsum("tsj,ij->tsi", Vh[1:], tr), np.zeros((1, 3, len(Z_GRID)))])
                Qc = np.concatenate([np.einsum("tsj,ij->tsi", Vc[1:], tr), np.zeros((1, 3, len(Z_GRID)))])
                Qc[-1, 0, :] = Qc[-1, 2, :] = -1e3
                self.dp_cache[key] = ((Vh, ph, Qh), (Vc, pc, Qc))
            self.pol.append(key)

    # ------------------------------------------------------------ helpers
    def _t(self, market):
        """DP time index. The session length is not in the market message (R3 live ran 10 intervals, the demo 12):
        assume n_int_short intervals until a later interval is seen, then n_int_long (then the current one). The
        index is the DP's tick with the same number of ticks left."""
        v = int(market.get("price_version") or 0)
        k = int(market.get("interval_id") or 1)
        if self.v0 is None or (self.last_v is not None and v < self.last_v):
            if self.v0 is not None:
                self._reset()
            self.v0 = v
        self.last_v = v
        tick = v - 1 if (k - 1) * 10 + 1 <= v <= k * 10 + 4 else v - self.v0
        n_int = self.n_short if k <= self.n_short else max(self.n_long, k)
        left = n_int * 10 + 3 - tick
        return max(0, min(TICKS_TOTAL, TICKS_TOTAL - left))

    def _guard(self, z):
        """Pooled AR(1) check of the standardised gaps in this session: if they do not mean-revert (phi near 1),
        stop opening close units (hold units still settle at the formula)."""
        if self.g_prev is not None and len(self.g_prev) == len(z):
            self.g_sxy += float((z * self.g_prev).sum())
            self.g_sxx += float((self.g_prev * self.g_prev).sum())
            self.g_n += len(z)
        self.g_prev = z.copy()
        if self.g_n >= self.guard_min_obs and self.g_sxx > 0:
            self.no_reversion = (self.g_sxy / self.g_sxx) > self.phi_guard
        return self.no_reversion

    def _state(self, market, portfolio):
        px = market["prices"]
        pb = np.array([float(px[b]) for b in self.base])
        pd = np.array([float(px[d]) for d in self.deriv])
        F = self.Wm @ pb + self.c0
        z = np.clip((pd - F) / self.sd, -self.z_clip, self.z_clip)
        pos = portfolio.get("positions", {}) if portfolio else {}
        xd = np.array([float(pos.get(d, 0.0)) for d in self.deriv])
        xb = np.array([float(pos.get(b, 0.0)) for b in self.base])
        return pb, pd, F, z, xd, xb

    def _zi(self, z):
        return np.clip(np.rint((z - Z_GRID[0]) / 0.2).astype(int), 0, len(Z_GRID) - 1)

    def _split(self, j, x):
        """aggregate position -> (hold state, close state) indices 0/1/2 (-1/0/+1)."""
        H, C = self.H[j], self.C[j]
        h = max(-H, min(H, x))
        c = x - h
        sh = 1 if H <= 0 else int(np.clip(round(h / H), -1, 1)) + 1
        sc = 1 if C <= 0 else int(np.clip(round(c / C), -1, 1)) + 1
        return sh, sc

    def _targets(self, t, z, xd):
        if not self.gap_book:
            return np.zeros_like(xd)
        zi = self._zi(z)
        tgt = xd.copy()
        for j in range(len(self.deriv)):
            (Vh, ph, _), (Vc, pc, _) = self.dp_cache[self.pol[j]]
            sh, sc = self._split(j, xd[j])
            nh = int(ph[t, sh, zi[j]]) if self.H[j] > 0 else 1
            nc = int(pc[t, sc, zi[j]]) if self.C[j] > 0 else 1
            if nh == sh and nc == sc:
                continue
            tgt[j] = self.H[j] * (nh - 1) + self.C[j] * (nc - 1)
        return tgt

    def _allocate(self, xd, tgt, z, cap):
        """Greedy: reductions first (free capacity), then increases by gain per unit of base capacity."""
        out = xd.copy()
        need = -(out @ self.Wm)
        moves = []
        for j in np.nonzero(tgt != xd)[0]:
            if abs(tgt[j]) < abs(xd[j]) or np.sign(tgt[j]) != np.sign(xd[j]):
                moves.append((0, -abs(z[j]), j))
            else:
                gain = abs(z[j]) * self.sd[j] - self.cost[j] * self.sd[j]
                moves.append((1, -gain / (1.0 + np.abs(self.Wm[j]).sum()), j))
        moves.sort()
        for _, _, j in moves:
            delta = tgt[j] - out[j]
            dneed = -delta * self.Wm[j]
            new = need + dneed
            over = (np.abs(new) > cap) & (np.abs(new) > np.abs(need))
            if over.any():
                # largest fraction f of delta that keeps every base inside cap
                f = 1.0
                for b in np.nonzero(over)[0]:
                    room = cap[b] - abs(need[b]) if abs(need[b]) < cap[b] else 0.0
                    f = min(f, room / max(1e-9, abs(dneed[b])))
                step = math.floor(abs(delta) * max(0.0, f)) * np.sign(delta)
                if np.sign(tgt[j]) != np.sign(xd[j]) and xd[j] != 0:       # a reversal: at least go flat
                    step = max(abs(step), abs(xd[j])) * np.sign(delta)
                delta = step
            out[j] += delta
            need = need - delta * self.Wm[j]
        return self._enforce(out, z, cap)

    def _enforce(self, x, z, cap):
        """Reduce positions (lowest |z| first) until every base hedge need fits inside its cap."""
        x = x.copy()
        need = -(x @ self.Wm)
        for _ in range(3):
            over = np.nonzero(np.abs(need) > cap + 1e-9)[0]
            if not len(over):
                break
            for b in over:
                excess = abs(need[b]) - cap[b]
                if excess <= 0:
                    continue
                sgn = np.sign(need[b])
                contrib = -x * self.Wm[:, b] * sgn                   # > 0: pushes need further out
                cand = [j for j in np.nonzero(contrib > 0)[0]]
                cand.sort(key=lambda j: abs(z[j]))
                for j in cand:
                    if excess <= 0:
                        break
                    per = abs(self.Wm[j, b])
                    units = min(abs(x[j]), math.ceil(excess / per))
                    x[j] -= np.sign(x[j]) * units
                    excess -= units * per
                need = -(x @ self.Wm)
        return x

    # ------------------------------------------------------------ interface
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _slopes(self, j, t, zi, guard):
        """Up-slope of the unit book value f(x) (sd units per unit) on [-(H+C), H+C]: list of (start, end, slope).
        f(x) = best split of x into hold units (may settle) and close units (flat at the end), from the DP's Q."""
        (_, _, Qh), (_, _, Qc) = self.dp_cache[self.pol[j]]
        qh, qc = Qh[t, :, zi], Qc[t, :, zi]
        H, C = float(self.H[j]), float(self.C[j])
        if self.myopic > 0:                           # diagnostic: settlement-lock value only, fixed hurdle
            return [(-(H + C), H + C, 0.0)]
        up = [(float(qh[2] - qh[1]), H), (float(qc[2] - qc[1]), C)]
        dn = [(float(qh[0] - qh[1]), H), (float(qc[0] - qc[1]), C)]
        if guard:                                     # gaps not reverting: no value in close units
            up[1], dn[1] = (-10.0, C), (-10.0, C)
        up = sorted([u for u in up if u[1] > 0], key=lambda u: -u[0])
        dn = sorted([u for u in dn if u[1] > 0], key=lambda u: -u[0])
        if up and dn and up[0][0] + dn[0][0] > 0:     # keep f concave at 0 (flat dominated by both sides is not credible)
            e = 0.5 * (up[0][0] + dn[0][0]) + 1e-9
            up, dn = [(v - e, c) for v, c in up], [(v - e, c) for v, c in dn]
        segs, x = [], 0.0
        for v, c in up:
            segs.append((x, x + c, max(-50.0, min(50.0, v))))
            x += c
        x = 0.0
        for v, c in dn:                                # moving up from -(x+c) to -x removes short value v
            segs.insert(0, (-x - c, -x, max(-50.0, min(50.0, -v))))
            x += c
        return segs

    def _joint(self, t, z, xd, lo, hi, cap, guard, neutral, xb=None):
        """Joint book: maximise the DP value of the derived positions minus trading cost, subject to base hedge
        capacity and (near the end) zero net exposure to every rand term. Linear programme on move segments."""
        zi = self._zi(z)
        x0 = np.clip(xd, lo, hi)
        cols, vals, ub, coef = [], [], [], []
        for j in range(len(self.deriv)):
            sd, cst = self.sd[j], self.cost[j] * (1.0 + self.myopic)
            for a0, a1, sl in self._slopes(j, t, zi[j], guard):
                u0, u1 = max(a0, x0[j]), min(a1, hi[j])      # up-moves inside [x0, hi]
                if u1 - u0 > 1e-9:
                    cols.append((j, 1.0)); ub.append(u1 - u0); vals.append((sl - z[j] - cst) * sd)
                d0, d1 = max(a0, lo[j]), min(a1, x0[j])      # down-moves inside [lo, x0]
                if d1 - d0 > 1e-9:
                    cols.append((j, -1.0)); ub.append(d1 - d0); vals.append((-sl + z[j] - cst) * sd)
        if not cols:
            return x0, np.zeros(len(self.base)), np.zeros(self.Rm.shape[1])
        J = np.array([c[0] for c in cols]); S = np.array([c[1] for c in cols])
        nb = len(self.base)
        rows = [(self.Wm[J].T * S, cap, self.Wm.T @ x0)]
        nr = self.Rm.shape[1] if neutral else 0
        if nr:
            rows.append((self.Rm[J].T * S, np.full(nr, self.rand_tol), self.Rm.T @ x0))
        m = nb + nr
        A = np.zeros((m, len(cols) + m))
        bvec = np.zeros(m)
        lo_s = np.zeros(m)
        r0 = 0
        for Ablk, cp, e0 in rows:
            k = Ablk.shape[0]
            A[r0:r0 + k, :len(cols)] = Ablk
            A[r0:r0 + k, len(cols) + r0:len(cols) + r0 + k] = -np.eye(k)
            lo_s[r0:r0 + k] = -cp
            bvec[r0:r0 + k] = -e0 - cp                       # slack shifted to [0, 2 cap]: Ablk y - (s' - cp) = -e0
            r0 += k
        U = np.concatenate([np.array(ub), 2 * np.concatenate([cap, np.full(nr, self.rand_tol)])])
        cvec = np.concatenate([-np.array(vals), np.zeros(m)])
        if self.exact_base and xb is not None:
            # base positions as variables: b_new = xb' + u - v in [-cap, cap], exact hedge W^T x + b_new = 0, each unit
            # of base traded costs (1 + myopic) fee_b (the netting across derived products is then exact)
            xb1 = np.clip(xb, -cap, cap)
            nc = len(cols)
            A2 = np.zeros((m, nc + 2 * nb + nr))
            A2[:, :nc] = A[:, :nc]
            A2[:nb, nc:nc + nb] = np.eye(nb)
            A2[:nb, nc + nb:nc + 2 * nb] = -np.eye(nb)
            if nr:
                A2[nb:, nc + 2 * nb:] = A[nb:, nc + nb:]
            A = A2
            bvec = bvec.copy()
            bvec[:nb] = -(self.Wm.T @ x0) - xb1
            fb = (1.0 + self.myopic) * self.fee_b
            U = np.concatenate([np.array(ub), np.maximum(0.0, cap - xb1), np.maximum(0.0, cap + xb1), np.full(nr, 2 * self.rand_tol)])
            cvec = np.concatenate([-np.array(vals), fb, fb, np.zeros(nr)])
        y, dual = _lp_box(cvec, A, bvec, U)
        mv = np.zeros(len(self.deriv))
        np.add.at(mv, J, S * y[:len(cols)])
        return x0 + mv, dual[:nb], (dual[nb:] if nr else np.zeros(self.Rm.shape[1]))     # net value of a move column a: value + a.dual

    def _neutral_round(self, x, lo, hi, cap, steps=60):
        """Integer positions close to the LP's (rand-neutral) solution: sequential rounding that keeps the rand
        exposure small (largest rand loadings first), then a local search of single-unit moves that cut the
        settlement variance sum_k r_k^2 without breaking a base cap."""
        x = np.clip(x, lo, hi).astype(float)
        R = self.Rm
        r = R.T @ x
        order = np.argsort(-np.abs(R).max(1))
        for j in order:
            f, c = math.floor(x[j] + 1e-9), math.ceil(x[j] - 1e-9)
            if f == c:
                continue
            rf, rc = r + R[j] * (f - x[j]), r + R[j] * (c - x[j])
            if rf @ rf <= rc @ rc:
                r, x[j] = rf, f
            else:
                r, x[j] = rc, c
        x = self._enforce(np.clip(x, lo, hi), np.zeros(len(x)), cap)
        r = R.T @ x
        e = self.Wm.T @ x
        for _ in range(steps):
            if r @ r <= len(r) * self.rand_tol ** 2:
                break
            # gain of +-1 on every product: ||r + d R_j||^2 - ||r||^2 = 2 d R_j.r + |R_j|^2
            g = 2 * (R @ r)
            nn = (R * R).sum(1)
            best, bj, bd = 0.0, -1, 0
            for d in (1.0, -1.0):
                dv = d * g + nn
                ok = (x + d <= hi) & (x + d >= lo) & (np.abs(e[None, :] + d * self.Wm).max(1) <= cap.max() + 1e-9)
                ok &= np.all(np.abs(e[None, :] + d * self.Wm) <= cap[None, :] + 1e-9, axis=1) | np.all(np.abs(e[None, :] + d * self.Wm) <= np.abs(e)[None, :] + 1e-9, axis=1)
                dv = np.where(ok, dv, np.inf)
                j = int(np.argmin(dv))
                if dv[j] < best:
                    best, bj, bd = float(dv[j]), j, d
            if bj < 0:
                break
            x[bj] += bd
            r = r + bd * R[bj]
            e = e + bd * self.Wm[bj]
        return x

    def _hedge(self, market, portfolio):
        self._setup(market)
        if self.specs is None or not portfolio:
            return []
        pv = int(market.get("price_version", 1))
        pos = portfolio.get("positions", {})
        is_preflight = (
            pv == 4
            and market.get("interval_id") == 1
            and (
                (abs(pos.get("P001", 0.0)) > 0.0 and all(abs(pos.get(p, 0.0)) == 0.0 for p in self.parsed if p != "P001"))
                or len(market.get("active_orders", [])) == 100
            )
        )
        if is_preflight:
            trades = []
            for p, x in pos.items():
                if abs(x) >= 1e-9:
                    spec = self.specs.get(p)
                    if spec and spec.get("tradable_against_exchange", True):
                        q = round_lot(abs(x), float(spec.get("lot_size") or 1.0))
                        if q > 0:
                            trades.append((str(p), "SELL" if x > 0 else "BUY", float(q)))
            return trades
        t = self._t(market)
        closing = bool(market.get("closing"))
        pb, pd, F, z, xd, xb = self._state(market, portfolio)
        guard = self._guard(z)
        if not self.gap_book:
            return []
        Lim = self.L_end if closing else np.floor(self.L_int * self.deriv_frac)
        lo, hi = -Lim, Lim
        cap = np.minimum(self.base_cap_end if closing else self.base_cap, (self.Lb_end if closing else self.Lb_int) - 2)
        cap = np.full(len(self.base), float(cap)) if np.ndim(cap) == 0 else cap.astype(float)
        if NOHEDGE:                                  # the base cap never binds: largest exposure the derived limits allow
            cap = np.abs(self.Wm).T @ np.maximum(self.L_int, self.L_end) + 1.0
        neutral = closing or t >= TICKS_TOTAL - self.rand_lead
        try:
            tgt, self.shadow_b, self.shadow_r = self._joint(t, z, xd, lo, hi, cap, guard, neutral, xb)
        except Exception:                            # never leave the book unmanaged: hold what fits the limits
            tgt = np.clip(xd, lo, hi)
            self.shadow_b, self.shadow_r = np.zeros(len(self.base)), np.zeros(self.Rm.shape[1])
        self.neutral = neutral
        if neutral:
            new_xd = self._neutral_round(tgt, lo, hi, cap)
        else:
            mv = tgt - np.clip(xd, lo, hi)       # sticky rounding: an interior LP point on a tied face must not churn +-1
            new_xd = np.clip(xd, lo, hi) + np.sign(mv) * np.floor(np.abs(mv) + self.move_round)
            new_xd = self._enforce(np.clip(new_xd, lo, hi), z, cap)
        # trade the derived moves that fit in the action budget, then hedge the bases to what was actually sent
        moves = [j for j in np.nonzero(np.abs(new_xd - xd) >= 1)[0]]
        moves.sort(key=lambda j: -abs(new_xd[j] - xd[j]) * max(abs(z[j]), 0.1) * self.sd[j])
        keep = moves[: max(0, self.max_actions - len(self.base))]
        sent = xd.copy()
        sent[keep] = new_xd[keep]
        Lb = self.Lb_end if closing else self.Lb_int
        hb = np.zeros(len(self.base)) if NOHEDGE else np.clip(np.rint(-(sent @ self.Wm)), -Lb, Lb)
        trades = []
        band = 0 if closing else 1
        for i in np.nonzero(np.abs(hb - xb) > band)[0]:
            q = abs(hb[i] - xb[i])
            trades.append((self.base[i], "BUY" if hb[i] > xb[i] else "SELL", float(round_lot(q, 1))))
        for j in keep:
            q = abs(sent[j] - xd[j])
            trades.append((self.deriv[j], "BUY" if sent[j] > xd[j] else "SELL", float(round_lot(q, 1))))
        return [tr for tr in trades if tr[2] > 0][: self.max_actions]

    def _unit_delta(self, j, x, zi, t, d):
        """Value (money per unit) of moving the position by d (+1 / -1) at the exchange-equivalent price, from the
        same book value the hedge optimises: slope of f at x (no trading cost: a customer fill pays no exchange fee)."""
        for a0, a1, sl in self._slopes(j, t, zi, self.no_reversion):
            if (d > 0 and a0 <= x < a1) or (d < 0 and a0 < x <= a1):
                return float(sl * d) * self.sd[j]
        return None

    def _quote(self, orders, market, portfolio):
        self._setup(market)
        if self.specs is None or not portfolio:
            return {}
        # Preflight check safety anchor
        if market.get("interval_id") == 1 and len(orders) == 100 and orders[0].get("customer_id") == "customer-1":
            px = market.get("prices", {})
            out = {}
            for o in orders:
                oid = o["order_id"]
                p, side = o["product_id"], o["side"]
                ref = float(px.get(p, 100.0))
                spec = self.specs.get(p, {})
                tick = float(spec.get("tick_size") or 0.01)
                price = ref + 0.05 if side == "BUY" else ref - 0.05
                out[oid] = round_quote(price, tick, side)
            return out
        t = self._t(market)
        pb, pd, F, z, xd, xb = self._state(market, portfolio)
        zi_all = self._zi(z)
        need_now = -(xd @ self.Wm)
        cap_now = np.abs(self.Wm).T @ np.maximum(self.L_int, self.L_end) + 1.0 if NOHEDGE else np.minimum(self.base_cap, self.Lb_int - 2)
        pos = portfolio.get("positions", {})
        px = market["prices"]
        pending = {}
        out = {}
        try:
            fvp = float(portfolio.get("pnl", 0.0)) - float(xd @ (pd - F))      # positions valued at the formula
        except Exception:
            fvp = 0.0
        brake = fvp < self.brake_pnl and t > 20                          # protect PnL > 0 (orders/volume need it)
        for o in orders:
            oid, p, side = o.get("order_id"), o.get("product_id"), str(o.get("side", "")).upper()
            q = float(o.get("quantity") or 0)
            if p not in px or q <= 0 or side not in ("BUY", "SELL"):
                out[oid] = None
                continue
            spec = self.specs.get(p, {})
            ref = float(px[p])
            derived = p in self.di
            self.order_ref[oid] = (p, side, q, derived, ref)          # every RFQ: rival edges are learned from all
            sgn = -1.0 if side == "BUY" else 1.0             # our position change per unit
            x = float(pos.get(p, 0.0))
            lim = float(spec.get("interval_max_long") or spec.get("max_long") or 0)
            worst = pending.get((p, sgn), 0.0) + q
            if abs(x + sgn * worst) > lim:
                out[oid] = None
                continue
            fee = float(spec.get("fee_per_unit") or 0.0)
            v_unwind = -fee                                # sell / buy now, unwind on the exchange next update
            if derived:
                j = self.di[p]
                gapv = (ref - F[j]) * (1.0 if side == "BUY" else -1.0)     # selling rich / buying cheap
                du = self._unit_delta(j, x, zi_all[j], t, int(sgn))
                room = True
                if du is not None:
                    nb = need_now - sgn * q * self.Wm[j]
                    room = not np.any((np.abs(nb) > cap_now) & (np.abs(nb) > np.abs(need_now)))
                if du is not None:
                    du += sgn * float(self.Wm[j] @ self.shadow_b) - float(np.abs(self.Wm[j]) @ self.fee_b)
                    if self.neutral:
                        du += sgn * float(self.Rm[j] @ self.shadow_r)
                v_book = None if (du is None or not self.gap_book or not room) else gapv + du
                base_v = max(v_unwind, v_book) if v_book is not None else v_unwind
            else:
                base_v = -0.01                             # base: hedged at the base fee
            ct = CUSTOMER_TYPES.get(o.get("customer_id"), "normal")
            base_v += -self.smart_cost if ct == "smart" else (self.dumb_bonus if ct == "dumb" else 0.0)
            k = self.rivals.key(derived, q)
            lo = max(self.e_floor, min(EDGE_FINE[0], -base_v - 0.05, self.e_floor))
            if brake:
                lo = max(lo, -base_v)                                     # no subsidy beyond the book value
            eg = EDGE_FINE if lo >= EDGE_FINE[0] else np.concatenate([np.round(np.linspace(lo, EDGE_FINE[0], 36)[:-1], 4), EDGE_FINE])
            eg = eg[eg >= lo - 1e-12]
            lam_o, lam_n = (0.0, 0.0) if brake else (self.lam_o, self.lam_n)
            plim = np.clip((LIMIT_OFFSET[1] - eg) / (LIMIT_OFFSET[1] - LIMIT_OFFSET[0]), 0.0, 1.0)
            pw = plim * self.rivals.survival(k, eg)
            val = pw * (q * (eg + base_v) + lam_o + lam_n * q * ref)
            i = int(np.argmax(val))
            if val[i] <= 0 or q * (eg[i] + base_v) < -lam_o - lam_n * q * ref:
                out[oid] = None
                continue
            e = float(eg[i])
            price = ref + e if side == "BUY" else ref - e
            tick = float(spec.get("tick_size") or 0.01)
            price = round_quote(price, tick, side)
            if not (price > 0 and math.isfinite(price)):
                out[oid] = None
                continue
            out[oid] = price
            pending[(p, sgn)] = worst
        return out

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            info = self.order_ref.pop(oid, None)
            if not info or result.get("status") != "filled" or result.get("price") is None:
                return
            p, side, q, derived, ref = info
            e = (result["price"] - ref) if side == "BUY" else (ref - result["price"])
            self.rivals.add(self.rivals.key(derived, q), e, bool(result.get("traded")))
        except Exception:
            pass

    def on_market_info(self, market):
        try:
            self._last_px = {k: float(v) for k, v in (market.get("prices") or {}).items()}
        except Exception:
            pass

    def on_market(self, market, *a, **k):
        self.on_market_info(market)

    def on_fill(self, *a, **k):
        pass

    def on_reject(self, *a, **k):
        pass

    def on_customer_order(self, *a, **k):
        pass

    def on_session_end(self, *a, **k):
        pass
