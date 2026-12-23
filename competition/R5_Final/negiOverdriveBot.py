"""OVERDRIVE - capacity experiment: util 1.0 on interval and end limits, hold_end 9 (fills stay over the limit until the last tick), push kappa x1.2, low fee hurdle (c 0.15), eight-customer roster. Risk: sits on the breach cliff if the live limit rule or timing differs from the harness.

Round 5 dealer. One file, numpy only, no file reads. Engine = the r5_scaled "precision" book (every product held at +- its interval limit by
E = informed push + gap reversion, push strength s learned live) + a spending layer built from the tournament ideas:
learned price to beat per pool, budget = cap x (PnL + spent) + seed, rival-lead / share / dual pacing of the two points multipliers,
tide and surge schedules, customer-class multipliers, ticket-size filters, stop-loss. Limits: util is the share of the interval limit used
(1.0 = full; above 1 the breach penalty ~1% of price per unit per interval beats the ~0.1-0.15% push edge, so no sustained overshoot);
hold_end is how many ticks of an interval a customer fill may sit over the limit before it is cut back (penalties are checked at the boundary).
Rename to <team_code>_round5.py before submitting.
"""
from collections import deque
import math
import re
import numpy as np

SIX = {"BL2Y": 1.0, "PG1H": 1.0, "TC8R": 1.0, "MW1V": -1.0, "VN9G": -1.0, "YK3S": -1.0}
ROSTERS = {"six": SIX, "eight": dict(SIX, UD5M=0.5, XF7A=-0.4)}     # eight = + weak smart UD5M, slow dumb XF7A
# R4 live: median clearing cost per order by interval (10 at 1, ~70 in the 11-25 hump, ~20 after 50), relative to the late level
CURVE = ((1, 10), (3, 25), (5, 40), (10, 61), (15, 71), (20, 70), (25, 66), (30, 51), (40, 34), (50, 28), (75, 21), (100, 20))


def _curve(i):
    for hi, v in CURVE:
        if i <= hi:
            return v / 20.0
    return 1.0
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
        res, c, rnd = {}, cc + (lo + hi) / 2, lo != hi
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


class _Engine:
    def __init__(self, engine="precision", H=None, c=None, gap=None, kappa=0.0695e-4, phi=0.933, hold=True, hold_end=8, close="end",
                 cap=0.10, seed_budget=3000.0, o=15.0, nb=10.0, side_share=0.5, q_win=0.6, beat=1.02, lam_up=1.06, lam_down=0.97,
                 margin=0.1, quote_from=7, keep=60, a0=13.9, b0=19.7e-4, strict=False, scale=True, n0=4e-4,
                 util=1.0, util_end=1.0, roster="six", tide=None, start=1, cost_o=1e9, cost_n=0.0, kd=1.0, ks=1.0, kn=1.0,
                 n_min=0.0, n_max=1e18, ctl="rival", share_target=0.28, surge=None, stop=None, prior=1.0, n_int=100,
                 eta=0.35, lam_cap=40.0, max_trades=190):
        self._kw = {k: v for k, v in locals().items() if k != "self"}    # to restart if a new session arrives in a reused object
        self.strict, self.errors, self.close_t = strict, 0, None
        p = {"ref": (5, 4.0, 0.0), "precision": (1, 0.25, 1.0)}[engine]
        self.H, self.c, self.gap = p[0] if H is None else H, p[1] if c is None else c, p[2] if gap is None else float(gap)
        self.kappa, self.phi, self.hold, self.hold_end, self.close = kappa, phi, hold, hold_end, close
        self.cap, self.seed_budget, self.o, self.nb, self.side_share = cap, seed_budget, o, nb, side_share
        self.q_win, self.beat, self.lam_up, self.lam_down, self.margin = q_win, beat, lam_up, lam_down, margin
        self.quote_from, self.a0, self.b0 = quote_from, a0, b0
        self.util, self.util_end, self.six = util, util_end, ROSTERS[roster]
        self.tide, self.start, self.cost_o, self.cost_n = tide, start, cost_o, cost_n
        self.kd, self.ks, self.kn, self.n_min, self.n_max = kd, ks, kn, n_min, n_max
        self.ctl, self.share_target, self.surge, self.stop = ctl, share_target, surge, stop
        self.n_int, self.eta, self.lam_cap, self.max_trades = n_int, eta, lam_cap, max_trades
        self.mult, self.sp_mark, self.sh_me, self.sh_tot = 1.0, 0.0, 0, 0
        self.scale, self.n0, self.s, self.sa, self.sb = scale, n0, 1.0, 0.0, 0.0     # push strength: s = (sa + n0) / (sb + n0)
        self.PB = self.xnow = None
        self.names = None
        self.pv = self.iid = None
        self.live = []                                  # (row t0, base bp per unit of kappa) of the running pushes
        self.lam_o = self.lam_n = 1.0
        self.spent = 0.0
        self.tick_seen = None
        self.pools = [deque([prior, prior], maxlen=keep) for _ in range(36)]
        self.levels = np.ones(36) * prior
        self.dirty = False
        self.cur = self.prev = None                     # this interval's and the last interval's RFQ arrays
        self.orders_won, self.notional_won = {}, {}     # dealer -> count, notional, this session

    def _setup(self, market):
        names = list(market["prices"])
        rules = {p: parse(RULES[p]) for p in names}
        res = resolve(rules)
        self.ix = {p: i for i, p in enumerate(names)}
        bases = [p for p in names if rules[p] is None]
        bi = {b: j for j, b in enumerate(bases)}
        self.W = np.zeros((len(names), len(bases)))
        self.F = np.zeros((len(names), len(names)))     # one-level formula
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
                self.C[i] = cc + (lo + hi) / 2
        self.bcol = [self.ix[b] for b in bases]
        self.H2 = (self.W ** 2).sum(1)
        self.rnd = np.array([res[p][2] for p in names])
        P = market["products"]
        self.fee = np.array([P[p]["fee_per_unit"] for p in names])
        self.lim = np.array([P[p]["interval_max_long"] for p in names], float)
        self.lim_end = np.array([P[p]["max_long"] for p in names], float)
        self.lim_u = np.floor(self.lim * self.util + 1e-9)
        self.lim_endu = np.floor(self.lim_end * self.util_end + 1e-9)
        self.names = names

    def _fail(self):
        self.errors += 1
        if self.strict:
            raise

    def _update(self, market):
        """Prices, running pushes and this interval's RFQ arrays; once per price version."""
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
        self.px = np.array([market["prices"][p] for p in self.names])
        self.PB = self.px[self.bcol]
        self.t = t = pv - 1
        if self.scale and prev_pv == pv - 1 and self.xnow is not None:
            r = self.PB / prev_PB - 1.0
            self.sa += self.xnow @ r
            self.sb += self.xnow @ self.xnow
        i = market["interval_id"]
        if i != self.iid and not market.get("closing"):
            self.iid = i
            if self.scale:
                self.s = min(max((self.sa + self.n0) / (self.sb + self.n0), 0.0), 1.2)
            orders = market.get("active_orders") or []
            v = np.zeros(len(self.PB))
            for o in orders:
                s, j = self.six.get(o["customer_id"]), self.ix[o["product_id"]]
                if s and self.H2[j]:
                    v += s * (1.0 if o["side"] == "BUY" else -1.0) * o["quantity"] * self.px[j] * self.W[j] / self.H2[j] / self.PB
            self.live.append((t, v))
            if self.cap > 0:
                self.prev, self.cur = self.cur, {
                    "ids": [o["order_id"] for o in orders], "ix": {o["order_id"]: k for k, o in enumerate(orders)},
                    "j": np.array([self.ix[o["product_id"]] for o in orders], int),
                    "sg": np.array([1.0 if o["side"] == "BUY" else -1.0 for o in orders]),      # customer BUY = we sell
                    "q": np.array([float(o["quantity"]) for o in orders]),
                    "ref": np.zeros(len(orders)), "model": np.ones(len(orders)), "pool": np.zeros(len(orders), int),
                    "cls": np.array([np.sign(self.six.get(o["customer_id"], 0.0)) for o in orders])}
        self.live = [(t0, v) for t0, v in self.live if t - t0 < 20]
        self.xnow = sum((v for _, v in self.live), np.zeros(len(self.PB))) * self.kappa

    def _E(self, H, gap_part=None, own=False):
        rem = np.zeros(len(self.PB))
        for t0, v in self.live:
            rem += v * min(H, 20 - (self.t - t0))
        E = self.W @ (self.PB * rem) * self.kappa * self.s
        k = self.gap * (1 - self.phi ** H) if gap_part is None else gap_part
        if k:
            E = E - k * (self.px - (self.F @ self.px + self.C if own else self.W @ self.PB + self.Cres))
        return E

    def hedge(self, market, portfolio):
        try:
            self._update(market)
            pos = np.array([portfolio["positions"][p] for p in self.names])
            if market.get("closing"):
                if self.close == "flat":
                    tgt = np.zeros(len(pos))
                else:
                    if self.close_t is None:
                        self.close_t = self.t
                    E = self._E(max(3 - (self.t - self.close_t), 0), gap_part=self.gap, own=True)
                    tgt = np.where(self.rnd, 0.0, np.where(E > self.fee, self.lim_endu, np.where(E < -self.fee, -self.lim_endu, 0.0)))
            else:
                E = self._E(self.H)
                cf = self.c * self.fee
                tgt = np.where(E > cf, self.lim_u, np.where(E < -cf, -self.lim_u, pos))
                if self.hold and (self.t % 10) < self.hold_end:
                    keep = (np.abs(pos) > self.lim) & ((tgt == pos) | (np.sign(pos) == np.sign(tgt)))
                    tgt = np.where(keep, pos, tgt)
                else:
                    tgt = np.clip(tgt, -self.lim, self.lim)
            idx = np.nonzero(tgt != pos)[0]
            if len(idx) > self.max_trades:               # the exchange drops a callback with >200 actions: keep the most valuable
                over = np.abs(pos[idx]) > self.lim[idx] + 1e-9
                score = np.abs(tgt - pos)[idx] * self.px[idx]
                idx = idx[np.lexsort((-score, (~over).astype(int)))][:self.max_trades]
            return [(self.names[i], "BUY" if tgt[i] > pos[i] else "SELL", float(abs(tgt[i] - pos[i]))) for i in idx]
        except Exception:
            self._fail()
            return []

    def _steer(self, portfolio):
        """Once per interval: levels of the price to beat, the budget, and the two value multipliers."""
        if self.dirty:
            self.levels = np.array([np.quantile(p, self.q_win) for p in self.pools])
            self.dirty = False
        pnl = portfolio.get("pnl", 0.0)
        allowed = self.cap * max(pnl + self.spent, 0.0) + self.seed_budget
        self.over = self.spent >= allowed or (self.stop is not None and pnl < -self.stop)
        me_o, me_n = self.orders_won.get("me", 0), self.notional_won.get("me", 0.0)
        top_o = max((v for k, v in self.orders_won.items() if k != "me"), default=0)
        top_n = max((v for k, v in self.notional_won.items() if k != "me"), default=0.0)
        t = self.iid if isinstance(self.iid, int) else 50
        if self.ctl == "dual":                          # Lagrangian pacing: multiplier follows a spend plan weighted 1/(field cost)
            w = [1.0 / _curve(k) for k in range(t, max(self.n_int, t) + 1)]
            target = max(allowed - self.spent, 0.0) * w[0] / max(sum(w), 1e-9)
            last, self.sp_mark = self.spent - self.sp_mark, self.spent
            if t > 1:
                err = max(min((target - last) / max(target, 50.0), 1.5), -1.5)
                self.mult = min(max(self.mult * math.exp(self.eta * err), 0.25), 4.0)
            self.lam_o = self.lam_n = self.mult
            if self.over:
                self.lam_o = self.lam_n = 0.25
        else:
            if self.ctl == "share":                     # steer our share of the interval's RFQs to share_target
                tot = sum(self.orders_won.values())
                d_me, d_tot = me_o - self.sh_me, tot - self.sh_tot
                self.sh_me, self.sh_tot = me_o, tot
                low = (d_me / max(d_tot, 1)) < self.share_target
            else:
                low = me_o < (1 + self.margin) * top_o
            self.lam_o *= self.lam_up if low else self.lam_down
            lead_ok = True if self.ctl in ("share", "notional") else me_o >= top_o
            if me_n < (1 + self.margin) * top_n and lead_ok and self.spent < 0.8 * allowed:
                self.lam_n *= self.lam_up
            else:
                self.lam_n *= self.lam_down
            if self.over:
                self.lam_o *= 0.9
                self.lam_n *= 0.9
            self.lam_o, self.lam_n = min(max(self.lam_o, 0.2), self.lam_cap), min(max(self.lam_n, 0.2), self.lam_cap)

    def _tide_mult(self):
        m, i = 1.0, (self.iid if isinstance(self.iid, int) else 50)
        for a, b, f in (self.tide or ()):
            if a <= i <= b:
                m = f
                break
        if self.surge:                                  # adaptive: spend when the field's learned price is low, sit out the hump
            lo, hi, f_up, f_dn = self.surge
            lev = float(np.median(self.levels))
            m *= f_up if lev <= lo else (f_dn if lev >= hi else 1.0)
        return m

    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            self._update(market)
            tick = self.t % 10
            if self.cap <= 0 or tick < self.quote_from or self.cur is None or len(orders) != len(self.cur["ids"]):
                return out
            if self.tick_seen != self.iid:
                self.tick_seen = self.iid
                self._steer(portfolio)
            c = self.cur
            j, sg, q = c["j"], c["sg"], c["q"]
            P = self.px[j]
            n = q * P
            d = -sg                                     # our side: + = we buy
            E9, E1 = self._E(9, gap_part=self.gap * (1 - self.phi ** 9))[j], self._E(1)[j]
            on = d * E9 > 0
            V = q * (np.where(on, d * E9, d * E1) - self.fee[j])
            side = self.side_share * np.maximum(V, 0.0) + np.minimum(V, 0.0)
            model = self.a0 + self.b0 * n
            pool = np.digitize(q, [3, 5]) * 12 + np.digitize(P, [300, 1000, 3000, 10000, 30000]) * 2 + on
            cls = c["cls"]
            km = np.where(cls < 0, self.kd, np.where(cls > 0, self.ks, self.kn))
            worth = (self.lam_o * self.o + self.lam_n * self.nb * 1e-4 * n) * km * self._tide_mult() + side
            bid = np.minimum(worth, self.levels[pool] * model * self.beat)
            bid = np.minimum(bid, self.cost_o + self.cost_n * n)
            bid = np.where((n >= self.n_min) & (n <= self.n_max) & (self.iid >= self.start), bid, 0.0)
            if self.over:
                bid = np.minimum(bid, self.side_share * np.maximum(V, 0.0))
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

DEFAULTS = {'cap': 0.12, 'seed_budget': 3000.0, 'util': 1.0, 'util_end': 1.0, 'hold_end': 9, 'kappa': 8.34e-06, 'c': 0.15, 'roster': 'eight', 'tide': ((1, 6, 1.3), (7, 40, 0.7), (41, 100, 1.2)), 'cost_o': 60.0, 'cost_n': 0.004}


class Dealer(_Engine):
    def __init__(self, **kw):
        p = dict(DEFAULTS)
        p.update(kw)
        _Engine.__init__(self, **p)
