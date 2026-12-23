"""Round 6 dealer, team 1960: v0 baseline.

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
    from rfq.sdk import risk_groups
except Exception:  # pragma: no cover
    risk_groups = None
try:
    from rfq.sdk import breach_count
except Exception:  # pragma: no cover
    breach_count = None

# RULES-BEGIN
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
        soft_frac=0.8,            # keep worst-case positions inside this share of each session limit
        drift_bps=13.0,           # expected move after the last tick of the interval, informed / wrong-way
        min_margin_bps=2.0,       # smallest margin on a noise or informed fill
        wrong_way_credit=0.5,     # share of the wrong-way drift we are willing to give back in the price
        prior_markup_bps=8.0,     # winning markup assumed until real results arrive
        prior_weight=8,           # how many samples the prior counts for
        target_q_informed=0.30,   # quantile of winning markups to quote at, per group
        target_q_wrong=0.65,
        target_q_noise=0.50,
        pool_len=300,
        stop_breaches=8,
    ):
        self.soft_frac = float(soft_frac)
        self.drift = float(drift_bps)
        self.margin = float(min_margin_bps)
        self.credit = float(wrong_way_credit)
        self.tq = (float(target_q_informed), float(target_q_wrong), float(target_q_noise))
        self.stop_breaches = int(stop_breaches)
        self.floor = (self.drift + self.margin, -self.credit * self.drift, self.margin)
        self.pools = {}
        for g in range(3):
            for lb in range(3):
                self.pools[(g, lb)] = deque([float(prior_markup_bps)] * int(prior_weight), maxlen=int(pool_len))
        self.ready = False
        self.iid = None
        self.unres = {}      # order_id -> (idx, signed qty, interval) quoted last interval, result not seen yet
        self.cur_open = {}   # order_id -> (idx, signed qty) latest non-None quotes this interval
        self.refs = {}       # order_id -> (ref price, side sign, pool key, interval)
        self.stats = {"rfq": [0, 0, 0], "quoted": [0, 0, 0], "won": [0, 0, 0], "lost": [0, 0, 0],
                      "expired": [0, 0, 0], "guard_declined": 0, "errors": 0, "markup_sum_won": [0.0, 0.0, 0.0],
                      "quote_calls": 0, "max_quote_ms": 0.0}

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
        self.cap_long = np.array([self.soft_frac * float(P[p]["max_long"]) for p in names])
        self.cap_short = np.array([self.soft_frac * float(P[p]["max_short"]) for p in names])
        self.hard_long = np.array([float(P[p]["max_long"]) for p in names])
        self.hard_short = np.array([float(P[p]["max_short"]) for p in names])
        self.int_long = np.array([float(P[p].get("interval_max_long", P[p]["max_long"])) for p in names])
        self.int_short = np.array([float(P[p].get("interval_max_short", P[p]["max_short"])) for p in names])
        self.lot = np.array([float(P[p].get("lot_size", 1) or 1) for p in names])
        self.tick = np.array([float(P[p].get("tick_size", 0.01) or 0.01) for p in names])
        self.tradable = np.array([bool(P[p].get("tradable_against_exchange", True)) for p in names])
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
        self.g_cap = np.array([self.soft_frac * g[1] for g in groups])
        self.g_hard = np.array([g[1] for g in groups])
        self.prod_groups = [[(k, self.G[k, i]) for k in range(ng) if self.G[k, i] != 0.0] for i in range(n)]
        self.ready = True

    def _roll(self, market):
        iid = market.get("interval_id")
        if iid != self.iid:
            for oid, (i, s) in self.cur_open.items():
                self.unres[oid] = (i, s, self.iid)
            self.cur_open = {}
            self.iid = iid
            keep = (iid or 0) - 3
            self.unres = {k: v for k, v in self.unres.items() if (v[2] or 0) >= keep}
            self.refs = {k: v for k, v in self.refs.items() if v[3] >= keep}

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

    def _level(self, g, lb):
        return float(np.quantile(np.fromiter(self.pools[(g, lb)], float), self.tq[g]))

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            t0 = _t.perf_counter()
            if not self.ready:
                self._setup(market)
            self._roll(market)
            if self._halted(portfolio):
                self.cur_open = {}
                return out
            px = np.array([market["prices"][p] for p in self.names], float)
            fair = np.where(self.is_base, px, self.W @ px[self.bcol])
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
            levels = {}
            cands = []
            for o in orders:
                i = self.ix.get(o["product_id"])
                if i is None:
                    continue
                q = float(o["quantity"])
                sc = 1.0 if o["side"] == "BUY" else -1.0
                g = GROUP_OF.get(o["customer_id"], 2)
                lb = 0 if q <= 2 else (1 if q <= 4 else 2)
                if (g, lb) not in levels:
                    levels[(g, lb)] = self._level(g, lb)
                markup = max(levels[(g, lb)], self.floor[g])
                drift_val = (-self.drift, self.drift, 0.0)[g]
                exp_bps = markup + drift_val
                ref = float(fair[i])
                self.refs[o["order_id"]] = (ref, sc, (g, lb), self.iid or 0)
                if ref <= 0:
                    continue
                cands.append((exp_bps * q * ref, o["order_id"], i, q, sc, markup, g, ref))
            cands.sort(key=lambda c: -c[0])
            acc_up = np.zeros_like(pos)
            acc_dn = np.zeros_like(pos)
            ghi_w, glo_w = ghi.copy(), glo.copy()
            self.cur_open = {}
            for _, oid, i, q, sc, markup, g, ref in cands:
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
                    self.stats["quoted"][g] += 1
            # count RFQs once per interval (first call of the interval sees them all)
            if self.stats.get("_counted_iid") != self.iid:
                self.stats["_counted_iid"] = self.iid
                for o in orders:
                    self.stats["rfq"][GROUP_OF.get(o["customer_id"], 2)] += 1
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
            pos = self._vec_pos(portfolio)
            closing = bool(market.get("closing"))
            trades = []
            for i in range(len(self.names)):
                if not self.tradable[i]:
                    continue
                p = pos[i]
                lim_l = self.hard_long[i] if closing else self.int_long[i]
                lim_s = self.hard_short[i] if closing else self.int_short[i]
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
            if traded:
                self.stats["won"][g] += 1
            elif price is not None and result.get("winner") is not None:
                self.stats["lost"][g] += 1
            else:
                self.stats["expired"][g] += 1
            if info and price is not None and result.get("winner") is not None:
                ref, sc, key, _ = info
                m = sc * (float(price) / ref - 1.0) * 1e4  # positive = margin for the dealer
                self.pools[key].append(min(max(m, -60.0), 150.0))
                if traded:
                    self.stats["markup_sum_won"][g] += m
        except Exception:
            self.stats["errors"] += 1
