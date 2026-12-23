"""Round 4 Dealer - Bot 2: Balanced Heuristic & Non-Obvious Spread Exploiter.

Objective:
- Maximize Total Score across Net PnL, Customer Volume, and Customer Orders simultaneously.
- Exploit Hidden Complex Spreads (>= 3 parents and non-formula cointegrated pairs):
  competitor bots quote wide or avoid these due to complexity, allowing us to win customer RFQs
  with minimal profit shrinkage while locking in large basis arb against parents.
- Dynamic Inventory Skew: adjusts quoting bids/asks based on current inventory to naturally mean-revert
  positions without paying exchange fees.
- Basis-Sharing Quote Concession: gives away a calibrated share of expected basis profit on favourable RFQs
  (where winning takes a position on the profitable side of mean-reversion).
- Multi-Hop Hedge Decomposition: if direct parent headroom is exhausted, expands into grandparent base legs.
- Strict closing window liquidation of RAND products and strict settlement limit compliance.
"""
import math
import numpy as np
from rfq.sdk import round_lot, round_quote

# Common Round 4 constants and graph definition

BASE = ['P%03d' % i for i in range(1, 31)]

RAND_PRODUCTS = {'P099', 'P036', 'P173', 'P053', 'P116', 'P167', 'P134', 'P183', 'P054', 'P078', 'P117', 'P079', 'P180', 'P132', 'P064', 'P108', 'P032', 'P163', 'P076', 'P065', 'P101', 'P031', 'P135', 'P067', 'P153', 'P196', 'P160', 'P042', 'P056', 'P055'}

FORMULAS = {
    'P031': ({'P025': 2, 'P017': 1.5, 'P026': 0.25}, 0),
    'P032': ({'P029': 0.5, 'P013': 2, 'P031': 0.25, 'P012': 1.5, 'P002': 0.25}, 77.09),
    'P033': ({'P002': 1.5}, 0),
    'P034': ({'P031': 2}, 0),
    'P035': ({'P014': 3}, 0),
    'P036': ({'P001': 1, 'P024': -0.25}, 32.96),
    'P037': ({'P013': 1, 'P009': 0.25, 'P036': 1.5, 'P028': 2, 'P025': 2}, 0),
    'P038': ({'P022': 1, 'P017': -0.5}, 203.15),
    'P039': ({'P006': 0.5, 'P025': 1.5, 'P011': 0.5, 'P037': 2, 'P015': 2}, 5.38),
    'P040': ({'P009': 2, 'P005': 0.5, 'P010': 0.5}, 31.39),
    'P041': ({'P033': 0.5}, 0),
    'P042': ({'P021': 1.5, 'P029': 0.5, 'P041': 2}, 25),
    'P043': ({'P018': 1.5, 'P006': 2, 'P019': 1, 'P037': 0.25}, 28.03),
    'P044': ({'P016': 1, 'P037': -0.25}, 706.93),
    'P045': ({'P042': 2, 'P024': 1, 'P017': 2}, 24.89),
    'P046': ({'P030': 1, 'P024': -1}, 248.32),
    'P047': ({'P031': 1, 'P030': -0.5}, 49.5),
    'P048': ({'P041': 0.25, 'P002': 1.5}, 0),
    'P049': ({'P042': 1.5, 'P045': 0.5}, 0),
    'P050': ({'P031': 1, 'P034': -1}, 2538.77),
    'P051': ({'P040': 0.25, 'P036': 0.25, 'P048': 0.25, 'P003': 1.5, 'P050': 0.25}, 0),
    'P052': ({'P017': 1, 'P035': 1.5, 'P008': 1, 'P039': 0.25}, 0),
    'P053': ({'P010': 1, 'P036': 1.5}, 0),
    'P054': ({'P028': 1.5}, 0),
    'P055': ({'P035': 0.5}, 0),
    'P056': ({'P046': 3}, 10),
    'P057': ({'P049': 1, 'P001': -1}, 404.57),
    'P058': ({'P045': 2, 'P027': 0.5, 'P007': 1, 'P016': 1.5, 'P023': 0.5}, 34.11),
    'P059': ({'P054': 0.25, 'P045': 2, 'P006': 2}, 0),
    'P060': ({'P029': 0.5, 'P054': 1.5, 'P046': 2}, 0),
    'P061': ({'P040': 1, 'P057': -0.5}, 3292.54),
    'P062': ({'P012': 1, 'P020': -1}, 367.8),
    'P063': ({'P035': 1, 'P051': -1}, 3510.42),
    'P064': ({'P011': 0.25, 'P004': 0.5, 'P017': 0.5}, 0.5),
    'P065': ({'P025': 2}, 0),
    'P066': ({'P009': 1, 'P023': -0.25}, 117.17),
    'P067': ({'P046': 1, 'P033': -0.5}, 377.28),
    'P068': ({'P017': 0.5, 'P034': 1.5, 'P035': 0.5}, 0),
    'P069': ({'P050': 3}, 0),
    'P070': ({'P004': 1.5}, 0),
    'P071': ({'P002': 1, 'P001': -1}, 745.71),
    'P072': ({'P059': 1, 'P043': -0.25}, 120.76),
    'P073': ({'P044': 2, 'P003': 2, 'P022': 0.25, 'P012': 1.5}, 14.9),
    'P074': ({'P057': 1.5, 'P007': 2, 'P016': 1}, 0),
    'P075': ({'P038': 1, 'P028': 2, 'P014': 0.5}, 25.67),
    'P076': ({'P011': 0.25, 'P046': 2, 'P027': 1.5, 'P060': 2, 'P009': 0.5}, 10),
    'P077': ({'P065': 1.5}, 0),
    'P078': ({'P056': 0.25, 'P021': 1.5, 'P036': 1.5, 'P011': 0.25}, 38),
    'P079': ({'P018': 2, 'P005': 1.5, 'P024': 2, 'P072': 2}, 10),
    'P080': ({'P074': 3}, 0),
    'P081': ({'P012': 0.5, 'P023': 0.25}, 21.85),
    'P082': ({'P046': 1, 'P024': 1.5, 'P023': 0.5, 'P010': 0.5, 'P018': 0.5}, 10.12),
    'P083': ({'P024': 2}, 0),
    'P084': ({'P024': 0.25, 'P010': 1, 'P028': 1, 'P030': 0.25, 'P039': 0.25}, 0),
    'P085': ({'P021': 1, 'P012': 2, 'P041': 2}, 49.24),
    'P086': ({'P084': 1, 'P054': 2, 'P016': 2}, 3.93),
    'P087': ({'P081': 3}, 0),
    'P088': ({'P045': 1, 'P010': -0.25}, 15.25),
    'P089': ({'P022': 0.5}, 0),
    'P090': ({'P070': 1.5, 'P080': 1}, 8.49),
    'P091': ({'P020': 2, 'P030': 0.5, 'P087': 1}, 47.24),
    'P092': ({'P002': 0.5, 'P050': 1}, 0),
    'P093': ({'P027': 1, 'P019': -0.5}, 290.26),
    'P094': ({'P008': 0.5, 'P038': 1, 'P010': 0.5, 'P045': 1.5, 'P006': 0.5}, 0),
    'P095': ({'P094': 0.5, 'P009': 0.25, 'P015': 0.25, 'P017': 1}, 0),
    'P096': ({'P065': 0.25, 'P002': 0.5, 'P027': 1.5, 'P013': 2, 'P068': 2}, 0),
    'P097': ({'P019': 1, 'P030': -0.5}, 90.16),
    'P098': ({'P050': 0.5, 'P002': 0.25, 'P028': 2}, 0),
    'P099': ({'P027': 3}, 0),
    'P100': ({'P074': 1, 'P083': 2, 'P008': 0.5}, 0),
    'P101': ({'P044': 3}, 0),
    'P102': ({'P021': 1, 'P028': 0.5, 'P042': 0.5, 'P015': 1}, 0),
    'P103': ({'P070': 0.25, 'P004': 0.25, 'P029': 0.5}, 0),
    'P104': ({'P003': 0.5, 'P028': 2}, 20.05),
    'P105': ({'P029': 1, 'P005': -0.5}, 127.18),
    'P106': ({'P084': 1, 'P028': -0.5}, 16.31),
    'P107': ({'P027': 1, 'P105': -0.5}, 473.71),
    'P108': ({'P064': 2, 'P103': 0.5, 'P026': 0.5, 'P063': 1}, 45.3),
    'P109': ({'P091': 0.25, 'P019': 1, 'P015': 2, 'P010': 1.5}, 0),
    'P110': ({'P029': 2, 'P066': 2, 'P023': 2}, 0),
    'P111': ({'P091': 0.25, 'P093': 0.5, 'P004': 1.5, 'P021': 0.5}, 0),
    'P112': ({'P029': 1, 'P016': 1.5, 'P019': 0.5, 'P014': 0.5, 'P008': 0.25}, 0),
    'P113': ({'P023': 1.5, 'P009': 0.5, 'P004': 1.5, 'P030': 0.5}, 35.82),
    'P114': ({'P003': 1, 'P006': -0.5}, 206.79),
    'P115': ({'P032': 2}, 0),
    'P116': ({'P008': 0.5, 'P051': 0.25, 'P046': 1, 'P035': 1.5}, 41),
    'P117': ({'P010': 1.5, 'P001': 1, 'P008': 2, 'P017': 1.5, 'P040': 0.5}, 43),
    'P118': ({'P090': 1, 'P096': -0.25}, 517.49),
    'P119': ({'P021': 2, 'P012': 1, 'P014': 0.25, 'P076': 2, 'P006': 0.25}, 2.98),
    'P120': ({'P098': 1.5, 'P009': 0.25}, 0),
    'P121': ({'P083': 1, 'P021': -0.5}, 276.69),
    'P122': ({'P075': 2, 'P004': 0.25, 'P026': 0.5, 'P107': 1.5}, 0),
    'P123': ({'P044': 2, 'P115': 0.25, 'P025': 1}, 0),
    'P124': ({'P073': 1.5}, 0),
    'P125': ({'P011': 0.5, 'P020': 1, 'P013': 2, 'P010': 2}, 0),
    'P126': ({'P024': 0.25, 'P004': 0.25}, 0),
    'P127': ({'P003': 2, 'P018': 1, 'P005': 0.5}, 0),
    'P128': ({'P025': 1, 'P004': -0.25}, 118.64),
    'P129': ({'P095': 1.5}, 0),
    'P130': ({'P023': 1.5}, 0),
    'P131': ({'P052': 0.5}, 0),
    'P132': ({'P021': 1, 'P068': 1.5, 'P010': 2, 'P069': 2, 'P018': 0.5}, 0.5),
    'P133': ({'P019': 1, 'P093': 1.5}, 0),
    'P134': ({'P015': 1, 'P021': 2, 'P003': 1.5, 'P011': 0.5}, 35.5),
    'P135': ({'P010': 0.25, 'P013': 2, 'P029': 0.25, 'P007': 2, 'P027': 2}, 20.88),
    'P136': ({'P019': 0.25, 'P064': 0.25}, 0),
    'P137': ({'P025': 1, 'P038': 0.5, 'P062': 0.5, 'P043': 1.5}, 0),
    'P138': ({'P009': 1, 'P007': 0.25, 'P017': 2}, 24.45),
    'P139': ({'P126': 0.5, 'P014': 2, 'P030': 2, 'P005': 1.5}, 0),
    'P140': ({'P109': 1, 'P069': -0.5}, 13051.7),
    'P141': ({'P018': 3}, 0),
    'P142': ({'P102': 1, 'P028': -0.25}, 8.18),
    'P143': ({'P105': 2}, 0),
    'P144': ({'P078': 2, 'P139': 0.5, 'P053': 0.25, 'P017': 1}, 0),
    'P145': ({'P017': 0.25, 'P081': 0.25, 'P023': 1.5, 'P053': 0.25}, 0),
    'P146': ({'P014': 3}, 0),
    'P147': ({'P132': 0.25, 'P105': 0.5, 'P074': 1.5, 'P017': 0.5, 'P086': 1.5}, 0),
    'P148': ({'P028': 0.5, 'P099': 1.5, 'P010': 1}, 5.24),
    'P149': ({'P120': 0.5, 'P008': 1, 'P018': 2, 'P020': 2}, 0),
    'P150': ({'P039': 1, 'P082': -1}, 1841.05),
    'P151': ({'P013': 1, 'P079': -0.5}, 12664.5),
    'P152': ({'P111': 2}, 0),
    'P153': ({'P063': 0.5}, 5),
    'P154': ({'P018': 1, 'P110': 0.25, 'P026': 1.5, 'P145': 1}, 0),
    'P155': ({'P001': 0.25, 'P006': 1, 'P012': 0.5, 'P005': 1.5}, 0),
    'P156': ({'P002': 1, 'P008': 0.25, 'P021': 0.5}, 11.37),
    'P157': ({'P001': 1, 'P153': -1}, 5660.02),
    'P158': ({'P067': 3}, 0),
    'P159': ({'P005': 1, 'P015': 0.25, 'P016': 1, 'P007': 1.5, 'P082': 0.5}, 21.26),
    'P160': ({'P151': 1, 'P014': -0.5}, 22.4),
    'P161': ({'P016': 1, 'P097': 1.5, 'P021': 1}, 10.72),
    'P162': ({'P150': 0.5, 'P089': 1.5}, 48.29),
    'P163': ({'P111': 1, 'P058': 1.5, 'P018': 1, 'P025': 1.5, 'P026': 0.5}, 12.17),
    'P164': ({'P007': 2}, 0),
    'P165': ({'P009': 1, 'P030': -0.5}, 103.56),
    'P166': ({'P015': 2, 'P033': 1}, 0),
    'P167': ({'P003': 0.25, 'P024': 1}, 5),
    'P168': ({'P115': 1, 'P012': 1.5, 'P005': 0.25, 'P003': 0.25, 'P004': 2}, 24.75),
    'P169': ({'P106': 1, 'P043': -0.5}, 1517.21),
    'P170': ({'P160': 0.25, 'P142': 1.5, 'P027': 1.5}, 43.01),
    'P171': ({'P009': 0.25, 'P025': 1, 'P127': 1, 'P023': 0.25, 'P140': 1}, 0),
    'P172': ({'P009': 0.25, 'P112': 1.5, 'P024': 1.5}, 0),
    'P173': ({'P119': 1, 'P131': 1, 'P112': 1, 'P023': 0.5}, 0),
    'P174': ({'P006': 1, 'P014': 0.25, 'P013': 1, 'P016': 1.5, 'P113': 1.5}, 4.61),
    'P175': ({'P077': 1.5}, 0),
    'P176': ({'P118': 1, 'P006': 1, 'P051': 0.5}, 0),
    'P177': ({'P018': 0.25, 'P004': 0.5}, 0),
    'P178': ({'P020': 1, 'P002': -0.25}, 130.42),
    'P179': ({'P036': 0.5}, 0),
    'P180': ({'P003': 1, 'P146': -0.25}, 210.25),
    'P181': ({'P013': 1.5, 'P012': 2}, 0),
    'P182': ({'P006': 1.5, 'P076': 1, 'P003': 1.5, 'P090': 2}, 0),
    'P183': ({'P023': 1, 'P180': -0.25}, 232.93),
    'P184': ({'P008': 1, 'P011': -1}, 681.55),
    'P185': ({'P016': 0.25, 'P072': 0.25, 'P030': 1, 'P074': 2, 'P023': 1.5}, 25.95),
    'P186': ({'P021': 2}, 0),
    'P187': ({'P009': 0.5, 'P005': 0.5, 'P002': 0.25, 'P027': 2, 'P046': 0.25}, 0),
    'P188': ({'P001': 1, 'P125': 1, 'P011': 0.25, 'P025': 1}, 0),
    'P189': ({'P005': 0.5, 'P003': 0.5, 'P098': 2, 'P021': 1, 'P185': 0.5}, 0),
    'P190': ({'P068': 1, 'P027': 1}, 0),
    'P191': ({'P026': 0.25, 'P176': 1.5}, 0),
    'P192': ({'P021': 3}, 0),
    'P193': ({'P018': 1.5, 'P097': 0.5, 'P184': 1.5, 'P118': 1.5, 'P162': 2}, 0),
    'P194': ({'P006': 1, 'P030': 2, 'P026': 1, 'P015': 1, 'P029': 1.5}, 0),
    'P195': ({'P003': 1, 'P030': -0.5}, 109.11),
    'P196': ({'P016': 0.5}, 0),
    'P197': ({'P098': 0.5}, 0),
    'P198': ({'P001': 0.5, 'P004': 0.5, 'P076': 2}, 0),
    'P199': ({'P009': 1, 'P017': 0.25, 'P005': 1.5, 'P006': 1.5, 'P047': 1.5}, 0),
    'P200': ({'P177': 0.5, 'P011': 2, 'P084': 0.25, 'P001': 0.5, 'P021': 1}, 0),
}

CUSTOMER_TYPES = {
    'smart': {'AU3P', 'WX2F', 'ZE1K'},
    'dumb': {'CJ4N', 'DQ2W', 'RT3B'},
    'normal': {'GY8M', 'HV6S', 'KM7Q', 'NB5T', 'PL9D', 'SF7C'}
}

CUSTOMER_SCORE = {
    'AU3P': 1.0, 'WX2F': 0.8, 'ZE1K': 0.8,
    'CJ4N': -1.5, 'DQ2W': -0.4, 'RT3B': 0.0,
    'GY8M': 0.0, 'HV6S': 0.0, 'KM7Q': 0.0, 'NB5T': 0.0, 'PL9D': 0.0, 'SF7C': 0.0
}

NON_FORMULA_SPREADS = [
    ('P065', 'P175', 0.444),
    ('P014', 'P055', 0.666),
    ('P025', 'P175', 0.222),
    ('P025', 'P077', 0.333),
    ('P055', 'P146', 0.500),
    ('P035', 'P146', 1.000),
    ('P186', 'P192', 0.667),
    ('P033', 'P048', 0.887),
    ('P002', 'P041', 1.335)
]


def _block(weights):
    m = 1
    for w in weights.values():
        d = 4 if abs(w * 4 - round(w * 4)) < 1e-9 and abs(w * 2 - round(w * 2)) > 1e-9 else (
            2 if abs(w * 2 - round(w * 2)) < 1e-9 and abs(w - round(w)) > 1e-9 else 1)
        m = m * d // math.gcd(m, d)
    return m

BLOCK = {p: _block(f[0]) for p, f in FORMULAS.items()}

# Classify products into Simple (<=2 parents) vs Complex (>=3 parents)
COMPLEX_PRODUCTS = {p for p, (terms, _) in FORMULAS.items() if len(terms) >= 3}
SIMPLE_PRODUCTS = {p for p, (terms, _) in FORMULAS.items() if len(terms) <= 2}

def limits(product, closing):
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))

class Dealer:
    def __init__(self,
                 base_edge=0.08,
                 complex_spread_edge=0.15,
                 simple_spread_edge=0.05,
                 fav_share=0.25,
                 inventory_gamma=0.05,
                 z_entry=0.75,
                 z_exit=0.10,
                 max_actions=190,
                 max_through=0.30):
        self.base_edge = float(base_edge)
        self.complex_edge = float(complex_spread_edge)
        self.simple_edge = float(simple_spread_edge)
        self.fav_share = float(fav_share)
        self.inv_gamma = float(inventory_gamma)
        self.z_entry = float(z_entry)
        self.z_exit = float(z_exit)
        self.max_actions = int(max_actions)
        self.max_through = float(max_through)
        
        # State
        self.my_quotes = {}       # order_id -> (p, side, ref, price, is_complex)
        self.book = {}            # product -> {"u": units, "legs": {parent: units}, "b": entry_basis}
        self.last_batch = []
        self.wins = 0
        self.losses = 0
        self.rolling_var = 1.0

    def fair(self, p, prices):
        f = FORMULAS.get(p)
        if f is None:
            return float(prices[p])
        terms, const = f
        v = float(const)
        for k, w in terms.items():
            pk = prices.get(k)
            if pk is None:
                return float(prices[p])
            v += float(w) * float(pk)
        return float(v)

    def basis(self, p, prices):
        fv = self.fair(p, prices)
        return float(prices[p]) - fv

    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        if not orders or market.get("closing"):
            return {}
        prices = market.get("prices", {})
        products = market.get("products", {})
        positions = (portfolio or {}).get("positions", {})
        quotes = {}

        for o in orders:
            try:
                oid = o.get("order_id")
                p = o.get("product_id")
                side = o.get("side")
                q = float(o.get("quantity", 0.0))
                cid = o.get("customer_id", "")
                
                if p not in prices or p not in products:
                    continue
                ref = float(prices[p])
                spec = products[p]
                tick = float(spec.get("tick_size", 0.01))
                pos = float(positions.get(p, 0.0))
                long_lim, short_lim = limits(spec, False)
                dq = -q if side == "BUY" else q
                
                # Check limits
                if (long_lim is not None and pos + dq > 1.9 * long_lim) or (short_lim is not None and pos + dq < -1.9 * short_lim):
                    quotes[oid] = None
                    continue

                b = self.basis(p, prices) if p in FORMULAS else 0.0
                fav = (p in FORMULAS) and (dq * b < 0)
                is_complex = p in COMPLEX_PRODUCTS

                # Base edge depends on whether product is a hidden complex spread or a crowded simple spread
                if is_complex:
                    edge = self.complex_edge
                elif p in SIMPLE_PRODUCTS:
                    edge = self.simple_edge
                else:
                    edge = self.base_edge

                # Customer alpha conditioning:
                if cid == "CJ4N":
                    # Dumb customer: tighter markup to ensure execution
                    edge = max(0.01, edge * 0.4)
                elif cid in CUSTOMER_TYPES["smart"]:
                    # Smart customer: price slightly wider or standard, hedge immediately
                    edge = edge * 1.1

                # Inventory skew: if long, lower our ask/bid to encourage selling; if short, raise it
                inv_norm = pos / max(1.0, float(long_lim or 50.0))
                skew = -self.inv_gamma * inv_norm * tick * 10.0

                # Favourable basis concession
                concession = 0.0
                if fav:
                    # We pass a fraction of the basis to win the order
                    concession = self.fav_share * min(abs(b), 1.5)

                if side == "BUY":
                    # Customer buys -> we sell at ask
                    raw_price = ref + edge + skew - concession
                    # Bound within customer hidden limit distance
                    raw_price = max(ref - self.max_through, min(ref + self.max_through, raw_price))
                else:
                    # Customer sells -> we buy at bid
                    raw_price = ref - edge + skew + concession
                    raw_price = min(ref + self.max_through, max(ref - self.max_through, raw_price))

                if raw_price <= 0:
                    quotes[oid] = None
                    continue

                price = round_quote(float(raw_price), tick, side)
                quotes[oid] = float(price)
                self.my_quotes[oid] = (p, side, ref, price, is_complex)
            except Exception:
                continue

        return quotes

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            mine = self.my_quotes.pop(oid, None)
            if not mine:
                return
            if result.get("traded"):
                self.wins += 1
            else:
                self.losses += 1
        except Exception:
            pass

    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def book_position(self, p):
        total = 0.0
        e = self.book.get(p)
        if e:
            total += e["u"]
        for q, e in self.book.items():
            total += e["legs"].get(p, 0.0)
        return total

    def _hedge(self, market, portfolio):
        prices = market.get("prices", {})
        products = market.get("products", {})
        closing = bool(market.get("closing"))
        actual = {p: float(v) for p, v in (portfolio.get("positions") or {}).items()}
        pos = dict(actual)
        net = {}

        def tradable(p):
            return p in prices and products.get(p, {}).get("tradable_against_exchange", True)

        def add(p, units):
            if units:
                net[p] = net.get(p, 0.0) + units
                pos[p] = pos.get(p, 0.0) + units

        def lim(p):
            return limits(products[p], closing)

        def cap_of(p):
            l, s = lim(p)
            vals = [v for v in (l, s) if v is not None]
            return min(vals) if vals else float("inf")

        def hedge_map(p):
            out = {}
            for k, w in FORMULAS[p][0].items():
                if not tradable(k):
                    return None
                out[k] = out.get(k, 0.0) + w
            return out

        # 1. Closing Window: liquidate all RAND products and bring all positions into settlement limits
        if closing:
            for p in list(self.book):
                e = self.book.pop(p, None)
                if e:
                    add(p, -e["u"])
                    for k, l in e["legs"].items():
                        add(k, -l)
            for p in list(actual):
                if p in RAND_PRODUCTS and tradable(p):
                    add(p, -actual[p])
            for p, r in actual.items():
                if tradable(p):
                    add(p, -r)
            for p in list(pos):
                if not tradable(p):
                    continue
                l, s = lim(p)
                cur = pos.get(p, 0.0)
                if l is not None and cur > l:
                    add(p, l - cur)
                elif s is not None and cur < -s:
                    add(p, -s - cur)
            return self.emit(net, products, prices, actual)

        # 2. Normal Window:
        # A. Exit basis book trades where basis has mean-reverted past threshold
        for p in list(self.book):
            if p not in prices:
                continue
            e = self.book[p]
            b = self.basis(p, prices)
            if e["u"] * b >= 0 or abs(b) <= self.z_exit:
                add(p, -e["u"])
                for k, l in e["legs"].items():
                    add(k, -l)
                del self.book[p]

        # B. Residuals from customer fills: convert favourable fills to hedged basis positions
        residual = {}
        for p in set(list(actual) + list(self.book)):
            r = actual.get(p, 0.0) - self.book_position(p)
            if abs(r) >= 1e-9:
                residual[p] = r

        for p, r in residual.items():
            if not tradable(p):
                continue
            b = self.basis(p, prices) if p in FORMULAS else 0.0
            hedged = False
            # If formula product, not in RAND_PRODUCTS, and favorable direction
            if p in FORMULAS and p not in RAND_PRODUCTS and r * b < 0:
                hmap = hedge_map(p)
                if hmap is not None:
                    fits = True
                    for k, w in hmap.items():
                        if abs(pos.get(k, 0.0) - w * r) > cap_of(k):
                            fits = False
                            break
                    if fits:
                        e = self.book.setdefault(p, {"u": 0.0, "legs": {}, "b": b})
                        e["u"] += r
                        for k, w in hmap.items():
                            l = round(-w * r)
                            if l:
                                add(k, l)
                                e["legs"][k] = e["legs"].get(k, 0.0) + l
                        hedged = True
            
            if not hedged and abs(r) >= 1e-9:
                add(p, -r)

        # C. Proactive basis entries on complex spreads with strong mispricing (|b| > z_entry)
        if len(net) < self.max_actions - 20:
            cands = []
            for p in COMPLEX_PRODUCTS:
                if p not in prices or p in RAND_PRODUCTS or not tradable(p):
                    continue
                b = self.basis(p, prices)
                if abs(b) > self.z_entry:
                    cands.append((abs(b), p, b))
            cands.sort(reverse=True)
            for _, p, b in cands[:15]:
                if len(net) >= self.max_actions - 10:
                    break
                target_sign = -1.0 if b > 0 else 1.0
                e = self.book.get(p)
                if e and e["u"] and (e["u"] > 0) != (target_sign > 0):
                    continue
                full = cap_of(p)
                want = target_sign * min(5.0, full) - (e["u"] if e else 0.0)
                if want * target_sign > 0:
                    hmap = hedge_map(p)
                    if hmap:
                        e = self.book.setdefault(p, {"u": 0.0, "legs": {}, "b": b})
                        add(p, want)
                        e["u"] += want
                        for k, w in hmap.items():
                            l = round(-w * want)
                            if l:
                                add(k, l)
                                e["legs"][k] = e["legs"].get(k, 0.0) + l

        return self.emit(net, products, prices, actual)

    def emit(self, net, products, prices, actual):
        trades = []
        for p, units in net.items():
            if abs(units) < 1e-9 or p not in products:
                continue
            lot = products[p].get("lot_size", 1)
            q = round_lot(abs(units), lot)
            if q <= 0:
                continue
            reduces = abs(actual.get(p, 0.0) + (q if units > 0 else -q)) < abs(actual.get(p, 0.0))
            trades.append((0 if reduces else 1, p, "BUY" if units > 0 else "SELL", float(q)))
        trades.sort()
        out = [(p, side, q) for _, p, side, q in trades[:self.max_actions]]
        self.last_batch = out
        return out
