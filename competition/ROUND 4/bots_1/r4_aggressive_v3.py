"""Round 4 aggressive v3: formula-edge quoting with competitive fills and interval-aware risk.

Designed for the 50-RFQ / 100-interval format. Quotes compete more actively when formula basis can fund the concession; inventory uses interval limits intraday and settlement limits for package positions. A positive expected-edge and PnL-aware hedge remain in place. This is an unbacktested candidate, not a profit guarantee."""
import math
from rfq.sdk import round_lot, round_quote

BOT_VERSION = "r4_aggressive_v3"

FORMULAS = {'P031': (0.0, {'P025': 2.0, 'P017': 1.5, 'P026': 0.25}), 'P032': (77.09, {'P029': 0.5, 'P013': 2.0, 'P031': 0.25, 'P012': 1.5, 'P002': 0.25}), 'P033': (0.0, {'P002': 1.5}), 'P034': (0.0, {'P031': 2.0}), 'P035': (0.0, {'P014': 3.0}), 'P036': (32.96, {'P001': 1.0, 'P024': -0.25}), 'P037': (0.0, {'P013': 1.0, 'P009': 0.25, 'P036': 1.5, 'P028': 2.0, 'P025': 2.0}), 'P038': (203.15, {'P022': 1.0, 'P017': -0.5}), 'P039': (5.38, {'P006': 0.5, 'P025': 1.5, 'P011': 0.5, 'P037': 2.0, 'P015': 2.0}), 'P040': (31.39, {'P009': 2.0, 'P005': 0.5, 'P010': 0.5}), 'P041': (0.0, {'P033': 0.5}), 'P042': (25.0, {'P021': 1.5, 'P029': 0.5, 'P041': 2.0}), 'P043': (28.03, {'P018': 1.5, 'P006': 2.0, 'P019': 1.0, 'P037': 0.25}), 'P044': (706.93, {'P016': 1.0, 'P037': -0.25}), 'P045': (24.89, {'P042': 2.0, 'P024': 1.0, 'P017': 2.0}), 'P046': (248.32, {'P030': 1.0, 'P024': -1.0}), 'P047': (49.5, {'P031': 1.0, 'P030': -0.5}), 'P048': (0.0, {'P041': 0.25, 'P002': 1.5}), 'P049': (0.0, {'P042': 1.5, 'P045': 0.5}), 'P050': (2538.77, {'P031': 1.0, 'P034': -1.0}), 'P051': (0.0, {'P040': 0.25, 'P036': 0.25, 'P048': 0.25, 'P003': 1.5, 'P050': 0.25}), 'P052': (0.0, {'P017': 1.0, 'P035': 1.5, 'P008': 1.0, 'P039': 0.25}), 'P053': (0.0, {'P010': 1.0, 'P036': 1.5}), 'P054': (0.0, {'P028': 1.5}), 'P055': (0.0, {'P035': 0.5}), 'P056': (10.0, {'P046': 3.0}), 'P057': (404.57, {'P049': 1.0, 'P001': -1.0}), 'P058': (34.11, {'P045': 2.0, 'P027': 0.5, 'P007': 1.0, 'P016': 1.5, 'P023': 0.5}), 'P059': (0.0, {'P054': 0.25, 'P045': 2.0, 'P006': 2.0}), 'P060': (0.0, {'P029': 0.5, 'P054': 1.5, 'P046': 2.0}), 'P061': (3292.54, {'P040': 1.0, 'P057': -0.5}), 'P062': (367.8, {'P012': 1.0, 'P020': -1.0}), 'P063': (3510.42, {'P035': 1.0, 'P051': -1.0}), 'P064': (0.5, {'P011': 0.25, 'P004': 0.5, 'P017': 0.5}), 'P065': (0.0, {'P025': 2.0}), 'P066': (117.17, {'P009': 1.0, 'P023': -0.25}), 'P067': (377.28, {'P046': 1.0, 'P033': -0.5}), 'P068': (0.0, {'P017': 0.5, 'P034': 1.5, 'P035': 0.5}), 'P069': (0.0, {'P050': 3.0}), 'P070': (0.0, {'P004': 1.5}), 'P071': (745.71, {'P002': 1.0, 'P001': -1.0}), 'P072': (120.76, {'P059': 1.0, 'P043': -0.25}), 'P073': (14.9, {'P044': 2.0, 'P003': 2.0, 'P022': 0.25, 'P012': 1.5}), 'P074': (0.0, {'P057': 1.5, 'P007': 2.0, 'P016': 1.0}), 'P075': (25.67, {'P038': 1.0, 'P028': 2.0, 'P014': 0.5}), 'P076': (10.0, {'P011': 0.25, 'P046': 2.0, 'P027': 1.5, 'P060': 2.0, 'P009': 0.5}), 'P077': (0.0, {'P065': 1.5}), 'P078': (38.0, {'P056': 0.25, 'P021': 1.5, 'P036': 1.5, 'P011': 0.25}), 'P079': (10.0, {'P018': 2.0, 'P005': 1.5, 'P024': 2.0, 'P072': 2.0}), 'P080': (0.0, {'P074': 3.0}), 'P081': (21.85, {'P012': 0.5, 'P023': 0.25}), 'P082': (10.12, {'P046': 1.0, 'P024': 1.5, 'P023': 0.5, 'P010': 0.5, 'P018': 0.5}), 'P083': (0.0, {'P024': 2.0}), 'P084': (0.0, {'P024': 0.25, 'P010': 1.0, 'P028': 1.0, 'P030': 0.25, 'P039': 0.25}), 'P085': (49.24, {'P021': 1.0, 'P012': 2.0, 'P041': 2.0}), 'P086': (3.93, {'P084': 1.0, 'P054': 2.0, 'P016': 2.0}), 'P087': (0.0, {'P081': 3.0}), 'P088': (15.25, {'P045': 1.0, 'P010': -0.25}), 'P089': (0.0, {'P022': 0.5}), 'P090': (8.49, {'P070': 1.5, 'P080': 1.0}), 'P091': (47.24, {'P020': 2.0, 'P030': 0.5, 'P087': 1.0}), 'P092': (0.0, {'P002': 0.5, 'P050': 1.0}), 'P093': (290.26, {'P027': 1.0, 'P019': -0.5}), 'P094': (0.0, {'P008': 0.5, 'P038': 1.0, 'P010': 0.5, 'P045': 1.5, 'P006': 0.5}), 'P095': (0.0, {'P094': 0.5, 'P009': 0.25, 'P015': 0.25, 'P017': 1.0}), 'P096': (0.0, {'P065': 0.25, 'P002': 0.5, 'P027': 1.5, 'P013': 2.0, 'P068': 2.0}), 'P097': (90.16, {'P019': 1.0, 'P030': -0.5}), 'P098': (0.0, {'P050': 0.5, 'P002': 0.25, 'P028': 2.0}), 'P099': (0.0, {'P027': 3.0}), 'P100': (0.0, {'P074': 1.0, 'P083': 2.0, 'P008': 0.5}), 'P101': (0.0, {'P044': 3.0}), 'P102': (0.0, {'P021': 1.0, 'P028': 0.5, 'P042': 0.5, 'P015': 1.0}), 'P103': (0.0, {'P070': 0.25, 'P004': 0.25, 'P029': 0.5}), 'P104': (20.05, {'P003': 0.5, 'P028': 2.0}), 'P105': (127.18, {'P029': 1.0, 'P005': -0.5}), 'P106': (16.31, {'P084': 1.0, 'P028': -0.5}), 'P107': (473.71, {'P027': 1.0, 'P105': -0.5}), 'P108': (45.3, {'P064': 2.0, 'P103': 0.5, 'P026': 0.5, 'P063': 1.0}), 'P109': (0.0, {'P091': 0.25, 'P019': 1.0, 'P015': 2.0, 'P010': 1.5}), 'P110': (0.0, {'P029': 2.0, 'P066': 2.0, 'P023': 2.0}), 'P111': (0.0, {'P091': 0.25, 'P093': 0.5, 'P004': 1.5, 'P021': 0.5}), 'P112': (0.0, {'P029': 1.0, 'P016': 1.5, 'P019': 0.5, 'P014': 0.5, 'P008': 0.25}), 'P113': (35.82, {'P023': 1.5, 'P009': 0.5, 'P004': 1.5, 'P030': 0.5}), 'P114': (206.79, {'P003': 1.0, 'P006': -0.5}), 'P115': (0.0, {'P032': 2.0}), 'P116': (41.0, {'P008': 0.5, 'P051': 0.25, 'P046': 1.0, 'P035': 1.5}), 'P117': (43.0, {'P010': 1.5, 'P001': 1.0, 'P008': 2.0, 'P017': 1.5, 'P040': 0.5}), 'P118': (517.49, {'P090': 1.0, 'P096': -0.25}), 'P119': (2.98, {'P021': 2.0, 'P012': 1.0, 'P014': 0.25, 'P076': 2.0, 'P006': 0.25}), 'P120': (0.0, {'P098': 1.5, 'P009': 0.25}), 'P121': (276.69, {'P083': 1.0, 'P021': -0.5}), 'P122': (0.0, {'P075': 2.0, 'P004': 0.25, 'P026': 0.5, 'P107': 1.5}), 'P123': (0.0, {'P044': 2.0, 'P115': 0.25, 'P025': 1.0}), 'P124': (0.0, {'P073': 1.5}), 'P125': (0.0, {'P011': 0.5, 'P020': 1.0, 'P013': 2.0, 'P010': 2.0}), 'P126': (0.0, {'P024': 0.25, 'P004': 0.25}), 'P127': (0.0, {'P003': 2.0, 'P018': 1.0, 'P005': 0.5}), 'P128': (118.64, {'P025': 1.0, 'P004': -0.25}), 'P129': (0.0, {'P095': 1.5}), 'P130': (0.0, {'P023': 1.5}), 'P131': (0.0, {'P052': 0.5}), 'P132': (0.5, {'P021': 1.0, 'P068': 1.5, 'P010': 2.0, 'P069': 2.0, 'P018': 0.5}), 'P133': (0.0, {'P019': 1.0, 'P093': 1.5}), 'P134': (35.5, {'P015': 1.0, 'P021': 2.0, 'P003': 1.5, 'P011': 0.5}), 'P135': (20.880000000000003, {'P010': 0.25, 'P013': 2.0, 'P029': 0.25, 'P007': 2.0, 'P027': 2.0}), 'P136': (0.0, {'P019': 0.25, 'P064': 0.25}), 'P137': (0.0, {'P025': 1.0, 'P038': 0.5, 'P062': 0.5, 'P043': 1.5}), 'P138': (24.45, {'P009': 1.0, 'P007': 0.25, 'P017': 2.0}), 'P139': (0.0, {'P126': 0.5, 'P014': 2.0, 'P030': 2.0, 'P005': 1.5}), 'P140': (13051.7, {'P109': 1.0, 'P069': -0.5}), 'P141': (0.0, {'P018': 3.0}), 'P142': (8.18, {'P102': 1.0, 'P028': -0.25}), 'P143': (0.0, {'P105': 2.0}), 'P144': (0.0, {'P078': 2.0, 'P139': 0.5, 'P053': 0.25, 'P017': 1.0}), 'P145': (0.0, {'P017': 0.25, 'P081': 0.25, 'P023': 1.5, 'P053': 0.25}), 'P146': (0.0, {'P014': 3.0}), 'P147': (0.0, {'P132': 0.25, 'P105': 0.5, 'P074': 1.5, 'P017': 0.5, 'P086': 1.5}), 'P148': (5.24, {'P028': 0.5, 'P099': 1.5, 'P010': 1.0}), 'P149': (0.0, {'P120': 0.5, 'P008': 1.0, 'P018': 2.0, 'P020': 2.0}), 'P150': (1841.05, {'P039': 1.0, 'P082': -1.0}), 'P151': (12664.5, {'P013': 1.0, 'P079': -0.5}), 'P152': (0.0, {'P111': 2.0}), 'P153': (5.0, {'P063': 0.5}), 'P154': (0.0, {'P018': 1.0, 'P110': 0.25, 'P026': 1.5, 'P145': 1.0}), 'P155': (0.0, {'P001': 0.25, 'P006': 1.0, 'P012': 0.5, 'P005': 1.5}), 'P156': (11.37, {'P002': 1.0, 'P008': 0.25, 'P021': 0.5}), 'P157': (5660.02, {'P001': 1.0, 'P153': -1.0}), 'P158': (0.0, {'P067': 3.0}), 'P159': (21.26, {'P005': 1.0, 'P015': 0.25, 'P016': 1.0, 'P007': 1.5, 'P082': 0.5}), 'P160': (22.4, {'P151': 1.0, 'P014': -0.5}), 'P161': (10.72, {'P016': 1.0, 'P097': 1.5, 'P021': 1.0}), 'P162': (48.29, {'P150': 0.5, 'P089': 1.5}), 'P163': (12.17, {'P111': 1.0, 'P058': 1.5, 'P018': 1.0, 'P025': 1.5, 'P026': 0.5}), 'P164': (0.0, {'P007': 2.0}), 'P165': (103.56, {'P009': 1.0, 'P030': -0.5}), 'P166': (0.0, {'P015': 2.0, 'P033': 1.0}), 'P167': (5.0, {'P003': 0.25, 'P024': 1.0}), 'P168': (24.75, {'P115': 1.0, 'P012': 1.5, 'P005': 0.25, 'P003': 0.25, 'P004': 2.0}), 'P169': (1517.21, {'P106': 1.0, 'P043': -0.5}), 'P170': (43.01, {'P160': 0.25, 'P142': 1.5, 'P027': 1.5}), 'P171': (0.0, {'P009': 0.25, 'P025': 1.0, 'P127': 1.0, 'P023': 0.25, 'P140': 1.0}), 'P172': (0.0, {'P009': 0.25, 'P112': 1.5, 'P024': 1.5}), 'P173': (0.0, {'P119': 1.0, 'P131': 1.0, 'P112': 1.0, 'P023': 0.5}), 'P174': (4.61, {'P006': 1.0, 'P014': 0.25, 'P013': 1.0, 'P016': 1.5, 'P113': 1.5}), 'P175': (0.0, {'P077': 1.5}), 'P176': (0.0, {'P118': 1.0, 'P006': 1.0, 'P051': 0.5}), 'P177': (0.0, {'P018': 0.25, 'P004': 0.5}), 'P178': (130.42, {'P020': 1.0, 'P002': -0.25}), 'P179': (0.0, {'P036': 0.5}), 'P180': (210.25, {'P003': 1.0, 'P146': -0.25}), 'P181': (0.0, {'P013': 1.5, 'P012': 2.0}), 'P182': (0.0, {'P006': 1.5, 'P076': 1.0, 'P003': 1.5, 'P090': 2.0}), 'P183': (232.93, {'P023': 1.0, 'P180': -0.25}), 'P184': (681.55, {'P008': 1.0, 'P011': -1.0}), 'P185': (25.95, {'P016': 0.25, 'P072': 0.25, 'P030': 1.0, 'P074': 2.0, 'P023': 1.5}), 'P186': (0.0, {'P021': 2.0}), 'P187': (0.0, {'P009': 0.5, 'P005': 0.5, 'P002': 0.25, 'P027': 2.0, 'P046': 0.25}), 'P188': (0.0, {'P001': 1.0, 'P125': 1.0, 'P011': 0.25, 'P025': 1.0}), 'P189': (0.0, {'P005': 0.5, 'P003': 0.5, 'P098': 2.0, 'P021': 1.0, 'P185': 0.5}), 'P190': (0.0, {'P068': 1.0, 'P027': 1.0}), 'P191': (0.0, {'P026': 0.25, 'P176': 1.5}), 'P192': (0.0, {'P021': 3.0}), 'P193': (0.0, {'P018': 1.5, 'P097': 0.5, 'P184': 1.5, 'P118': 1.5, 'P162': 2.0}), 'P194': (0.0, {'P006': 1.0, 'P030': 2.0, 'P026': 1.0, 'P015': 1.0, 'P029': 1.5}), 'P195': (109.11, {'P003': 1.0, 'P030': -0.5}), 'P196': (0.0, {'P016': 0.5}), 'P197': (0.0, {'P098': 0.5}), 'P198': (0.0, {'P001': 0.5, 'P004': 0.5, 'P076': 2.0}), 'P199': (0.0, {'P009': 1.0, 'P017': 0.25, 'P005': 1.5, 'P006': 1.5, 'P047': 1.5}), 'P200': (0.0, {'P177': 0.5, 'P011': 2.0, 'P084': 0.25, 'P001': 0.5, 'P021': 1.0})}
CUSTOMER_TYPES = {
    "AU3P": "smart", "CJ4N": "dumb", "DQ2W": "dumb", "GY8M": "normal",
    "HV6S": "normal", "KM7Q": "normal", "NB5T": "normal", "PL9D": "normal",
    "RT3B": "dumb", "SF7C": "normal", "WX2F": "smart", "ZE1K": "smart",
}
PARAMS = {'base_offset': 0.0, 'minimum_expected_edge': 0.004, 'max_order_risk': 400.0, 'interval_risk_budget': 4500.0, 'quote_limit_fraction': 0.90, 'volume_bonus': 0.28, 'notional_bonus_rate': 1.0e-05, 'notional_bonus_cap': 0.55, 'pnl_weight': 1.0, 'adapt_step': 0.015, 'adapt_min': -0.25, 'adapt_max': 0.15, 'entry_z': 1.15, 'exit_z': 0.60, 'arb_horizon_ticks': 10, 'arb_min_edge': 0.01, 'package_limit_fraction': 0.90, 'max_package_units': 4, 'package_scale': 1.25, 'inventory_risk': 0.15, 'drawdown_scale': 20000.0, 'max_loss_hurdle': 0.025}
PHI = 0.931
BASE_REL_VOL = 0.0015
P025_REL_VOL = 0.0023
RAND_PRODUCTS = frozenset('P031 P032 P036 P042 P053 P054 P055 P056 P064 P065 P067 P076 P078 P079 P099 P101 P108 P116 P117 P132 P134 P135 P153 P160 P163 P167 P173 P180 P183 P196'.split())


def _num(value, default=0.0):
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _clip(x, low, high):
    return max(low, min(high, x))


def _package_block(weights):
    """Smallest whole child quantity that makes every parent hedge a whole lot."""
    block = 1
    for weight in weights.values():
        denom = next((d for d in (1, 2, 4, 8, 16)
                      if abs(weight * d - round(weight * d)) < 1e-9), 16)
        block = block * denom // math.gcd(block, denom)
    return block


class Dealer:
    def __init__(self, **kwargs):
        self.cfg = dict(PARAMS)
        for key, value in kwargs.items():
            if key in self.cfg:
                self.cfg[key] = value
        self.last_prices = {}
        self.last_version = None
        self.var = {}
        self.momentum = {}
        self.offset_adj = {}
        self.pending_quote = {}
        self.package_targets = {}
        self.forecast_cache = {}
        self.win_bins = {}

    def _observe(self, market):
        prices = market.get("prices") or {}
        version = market.get("price_version")
        if isinstance(version, int) and isinstance(self.last_version, int) and version < self.last_version:
            # A new session may reuse the same Dealer object; discard prior-session learning.
            self.last_prices = {}
            self.var = {}
            self.momentum = {}
            self.offset_adj = {}
            self.pending_quote = {}
            self.package_targets = {}
            self.win_bins = {}
            self.last_version = None
        if version == self.last_version:
            return
        self.forecast_cache = {}
        if self.last_prices:
            for pid, raw in prices.items():
                price = _num(raw)
                old = _num(self.last_prices.get(pid))
                if price > 0 and old > 0:
                    r = price / old - 1.0
                    oldvar = self.var.get(pid, (P025_REL_VOL if pid == "P025" else BASE_REL_VOL) ** 2)
                    self.var[pid] = 0.96 * oldvar + 0.04 * r * r
                    self.momentum[pid] = 0.85 * self.momentum.get(pid, 0.0) + 0.15 * r
        self.last_prices = {pid: _num(v) for pid, v in prices.items()}
        self.last_version = version

    def _sigma(self, pid, price):
        base = P025_REL_VOL if pid == "P025" else BASE_REL_VOL
        rel = math.sqrt(max(1.0e-10, self.var.get(pid, base * base)))
        return max(0.01, price * rel)

    def _implied(self, pid, prices):
        rule = FORMULAS.get(pid)
        if not rule:
            return _num(prices.get(pid))
        const, weights = rule
        return const + sum(w * _num(prices.get(parent)) for parent, w in weights.items())

    def _forecast(self, pid, prices, depth=0):
        if depth == 0 and pid in self.forecast_cache:
            return self.forecast_cache[pid]
        price = _num(prices.get(pid))
        if price <= 0 or depth > 14:
            return price
        rule = FORMULAS.get(pid)
        if not rule:
            # The only strong directional exception in the supplied history is P025.
            if pid == "P025":
                forecast = price + price * _clip(0.35 * self.momentum.get(pid, 0.0), -0.0015, 0.0015)
            else:
                forecast = price
            if depth == 0:
                self.forecast_cache[pid] = forecast
            return forecast
        const, weights = rule
        implied = const + sum(w * _num(prices.get(parent)) for parent, w in weights.items())
        parent_forecast = const + sum(w * self._forecast(parent, prices, depth + 1)
                                      for parent, w in weights.items())
        basis = price - implied
        forecast = parent_forecast + PHI * basis
        if depth == 0:
            self.forecast_cache[pid] = forecast
        return forecast

    def _edge_signal(self, order, price, prices):
        future = self._forecast(order["product_id"], prices)
        # For a customer BUY we sell; for a customer SELL we buy.
        return (price - future) if order["side"] == "BUY" else (future - price)

    def _limits(self, spec, interval=True):
        """Use the active intrainterval cap while trading; settlement cap for carry."""
        prefix = "interval_max_" if interval else "max_"

        def get_limit(side):
            value = spec.get(prefix + side)
            if value is None:
                value = spec.get("max_" + side)
            if value is None:
                return None
            return max(0.0, _num(value))

        return get_limit("long"), get_limit("short")

    def quote(self, orders, market, portfolio):
        self._observe(market)
        prices = market.get("prices") or {}
        products = market.get("products") or {}
        positions = portfolio.get("positions") or {}
        if market.get("closing"):
            return {o.get("order_id"): None for o in orders if o.get("order_id") is not None}

        reserved_buy, reserved_sell = {}, {}
        interval_risk = 0.0
        answer = {}
        for order in orders:
            oid = order.get("order_id")
            pid = order.get("product_id")
            side = order.get("side")
            spec = products.get(pid) or {}
            price = _num(prices.get(pid))
            qty = _num(order.get("quantity"))
            if oid is None:
                continue
            answer[oid] = None
            if price <= 0 or qty <= 0 or side not in ("BUY", "SELL") or not spec:
                continue

            pos = _num(positions.get(pid))
            long_lim, short_lim = self._limits(spec, interval=True)
            safety = self.cfg["quote_limit_fraction"]
            if side == "SELL":  # customer sells; dealer buys
                room = (long_lim * safety - pos - reserved_buy.get(pid, 0.0)) if long_lim is not None else qty
            else:  # customer buys; dealer sells
                room = (short_lim * safety + pos - reserved_sell.get(pid, 0.0)) if short_lim is not None else qty
            if qty > max(0.0, room) + 1e-9:
                continue

            tick = max(0.01, _num(spec.get("tick_size"), 0.01))
            fee = max(0.0, _num(spec.get("fee_per_unit")))
            signal = self._edge_signal(order, price, prices)
            ctype = CUSTOMER_TYPES.get(order.get("customer_id"), "normal")
            # Customer labels are weak; only apply a small risk adjustment.
            toxic = self._sigma(pid, price) * (0.025 if ctype == "smart" else (-0.008 if ctype == "dumb" else 0.0))
            signal -= toxic

            vol_risk = qty * self._sigma(pid, price)
            if vol_risk > self.cfg["max_order_risk"]:
                continue
            if interval_risk + vol_risk > self.cfg["interval_risk_budget"]:
                continue

            signed_qty = qty if side == "SELL" else -qty
            post_pos = pos + signed_qty
            inv_cap = max(qty, long_lim or 0.0, short_lim or 0.0, 1.0)
            inventory_cost = self.cfg["inventory_risk"] * self._sigma(pid, price) * (
                (post_pos / inv_cap) ** 2 - (pos / inv_cap) ** 2
            )
            running_pnl = _num(portfolio.get("pnl"))
            loss_hurdle = min(
                self.cfg["max_loss_hurdle"],
                max(0.0, -running_pnl) / self.cfg["drawdown_scale"],
            )
            required_edge = self.cfg["minimum_expected_edge"] + loss_hurdle
            if inventory_cost < 0.0:
                required_edge = max(0.0, required_edge + inventory_cost / max(qty, 1.0))

            tier = 0 if price < 433.0 else (1 if price < 1311.0 else 2)
            qbin = 0 if qty <= 2 else (1 if qty <= 4 else 2)
            adapt_key = (tier, qbin, side)
            base = self.cfg["base_offset"] + self.offset_adj.get(adapt_key, 0.0)
            offsets = (-0.25, -0.20, -0.15, -0.10, -0.05, 0.0,
                       0.02, 0.05, 0.10, 0.15, 0.20, 0.25)
            candidates = sorted(set(round(_clip(base + d, -0.25, 0.25), 2) for d in offsets))

            best_u, best_px, best_edge, best_key = 0.0, None, None, None
            for offset in candidates:
                raw = price + offset if side == "BUY" else price - offset
                qprice = round_quote(raw, tick, side)
                actual_offset = (qprice - price) if side == "BUY" else (price - qprice)

                # Prior favors quotes through mid and discounts quotes competitors can beat.
                x = _clip(12.0 * actual_offset, -30.0, 30.0)
                prior = 1.0 / (1.0 + math.exp(x))
                key = (tier, qbin, side, int(round(actual_offset / 0.05)))
                n, wins = self.win_bins.get(key, (0, 0))
                prior_n = 8.0
                fill_prob = (wins + prior_n * prior) / (n + prior_n)
                fill_prob = _clip(fill_prob, 0.02, 0.98)

                net_edge = actual_offset + signal - fee - inventory_cost / max(qty, 1.0)
                if net_edge < required_edge:
                    continue

                # Reward both count and notional; size is included in traded notional.
                volume_value = self.cfg["volume_bonus"] + min(
                    self.cfg["notional_bonus_cap"],
                    qty * price * self.cfg["notional_bonus_rate"],
                )
                utility = fill_prob * (
                    self.cfg["pnl_weight"] * net_edge * qty + volume_value
                )
                if utility > best_u:
                    best_u, best_px, best_edge, best_key = utility, qprice, actual_offset, key

            if best_px is not None:
                answer[oid] = best_px
                if side == "SELL":
                    reserved_buy[pid] = reserved_buy.get(pid, 0.0) + qty
                else:
                    reserved_sell[pid] = reserved_sell.get(pid, 0.0) + qty
                interval_risk += vol_risk
                self.pending_quote[oid] = (pid, side, best_edge, best_key)
        return answer

    def on_customer_result(self, result):
        oid = result.get("order_id")
        info = self.pending_quote.pop(oid, None)
        if info is None:
            return
        pid, side, _, win_key = info
        n, wins = self.win_bins.get(win_key, (0, 0))
        traded = bool(result.get("traded"))
        self.win_bins[win_key] = (n + 1, wins + int(traded))

        # If this quote bucket loses too often, move closer to the customer.
        key = win_key[:3]
        total_n = total_wins = 0
        for observed_key, (count, won_count) in self.win_bins.items():
            if observed_key[:3] == key:
                total_n += count
                total_wins += won_count
        rate = total_wins / max(total_n, 1)
        target = 0.28
        if total_n < 5:
            shift = -self.cfg["adapt_step"] if not traded else 0.0
        elif rate < target:
            shift = -self.cfg["adapt_step"]
        elif rate > target + 0.12:
            shift = self.cfg["adapt_step"]
        else:
            shift = 0.0
        self.offset_adj[key] = _clip(
            self.offset_adj.get(key, 0.0) + shift,
            self.cfg["adapt_min"],
            self.cfg["adapt_max"],
        )

    def _desired_positions(self, market):
        prices = market.get("prices") or {}
        products = market.get("products") or {}
        desired = {pid: 0.0 for pid in prices}
        candidates = []
        entry_z = self.cfg["entry_z"]
        exit_z = self.cfg["exit_z"]
        for pid, (const, weights) in FORMULAS.items():
            if pid in RAND_PRODUCTS:
                self.package_targets[pid] = 0
                continue
            price = _num(prices.get(pid))
            if price <= 0 or pid not in products:
                self.package_targets[pid] = 0
                continue
            implied = const + sum(w * _num(prices.get(parent)) for parent, w in weights.items())
            basis = price - implied
            sigma = max(_num(products[pid].get("tick_size"), 0.01), price * 0.0005)
            z = basis / sigma
            old_target = self.package_targets.get(pid, 0)
            if old_target and z * old_target <= 0 and abs(z) >= exit_z:
                required_z = exit_z
            else:
                required_z = entry_z
            if abs(z) < required_z:
                self.package_targets[pid] = 0
                continue
            fee_pkg = max(0.0, _num(products[pid].get("fee_per_unit")))
            for parent, w in weights.items():
                fee_pkg += abs(w) * max(0.0, _num((products.get(parent) or {}).get("fee_per_unit")))
            expected_gross = abs(basis) * (1.0 - PHI ** self.cfg["arb_horizon_ticks"])
            net = expected_gross - 2.0 * fee_pkg
            if net <= self.cfg["arb_min_edge"]:
                self.package_targets[pid] = 0
                continue
            score = (abs(z) - required_z) + min(5.0, net / max(fee_pkg, 0.01))
            candidates.append((score, pid, basis, weights, net))
        candidates.sort(reverse=True)
        for score, pid, basis, weights, net in candidates:
            spec = products[pid]
            max_long, max_short = self._limits(spec, interval=False)
            cap = min(max_long if max_long is not None else 5.0,
                      max_short if max_short is not None else 5.0)
            cap = max(0.0, cap * self.cfg["package_limit_fraction"])
            block = _package_block(weights)
            qcap = min(self.cfg["max_package_units"], int(cap))
            qcap = (qcap // block) * block
            if qcap <= 0:
                self.package_targets[pid] = 0
                continue
            raw_mag = max(block, int((abs(basis) / max(_num(prices[pid]) * 0.0005, 0.01)
                                      - self.cfg["entry_z"] + 0.75) * self.cfg["package_scale"]))
            mag = min(qcap, (raw_mag // block) * block)
            if mag < block:
                self.package_targets[pid] = 0
                continue
            q = -int(math.copysign(mag, basis))
            legs = {pid: float(q)}
            for parent, w in weights.items():
                legs[parent] = legs.get(parent, 0.0) - q * w
            scale = 1.0
            for leg, delta in legs.items():
                pspec = products.get(leg) or {}
                lim_l, lim_s = self._limits(pspec, interval=False)
                lim_l = (lim_l if lim_l is not None else 5.0) * self.cfg["package_limit_fraction"]
                lim_s = (lim_s if lim_s is not None else 5.0) * self.cfg["package_limit_fraction"]
                current = desired.get(leg, 0.0)
                if delta > 0:
                    scale = min(scale, max(0.0, lim_l - current) / delta)
                elif delta < 0:
                    scale = min(scale, max(0.0, lim_s + current) / (-delta))
            units = int(mag * scale)
            units = (units // block) * block
            if units <= 0:
                self.package_targets[pid] = 0
                continue
            q = -int(math.copysign(units, basis))
            self.package_targets[pid] = q
            desired[pid] += q
            for parent, w in weights.items():
                desired[parent] = desired.get(parent, 0.0) - q * w
        return desired

    def hedge(self, market, portfolio):
        self._observe(market)
        positions = portfolio.get("positions") or {}
        products = market.get("products") or {}
        if market.get("closing"):
            target = {pid: 0.0 for pid in positions}
        else:
            target = self._desired_positions(market)
        trades = []
        for pid, current in positions.items():
            spec = products.get(pid) or {}
            if not spec.get("tradable_against_exchange", True):
                continue
            delta = _num(target.get(pid)) - _num(current)
            qty = round_lot(abs(delta), _num(spec.get("lot_size"), 1.0))
            if qty <= 0:
                continue
            side = "BUY" if delta > 0 else "SELL"
            trades.append((pid, side, qty))
        return trades

