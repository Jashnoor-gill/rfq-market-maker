"""Round 4 dealer, volume-skewed variant: deep concession and caps, large favourable giveaway, PnL guard on. Rename to r4m1_round4.py to submit.

Fair value of every formula product = its published formula on the parents' live prices (rand at midpoint).
The live price deviates from that by a mean-reverting noise (AR(1), ~0.93 per tick, ~5 bps of price) that is
exactly zero at settlement.

quote():  every RFQ is quoted through the exchange price by a concession (default 0.20, adapted per price bucket
          from the winners' prices on RFQs we lost, bounded). On the favourable side (we would end up short a rich
          product or long a cheap one) part of the basis is given away too, so we win the inventory we want.
hedge():  a position book of basis trades hedged with direct parents (rand cancels). Every call: exit positions
          whose basis crossed zero, convert favourable customer fills into book positions (or flatten them),
          flatten everything else, then open new basis trades at |z| > z_entry up to the interval limits.
          In the closing window everything is cut to the settlement limits.
"""
import math

from rfq.sdk import round_lot, round_quote

# ---- settlement formulas: product -> ({parent: weight}, constant incl. rand midpoint). Generated offline. ----
FORMULAS = {
    "P031": ({"P025": 2, "P017": 1.5, "P026": 0.25}, 0),
    "P032": ({"P029": 0.5, "P013": 2, "P031": 0.25, "P012": 1.5, "P002": 0.25}, 77.09),
    "P033": ({"P002": 1.5}, 0),
    "P034": ({"P031": 2}, 0),
    "P035": ({"P014": 3}, 0),
    "P036": ({"P001": 1, "P024": -0.25}, 32.96),
    "P037": ({"P013": 1, "P009": 0.25, "P036": 1.5, "P028": 2, "P025": 2}, 0),
    "P038": ({"P022": 1, "P017": -0.5}, 203.15),
    "P039": ({"P006": 0.5, "P025": 1.5, "P011": 0.5, "P037": 2, "P015": 2}, 5.38),
    "P040": ({"P009": 2, "P005": 0.5, "P010": 0.5}, 31.39),
    "P041": ({"P033": 0.5}, 0),
    "P042": ({"P021": 1.5, "P029": 0.5, "P041": 2}, 25),
    "P043": ({"P018": 1.5, "P006": 2, "P019": 1, "P037": 0.25}, 28.03),
    "P044": ({"P016": 1, "P037": -0.25}, 706.93),
    "P045": ({"P042": 2, "P024": 1, "P017": 2}, 24.89),
    "P046": ({"P030": 1, "P024": -1}, 248.32),
    "P047": ({"P031": 1, "P030": -0.5}, 49.5),
    "P048": ({"P041": 0.25, "P002": 1.5}, 0),
    "P049": ({"P042": 1.5, "P045": 0.5}, 0),
    "P050": ({"P031": 1, "P034": -1}, 2538.77),
    "P051": ({"P040": 0.25, "P036": 0.25, "P048": 0.25, "P003": 1.5, "P050": 0.25}, 0),
    "P052": ({"P017": 1, "P035": 1.5, "P008": 1, "P039": 0.25}, 0),
    "P053": ({"P010": 1, "P036": 1.5}, 0),
    "P054": ({"P028": 1.5}, 0),
    "P055": ({"P035": 0.5}, 0),
    "P056": ({"P046": 3}, 10),
    "P057": ({"P049": 1, "P001": -1}, 404.57),
    "P058": ({"P045": 2, "P027": 0.5, "P007": 1, "P016": 1.5, "P023": 0.5}, 34.11),
    "P059": ({"P054": 0.25, "P045": 2, "P006": 2}, 0),
    "P060": ({"P029": 0.5, "P054": 1.5, "P046": 2}, 0),
    "P061": ({"P040": 1, "P057": -0.5}, 3292.54),
    "P062": ({"P012": 1, "P020": -1}, 367.8),
    "P063": ({"P035": 1, "P051": -1}, 3510.42),
    "P064": ({"P011": 0.25, "P004": 0.5, "P017": 0.5}, 0.5),
    "P065": ({"P025": 2}, 0),
    "P066": ({"P009": 1, "P023": -0.25}, 117.17),
    "P067": ({"P046": 1, "P033": -0.5}, 377.28),
    "P068": ({"P017": 0.5, "P034": 1.5, "P035": 0.5}, 0),
    "P069": ({"P050": 3}, 0),
    "P070": ({"P004": 1.5}, 0),
    "P071": ({"P002": 1, "P001": -1}, 745.71),
    "P072": ({"P059": 1, "P043": -0.25}, 120.76),
    "P073": ({"P044": 2, "P003": 2, "P022": 0.25, "P012": 1.5}, 14.9),
    "P074": ({"P057": 1.5, "P007": 2, "P016": 1}, 0),
    "P075": ({"P038": 1, "P028": 2, "P014": 0.5}, 25.67),
    "P076": ({"P011": 0.25, "P046": 2, "P027": 1.5, "P060": 2, "P009": 0.5}, 10),
    "P077": ({"P065": 1.5}, 0),
    "P078": ({"P056": 0.25, "P021": 1.5, "P036": 1.5, "P011": 0.25}, 38),
    "P079": ({"P018": 2, "P005": 1.5, "P024": 2, "P072": 2}, 10),
    "P080": ({"P074": 3}, 0),
    "P081": ({"P012": 0.5, "P023": 0.25}, 21.85),
    "P082": ({"P046": 1, "P024": 1.5, "P023": 0.5, "P010": 0.5, "P018": 0.5}, 10.12),
    "P083": ({"P024": 2}, 0),
    "P084": ({"P024": 0.25, "P010": 1, "P028": 1, "P030": 0.25, "P039": 0.25}, 0),
    "P085": ({"P021": 1, "P012": 2, "P041": 2}, 49.24),
    "P086": ({"P084": 1, "P054": 2, "P016": 2}, 3.93),
    "P087": ({"P081": 3}, 0),
    "P088": ({"P045": 1, "P010": -0.25}, 15.25),
    "P089": ({"P022": 0.5}, 0),
    "P090": ({"P070": 1.5, "P080": 1}, 8.49),
    "P091": ({"P020": 2, "P030": 0.5, "P087": 1}, 47.24),
    "P092": ({"P002": 0.5, "P050": 1}, 0),
    "P093": ({"P027": 1, "P019": -0.5}, 290.26),
    "P094": ({"P008": 0.5, "P038": 1, "P010": 0.5, "P045": 1.5, "P006": 0.5}, 0),
    "P095": ({"P094": 0.5, "P009": 0.25, "P015": 0.25, "P017": 1}, 0),
    "P096": ({"P065": 0.25, "P002": 0.5, "P027": 1.5, "P013": 2, "P068": 2}, 0),
    "P097": ({"P019": 1, "P030": -0.5}, 90.16),
    "P098": ({"P050": 0.5, "P002": 0.25, "P028": 2}, 0),
    "P099": ({"P027": 3}, 0),
    "P100": ({"P074": 1, "P083": 2, "P008": 0.5}, 0),
    "P101": ({"P044": 3}, 0),
    "P102": ({"P021": 1, "P028": 0.5, "P042": 0.5, "P015": 1}, 0),
    "P103": ({"P070": 0.25, "P004": 0.25, "P029": 0.5}, 0),
    "P104": ({"P003": 0.5, "P028": 2}, 20.05),
    "P105": ({"P029": 1, "P005": -0.5}, 127.18),
    "P106": ({"P084": 1, "P028": -0.5}, 16.31),
    "P107": ({"P027": 1, "P105": -0.5}, 473.71),
    "P108": ({"P064": 2, "P103": 0.5, "P026": 0.5, "P063": 1}, 45.3),
    "P109": ({"P091": 0.25, "P019": 1, "P015": 2, "P010": 1.5}, 0),
    "P110": ({"P029": 2, "P066": 2, "P023": 2}, 0),
    "P111": ({"P091": 0.25, "P093": 0.5, "P004": 1.5, "P021": 0.5}, 0),
    "P112": ({"P029": 1, "P016": 1.5, "P019": 0.5, "P014": 0.5, "P008": 0.25}, 0),
    "P113": ({"P023": 1.5, "P009": 0.5, "P004": 1.5, "P030": 0.5}, 35.82),
    "P114": ({"P003": 1, "P006": -0.5}, 206.79),
    "P115": ({"P032": 2}, 0),
    "P116": ({"P008": 0.5, "P051": 0.25, "P046": 1, "P035": 1.5}, 41),
    "P117": ({"P010": 1.5, "P001": 1, "P008": 2, "P017": 1.5, "P040": 0.5}, 43),
    "P118": ({"P090": 1, "P096": -0.25}, 517.49),
    "P119": ({"P021": 2, "P012": 1, "P014": 0.25, "P076": 2, "P006": 0.25}, 2.98),
    "P120": ({"P098": 1.5, "P009": 0.25}, 0),
    "P121": ({"P083": 1, "P021": -0.5}, 276.69),
    "P122": ({"P075": 2, "P004": 0.25, "P026": 0.5, "P107": 1.5}, 0),
    "P123": ({"P044": 2, "P115": 0.25, "P025": 1}, 0),
    "P124": ({"P073": 1.5}, 0),
    "P125": ({"P011": 0.5, "P020": 1, "P013": 2, "P010": 2}, 0),
    "P126": ({"P024": 0.25, "P004": 0.25}, 0),
    "P127": ({"P003": 2, "P018": 1, "P005": 0.5}, 0),
    "P128": ({"P025": 1, "P004": -0.25}, 118.64),
    "P129": ({"P095": 1.5}, 0),
    "P130": ({"P023": 1.5}, 0),
    "P131": ({"P052": 0.5}, 0),
    "P132": ({"P021": 1, "P068": 1.5, "P010": 2, "P069": 2, "P018": 0.5}, 0.5),
    "P133": ({"P019": 1, "P093": 1.5}, 0),
    "P134": ({"P015": 1, "P021": 2, "P003": 1.5, "P011": 0.5}, 35.5),
    "P135": ({"P010": 0.25, "P013": 2, "P029": 0.25, "P007": 2, "P027": 2}, 20.88),
    "P136": ({"P019": 0.25, "P064": 0.25}, 0),
    "P137": ({"P025": 1, "P038": 0.5, "P062": 0.5, "P043": 1.5}, 0),
    "P138": ({"P009": 1, "P007": 0.25, "P017": 2}, 24.45),
    "P139": ({"P126": 0.5, "P014": 2, "P030": 2, "P005": 1.5}, 0),
    "P140": ({"P109": 1, "P069": -0.5}, 13051.7),
    "P141": ({"P018": 3}, 0),
    "P142": ({"P102": 1, "P028": -0.25}, 8.18),
    "P143": ({"P105": 2}, 0),
    "P144": ({"P078": 2, "P139": 0.5, "P053": 0.25, "P017": 1}, 0),
    "P145": ({"P017": 0.25, "P081": 0.25, "P023": 1.5, "P053": 0.25}, 0),
    "P146": ({"P014": 3}, 0),
    "P147": ({"P132": 0.25, "P105": 0.5, "P074": 1.5, "P017": 0.5, "P086": 1.5}, 0),
    "P148": ({"P028": 0.5, "P099": 1.5, "P010": 1}, 5.24),
    "P149": ({"P120": 0.5, "P008": 1, "P018": 2, "P020": 2}, 0),
    "P150": ({"P039": 1, "P082": -1}, 1841.05),
    "P151": ({"P013": 1, "P079": -0.5}, 12664.5),
    "P152": ({"P111": 2}, 0),
    "P153": ({"P063": 0.5}, 5),
    "P154": ({"P018": 1, "P110": 0.25, "P026": 1.5, "P145": 1}, 0),
    "P155": ({"P001": 0.25, "P006": 1, "P012": 0.5, "P005": 1.5}, 0),
    "P156": ({"P002": 1, "P008": 0.25, "P021": 0.5}, 11.37),
    "P157": ({"P001": 1, "P153": -1}, 5660.02),
    "P158": ({"P067": 3}, 0),
    "P159": ({"P005": 1, "P015": 0.25, "P016": 1, "P007": 1.5, "P082": 0.5}, 21.26),
    "P160": ({"P151": 1, "P014": -0.5}, 22.4),
    "P161": ({"P016": 1, "P097": 1.5, "P021": 1}, 10.72),
    "P162": ({"P150": 0.5, "P089": 1.5}, 48.29),
    "P163": ({"P111": 1, "P058": 1.5, "P018": 1, "P025": 1.5, "P026": 0.5}, 12.17),
    "P164": ({"P007": 2}, 0),
    "P165": ({"P009": 1, "P030": -0.5}, 103.56),
    "P166": ({"P015": 2, "P033": 1}, 0),
    "P167": ({"P003": 0.25, "P024": 1}, 5),
    "P168": ({"P115": 1, "P012": 1.5, "P005": 0.25, "P003": 0.25, "P004": 2}, 24.75),
    "P169": ({"P106": 1, "P043": -0.5}, 1517.21),
    "P170": ({"P160": 0.25, "P142": 1.5, "P027": 1.5}, 43.01),
    "P171": ({"P009": 0.25, "P025": 1, "P127": 1, "P023": 0.25, "P140": 1}, 0),
    "P172": ({"P009": 0.25, "P112": 1.5, "P024": 1.5}, 0),
    "P173": ({"P119": 1, "P131": 1, "P112": 1, "P023": 0.5}, 0),
    "P174": ({"P006": 1, "P014": 0.25, "P013": 1, "P016": 1.5, "P113": 1.5}, 4.61),
    "P175": ({"P077": 1.5}, 0),
    "P176": ({"P118": 1, "P006": 1, "P051": 0.5}, 0),
    "P177": ({"P018": 0.25, "P004": 0.5}, 0),
    "P178": ({"P020": 1, "P002": -0.25}, 130.42),
    "P179": ({"P036": 0.5}, 0),
    "P180": ({"P003": 1, "P146": -0.25}, 210.25),
    "P181": ({"P013": 1.5, "P012": 2}, 0),
    "P182": ({"P006": 1.5, "P076": 1, "P003": 1.5, "P090": 2}, 0),
    "P183": ({"P023": 1, "P180": -0.25}, 232.93),
    "P184": ({"P008": 1, "P011": -1}, 681.55),
    "P185": ({"P016": 0.25, "P072": 0.25, "P030": 1, "P074": 2, "P023": 1.5}, 25.95),
    "P186": ({"P021": 2}, 0),
    "P187": ({"P009": 0.5, "P005": 0.5, "P002": 0.25, "P027": 2, "P046": 0.25}, 0),
    "P188": ({"P001": 1, "P125": 1, "P011": 0.25, "P025": 1}, 0),
    "P189": ({"P005": 0.5, "P003": 0.5, "P098": 2, "P021": 1, "P185": 0.5}, 0),
    "P190": ({"P068": 1, "P027": 1}, 0),
    "P191": ({"P026": 0.25, "P176": 1.5}, 0),
    "P192": ({"P021": 3}, 0),
    "P193": ({"P018": 1.5, "P097": 0.5, "P184": 1.5, "P118": 1.5, "P162": 2}, 0),
    "P194": ({"P006": 1, "P030": 2, "P026": 1, "P015": 1, "P029": 1.5}, 0),
    "P195": ({"P003": 1, "P030": -0.5}, 109.11),
    "P196": ({"P016": 0.5}, 0),
    "P197": ({"P098": 0.5}, 0),
    "P198": ({"P001": 0.5, "P004": 0.5, "P076": 2}, 0),
    "P199": ({"P009": 1, "P017": 0.25, "P005": 1.5, "P006": 1.5, "P047": 1.5}, 0),
    "P200": ({"P177": 0.5, "P011": 2, "P084": 0.25, "P001": 0.5, "P021": 1}, 0),
}

BASE = ["P%03d" % i for i in range(1, 31)]
# products whose OWN settlement rule has a rand() term: a parent hedge cannot cancel their draw, so they are closed before settlement
RAND_PRODUCTS = {"P031", "P032", "P036", "P042", "P053", "P054", "P055", "P056", "P064", "P065", "P067", "P076", "P078", "P079", "P099", "P101", "P108", "P116", "P117", "P132", "P134", "P135", "P153", "P160", "P163", "P167", "P173", "P180", "P183", "P196"}


def _block(weights):
    """Smallest unit count that makes every parent leg a whole lot (weights are k/4)."""
    m = 1
    for w in weights.values():
        d = 4 if abs(w * 4 - round(w * 4)) < 1e-9 and abs(w * 2 - round(w * 2)) > 1e-9 else (2 if abs(w * 2 - round(w * 2)) < 1e-9 and abs(w - round(w)) > 1e-9 else 1)
        m = m * d // math.gcd(m, d)
    return m


BLOCK = {p: _block(f[0]) for p, f in FORMULAS.items()}


def limits(product, closing):
    """(long, short) limits that bind now."""
    if closing:
        return product.get("max_long"), product.get("max_short")
    return (product.get("interval_max_long", product.get("max_long")),
            product.get("interval_max_short", product.get("max_short")))


class Dealer:
    def __init__(self, concession=0.30, conc_min=0.25, conc_max=(0.50, 1.0, 3.0), fav_share=0.5, unfav_reversion=0.076,
                 max_through=0.25, z_entry=0.7, z_exit=0.0, keep_zmin=0.5, sd_bps_prior=5.0, prior_weight=2000.0,
                 ewma=0.995, adapt=True, win_rate_high=0.9, max_actions=190, arb=True, entries_per_call=60, min_edge_over_fee=3.0, pnl_guard=True, pnl_grace=1000.0, pnl_target=3000.0, conc_safe=0.05, grace_intervals=20, debug=False):
        self.c0 = float(concession)              # base concession through mid, price units
        self.conc_min = float(conc_min)
        cm = conc_max if isinstance(conc_max, (list, tuple)) else (conc_max, conc_max, conc_max)
        self.conc_max = {0: float(cm[0]), 1: float(cm[1]), 2: float(cm[2])}   # cap per price bucket
        self.fav_share = float(fav_share)        # share of the basis edge given away on the favourable side
        self.unfav_rev = float(unfav_reversion)  # expected one-tick reversion toward fair, per unit of basis
        self.max_through = float(max_through)    # never quote further than this AWAY from mid (eligibility)
        self.z_entry, self.z_exit, self.keep_zmin = float(z_entry), float(z_exit), float(keep_zmin)
        self.s2 = float(sd_bps_prior) ** 2 * float(prior_weight)   # pooled EWMA of basis^2 (bps^2)
        self.s2n = float(prior_weight)
        self.ewma = float(ewma)
        self.adapt = bool(adapt)
        self.win_rate_high = float(win_rate_high)
        self.max_actions = int(max_actions)
        self.arb = bool(arb)
        self.entries_per_call = int(entries_per_call)
        self.min_edge_over_fee = float(min_edge_over_fee)   # enter only if |basis| >= this x round-trip fee per unit
        self.pnl_guard = bool(pnl_guard)         # throttle concession by the session's running PnL
        self.pnl_grace = float(pnl_grace)        # PnL allowance before the throttle bites (concession = conc_safe at -grace)
        self.pnl_target = float(pnl_target)      # PnL at which the full adaptive concession is allowed
        self.conc_safe = float(conc_safe)        # concession used when the session has no profit to spend
        self.throttle = 1.0
        self.grace_intervals = float(grace_intervals)   # the PnL allowance fades to zero over this many intervals
        self.safe_now = self.conc_safe
        self.buckets = (300.0, 3000.0)           # price buckets: cheap / mid / expensive
        self.conc = {0: self.c0, 1: self.c0, 2: self.c0}
        self.results = {0: [], 1: [], 2: []}     # recent win(1)/loss(0) per bucket
        self.my_quotes = {}                      # order_id -> (product, side, ref, conc, bucket)
        self.book = {}                           # product -> {"u": units, "legs": {parent: units}, "b": entry basis}
        self.last_batch = []                     # trades sent in the last hedge call, for on_ack
        self.wins = self.losses = self.expired = 0
        self.debug = bool(debug)
        self.expected = None

    # ------------------------------------------------------------------ helpers
    def fair(self, p, prices):
        f = FORMULAS.get(p)
        if f is None:
            return prices[p]
        terms, const = f
        v = const
        for k, w in terms.items():
            pk = prices.get(k)
            if pk is None:
                return prices[p]          # a parent is missing: fall back to the live price
            v += w * pk
        return v

    def scale_bps(self):
        return math.sqrt(self.s2 / self.s2n) if self.s2n > 0 else 5.0

    def update_scale(self, prices):
        s, n = 0.0, 0
        for p in FORMULAS:
            if p in prices:
                fv = self.fair(p, prices)
                if fv > 0:
                    d = (prices[p] - fv) / fv * 1e4
                    s += d * d
                    n += 1
        if n:
            self.s2 = self.ewma * self.s2 + s
            self.s2n = self.ewma * self.s2n + n

    def bucket(self, price):
        return 0 if price < self.buckets[0] else (1 if price < self.buckets[1] else 2)

    def basis_z(self, p, prices):
        fv = self.fair(p, prices)
        b = prices[p] - fv
        sd = self.scale_bps() * 1e-4 * max(fv, 1e-9)
        return b, (b / sd if sd > 0 else 0.0), sd

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        prices = market["prices"]
        products = market["products"]
        positions = portfolio.get("positions", {})
        if self.pnl_guard:
            pnl = float(portfolio.get("pnl", 0.0) or 0.0)
            iv = float(market.get("interval_id", 1) or 1)
            grace = self.pnl_grace * max(0.0, 1.0 - iv / max(self.grace_intervals, 1.0))
            self.throttle = max(0.0, min(1.0, (pnl + grace) / max(self.pnl_target, 1e-9)))
            self.safe_now = self.conc_safe if (pnl >= 0.0 or iv <= self.grace_intervals) else 0.0
        else:
            self.throttle = 1.0
            self.safe_now = self.conc_safe
        quotes = {}
        for o in orders:
            try:
                self._quote_one(o, prices, products, positions, quotes)
            except Exception:
                continue
        return quotes

    def _quote_one(self, o, prices, products, positions, quotes):
        if True:
            p, side, q = o["product_id"], o["side"], float(o["quantity"])
            if p not in prices:
                return
            spec = products[p]
            tick = spec["tick_size"]
            ref = prices[p]
            b, z, sd = self.basis_z(p, prices)
            dq = -q if side == "BUY" else q                    # our position change if we win
            fav = (p in FORMULAS) and (dq * b < 0) and abs(z) >= self.keep_zmin
            bk = self.bucket(ref)
            conc = self.safe_now + self.throttle * (self.conc[bk] - self.safe_now)
            if fav:
                conc = conc + self.throttle * self.fav_share * abs(b)
            elif p in FORMULAS:
                conc = conc - self.unfav_rev * abs(b)           # flattening next tick pays part of the reversion
            conc = max(-self.max_through, conc)                 # never wider than max_through away from mid
            # sanity: do not take a position beyond twice the interval limit even if everything fills
            long_, short = limits(spec, False)
            pos = float(positions.get(p, 0.0))
            if (long_ is not None and pos + dq > 2 * long_) or (short is not None and pos + dq < -2 * short):
                quotes[o["order_id"]] = None
                return
            price = ref - conc if side == "BUY" else ref + conc
            if price <= 0:
                quotes[o["order_id"]] = None
                return
            price = round_quote(price, tick, side)
            quotes[o["order_id"]] = float(price)
            self.my_quotes[o["order_id"]] = (p, side, ref, conc, bk)

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            mine = self.my_quotes.pop(oid, None)
            if result.get("status") == "expired":
                self.expired += 1
                return
            if mine is None:
                return
            p, side, ref, conc, bk = mine
            if result.get("traded"):
                self.wins += 1
                self.results[bk].append(1)
            else:
                self.losses += 1
                self.results[bk].append(0)
                price = result.get("price")
                if self.adapt and price is not None:
                    rival = (ref - price) if side == "BUY" else (price - ref)   # rival's concession through mid
                    if rival > self.conc[bk] - 1e-9:
                        cap = self.conc_max[bk]
                        self.conc[bk] = min(cap, max(self.conc[bk], min(rival, cap)) + 0.01)
            hist = self.results[bk]
            if len(hist) > 40:
                del hist[:-40]
            if self.adapt and len(hist) >= 20 and sum(hist[-20:]) / 20.0 > self.win_rate_high:
                self.conc[bk] = max(self.conc_min, self.conc[bk] - 0.01)
                del hist[:]
        except Exception:
            pass

    def on_ack(self, ack):
        try:
            errors = ack.get("errors") or {}
            if ack.get("status") == "rejected":
                errors = {str(i): "x" for i in range(len(self.last_batch))}
            bad = set()
            for idx in errors:
                try:
                    bad.add(self.last_batch[int(idx)][0])
                except Exception:
                    continue
            if not bad:
                return
            # Anything touching a rejected product becomes a residual and is handled next call.
            for p in list(self.book):
                entry = self.book[p]
                if p in bad or any(k in bad for k in entry["legs"]):
                    del self.book[p]
        except Exception:
            pass

    # ------------------------------------------------------------------ hedging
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
        prices = market["prices"]
        products = market["products"]
        closing = bool(market.get("closing"))
        actual = {p: float(v) for p, v in portfolio.get("positions", {}).items()}
        if self.debug and self.expected is not None:
            diff = {p: (actual.get(p, 0.0), self.expected.get(p, 0.0)) for p in set(actual) | set(self.expected)
                    if abs(actual.get(p, 0.0) - self.expected.get(p, 0.0)) > 1e-9}
            if diff:
                print("HEDGE v%s diff (actual, expected):" % market.get("price_version"), dict(list(diff.items())[:6]), "n=%d" % len(diff))
        self.update_scale(prices)
        pos = dict(actual)                               # working net positions as trades are planned
        net = {}                                         # planned net trade per product
        # Gross commitments of the book per product: |own| + sum |legs into it|. Limits are applied to the
        # gross figure, so closing any subset of positions can never push a product beyond its limit.
        gross = {}
        for p, e in self.book.items():
            gross[p] = gross.get(p, 0.0) + abs(e["u"])
            for k, l in e["legs"].items():
                gross[k] = gross.get(k, 0.0) + abs(l)

        def tradable(p):
            return p in prices and products.get(p, {}).get("tradable_against_exchange", True)

        def add(p, units):
            if units:
                net[p] = net.get(p, 0.0) + units
                pos[p] = pos.get(p, 0.0) + units

        def lim(p):
            return limits(products[p], closing)

        def cap_of(p):
            long_, short = lim(p)
            vals = [v for v in (long_, short) if v is not None]
            return min(vals) if vals else float("inf")

        def room(p):
            return max(0.0, cap_of(p) - gross.get(p, 0.0))

        def hedge_map(p, need, depth=0):
            """{leg product: weight} to hedge one unit of p. A parent with no room for `need` units is replaced by
            its own parents (up to two levels). Returns (map, rand_exposed) or (None, False) if impossible."""
            out = {}
            rand_exposed = False
            for k, w in FORMULAS[p][0].items():
                if not tradable(k):
                    return None, False
                if room(k) >= abs(w) * need or k not in FORMULAS or depth >= 2:
                    out[k] = out.get(k, 0.0) + w
                    continue
                sub, sub_rand = hedge_map(k, abs(w) * need, depth + 1)
                if sub is None:
                    return None, False
                for kk, ww in sub.items():
                    out[kk] = out.get(kk, 0.0) + w * ww
                if k in RAND_PRODUCTS:
                    rand_exposed = True          # k's own draw is no longer cancelled
                rand_exposed = rand_exposed or sub_rand
            return out, rand_exposed

        def block_of(hmap):
            m = 1
            for w in hmap.values():
                for d in (1, 2, 4, 8, 16):
                    if abs(w * d - round(w * d)) < 1e-9:
                        break
                m = m * d // math.gcd(m, d)
            return m

        def feasible(p, want):
            """Largest |u| <= |want| (same sign, whole block) such that p and every hedge leg fit the gross limits."""
            if want == 0:
                return 0.0, None, False
            sign = 1.0 if want > 0 else -1.0
            cap = min(abs(want), room(p))
            hmap, rexp = hedge_map(p, cap)
            if hmap is None or cap <= 0:
                return 0.0, None, False
            for k, w in hmap.items():
                if abs(w) > 1e-12:
                    cap = min(cap, room(k) / abs(w))
            blk = block_of(hmap)
            u = math.floor(cap / blk + 1e-9) * blk
            return sign * u, hmap, rexp

        def open_book(p, u, b, hmap=None, rand_exposed=False, product_leg=True):
            if hmap is None:
                hmap = dict(FORMULAS[p][0])
            e = self.book.setdefault(p, {"u": 0.0, "legs": {}, "b": 0.0, "rand": False})
            e["rand"] = e.get("rand", False) or rand_exposed
            if product_leg:
                add(p, u)
            gross[p] = gross.get(p, 0.0) + abs(u)
            for k, w in hmap.items():
                l = round(-w * u)
                if l == 0:
                    continue
                add(k, l)
                e["legs"][k] = e["legs"].get(k, 0.0) + l
                gross[k] = gross.get(k, 0.0) + abs(l)
            newu = e["u"] + u
            e["b"] = (e["b"] * e["u"] + b * u) / newu if newu else 0.0
            e["u"] = newu

        def close_book(p):
            e = self.book.pop(p, None)
            if not e:
                return
            add(p, -e["u"])
            gross[p] = max(0.0, gross.get(p, 0.0) - abs(e["u"]))
            for k, l in e["legs"].items():
                add(k, -l)
                gross[k] = max(0.0, gross.get(k, 0.0) - abs(l))

        # 0) residuals: actual minus book
        residual = {}
        for p in set(list(actual) + list(self.book)):
            r = actual.get(p, 0.0) - self.book_position(p)
            if abs(r) >= 1e-9:
                residual[p] = r

        if closing:
            # 0. a product's own rand draw is not cancelled by its parents: close those positions outright
            for p in list(self.book):
                if p in RAND_PRODUCTS or self.book[p].get("rand"):
                    close_book(p)
            # 1. close book positions until every product's gross commitment fits the settlement limits
            guard = 0
            while guard < 500:
                guard += 1
                worst, worst_p = 0.0, None
                for k, g in gross.items():
                    over = g - cap_of(k)
                    if over > worst + 1e-9:
                        worst, worst_p = over, k
                if worst_p is None:
                    break
                best, best_q = 0.0, None
                for q, e in self.book.items():
                    c = abs(e["u"]) if q == worst_p else abs(e["legs"].get(worst_p, 0.0))
                    if c > best:
                        best, best_q = c, q
                if best_q is None:
                    break
                close_book(best_q)
            # 2. flatten residuals; 3. cut anything still beyond a settlement limit outright
            for p, r in residual.items():
                if tradable(p):
                    add(p, -r)
            for p in list(pos):
                if not tradable(p):
                    continue
                long_, short = lim(p)
                cur = pos.get(p, 0.0)
                if long_ is not None and cur > long_:
                    add(p, long_ - cur)
                elif short is not None and cur < -short:
                    add(p, -short - cur)
            return self.emit(net, products, prices, pos, actual)

        # 1) exits: basis crossed zero (or inside z_exit)
        for p in list(self.book):
            if p not in prices:
                continue
            e = self.book[p]
            b, z, sd = self.basis_z(p, prices)
            if e["u"] * b >= 0 or abs(z) <= self.z_exit:
                close_book(p)

        # 2) residuals (customer fills, rounding, rejected legs): keep favourable formula fills hedged with
        #    parents when worthwhile and within the gross limits, flatten the rest
        for p, r in sorted(residual.items(), key=lambda kv: -abs(kv[1]) * prices.get(kv[0], 0.0)):
            if not tradable(p):
                continue
            keep = 0.0
            if p in FORMULAS and self.arb:
                b, z, sd = self.basis_z(p, prices)
                e = self.book.get(p)
                same_dir = e is None or e["u"] == 0 or (e["u"] > 0) == (r > 0)
                if r * b < 0 and abs(z) >= self.keep_zmin and same_dir:
                    sign = 1.0 if r > 0 else -1.0
                    cap = min(abs(r), room(p))
                    hmap, rexp = hedge_map(p, cap)
                    if hmap is not None and cap > 0:
                        for k, w in hmap.items():
                            if abs(w) > 1e-12:
                                cap = min(cap, room(k) / abs(w))
                        blk = block_of(hmap)
                        keep = sign * (math.floor(cap / blk + 1e-9) * blk)
                        if keep:
                            open_book(p, keep, b, hmap, rexp, product_leg=False)
            flat = r - keep
            if abs(flat) >= 1e-9:
                add(p, -flat)

        # 3) entries: new basis trades, best edge first
        if self.arb:
            cands = []
            for p in FORMULAS:
                if p not in prices or not tradable(p):
                    continue
                b, z, sd = self.basis_z(p, prices)
                if abs(z) <= self.z_entry:
                    continue
                rt_fee = 2.0 * (products[p].get("fee_per_unit", 0.0) + sum(abs(w) * products.get(k, {}).get("fee_per_unit", 0.0) for k, w in FORMULAS[p][0].items()))
                if abs(b) < self.min_edge_over_fee * rt_fee:
                    continue
                e = self.book.get(p)
                target_sign = -1.0 if b > 0 else 1.0
                if e and e["u"] and (e["u"] > 0) != (target_sign > 0):
                    continue
                full = cap_of(p)
                if full == float("inf"):
                    full = 0.0
                want = target_sign * full - (e["u"] if e else 0.0)
                if want * target_sign <= 0:
                    continue
                cands.append((abs(b) * abs(want), p, want, b))
            cands.sort(reverse=True)
            n = 0
            for score, p, want, b in cands:
                if n >= self.entries_per_call or len(net) >= self.max_actions - 10:
                    break
                u, hmap, rexp = feasible(p, want)
                if u:
                    open_book(p, u, b, hmap, rexp)
                    n += 1
        if self.debug:
            for p in net:
                long_, short = lim(p)
                if (long_ is not None and pos.get(p, 0.0) > long_ + 1e-9) or (short is not None and pos.get(p, 0.0) < -short - 1e-9):
                    print("PLAN OVER v%s %s actual=%s planned=%s net=%s gross=%s" % (market.get("price_version"), p, actual.get(p, 0.0), pos.get(p), net[p], gross.get(p)))
        return self.emit(net, products, prices, pos, actual)

    def emit(self, net, products, prices, pos, actual):
        trades = []
        for p, units in net.items():
            if abs(units) < 1e-9 or p not in products:
                continue
            lot = products[p]["lot_size"]
            q = round_lot(abs(units), lot)
            if q <= 0:
                continue
            reduces = abs(actual.get(p, 0.0) + units) < abs(actual.get(p, 0.0))
            trades.append((0 if reduces else 1, p, "BUY" if units > 0 else "SELL", float(q)))
        trades.sort()                                  # breach-reducing trades first
        out = [(p, side, q) for _, p, side, q in trades[: self.max_actions]]
        self.last_batch = out
        if self.debug:
            exp = dict(actual)
            for p, side, q in out:
                exp[p] = exp.get(p, 0.0) + (q if side == "BUY" else -q)
            self.expected = exp
        return out
