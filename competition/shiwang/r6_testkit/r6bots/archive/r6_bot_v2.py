"""Round 6 dealer, team 1960. One file: stdlib + numpy + rfq.sdk, no file reads. VOL5 is baked from r6_data.csv.

Fair = screen minus every dealer's outstanding impact. Customers judge quotes against fair, and settlement is on fair.
    Impact is read off the price stream. A clock tick moves ~all 300 prices; an exchange trade by anyone publishes an
    update that moves only the traded products. So on a "few changed" update, log(after / before) is added to that
    product's impact estimate, and every clock tick decays it with the product's mean half-life.
Engine: exchange lean on informed RFQs, priced against the impact already on the screen (ROUND6_FINDINGS 3, 3b, 6).
    An RFQ from customer c with accuracy x_c predicts the product's fair move over the next 5 intervals:
    e = edge_k x (2 x_c - 1) x E|move|, E|move| = sqrt(2/pi) x VOL5_p, signed by the customer's side; it arrives evenly
    over the RFQ's interval and the next 4, so after j intervals (5 - j) / 5 of it is left. E_rem = sum over live RFQs.
    Holding until the signal is used up gains G = E_rem - rho x I per unit against selling now: I = outstanding impact
    on the screen (anyone's), rho = the part of it that decays over the hold (1 - 0.5^(hold_s / half-life)).
    So crowded signals (rivals already pushed the price) shrink the lean, and a price pushed by rivals with no signal is
    faded (G = -rho I). Target: enter up to (|G| - round-trip fees) x k / 2 lots, keep up to (|G| + fee) x k / 2: a band
    with no trading in between, so our own impact never makes it oscillate.
Inventory (customer fills): held (variance, no expected cost), unwound in chunks only past a soft cap, and inside the
    session limit for the end. Interval limits are checked right after matching, so quotes are sized jointly: every open
    quote on a product (and its groups) is assumed to fill.
Customers (PnL-first): smart declined; dumb quoted tight, down to through-fair (worth ~12 bp to us); noise only with
    edge. Edges are learned from customer_results: rivals' winning edges against our fair, per customer group, never
    past the group's floor.
"""
import math
from collections import deque

import numpy as np

ACC = {"UU9Y": .561, "FR3J": .556, "CJ2K": .536, "CE3M": .434, "TJ3G": .435, "TN8B": .452}   # findings 3b; others .5
HORIZON = 5
# VOL5-BEGIN
VOL5 = {"A001": 0.01451, "A002": 0.02628, "A003": 0.02328, "A004": 0.03154, "A005": 0.01360, "A006": 0.02146, "A007": 0.02167, "A008": 0.03189, "A009": 0.01773, "A010": 0.02465, "A011": 0.02232, "A012": 0.01945, "A013": 0.01599, "A014": 0.02501, "A015": 0.02398, "A016": 0.02097, "A017": 0.02051, "A018": 0.01449, "A019": 0.03210, "A020": 0.03292, "A021": 0.02001, "A022": 0.03303, "A023": 0.02528, "A024": 0.01390, "A025": 0.02251, "A026": 0.02532, "A027": 0.02055, "A028": 0.02211, "A029": 0.03048, "A030": 0.02904, "A031": 0.02922, "A032": 0.01336, "A033": 0.02740, "A034": 0.02443, "A035": 0.02190, "A036": 0.02558, "A037": 0.02162, "A038": 0.03213, "A039": 0.01505, "A040": 0.02619, "A041": 0.02741, "A042": 0.02754, "A043": 0.02781, "A044": 0.01386, "A045": 0.03117, "A046": 0.01467, "A047": 0.02380, "A048": 0.02554, "A049": 0.02614, "A050": 0.02327, "A051": 0.02032, "A052": 0.01458, "A053": 0.01708, "A054": 0.01253, "A055": 0.01178, "A056": 0.02442, "A057": 0.01042, "A058": 0.01688, "A059": 0.02314, "A060": 0.01289, "A061": 0.00898, "A062": 0.01168, "A063": 0.01053, "A064": 0.01361, "A065": 0.01052, "A066": 0.01082, "A067": 0.02234, "A068": 0.01424, "A069": 0.01553, "A070": 0.00925, "A071": 0.01038, "A072": 0.01893, "A073": 0.01369, "A074": 0.03155, "A075": 0.02162, "A076": 0.01260, "A077": 0.01258, "A078": 0.01508, "A079": 0.01113, "A080": 0.01109, "A081": 0.01002, "A082": 0.02530, "A083": 0.00935, "A084": 0.01389, "A085": 0.00882, "A086": 0.01529, "A087": 0.03116, "A088": 0.03214, "A089": 0.01361, "A090": 0.01390, "A091": 0.00921, "A092": 0.02146, "A093": 0.00885, "A094": 0.01699, "A095": 0.01325, "A096": 0.02618, "A097": 0.01563, "A098": 0.01085, "A099": 0.02529, "A100": 0.02629, "A101": 0.01469, "A102": 0.02171, "A103": 0.01997, "A104": 0.01836, "A105": 0.01452, "A106": 0.02145, "A107": 0.01130, "A108": 0.01039, "A109": 0.02164, "A110": 0.02112, "A111": 0.01390, "A112": 0.00898, "A113": 0.01019, "A114": 0.02211, "A115": 0.01361, "A116": 0.01178, "A117": 0.01230, "A118": 0.02043, "A119": 0.01763, "A120": 0.01631, "A121": 0.02056, "A122": 0.01132, "A123": 0.00892, "A124": 0.02118, "A125": 0.03214, "A126": 0.01164, "A127": 0.01790, "A128": 0.02262, "A129": 0.01914, "A130": 0.01238, "A131": 0.01206, "A132": 0.02444, "A133": 0.02277, "A134": 0.02531, "A135": 0.01071, "A136": 0.02261, "A137": 0.02114, "A138": 0.01141, "A139": 0.02559, "A140": 0.01168, "A141": 0.02167, "A142": 0.01915, "A143": 0.00999, "A144": 0.01666, "A145": 0.01264, "A146": 0.01323, "A147": 0.01697, "A148": 0.01627, "A149": 0.02251, "A150": 0.00961, "A151": 0.00951, "A152": 0.01320, "A153": 0.01363, "A154": 0.00850, "A155": 0.02545, "A156": 0.01146, "A157": 0.01468, "A158": 0.02098, "A159": 0.02782, "A160": 0.01360, "A161": 0.00741, "A162": 0.01388, "A163": 0.01865, "A164": 0.03118, "A165": 0.01251, "A166": 0.01324, "A167": 0.01451, "A168": 0.01012, "A169": 0.01599, "A170": 0.02621, "A171": 0.01428, "A172": 0.02113, "A173": 0.01093, "A174": 0.02234, "A175": 0.02168, "A176": 0.00874, "A177": 0.01615, "A178": 0.02712, "A179": 0.01216, "A180": 0.00958, "A181": 0.02264, "A182": 0.01471, "A183": 0.01361, "A184": 0.01076, "A185": 0.02443, "A186": 0.02629, "A187": 0.01494, "A188": 0.01924, "A189": 0.01450, "A190": 0.02023, "A191": 0.01030, "A192": 0.01280, "A193": 0.01917, "A194": 0.01192, "A195": 0.01214, "A196": 0.00986, "A197": 0.01204, "A198": 0.01392, "A199": 0.01772, "A200": 0.00853, "A201": 0.02005, "A202": 0.01367, "A203": 0.01828, "A204": 0.01698, "A205": 0.02558, "A206": 0.01251, "A207": 0.00809, "A208": 0.01600, "A209": 0.01617, "A210": 0.02339, "A211": 0.01126, "A212": 0.01126, "A213": 0.02619, "A214": 0.01398, "A215": 0.02345, "A216": 0.01169, "A217": 0.03152, "A218": 0.02620, "A219": 0.02057, "A220": 0.02191, "A221": 0.01633, "A222": 0.00922, "A223": 0.01615, "A224": 0.01589, "A225": 0.01616, "A226": 0.01528, "A227": 0.01995, "A228": 0.01110, "A229": 0.02394, "A230": 0.00915, "A231": 0.01306, "A232": 0.00866, "A233": 0.01323, "A234": 0.02399, "A235": 0.01682, "A236": 0.01479, "A237": 0.01260, "A238": 0.01013, "A239": 0.01751, "A240": 0.01507, "A241": 0.01387, "A242": 0.00882, "A243": 0.01039, "A244": 0.01920, "A245": 0.02228, "A246": 0.02166, "A247": 0.02741, "A248": 0.02922, "A249": 0.01452, "A250": 0.01570, "A251": 0.01575, "A252": 0.01075, "A253": 0.02713, "A254": 0.00849, "A255": 0.00981, "A256": 0.01404, "A257": 0.01282, "A258": 0.02621, "A259": 0.01574, "A260": 0.00821, "A261": 0.00910, "A262": 0.01040, "A263": 0.01658, "A264": 0.01085, "A265": 0.02508, "A266": 0.01578, "A267": 0.02742, "A268": 0.01835, "A269": 0.01090, "A270": 0.02052, "A271": 0.00936, "A272": 0.02380, "A273": 0.01772, "A274": 0.01450, "A275": 0.03210, "A276": 0.01069, "A277": 0.00869, "A278": 0.01105, "A279": 0.00778, "A280": 0.01677, "A281": 0.01777, "A282": 0.01772, "A283": 0.01083, "A284": 0.01172, "A285": 0.02252, "A286": 0.00923, "A287": 0.01099, "A288": 0.01543, "A289": 0.01973, "A290": 0.01784, "A291": 0.03213, "A292": 0.01402, "A293": 0.01003, "A294": 0.01730, "A295": 0.01641, "A296": 0.01146, "A297": 0.01298, "A298": 0.01889, "A299": 0.01053, "A300": 0.01389}
# VOL5-END


def group_of(c):
    x = ACC.get(c, .5)
    return "smart" if x > .52 else "dumb" if x < .48 else "noise"


class Dealer:
    def __init__(self, lean_mult=1.0, edge_k=0.8, lean_cap=0.5, soft=0.6, chunk_bp=2.0, room=0.9, hold_s=12.5, fade=1,
                 e_dumb=2.0, f_dumb=-6.0, e_noise=6.0, f_noise=2.0, learn=1, quote_smart=0, end_intervals=3,
                 detect_indep=45, fast=0):
        self.lean_mult, self.edge_k, self.lean_cap, self.soft = lean_mult, edge_k, lean_cap, soft
        self.chunk_bp, self.room, self.end_intervals = chunk_bp, room, end_intervals
        self.hold_s, self.fade = hold_s, fade
        self.detect_indep = detect_indep
        self.fast = fast
        self.base = {"dumb": e_dumb, "noise": e_noise}
        self.floor = {"dumb": f_dumb, "noise": f_noise}
        self.learn, self.quote_smart = learn, quote_smart
        self.ready = False
        self.signals = deque()                  # (interval, product index, signed expected move as a fraction)
        self.seen = set()
        self.rival = {"dumb": deque(maxlen=400), "noise": deque(maxlen=400)}
        self.qinfo = {}                         # order_id -> (fair, dir, group) at our last quote
        self.lean = None
        self.last_px = None
        self.last_ver = -1
        self.me = None
        self.dead = False
        self.clock = 0                          # clock moves seen (ticks and boundaries)
        self.traded_at = -1                     # clock move of our last exchange trade: at most one trade per clock move

    # ---------------- set-up and state ----------------
    def _setup(self, market):
        prods = market["products"]
        self.ids = sorted(prods)
        self.ix = {p: i for i, p in enumerate(self.ids)}
        n = len(self.ids)
        f = lambda key, d=0.0: np.array([float(prods[p].get(key) or d) for p in self.ids])
        self.k = f("liquidity", 1e9)
        self.hl = f("impact_half_life", 1e9)
        self.fee = f("fee_rate")
        self.lim_i = np.array([float(prods[p].get("interval_max_long") or prods[p].get("max_long") or 1e9) for p in self.ids])
        self.lim_s = np.array([float(prods[p].get("max_long") or 1e9) for p in self.ids])
        self.vol = np.array([VOL5.get(p, 0.02) for p in self.ids])
        self.indep = np.array([prods[p].get("liquidity", 0) and p in VOL5 and int(p[1:]) <= 50 for p in self.ids], bool)
        if self.indep.sum() < 10:                # unknown universe: fall back to the most liquid fifth
            self.indep = self.k >= np.quantile(self.k, 0.8)
        self.detect_indep = min(self.detect_indep, int(0.9 * self.indep.sum()))
        self.I = np.zeros(n)
        self.lean = np.zeros(n)
        self.groups = []
        for g in market.get("groups") or ():
            w = np.zeros(n)
            for p, x in g["weights"].items():
                if p in self.ix:
                    w[self.ix[p]] = x
            lim = g.get("interval_limit") or g.get("limit")
            if lim is not None:
                self.groups.append((w, float(lim), float(g.get("limit") or lim)))
        info = market.get("round") or {}
        self.n_int = int(info.get("NUM_INTERVALS") or 400)
        # lots per unit of |2x - 1|: (E - round trip) x k / 2, E = edge_k x .798 x |2x - 1| x VOL5
        self.move = self.edge_k * 0.798 * self.vol
        self.chunk = np.maximum(1.0, np.floor(self.chunk_bp * 1e-4 * self.k))   # lots whose walk is ~chunk_bp / 2 bp
        self.rho = 1 - 0.5 ** (self.hold_s / self.hl)
        self.ready = True

    def _prices(self, market):
        """Advance the impact estimate to this price version. Called by quote() and hedge() on every update."""
        ver = market.get("price_version", 0)
        px = np.array([float(market["prices"][p]) for p in self.ids])
        if self.last_px is not None and ver != self.last_ver:
            ch = px != self.last_px
            nch = int(ch.sum())
            # a clock move shifts nearly every independent (~34 bp, always past a tick); a trade batch only what it traded
            if int(ch[self.indep].sum()) >= self.detect_indep:   # clock tick (or boundary): impacts decay 0.5 s
                self.I *= 0.5 ** (0.5 / self.hl)
                self.clock += 1
            elif nch:                            # an exchange trade by someone: its products moved
                self.I[ch] += np.log(px[ch] / self.last_px[ch])
        self.last_px, self.last_ver = px, ver
        self.px = px
        self.fair = px * np.exp(-self.I)
        self.interval = int(market.get("interval_id", 0))
        while self.signals and self.signals[0][0] <= self.interval - HORIZON:
            self.signals.popleft()

    def _signal(self, o):
        """Register an RFQ's signal once (its interval is the current one)."""
        if o["order_id"] in self.seen:
            return
        self.seen.add(o["order_id"])
        x = ACC.get(o["customer_id"])
        j = self.ix.get(o["product_id"])
        if x is None or j is None:
            return
        d = 1 if o["side"] == "BUY" else -1
        self.signals.append((self.interval, j, d * (2 * x - 1) * self.move[j]))

    def _targets(self):
        """(enter, keep) lean targets in lots: enter up to (|G| - c) k / 2, keep up to (|G| + fee) k / 2."""
        E = np.zeros(len(self.ids))
        for s0, j, e in self.signals:
            E[j] += e * (HORIZON - (self.interval - s0)) / HORIZON
        G = E - (self.rho * self.I if self.fade else 0.0)
        a = np.abs(G)
        sg = np.sign(G)
        enter = sg * np.maximum(0.0, a - 4 * self.fee) * self.k / 2 * self.lean_mult
        keep = sg * np.maximum(0.0, a + self.fee) * self.k / 2 * self.lean_mult
        cap = self.lean_cap * self.lim_i
        if self.n_int - self.interval < self.end_intervals:
            cap = np.minimum(cap, self.lean_cap * self.lim_s)
        return np.clip(enter, -cap, cap), np.clip(keep, -cap, cap)

    # ---------------- callbacks ----------------
    def hedge(self, market, portfolio):
        try:
            if self.dead:
                return []
            if not self.ready:
                self._setup(market)
            self._prices(market)
            if self.traded_at == self.clock:     # our own trade's impact update re-calls hedge(): wait for the next clock move
                return []
            return self._plan(market, portfolio, lean_only=False)
        except Exception:
            return []

    def on_market(self, market, portfolio, exchange):
        """fast=1: at a new interval's market (it carries the new RFQs) send the lean at once. The runner calls on_market
        before quote(), the fills, every customer result and the portfolio, so this beats a lean sent from hedge()."""
        try:
            if not self.fast or self.dead or market.get("closing"):
                return None
            if not self.ready:
                self._setup(market)
            self._prices(market)
            if self.traded_at == self.clock:
                return None
            for o in market.get("active_orders") or ():
                self._signal(o)
            for p, side, q in self._plan(market, portfolio, lean_only=True):
                (exchange.buy if side == "BUY" else exchange.sell)(p, q)
        except Exception:
            pass
        return None

    def _plan(self, market, portfolio, lean_only):
        if True:
            pos = np.array([float(portfolio["positions"].get(p, 0.0)) for p in self.ids])
            closing = bool(market.get("closing"))
            if closing:
                want = -self.lean
            else:
                enter, keep = self._targets()
                L = self.lean
                # move to enter when short of it (or on the wrong side), back to keep when beyond it, else hold
                short_of = np.where(enter >= 0, L < enter, L > enter)
                beyond = np.where(keep >= 0, (L > keep) | (L < 0), (L < keep) | (L > 0))
                want = np.where(short_of, enter - L, np.where(beyond, np.where(np.sign(L) == np.sign(keep), keep - L, enter - L), 0.0))
                want = np.round(want)
            inv = pos - self.lean
            end = closing or self.n_int - self.interval < self.end_intervals
            cap = (0.9 * self.lim_s) if end else self.soft * self.lim_i
            after = pos + want
            over = np.where(after > cap, cap - after, np.where(after < -cap, -cap - after, 0.0))   # inventory unwind
            step = np.clip(over, -self.chunk, self.chunk) if not closing else over
            if lean_only:
                step = np.zeros_like(step)
            elif not end:                          # unwind into a screen pushed our way, not against us, unless near the limit
                hard = np.abs(after) > 0.85 * self.lim_i
                step = np.where((np.sign(step) * self.I > 1e-4) & ~hard, 0.0, step)
            trade = np.round(want + step)
            pre = trade.copy()
            # never trade further past the interval limit, or a group's
            trade = np.clip(trade, -self.lim_i * self.room - pos, self.lim_i * self.room - pos)
            for w, lim, _ in self.groups:
                gnow = float(w @ pos)
                gnew = float(w @ (pos + trade))
                if abs(gnew) > lim * self.room and abs(gnew) > abs(gnow):
                    trade[w != 0] = 0.0
            out = []
            if trade.any():
                self.traded_at = self.clock
            self.lean += want + (trade - pre)       # what limits clipped comes off the lean part
            for j in np.nonzero(trade)[0]:
                out.append((self.ids[j], "BUY" if trade[j] > 0 else "SELL", float(abs(trade[j]))))
            return out

    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            if self.dead:
                return out
            if not self.ready:
                self._setup(market)
            self._prices(market)
            for o in orders:
                self._signal(o)
            pos = {p: float(v) for p, v in portfolio["positions"].items()}
            # most valuable first: dumb, then noise; smart declined
            rank = {"dumb": 0, "noise": 1, "smart": 2}
            longroom, shortroom = {}, {}
            gcum = [0.0] * len(self.groups)
            gpos = [float(sum(w[self.ix[p]] * v for p, v in pos.items() if p in self.ix)) for w, _, _ in self.groups]
            for o in sorted(orders, key=lambda o: rank[group_of(o["customer_id"])]):
                g = group_of(o["customer_id"])
                if g == "smart" and not self.quote_smart:
                    continue
                p = o["product_id"]
                j = self.ix.get(p)
                if j is None:
                    continue
                q = float(o["quantity"])
                d = 1 if o["side"] == "BUY" else -1                         # customer BUY: we sell q
                signed = -d * q
                lim = self.lim_i[j] * self.room
                if self.n_int - self.interval < self.end_intervals:
                    lim = min(lim, self.lim_s[j])
                x = pos.get(p, 0.0)
                if signed > 0:
                    used = longroom.get(p, 0.0)
                    if x + used + signed > lim:
                        continue
                else:
                    used = shortroom.get(p, 0.0)
                    if x + used + signed < -lim:
                        continue
                bad = False
                for gi, (w, glim, _) in enumerate(self.groups):
                    if w[j] and abs(gpos[gi] + gcum[gi] + w[j] * signed) > glim * self.room:
                        bad = True
                if bad:
                    continue
                e = self._edge(g)
                fair = float(self.fair[j])
                price = fair * (1 + d * e * 1e-4)
                price = math.ceil(price * 100 - 1e-9) / 100 if d > 0 else math.floor(price * 100 + 1e-9) / 100
                if price <= 0:
                    continue
                out[o["order_id"]] = price
                self.qinfo[o["order_id"]] = (fair, d, g)
                if signed > 0:
                    longroom[p] = longroom.get(p, 0.0) + signed
                else:
                    shortroom[p] = shortroom.get(p, 0.0) + signed
                for gi, (w, _, _) in enumerate(self.groups):
                    if w[j]:
                        gcum[gi] += w[j] * signed
            return out
        except Exception:
            return {o["order_id"]: None for o in orders}

    def _edge(self, g):
        base, floor = self.base[g], self.floor[g]
        r = self.rival[g]
        if not self.learn or len(r) < 30:
            return base
        beat = float(np.percentile(np.array(r), 30)) - 0.3
        return max(floor, min(base, beat))

    def on_customer_result(self, result):
        try:
            info = self.qinfo.pop(result.get("order_id"), None)
            if info is None or not result.get("winner") or result.get("traded"):
                return
            fair, d, g = info
            if g in self.rival and result.get("price"):
                self.rival[g].append(d * (float(result["price"]) - fair) / fair * 1e4)
        except Exception:
            pass
