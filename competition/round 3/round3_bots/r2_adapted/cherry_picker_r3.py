"""BOT 02 - CHERRY PICKER (formula-edge selective quoter).
C, D, E trade at a premium/discount to their settlement formula. If a customer wants to BUY a rich product or SELL a cheap
one, we can quote THROUGH the exchange price (beating exchange-referenced rivals) and still keep a positive margin
against the formula. We quote only those RFQs (plus A/B only at wide margin) and decline the unfavourable side."""
import math
from rfq.sdk import round_lot, round_quote

# Settlement formulas in terms of the two independent base products.
SETTLE = {"C": {"A": 1.0, "B": 1.0}}
EXPO = {"A": (1.0, 0.0), "B": (0.0, 1.0), "C": (1.0, 1.0)}
GRID0, GRIDN, GRIDS = -0.30, 61, 0.01          # edge grid used by the auction learners (relative to exchange price)


class Core:
    """Shared engine. Fair value = settlement formula. Hedge = limit protection + gap arbitrage + A/B delta hedge.
    Strategies override decide() (margin per RFQ) and optionally learn()."""

    DEF = dict(n_int=20, taper_from=14, soft=0.85, pend_w=0.5, skew=0.25, hp=0.6, min_margin=0.02,
               arb=True, arb_cap=0.9, arb_thr=0.01, arb_scale=0.15, arb_min=2.0, arb_close=True,
               band=6.0, band_close=3.0, tgt_frac=0.3, trig=1.0, tgt=0.8, closing_frac=1.0,
               prior_mu=-0.03, prior_sd=0.05, prior_w=25.0, lmax=0.30, max_edge=0.60)

    def __init__(self, **kw):
        for k, v in self.DEF.items():
            setattr(self, k, v)
        for k, v in kw.items():
            setattr(self, k, v)
        self.px = {}
        self.ver = None
        self.iv = 0
        self.closing = False
        self.spec = {}
        self.sig = {}
        self.last = {}
        self.ctx = {}
        self.book = {}
        self.ev = {}
        self.ce = {}
        self.Scache = {}
        self.xr = {}
        self.wins = self.losses = self.expired = 0
        self.nres = 0
        self._ivq = None

    # ------------------------------------------------------------------ market state
    def _obs(self, market, portfolio=None):
        self.spec = market.get("products", self.spec) or self.spec
        prices = market.get("prices", {})
        v = market.get("price_version")
        self.closing = bool(market.get("closing"))
        iv = market.get("interval_id")
        if iv is not None:
            self.iv = iv
        if v is not None and v == self.ver and self.px:
            return
        self.ver = v
        for k, p in prices.items():
            try:
                p = float(p)
            except Exception:
                continue
            if not (p > 0 and math.isfinite(p)):
                continue
            lp = self.last.get(k)
            if lp:
                self.sig[k] = 0.97 * self.sig.get(k, abs(p - lp)) + 0.03 * abs(p - lp)
            self.last[k] = p
            self.px[k] = p

    def V(self, k):
        f = SETTLE.get(k)
        if not f or any(b not in self.px for b in f):
            return self.px.get(k)
        return sum(c * self.px[b] for b, c in f.items())

    def gap(self, k):
        v = self.V(k)
        return 0.0 if v is None or k not in self.px else self.px[k] - v

    def fee(self, k):
        s = self.spec.get(k, {})
        return float(s.get("fee_per_unit", 0.01) or 0.0) + float(s.get("fee_rate", 0.0) or 0.0) * self.px.get(k, 0.0)

    def sg(self, k):
        return max(self.sig.get(k, 0.0), 0.05 * self.px.get(k, 1.0) * 0.01)

    def hedge_fee(self, k):
        """Cheapest per-unit fee to lay off product k (direct, or through A/B)."""
        f = SETTLE.get(k)
        if not f:
            return self.fee(k)
        return min(self.fee(k), sum(c * self.fee(b) for b, c in f.items()))

    def lim(self, k, closing=None):
        s = self.spec.get(k, {})
        closing = self.closing if closing is None else closing
        e = float(s.get("max_long", 50.0) or 50.0)
        if closing:
            return e
        i = float(s.get("interval_max_long", 2 * e) or 2 * e)
        n, t0 = self.n_int, self.taper_from
        if self.iv <= t0 or n <= t0:
            return i
        fr = max(0.0, min(1.0, (self.iv - t0) / float(n - t0)))
        return i - (i - e) * fr

    def posd(self, portfolio):
        p = portfolio.get("positions", {}) if portfolio else {}
        return {k: float(p.get(k, 0.0) or 0.0) for k in self.px}

    def expo(self, pos):
        a = sum(EXPO[k][0] * q for k, q in pos.items() if k in EXPO)
        b = sum(EXPO[k][1] * q for k, q in pos.items() if k in EXPO)
        return a, b

    # ------------------------------------------------------------------ quoting
    def order_sequence(self, orders):
        return orders

    def begin_interval(self, orders, market, pos):
        bk = {}
        for o in orders:
            key = (o["product_id"], o["side"])
            bk[key] = bk.get(key, 0.0) + float(o.get("quantity", 0.0))
        self.book = bk
        self.Scache = {}

    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        self._obs(market, portfolio)
        if self.closing or not orders:
            return {}
        pos = self.posd(portfolio)
        ids = orders[0].get("order_id")
        if ids != self._ivq:
            self._ivq = ids
            self.begin_interval(orders, market, pos)
        out, pend = {}, {}
        for o in self.order_sequence(orders):
            oid, k, side, q = o["order_id"], o["product_id"], o["side"], float(o["quantity"])
            if k not in self.px or side not in ("BUY", "SELL"):
                continue
            s = 1.0 if side == "BUY" else -1.0          # +1: customer buys, we sell
            P, Vk = self.px[k], self.V(k)
            tick = float(self.spec.get(k, {}).get("tick_size", 0.01))
            L = self.lim(k)
            chg = -s * q
            cur = pos.get(k, 0.0) + self.pend_w * pend.get(k, 0.0)
            grow = abs(cur + chg) - abs(cur)
            if grow > 0 and abs(cur + chg) > self.soft * L:
                out[oid] = None
                continue
            inv_pen = self.skew * self.sg(k) * grow / max(L, 1.0)
            hf = self.hp * self.hedge_fee(k)
            c = dict(o=o, k=k, s=s, q=q, P=P, V=Vk, g=P - Vk, tick=tick, hf=hf, inv=inv_pen, pos=pos.get(k, 0.0), L=L,
                     fav=s * (P - Vk) - hf - inv_pen, grow=grow, net=self.book.get((k, "BUY"), 0.0) - self.book.get((k, "SELL"), 0.0))
            m = self.decide(o, c)
            if m is None:
                out[oid] = None
                self.ctx[oid] = (k, side, q, P, None)
                continue
            price = Vk + s * (m + hf + inv_pen)
            x = s * (price - P)
            if x > self.max_edge or price <= 0:
                out[oid] = None
                self.ctx[oid] = (k, side, q, P, None)
                continue
            qp = float(round_quote(price, tick, side))
            if qp <= 0 or not math.isfinite(qp):
                out[oid] = None
                continue
            out[oid] = qp
            self.ctx[oid] = (k, side, q, P, s * (qp - P))
            pend[k] = pend.get(k, 0.0) + chg
        if len(self.ctx) > 3000:
            for kk in list(self.ctx)[:1500]:
                self.ctx.pop(kk, None)
        return out

    def decide(self, o, c):
        return self.min_margin + 0.05

    # ------------------------------------------------------------------ learning from RFQ results
    def gcell(self, x):
        return max(0, min(GRIDN - 1, int(round((x - GRID0) / GRIDS))))

    def on_customer_result(self, res):
        try:
            self._result(res)
        except Exception:
            pass

    def _result(self, res):
        oid = res.get("order_id")
        cx = self.ctx.pop(oid, None)
        self.nres += 1
        if cx is None:
            return
        k, side, q, P, xus = cx
        s = 1.0 if side == "BUY" else -1.0
        g = (k, side)
        ev = self.ev.setdefault(g, [0.0] * GRIDN)
        ce = self.ce.setdefault(g, [0.0] * GRIDN)
        st = res.get("status")
        if st == "expired":
            self.expired += 1
            ce[self.gcell(0.03)] += 1.0
            return
        price = res.get("price")
        if price is None:
            return
        if res.get("traded"):
            self.wins += 1
            if xus is not None:
                ce[self.gcell(xus)] += 1.0
            self.won(cx)
        else:
            self.losses += 1
            xr = s * (float(price) - P)
            ev[self.gcell(xr)] += 1.0
            self.xr.setdefault(g, []).append(xr)
            if len(self.xr[g]) > 80:
                self.xr[g].pop(0)
            self.learn(res, cx, xr)

    def learn(self, res, cx, xr):
        return

    def won(self, cx):
        return

    def survival(self, k, side):
        """P(best rival edge > x) on the grid, Kaplan-Meier with censoring, regularised by a normal prior."""
        g = (k, side)
        S = self.Scache.get(g)
        if S is not None:
            return S
        ev = self.ev.get(g, [0.0] * GRIDN)
        ce = self.ce.get(g, [0.0] * GRIDN)
        pri = [0.0] * GRIDN
        z = 0.0
        for i in range(GRIDN):
            x = GRID0 + i * GRIDS
            w = math.exp(-0.5 * ((x - self.prior_mu) / self.prior_sd) ** 2)
            pri[i] = w
            z += w
        pri = [self.prior_w * w / z for w in pri]
        d = [ev[i] + pri[i] for i in range(GRIDN)]
        tot = [d[i] + ce[i] for i in range(GRIDN)]
        atrisk = [0.0] * GRIDN
        run = 0.0
        for i in range(GRIDN - 1, -1, -1):
            run += tot[i]
            atrisk[i] = run
        S, surv = [], 1.0
        for i in range(GRIDN):
            if atrisk[i] > 0:
                surv *= max(0.0, 1.0 - d[i] / atrisk[i])
            S.append(surv)
        self.Scache[g] = S
        return S

    def win_prob(self, k, side, x):
        S = self.survival(k, side)
        i = self.gcell(x)
        # P(best rival edge strictly above x) times P(customer limit allows x)
        p = S[i] if x <= GRID0 + (GRIDN - 1) * GRIDS else 0.0
        lf = 1.0 if x <= 0.03 else max(0.0, (self.lmax - x) / (self.lmax - 0.03))
        return p * lf

    def best_x(self, c, floor_margin=None, x_lo=-0.25, x_hi=0.25, bonus=0.0):
        """Edge x (price relative to exchange price, in our favour) that maximises margin * P(win)."""
        fm = self.min_margin if floor_margin is None else floor_margin
        best, bx = -1e9, None
        i0, i1 = self.gcell(x_lo), self.gcell(x_hi)
        for i in range(i0, i1 + 1):
            x = GRID0 + i * GRIDS
            m = x + c["fav"]
            if m < fm:
                continue
            eu = (m + bonus) * self.win_prob(c["k"], "BUY" if c["s"] > 0 else "SELL", x)
            if eu > best:
                best, bx = eu, x
        return bx

    def margin_for_x(self, c, x):
        return x + c["fav"]

    # ------------------------------------------------------------------ hedging
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        self._obs(market, portfolio)
        if not self.px:
            return []
        closing = self.closing
        pos = self.posd(portfolio)
        trades = []
        spec = self.spec

        def lotq(k, q):
            return float(round_lot(abs(q), float(spec.get(k, {}).get("lot_size", 1.0))))

        def do(k, d):
            """trade signed quantity d in product k, never past the limit it would worsen."""
            if not spec.get(k, {}).get("tradable_against_exchange", True):
                return 0.0
            q = lotq(k, d)
            if q <= 0:
                return 0.0
            side = "BUY" if d > 0 else "SELL"
            hard = self.lim(k)
            new = pos[k] + (q if d > 0 else -q)
            if abs(new) > hard + 1e-9 and abs(new) > abs(pos[k]):
                room = max(0.0, hard - abs(pos[k]))
                q = lotq(k, room)
                if q <= 0:
                    return 0.0
                new = pos[k] + (q if d > 0 else -q)
            pos[k] = new
            trades.append((k, side, q))
            return q if d > 0 else -q

        # 1) limit protection (always reduces)
        for k in list(pos):
            L = self.lim(k)
            cf = self.closing_frac if closing else 1.0
            lim_k = L * cf
            if abs(pos[k]) > self.trig * lim_k or (closing and abs(pos[k]) > lim_k):
                tgt = lim_k if closing else self.tgt * lim_k
                excess = abs(pos[k]) - tgt
                if excess > 0:
                    do(k, -math.copysign(math.ceil(excess - 1e-9), pos[k]))
        # 2) formula arbitrage: C vs 2A, D vs 2B, E vs 2A+2B (hold to settlement, entry fee only)
        if self.arb and (not closing or self.arb_close):
            for k in ("C", "D", "E"):
                if k not in pos or k not in self.px:
                    continue
                g = self.gap(k)
                hurdle = self.fee(k) + sum(c * self.fee(b) for b, c in SETTLE[k].items())
                edge = abs(g) - hurdle - self.arb_thr
                if edge <= 0:
                    continue
                cap = self.arb_cap * self.lim(k, True) if not closing else self.closing_frac * self.lim(k, True)
                tgt = -math.copysign(cap * min(1.0, edge / self.arb_scale), g)
                d = tgt - pos[k]
                if d * (-g) <= 0 or abs(d) < self.arb_min:
                    continue
                do(k, d)
        # 3) delta hedge in A/B (cheapest legs)
        band = self.band_close if closing else self.band
        for base, idx in (("A", 0), ("B", 1)):
            if base not in pos:
                continue
            d = self.expo(pos)[idx]
            if abs(d) > band:
                do(base, -(d - math.copysign(self.tgt_frac * band, d)))
        return trades





class Dealer(Core):
    def __init__(self, cp_min=0.05, keep=0.03, ab_wide=0.12, **kw):
        kw.setdefault('taper_from', 20); kw.setdefault('arb_thr', 0.05); kw.setdefault('band', 8.0); kw.setdefault('arb_min', 3.0)
        super().__init__(**kw)
        self.cp_min, self.keep, self.ab_wide = cp_min, keep, ab_wide

    def decide(self, o, c):
        if c["k"] in ("A", "B"):
            return self.ab_wide
        if c["fav"] < self.cp_min:
            return None
        return self.keep + 0.1 * (c["fav"] - self.cp_min)
