"""BOT 4 - BOT 3 + GENEROUS TIT-FOR-TAT (Round 3).  Set tft=False and this is exactly Bot 3.

TFT layer (Axelrod): per (product, side) keep an offset `delta` added to the Kaplan-Meier optimal edge x.
  start cooperative (delta = x0 > 0: slightly wider than the KM optimum, probing for margin),
  PUNISH when a rival NARROWLY undercut our quote on a lost RFQ (<= `near`; move toward their price), FORGIVE after wins
  (probe wider again) and DRIFT back to x0.  The margin floor is never breached, and the layer is switched
  off while the funded-subsidy mode is active.  Risk: the KM learner already estimates the optimum, so this
  layer only helps if rivals react to our prices - compare against tft=False before trusting it.

LIMITS: offset clamped to [d_lo, d_hi]; only near-miss undercuts are punished (a kamikaze rival far below value is
ignored); a tightened quote still needs margin >= tft_margin; PnL breaker (pnl < 0 or drawdown > tft_dd -> back to the
cooperative offset, no tightening); off during the funded-subsidy mode.

BOT 3 description follows.

BOT 3 - FULL KIT (Round 3): informed follower (Bot 1) + basis arb (Bot 2) + auction-learning quoter.

Two position layers share one book (C settles at A + B):
  * ARB layer      : C position (package: C against A and B).  Target from the gap g = C - A - B, held to
                     settlement.  Delta-neutral, so it does not change exposure.
  * INFORMED layer : EXPOSURE target on each base, exposure_A = pos_A + pos_C, exposure_B = pos_B + pos_C.
                     Target = follow_scale * running signed flow of H3VN / FK5S / VG2P / B7TR (a C order
                     counts 1/2 on each base, price weighted).  Not filled?  Still counts: the push happens
                     whether or not anyone fills them.
  Capacity is shared: pos_A = exposure_target - pos_C must stay inside the A cap, so the exposure target is
  clipped to [pos_C - cap_A, pos_C + cap_A].  The arb is held to arb_frac of the C limit to leave room.

QUOTING (every RFQ is a sealed-bid first-price auction vs rivals + a hidden customer limit):
  * Fair value is the settlement formula (C -> A + B); margin = x + fav, x = our edge vs the exchange price.
  * Kaplan-Meier survival of the best rival edge, per (product, size bucket), starting from a prior taken from
    Round 2 winners (concession ~0.10 / 0.06 / 0.03 per unit for sizes 2 / 4 / 10, C a bit tighter) and updated
    from every RFQ result in the session (we see the winning price even when we lose or declined).
  * Pick x maximising (margin + bonus) * P(win).  Inventory skew is measured against the TARGET position, so
    fills that move us toward the targets are quoted tighter.
  * Informed customers get a lower margin floor (the overlay re-hedges them, so the fill is nearly free).
  * PnL-funded participation: once PnL is above `cushion`, a budget share may be spent on slightly negative
    margins (hard cap per order) to win volume/orders ranking.  Kill switch below kill_pnl, drawdown stop.
No cherry-pick special-casing here: the formula edge on C already is the cherry-pick.
Everything is wrapped; any problem returns {} / [].
"""
import math

from rfq.sdk import round_lot, round_quote

INFORMED = frozenset(("H3VN", "FK5S", "VG2P", "B7TR"))
GRID0, GRIDN, GRIDS = -0.30, 61, 0.01
PRIOR_MU = (-0.10, -0.06, -0.03)      # best rival edge (our favour, negative = they concede) by size bucket 2 / 4 / 10
PRIOR_SD = (0.035, 0.030, 0.030)
C_EXTRA = -0.015                      # C was more contested in Round 2


class Dealer:
    def __init__(self, n_int=10, taper_from=7,
                 # informed overlay
                 follow_scale=3.0, cap_frac=0.9, end_frac=0.96, fade_last=2, band=2.0,
                 # basis arb
                 th_enter=0.08, th_flip=0.12, arb_frac=0.50, hard_frac=0.97, arb_min=3.0,
                 # pricing
                 floor=0.02, floor_inf=0.01, size_slope=0.002, hp=0.6, skew=0.5, pend_w=0.5, soft=0.97,
                 lmax=0.30, max_edge=0.30, prior_w=20.0,
                 # participation budget / protection
                 cushion=25.0, budget_frac=0.25, dd_stop=25.0, give_unit=0.08, give_order=0.25, bonus=0.03,
                 max_tight=4, kill_pnl=-60.0,
                 # tit-for-tat layer
                 tft=True, x0=0.01, punish=0.008, forgive=0.004, drift=0.05, d_lo=-0.03, d_hi=0.04, near=0.05,
                 tft_margin=0.03, tft_dd=15.0, tft_min_pnl=0.0):
        self.n_int, self.taper_from = n_int, taper_from
        self.follow_scale, self.cap_frac, self.end_frac, self.fade_last, self.band = follow_scale, cap_frac, end_frac, fade_last, band
        self.th_enter, self.th_flip, self.arb_frac, self.hard_frac, self.arb_min = th_enter, th_flip, arb_frac, hard_frac, arb_min
        self.floor, self.floor_inf, self.size_slope = floor, floor_inf, size_slope
        self.hp, self.skew, self.pend_w, self.soft = hp, skew, pend_w, soft
        self.lmax, self.max_edge, self.prior_w = lmax, max_edge, prior_w
        self.cushion, self.budget_frac, self.dd_stop = cushion, budget_frac, dd_stop
        self.give_unit, self.give_order, self.bonus, self.max_tight, self.kill_pnl = give_unit, give_order, bonus, max_tight, kill_pnl
        self.tft, self.x0, self.punish, self.forgive, self.drift = tft, x0, punish, forgive, drift
        self.d_lo, self.d_hi = d_lo, d_hi
        self.near = near
        self.tft_margin, self.tft_dd, self.tft_min_pnl = tft_margin, tft_dd, tft_min_pnl
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.iv, self.closing, self.ver = 0, False, None
        self.px, self.sig, self.last, self.spec = {}, {}, {}, {}
        self.flow = {"A": 0.0, "B": 0.0}
        self.seen = set()
        self.ctx, self.ev, self.ce, self.Scache = {}, {}, {}, {}
        self.wins = self.losses = self.expired = 0
        self.pnl = self.peak = self.spent = self.res = 0.0
        self.nt = 0
        self.dl = {}

    def _obs(self, market):
        iv = market.get("interval_id")
        if iv is not None:
            if iv < self.iv:                      # new session on a reused object
                self._reset()
            self.iv = iv
        self.closing = bool(market.get("closing"))
        self.spec = market.get("products") or self.spec
        v = market.get("price_version")
        if not (v is not None and v == self.ver and self.px):
            self.ver = v
            for k, p in (market.get("prices") or {}).items():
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
        self._ingest(market.get("active_orders") or [])

    def _ingest(self, orders):
        pA, pB, pC = self.px.get("A"), self.px.get("B"), self.px.get("C")
        for o in orders:
            try:
                if o.get("customer_id") not in INFORMED:
                    continue
                key = (self.iv, o.get("order_id"))
                if key in self.seen:
                    continue
                self.seen.add(key)
                s = 1.0 if o["side"] == "BUY" else -1.0
                q, k = float(o["quantity"]), o["product_id"]
                if k == "A" and pA:
                    self.flow["A"] += s * q
                elif k == "B" and pB:
                    self.flow["B"] += s * q
                elif k == "C" and pA and pB and pC:
                    self.flow["A"] += s * q * 0.5 * pC / pA
                    self.flow["B"] += s * q * 0.5 * pC / pB
            except Exception:
                continue

    def fee(self, k):
        s = self.spec.get(k, {})
        return float(s.get("fee_per_unit", 0.01) or 0.0) + float(s.get("fee_rate", 0.0) or 0.0) * self.px.get(k, 0.0)

    def sg(self, k):
        return max(self.sig.get(k, 0.0), 0.0005 * self.px.get(k, 1.0))

    def gap(self):
        if not all(k in self.px for k in ("A", "B", "C")):
            return None
        return self.px["C"] - self.px["A"] - self.px["B"]

    @staticmethod
    def _posd(portfolio):
        p = (portfolio or {}).get("positions", {}) or {}
        return {k: float(p.get(k, 0.0) or 0.0) for k in ("A", "B", "C")}

    # ------------------------------------------------------------------ limits
    def _lims(self, k):
        s = self.spec.get(k, {})
        end = min(float(s.get("max_long", 50) or 50), float(s.get("max_short", 50) or 50))
        mid = min(float(s.get("interval_max_long", 2 * end) or 2 * end),
                  float(s.get("interval_max_short", 2 * end) or 2 * end))
        return mid, end

    def _glide(self):
        if self.closing or self.iv >= self.n_int:
            return 1.0
        if self.iv <= self.taper_from or self.n_int <= self.taper_from:
            return 0.0
        return max(0.0, min(1.0, (self.iv - self.taper_from) / float(self.n_int - self.taper_from)))

    def lim(self, k):
        mid, end = self._lims(k)
        return end if self.closing else mid - (mid - end) * self._glide()

    def cap(self, k):
        mid, end = self._lims(k)
        if self.closing:
            return end * self.end_frac
        hi, lo = mid * self.cap_frac, end * self.end_frac
        return hi - (hi - lo) * self._glide()

    # ------------------------------------------------------------------ position plan (arb layer + informed layer)
    def _arb_target(self, s, g, cap, hold):
        if g <= -self.th_enter and (s >= 0 or g <= -self.th_flip):
            return min(s, hold) if s > cap else cap
        if g >= self.th_enter and (s <= 0 or g >= self.th_flip):
            return max(s, -hold) if s < -cap else -cap
        return max(-hold, min(hold, s))

    def _follow(self, base):
        n_rem = max(0, self.n_int - self.iv)
        hz = min(1.0, (n_rem + 1.0) / (self.fade_last + 1.0))
        c = self.cap(base)
        return max(-c, min(c, self.follow_scale * self.flow.get(base, 0.0) * hz))

    def _plan(self, pos, tC=None):
        """-> (target C position, {A: target pos, B: target pos})."""
        g = self.gap()
        if tC is None:
            Lc = self.lim("C")
            tC = pos["C"] if g is None else self._arb_target(pos["C"], g, math.floor(self.arb_frac * Lc), math.floor(self.hard_frac * Lc))
        tp = {}
        for base in ("A", "B"):
            cb = self.cap(base)
            e = min(max(self._follow(base), tC - cb), tC + cb)
            tp[base] = e - tC
        tp["C"] = tC
        return tC, tp

    # ------------------------------------------------------------------ auction learner
    def _gcell(self, x):
        return max(0, min(GRIDN - 1, int(round((x - GRID0) / GRIDS))))

    @staticmethod
    def _bucket(q):
        return 0 if q <= 2 else (1 if q <= 5 else 2)

    def _survival(self, k, bk):
        key = (k, bk)
        S = self.Scache.get(key)
        if S is not None:
            return S
        ev = self.ev.get(key, [0.0] * GRIDN)
        ce = self.ce.get(key, [0.0] * GRIDN)
        mu = PRIOR_MU[bk] + (C_EXTRA if k == "C" else 0.0)
        sd = PRIOR_SD[bk]
        pri = [math.exp(-0.5 * (((GRID0 + i * GRIDS) - mu) / sd) ** 2) for i in range(GRIDN)]
        z = sum(pri)
        d = [ev[i] + self.prior_w * pri[i] / z for i in range(GRIDN)]
        tot = [d[i] + ce[i] for i in range(GRIDN)]
        atrisk, run = [0.0] * GRIDN, 0.0
        for i in range(GRIDN - 1, -1, -1):
            run += tot[i]
            atrisk[i] = run
        S, surv = [], 1.0
        for i in range(GRIDN):
            if atrisk[i] > 0:
                surv *= max(0.0, 1.0 - d[i] / atrisk[i])
            S.append(surv)
        self.Scache[key] = S
        return S

    def _win_prob(self, k, bk, x):
        lf = 1.0 if x <= 0.03 else max(0.0, (self.lmax - x) / (self.lmax - 0.03))
        return self._survival(k, bk)[self._gcell(x)] * lf

    def _best_x(self, k, bk, fav, fm, bonus, x_lo=-0.25, x_hi=0.25):
        best, bx = -1e9, None
        for i in range(self._gcell(x_lo), self._gcell(x_hi) + 1):
            x = GRID0 + i * GRIDS
            m = x + fav
            if m < fm:
                continue
            eu = (m + bonus) * self._win_prob(k, bk, x)
            if eu > best:
                best, bx = eu, x
        return bx

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        self._obs(market)
        self._ingest(orders)
        if self.closing or not orders or not self.px:
            return {}
        self.pnl = float((portfolio or {}).get("pnl", 0.0) or 0.0)
        self.peak = max(self.peak, self.pnl)
        pos = self._posd(portfolio)
        out = {}
        if self.pnl < self.kill_pnl:
            for o in orders:
                out[o["order_id"]] = None
            return out
        _, tp = self._plan(pos)
        self.res, self.nt = 0.0, 0
        pend = {}
        for o in orders:
            oid, k, side, q = o["order_id"], o["product_id"], o["side"], float(o["quantity"])
            if k not in self.px or side not in ("BUY", "SELL"):
                out[oid] = None
                continue
            bk = self._bucket(q)
            s = 1.0 if side == "BUY" else -1.0              # +1: customer buys, we sell
            P = self.px[k]
            V = (self.px["A"] + self.px["B"]) if k == "C" and "A" in self.px and "B" in self.px else P
            chg = -s * q
            L = max(self.lim(k), 1.0)
            cur = pos[k] + self.pend_w * pend.get(k, 0.0)
            new = cur + chg
            self.ctx[oid] = (k, side, q, None, 0.0, bk)
            if abs(new) > abs(cur) and abs(new) > self.soft * L:
                out[oid] = None
                continue
            grow = abs(new - tp[k]) - abs(cur - tp[k])       # drift away from the target position
            inv = max(-0.05, min(0.05, self.skew * self.sg(k) * grow / L))
            hf = self.hp * (self.fee("A") + self.fee("B")) if k == "C" else self.hp * self.fee(k)
            fav = s * (P - V) - hf - inv
            informed = o.get("customer_id") in INFORMED
            fm = (self.floor_inf if informed else self.floor) + self.size_slope * q
            if self.pnl < 0:
                fm += 0.01
            if self.iv >= self.n_int and grow > 0:
                fm += 0.02
            bonus = 0.0
            funded = self.pnl >= self.cushion and self.pnl >= self.peak - self.dd_stop and not (self.iv >= self.n_int and grow > 0)
            if funded and self.nt < self.max_tight:
                room = (self.budget_frac * max(0.0, self.pnl - self.cushion) - self.spent - self.res) / q
                if room > 0:
                    fm = min(fm, -min(self.give_unit, self.give_order / q, room))
                    bonus = self.bonus
            x = self._best_x(k, bk, fav, fm, bonus)
            if x is None or x > self.max_edge:
                out[oid] = None
                continue
            if self.tft and bonus == 0.0:
                dlt = self.dl.get((k, side), self.x0)
                if self.pnl < self.tft_min_pnl or self.pnl < self.peak - self.tft_dd:
                    dlt = self.x0                                            # breaker: losing -> back to cooperative, no tightening
                fl = fm if dlt >= 0 else max(fm, self.tft_margin)            # a tightened quote still needs tft_margin
                x = max(x + dlt, fl - fav)
                x = max(-0.25, x)
                if x > self.max_edge:
                    out[oid] = None
                    continue
            m = x + fav
            price = P + s * x
            tick = float(self.spec.get(k, {}).get("tick_size", 0.01))
            qp = float(round_quote(price, tick, side)) if price > 0 else 0.0
            if qp <= 0 or not math.isfinite(qp):
                out[oid] = None
                continue
            if m < 0:
                self.res += -m * q
                self.nt += 1
            out[oid] = qp
            self.ctx[oid] = (k, side, q, qp, m, bk)
            pend[k] = pend.get(k, 0.0) + chg
        if len(self.ctx) > 3000:
            for kk in list(self.ctx)[:1500]:
                self.ctx.pop(kk, None)
        return out

    # ------------------------------------------------------------------ results -> learner
    def on_customer_result(self, res):
        try:
            self._result(res)
        except Exception:
            pass

    def _result(self, res):
        cx = self.ctx.pop(res.get("order_id"), None)
        if cx is None:
            return
        k, side, q, qp, m, bk = cx
        s = 1.0 if side == "BUY" else -1.0
        key = (k, bk)
        ev = self.ev.setdefault(key, [0.0] * GRIDN)
        ce = self.ce.setdefault(key, [0.0] * GRIDN)
        Pref = self.px.get(k)
        if res.get("status") == "expired":
            self.expired += 1
            ce[self._gcell(0.03)] += 1.0
            self.Scache = {}
            return
        price = res.get("price")
        if price is None or Pref is None:
            return
        if res.get("traded"):
            self.wins += 1
            if qp is not None:
                ce[self._gcell(s * (qp - Pref))] += 1.0
            if m < 0:
                self.spent += -m * q
            if self.tft:                                                     # forgive: probe a wider price after a win
                d = self.dl.get((k, side), self.x0)
                self.dl[(k, side)] = min(self.d_hi, d + self.forgive)
        else:
            self.losses += 1
            xr = s * (float(price) - Pref)
            ev[self._gcell(xr)] += 1.0
            if self.tft and qp is not None:
                xus = s * (qp - Pref)
                d = self.dl.get((k, side), self.x0)
                if 0.0 < xus - xr <= self.near:                              # narrowly undercut: answer (big gaps are KM's job)
                    d -= self.punish
                d += self.drift * (self.x0 - d)
                self.dl[(k, side)] = max(self.d_lo, min(self.d_hi, d))
        self.Scache = {}

    # ------------------------------------------------------------------ hedging: arb + informed overlay
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        self._obs(market)
        if not all(k in self.px for k in ("A", "B", "C")):
            return []
        pos = self._posd(portfolio)
        trades = []

        def move(k, new):
            spec = self.spec.get(k, {})
            if not spec.get("tradable_against_exchange", True):
                return
            hard = self.lim(k)
            if abs(new) > hard and abs(new) > abs(pos[k]):
                new = math.copysign(hard, new)
            qty = float(round_lot(abs(new - pos[k]), float(spec.get("lot_size", 1.0) or 1.0)))
            if qty <= 0:
                return
            up = new > pos[k]
            trades.append((k, "BUY" if up else "SELL", qty))
            pos[k] += qty if up else -qty

        # 1) arb layer: C position
        tC, _ = self._plan(pos)
        Lc = self.lim("C")
        hold = math.floor(self.hard_frac * Lc)
        forced = self.closing or abs(pos["C"]) > hold
        if abs(tC - pos["C"]) >= (1.0 if forced else self.arb_min):
            move("C", tC)
        # 2) informed layer: exposure target on A and B given the C position we actually hold
        _, tp = self._plan(pos, tC=pos["C"])
        db = 0.0 if self.closing else self.band
        for base in ("A", "B"):
            cb = self.cap(base)
            if abs(tp[base] - pos[base]) > db or abs(pos[base]) > cb:
                move(base, max(-cb, min(cb, tp[base])))
        return trades
