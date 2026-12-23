"""BOT 2 - BASIS ARB (Round 3, products A, B, C; C settles at A + B exactly).

Idea. On the exchange C trades near A + B with a mean-reverting gap g = C - A - B (AR(1), phi ~0.93,
half-life ~5 s, stationary sd ~0.10).  At settlement the gap is exactly zero, so a delta-hedged unit of C
held to settlement earns its entry gap with no price risk:

      g < 0 (C cheap) : long C, short A and B       g > 0 (C rich) : short C, long A and B

  * Package state is simply the C position.  Delta hedge: pos_A + pos_C -> ~0 and pos_B + pos_C -> ~0, so
    every change in C is mirrored in A and B automatically (and customer A/B fills are flattened once their
    residual exceeds `band`).
  * Exchange arb: enter to `arb_frac` of the C limit when |g| > th_enter; flip sides only when |g| > th_flip;
    otherwise hold (no wasted fees).  Cost of one entered unit ~ 0.02 (C) + 0.01 + 0.01 = 0.04.
  * Customer C fills ARE arb entries, at the customer's price instead of the exchange's: a C RFQ is priced on
    the settlement formula, so we can quote THROUGH the exchange price when the gap favours us, win more of
    them and still keep `floor + keep * surplus` as margin.  No exchange fee is paid for the C leg.
  * A and B RFQs: plain small positive edge (no formula edge exists), residual hedged.
  * Informed customers are NOT followed here (that is Bot 1); they just get a little extra margin.
  * Limits: C is the binding one (+-50 in session, +-25 at settlement).  Caps glide from the session limit to
    the end limit after `taper_from`; unwinding the package costs fees only.
Everything is wrapped; any problem returns {} / [].
"""
import math

from rfq.sdk import round_lot, round_quote

INFORMED = frozenset(("H3VN", "FK5S", "VG2P", "B7TR"))


class Dealer:
    def __init__(self, n_int=10, taper_from=7,
                 # exchange arb
                 th_enter=0.08, th_flip=0.12, arb_frac=0.90, hard_frac=0.97, arb_min=3.0,
                 band=3.0, band_close=0.5, tgt_frac=0.3,
                 # customer pricing
                 floor=0.02, keep=0.3, size_slope=0.002, ab_margin=0.03, tox=0.02,
                 hp=0.6, skew=0.5, pend_w=0.5, max_edge=0.30, min_x=-0.25, soft=0.97,
                 # protection
                 kill_pnl=-60.0):
        self.n_int, self.taper_from = n_int, taper_from
        self.th_enter, self.th_flip, self.arb_frac, self.hard_frac = th_enter, th_flip, arb_frac, hard_frac
        self.arb_min, self.band, self.band_close, self.tgt_frac = arb_min, band, band_close, tgt_frac
        self.floor, self.keep, self.size_slope, self.ab_margin, self.tox = floor, keep, size_slope, ab_margin, tox
        self.hp, self.skew, self.pend_w, self.max_edge, self.min_x = hp, skew, pend_w, max_edge, min_x
        self.soft, self.kill_pnl = soft, kill_pnl
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.iv, self.closing, self.ver = 0, False, None
        self.px, self.sig, self.last, self.spec = {}, {}, {}, {}
        self.wins = self.losses = self.expired = 0

    def _obs(self, market):
        iv = market.get("interval_id")
        if iv is not None:
            if iv < self.iv:
                self._reset()
            self.iv = iv
        self.closing = bool(market.get("closing"))
        self.spec = market.get("products") or self.spec
        v = market.get("price_version")
        if v is not None and v == self.ver and self.px:
            return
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

    def fee(self, k):
        s = self.spec.get(k, {})
        return float(s.get("fee_per_unit", 0.01) or 0.0) + float(s.get("fee_rate", 0.0) or 0.0) * self.px.get(k, 0.0)

    def sg(self, k):
        return max(self.sig.get(k, 0.0), 0.0005 * self.px.get(k, 1.0))

    def gap(self):
        if not all(k in self.px for k in ("A", "B", "C")):
            return None
        return self.px["C"] - self.px["A"] - self.px["B"]

    # ------------------------------------------------------------------ limits
    def _lims(self, k):
        s = self.spec.get(k, {})
        end = min(float(s.get("max_long", 50) or 50), float(s.get("max_short", 50) or 50))
        mid = min(float(s.get("interval_max_long", 2 * end) or 2 * end),
                  float(s.get("interval_max_short", 2 * end) or 2 * end))
        return mid, end

    def lim(self, k):
        """Position limit that binds now (glides from the session limit to the end limit)."""
        mid, end = self._lims(k)
        if self.closing or self.iv >= self.n_int:
            return end
        if self.iv <= self.taper_from or self.n_int <= self.taper_from:
            return mid
        fr = max(0.0, min(1.0, (self.iv - self.taper_from) / float(self.n_int - self.taper_from)))
        return mid - (mid - end) * fr

    @staticmethod
    def _posd(portfolio):
        p = (portfolio or {}).get("positions", {}) or {}
        return {k: float(p.get(k, 0.0) or 0.0) for k in ("A", "B", "C")}

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        self._obs(market)
        if self.closing or not orders or not self.px:
            return {}
        if float((portfolio or {}).get("pnl", 0.0) or 0.0) < self.kill_pnl:
            return {o["order_id"]: None for o in orders}
        pos = self._posd(portfolio)
        pend = {}
        out = {}
        for o in orders:
            oid, k, side, q = o["order_id"], o["product_id"], o["side"], float(o["quantity"])
            if k not in self.px or side not in ("BUY", "SELL"):
                out[oid] = None
                continue
            s = 1.0 if side == "BUY" else -1.0                 # +1: customer buys, we sell
            P = self.px[k]
            V = (self.px["A"] + self.px["B"]) if k == "C" and "A" in self.px and "B" in self.px else P
            chg = -s * q
            L = max(self.lim(k), 1.0)
            cur = pos[k] + self.pend_w * pend.get(k, 0.0)
            new = cur + chg
            if abs(new) > abs(cur) and abs(new) > self.soft * L:
                out[oid] = None
                continue
            grow = abs(new) - abs(cur)
            inv = self.skew * self.sg(k) * grow / L
            hf = self.hp * (self.fee("A") + self.fee("B")) if k == "C" else self.hp * self.fee(k)
            fav = s * (P - V) - hf - inv                       # margin we would have by quoting the exchange price
            if k == "C":
                m = self.floor + self.keep * max(0.0, fav) + self.size_slope * q
            else:
                m = self.ab_margin + self.size_slope * q
            if o.get("customer_id") in INFORMED:
                m += self.tox
            x = max(self.min_x, m - fav)                       # edge vs exchange price, in our favour
            if x > self.max_edge:
                out[oid] = None
                continue
            price = P + s * x
            if price <= 0:
                out[oid] = None
                continue
            tick = float(self.spec.get(k, {}).get("tick_size", 0.01))
            qp = float(round_quote(price, tick, side))
            if qp <= 0 or not math.isfinite(qp):
                out[oid] = None
                continue
            out[oid] = qp
            pend[k] = pend.get(k, 0.0) + chg
        return out

    # ------------------------------------------------------------------ hedging + exchange arb
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _arb_target(self, s, g, cap, hold):
        """Target C position. Entry goes to cap; flips need |g| > th_flip; a position beyond cap is only trimmed to hold."""
        if g <= -self.th_enter and (s >= 0 or g <= -self.th_flip):
            return min(s, hold) if s > cap else cap
        if g >= self.th_enter and (s <= 0 or g >= self.th_flip):
            return max(s, -hold) if s < -cap else -cap
        return max(-hold, min(hold, s))

    def _hedge(self, market, portfolio):
        self._obs(market)
        g = self.gap()
        if g is None:
            return []
        pos = self._posd(portfolio)
        trades = []

        def move(k, new):
            spec = self.spec.get(k, {})
            if not spec.get("tradable_against_exchange", True):
                return
            hard = self.lim(k)
            if abs(new) > hard and abs(new) > abs(pos[k]):          # never push past a limit
                new = math.copysign(hard, new)
            qty = float(round_lot(abs(new - pos[k]), float(spec.get("lot_size", 1.0) or 1.0)))
            if qty <= 0:
                return
            up = new > pos[k]
            trades.append((k, "BUY" if up else "SELL", qty))
            pos[k] += qty if up else -qty

        # 1) exchange arb on C (also trims C to the gliding limit)
        Lc = self.lim("C")
        cap = math.floor(self.arb_frac * Lc)
        hold = math.floor(self.hard_frac * Lc)
        tgt = self._arb_target(pos["C"], g, cap, hold)
        d = tgt - pos["C"]
        if abs(d) >= (1.0 if (self.closing or abs(pos["C"]) > hold) else self.arb_min):
            move("C", tgt)

        # 2) delta hedge: pos_A + pos_C and pos_B + pos_C back towards zero
        band = self.band_close if self.closing else self.band
        for base in ("A", "B"):
            exp = pos[base] + pos["C"]
            if abs(exp) > band:
                move(base, pos[base] - (exp - math.copysign(self.tgt_frac * band, exp)))
        return trades

    # ------------------------------------------------------------------ results
    def on_customer_result(self, result):
        try:
            if result.get("status") == "expired":
                self.expired += 1
            elif result.get("traded"):
                self.wins += 1
            else:
                self.losses += 1
        except Exception:
            pass
