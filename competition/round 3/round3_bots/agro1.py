"""R3 BOT 1 - MAX-GROSS INFORMED FOLLOWER (products A, B, C; C settles at A + B).  PnL engine only: it never quotes customers.

IDEA
  Four customers are informed.  After one of them asks, the price drifts their way for ~20 intervals (flat push,
  ~0.85 bp per unit per interval) whether or not anyone fills them.  A live session is 10 intervals, so the push never
  expires inside a session: the drift is just the running sum F of every informed RFQ seen so far.  We hold A and B
  in the direction of F, as large as the limits allow, and keep that until the closing window.

WHAT IS "MAX-GROSS" (the three changes vs the earlier follower bots, each measured on the training tape)
  1. EXPOSURE THROUGH C.  C is exposure on BOTH bases (C settles at A + B) and has its own limit.  So exposure_A = pos_A + pos_C
     can reach cap_AB + cap_C (about 97 + 48 = 145) during the session instead of ~90.            (+31% PnL vs cap ~98)
  2. NO TAPER.  The during-session limit (2x) is only checked at interval boundaries; the end limit (1x) only matters at
     settlement.  Inventory is therefore held at the 2x level through the last interval and cut to the end limit in the
     first call of the closing window (cost: fees only, ~$1-2).                                    (+19% PnL vs tapering from interval 7)
  3. NEAR BANG-BANG SIZING.  Over 500 sessions only the average counts, so we are risk neutral: target = clip(scale * F),
     with a large scale.  Live flow is ~2.5x the history's (50 vs 20 RFQs per interval), so the cap binds almost at once.

DEFAULT PARAMETERS (and why; sweep ranges are what I would test)
  follow_scale 16.0   exposure units held per unit of informed flow F; saturates at |F| ~ 9.  Tape: scale 4 -> 260, 8 -> 287,
                      16 -> 299, 32 -> 311, inf -> 320 (mean PnL per 10-interval window, higher = more variance).  Sweep {4, 16, 1e9}.
  f_min 2.0           |F| below this -> target 0 (avoids flipping on noise).  Sweep {0, 2, 6}.
  b7tr_w 0.0          B7TR's push is delayed (zero effect up to ~10 intervals), i.e. never arrives inside a 10-interval session.
                      Tape: weight 0 -> 314, 0.6 -> 287, 1.0 -> 270.  Sweep {0, 0.3}.  H3VN, FK5S, VG2P have weight 1.
  in_frac 0.97        share of the during-session limit used (A/B 97, C 48).  The bot never quotes, so no fill can push us over.
  end_frac 0.98       share of the end-of-session limit held after the cut (A/B 49, C 24).  Each unit over costs $1 / 0.5 / 1.5.
  band 2, c_band 2    do not trade for changes smaller than this (saves fees; ignored in the closing window).
  arb True            C-vs-(A+B) basis (gap g = C - A - B, AR(1), half-life ~1 interval, settles at exactly 0): the spare C capacity
  th_enter 0.08       is used as a hold-to-settlement arbitrage: long C (short A and B) when g <= -th_enter, short C when
  th_flip 0.12        g >= +th_enter; flip sides only beyond th_flip.  Round trip fee ~0.04 per unit.  The follower's exposure
  arb_frac 0.5        target always has priority over the arb (C is moved only inside the range the exposure targets allow).
                      Set arb=False for a pure ablation.

EXPECTED (in-sample, training tape, 10-interval windows, 20 RFQs/interval): ~$290-320 per session before the arb; live drift
should be stronger.  Treat it as a ranking of settings, not a forecast.

THINGS TO CHECK IN YOUR RUNS
  * penalties line must be 0 and final positions must be inside +-49 / +-49 / +-24 (otherwise the closing cut failed).
  * ~15-40 exchange trades per session; a large number means churn (raise band / f_min).
  * assumes the live exchange checks the 2x limit at interval boundaries and the 1x limit only at settlement (as in the demo).
Every public method is wrapped: on any problem it returns {} / [].
"""
import math

from rfq.sdk import round_lot

INFORMED = ("H3VN", "FK5S", "VG2P", "B7TR")


class Dealer:
    def __init__(self, follow_scale=16.0, f_min=2.0, b7tr_w=0.0,
                 in_frac=0.97, end_frac=0.98, band=2.0, c_band=2.0,
                 arb=True, th_enter=0.08, th_flip=0.12, arb_frac=0.5):
        self.follow_scale, self.f_min = follow_scale, f_min
        self.w = {"H3VN": 1.0, "FK5S": 1.0, "VG2P": 1.0, "B7TR": b7tr_w}
        self.in_frac, self.end_frac = in_frac, end_frac
        self.band, self.c_band = band, c_band
        self.arb, self.th_enter, self.th_flip, self.arb_frac = arb, th_enter, th_flip, arb_frac
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.iv = 0
        self.closing = False
        self.spec = {}
        self.px = {}
        self.F = {"A": 0.0, "B": 0.0}       # signed informed flow, in units of the base product
        self.seen = set()

    def _sync(self, market):
        iv = market.get("interval_id")
        if iv is not None:
            if iv < self.iv:                 # a new session reused this object
                self._reset()
            self.iv = iv
        self.closing = bool(market.get("closing"))
        sp = market.get("products")
        if sp:
            self.spec = sp
        for k, v in (market.get("prices") or {}).items():
            try:
                v = float(v)
            except Exception:
                continue
            if v > 0 and math.isfinite(v):
                self.px[k] = v
        self._ingest(market.get("active_orders") or [])

    def _ingest(self, orders):
        """Add each informed RFQ to the running flow exactly once (a C order counts half on each base, price weighted)."""
        pA, pB, pC = self.px.get("A"), self.px.get("B"), self.px.get("C")
        for o in orders:
            try:
                w = self.w.get(o.get("customer_id"), 0.0)
                if w <= 0:
                    continue
                key = (self.iv, o.get("order_id"))
                if key in self.seen:
                    continue
                s = 1.0 if o["side"] == "BUY" else -1.0
                q = float(o["quantity"])
                k = o["product_id"]
                if k == "A":
                    self.F["A"] += w * s * q
                elif k == "B":
                    self.F["B"] += w * s * q
                elif k == "C" and pA and pB and pC:
                    self.F["A"] += w * s * q * 0.5 * pC / pA
                    self.F["B"] += w * s * q * 0.5 * pC / pB
                else:
                    continue                  # C order but prices not known yet: retry on the next call
                self.seen.add(key)
            except Exception:
                continue

    # ------------------------------------------------------------------ limits
    def _lims(self, k):
        s = self.spec.get(k) or {}
        end = min(float(s.get("max_long") or 50.0), float(s.get("max_short") or 50.0))
        mid = min(float(s.get("interval_max_long") or 2 * end), float(s.get("interval_max_short") or 2 * end))
        return mid, end

    def lim(self, k):
        """Hard limit that binds now (2x in the session, 1x in the closing window)."""
        mid, end = self._lims(k)
        return end if self.closing else mid

    def cap(self, k):
        """Largest |position| we allow ourselves now."""
        return float(math.floor((self.end_frac if self.closing else self.in_frac) * self.lim(k)))

    # ------------------------------------------------------------------ position plan
    def _target(self, base, E):
        f = self.F[base]
        if abs(f) < self.f_min:
            return 0.0
        return max(-E, min(E, self.follow_scale * f))

    def _plan(self, pos, g):
        """-> (pos_A, pos_B, pos_C) targets.  Exposure targets tA, tB are met with pos_X + pos_C; C is chosen inside the
        range that keeps pos_A and pos_B inside their caps (C is the only way past cap_AB)."""
        capA, capB, capC = self.cap("A"), self.cap("B"), self.cap("C")
        tA = self._target("A", capA + capC)
        tB = self._target("B", capB + capC)
        lo = max(tA - capA, tB - capB, -capC)
        hi = min(tA + capA, tB + capB, capC)
        cc = max(-capC, min(capC, pos["C"]))
        if lo <= hi:
            pref = cc
            if self.arb and not self.closing and g is not None:
                ac = self.arb_frac * capC
                if g <= -self.th_enter and (cc >= 0 or g <= -self.th_flip):
                    pref = max(cc, ac)                 # C cheap: long C against A and B
                elif g >= self.th_enter and (cc <= 0 or g >= self.th_flip):
                    pref = min(cc, -ac)                # C rich: short C against A and B
            c = max(lo, min(hi, pref))
        else:                                          # exposures larger than A/B/C can carry: use C as far as it helps
            c = max(-capC, min(capC, 0.5 * (tA + tB)))
        a = max(-capA, min(capA, tA - c))
        b = max(-capB, min(capB, tB - c))
        return int(round(a)), int(round(b)), int(round(c))

    # ------------------------------------------------------------------ quoting (none) / hedging (the strategy)
    def quote(self, orders, market, portfolio):
        try:
            self._sync(market)
            self._ingest(orders or [])      # make sure this interval's RFQs are counted before the first hedge()
        except Exception:
            pass
        return {}

    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        self._sync(market)
        if not all(k in self.px for k in ("A", "B", "C")):
            return []
        p = (portfolio or {}).get("positions", {}) or {}
        pos = {k: float(p.get(k, 0.0) or 0.0) for k in ("A", "B", "C")}
        g = self.px["C"] - self.px["A"] - self.px["B"]
        a, b, c = self._plan(pos, g)
        tgt = {"A": float(a), "B": float(b), "C": float(c)}
        trades = []
        # reduce exposure first, then add (a trade that worsens a limit breach is rejected by the exchange)
        for k in sorted(("A", "B", "C"), key=lambda x: -(abs(pos[x]) - abs(tgt[x]))):
            spec = self.spec.get(k) or {}
            if not spec.get("tradable_against_exchange", True):
                continue
            d = tgt[k] - pos[k]
            band = 0.0 if self.closing else (self.c_band if k == "C" else self.band)
            over = abs(pos[k]) > self.cap(k)
            if abs(d) < 1.0 or (abs(d) < band and not over):
                continue
            hard = self.lim(k)
            new = max(-hard, min(hard, pos[k] + d))
            qty = float(round_lot(abs(new - pos[k]), float(spec.get("lot_size", 1.0) or 1.0)))
            if qty <= 0:
                continue
            trades.append((k, "BUY" if new > pos[k] else "SELL", qty))
            pos[k] += qty if new > pos[k] else -qty
        return trades

    def on_customer_result(self, result):
        pass