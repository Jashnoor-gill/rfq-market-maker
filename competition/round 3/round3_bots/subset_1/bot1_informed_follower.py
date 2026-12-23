"""BOT 1 - INFORMED FOLLOWER (Round 3, products A, B, C; C settles at A + B).

One idea only: four customers (H3VN, FK5S, VG2P, B7TR) are informed. After they ask, the price drifts their
way for ~20 intervals (flat "box" push, ~0.85 bp per unit per interval), whether or not anyone fills them.
A 10-interval session is shorter than that kernel, so the push never expires: the drift is the running sum of
every informed RFQ seen so far.  We therefore hold A/B in the direction of that running sum.

  * Flow tracker : signed informed quantity, A orders on A, B orders on B, a C order splits 1/2 onto each base
                   with the compendium's price weighting  d_A = kappa*(q_A*s*P_A + 0.5*q_C*s*P_C).
  * Position     : target exposure (position + C position) = follow_scale * flow, clipped to a cap that glides
                   from the during-session limit to the end-of-session limit (taper_from .. n_int).
  * C            : never traded on purpose.  A C fill just counts as exposure on both A and B; it is only
                   reduced directly if C itself nears its own limit.
  * Quoting      : informed RFQs get a slightly generous price (we want the fill, then the hedge flips us
                   with the flow).  Everyone else gets a small positive edge.  No cherry-picking, no
                   auction learning (those belong to later bots).
  * Safety       : every public method is wrapped, falls back to {} / [], never raises.
"""
import math

from rfq.sdk import round_lot, round_quote

INFORMED = frozenset(("H3VN", "FK5S", "VG2P", "B7TR"))
KAPPA = 0.85e-4


class Dealer:
    def __init__(self, n_int=10, taper_from=7, follow_scale=3.0, cap_frac=0.9, end_frac=0.96,
                 band=2.0, fade_last=2, inf_edge=-0.02, uninf_edge=0.03, soft=0.85, c_cap_frac=0.8):
        self.n_int = n_int                  # intervals per session (Round 3 live: 10)
        self.taper_from = taper_from        # start gliding to the end limits after this interval
        self.follow_scale = follow_scale    # units held per unit of informed flow
        self.cap_frac = cap_frac            # share of the during-session limit we allow ourselves
        self.end_frac = end_frac            # share of the end-of-session limit at the very end
        self.band = band                    # no exchange trade if we are this close to target
        self.fade_last = fade_last          # shrink targets over the last intervals (little drift left to earn)
        self.inf_edge = inf_edge            # edge on informed RFQs (negative = we subsidise to win)
        self.uninf_edge = uninf_edge        # edge on all other RFQs
        self.soft = soft                    # decline fills that push a position past this share of its limit
        self.c_cap_frac = c_cap_frac        # C is only reduced directly beyond this share of its cap
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self):
        self.iv = 0
        self.closing = False
        self.prices = {}
        self.products = {}
        self.seen = set()
        self.flow = {"A": 0.0, "B": 0.0}    # signed informed flow, in units of the base product
        self.wins = self.losses = self.expired = 0

    def _sync(self, market):
        iv = market.get("interval_id")
        if iv is not None:
            if iv < self.iv:                # a new session reused this object: start clean
                self._reset()
            self.iv = iv
        self.closing = bool(market.get("closing"))
        self.products = market.get("products") or self.products
        pr = market.get("prices") or {}
        for k, v in pr.items():
            try:
                v = float(v)
            except Exception:
                continue
            if v > 0 and math.isfinite(v):
                self.prices[k] = v
        self._ingest(market.get("active_orders") or [])

    def _ingest(self, orders):
        """Add each informed RFQ to the running flow exactly once."""
        pA, pB, pC = self.prices.get("A"), self.prices.get("B"), self.prices.get("C")
        for o in orders:
            try:
                if o.get("customer_id") not in INFORMED:
                    continue
                key = (self.iv, o.get("order_id"))
                if key in self.seen:
                    continue
                self.seen.add(key)
                s = 1.0 if o["side"] == "BUY" else -1.0
                q = float(o["quantity"])
                k = o["product_id"]
                if k == "A" and pA:
                    self.flow["A"] += s * q
                elif k == "B" and pB:
                    self.flow["B"] += s * q
                elif k == "C" and pC and pA and pB:
                    # push on each base = kappa * 0.5 * q * P_C ; express it in units of that base
                    self.flow["A"] += s * q * 0.5 * pC / pA
                    self.flow["B"] += s * q * 0.5 * pC / pB
            except Exception:
                continue

    # ------------------------------------------------------------------ limits
    def _lims(self, k):
        s = self.products.get(k, {})
        end = min(float(s.get("max_long", 50) or 50), float(s.get("max_short", 50) or 50))
        mid = min(float(s.get("interval_max_long", 2 * end) or 2 * end),
                  float(s.get("interval_max_short", 2 * end) or 2 * end))
        return mid, end

    def _glide(self):
        """0 during the session, rising to 1 at the last interval (and the closing window)."""
        if self.closing or self.iv >= self.n_int:
            return 1.0
        if self.iv <= self.taper_from or self.n_int <= self.taper_from:
            return 0.0
        return max(0.0, min(1.0, (self.iv - self.taper_from) / float(self.n_int - self.taper_from)))

    def cap(self, k):
        """Largest |position| we are willing to hold in k right now."""
        mid, end = self._lims(k)
        if self.closing:
            return end * self.end_frac
        g = self._glide()
        hi, lo = mid * self.cap_frac, end * self.end_frac
        return hi - (hi - lo) * g

    def lim_now(self, k):
        """Hard-ish limit used for gating fills (glides like cap, without the safety fractions)."""
        mid, end = self._lims(k)
        if self.closing:
            return end
        return mid - (mid - end) * self._glide()

    def target(self, base):
        n_rem = max(0, self.n_int - self.iv)
        horizon = min(1.0, (n_rem + 1.0) / (self.fade_last + 1.0))
        t = self.follow_scale * self.flow.get(base, 0.0) * horizon
        c = self.cap(base)
        return max(-c, min(c, t))

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        self._sync(market)
        self._ingest(orders)
        if self.closing or not orders:
            return {}
        pos = portfolio.get("positions", {}) if portfolio else {}
        pend = {}
        out = {}
        for o in orders:
            oid, k, side = o["order_id"], o["product_id"], o["side"]
            q = float(o["quantity"])
            P = self.prices.get(k)
            if P is None or side not in ("BUY", "SELL"):
                out[oid] = None
                continue
            s = 1.0 if side == "BUY" else -1.0            # +1: customer buys, we sell
            chg = -s * q
            cur = float(pos.get(k, 0.0) or 0.0) + 0.5 * pend.get(k, 0.0)
            new = cur + chg
            if abs(new) > abs(cur) and abs(new) > self.soft * self.lim_now(k):
                out[oid] = None                           # would crowd the limit
                continue
            edge = self.inf_edge if o.get("customer_id") in INFORMED else self.uninf_edge
            price = P + s * edge
            if price <= 0:
                out[oid] = None
                continue
            tick = float(self.products.get(k, {}).get("tick_size", 0.01))
            qp = float(round_quote(price, tick, side))
            if qp <= 0 or not math.isfinite(qp):
                out[oid] = None
                continue
            out[oid] = qp
            pend[k] = pend.get(k, 0.0) + chg
        return out

    # ------------------------------------------------------------------ hedging / the overlay
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        self._sync(market)
        if not self.prices:
            return []
        pos = {k: float((portfolio.get("positions", {}) or {}).get(k, 0.0) or 0.0) for k in ("A", "B", "C")}
        trades = []

        def trade(k, new):
            spec = self.products.get(k, {})
            if not spec.get("tradable_against_exchange", True):
                return
            qty = float(round_lot(abs(new - pos[k]), float(spec.get("lot_size", 1.0) or 1.0)))
            if qty <= 0:
                return
            trades.append((k, "BUY" if new > pos[k] else "SELL", qty))
            pos[k] += qty if new > pos[k] else -qty

        # 1) C: only trimmed if it nears its own cap (its exposure is otherwise just part of A/B)
        capc = self.cap("C")
        if abs(pos["C"]) > (1.0 if self.closing else self.c_cap_frac) * capc:
            trade("C", math.copysign(capc if self.closing else self.c_cap_frac * capc, pos["C"]))

        # 2) A and B: follow the informed flow, counting C as exposure on both
        db = 0.0 if self.closing else self.band
        for base in ("A", "B"):
            cap = self.cap(base)
            exp = pos[base] + pos["C"]
            d = self.target(base) - exp
            if abs(d) <= db and abs(pos[base]) <= cap:
                continue
            new = max(-cap, min(cap, pos[base] + d))
            trade(base, new)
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
