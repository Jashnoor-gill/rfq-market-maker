"""BOT 1 - spread-arb core adapted for Round 3 (products A, B, C; C = A + B).
Pure statistical exchange arbitrage. Zero customer quotes.

Settlement rule: C settles at exactly A + B.
On exchange, gap g = P_C - (P_A + P_B) mean-reverts.
Position delta-neutral: q_C = s, q_A = -s, q_B = -s.
"""

import math
from rfq.sdk import round_lot

PRODUCTS = ("A", "B", "C")


class Dealer:
    def __init__(self, th_enter=0.04, th_flip=0.04, limit_frac=0.90, use_interval_tier=True,
                 final_interval=10, taper_in_closing_only=False):
        self.th_enter = th_enter
        self.th_flip = th_flip
        self.limit_frac = limit_frac
        self.use_interval_tier = use_interval_tier
        self.final_interval = final_interval
        self.taper_in_closing_only = taper_in_closing_only

    @staticmethod
    def _limit(spec, tier):
        if tier == "interval":
            lo = spec.get("interval_max_long", spec.get("max_long", 50))
            hi = spec.get("interval_max_short", spec.get("max_short", 50))
        else:
            lo = spec.get("max_long", 50)
            hi = spec.get("max_short", 50)
        vals = [v for v in (lo, hi) if v is not None]
        return min(vals) if vals else 50.0

    def _cap(self, market):
        products = market.get("products", {})
        closing = bool(market.get("closing"))
        late = (not self.taper_in_closing_only) and market.get("interval_id", 0) >= self.final_interval
        tier = "interval" if (self.use_interval_tier and not closing and not late) else "end"
        frac = self.limit_frac if tier == "interval" else 1.0

        lim_a = frac * self._limit(products.get("A", {}), tier)
        lim_b = frac * self._limit(products.get("B", {}), tier)
        lim_c = frac * self._limit(products.get("C", {}), tier)
        # s requires 1 C, 1 A, 1 B
        return math.floor(min(lim_c, lim_a, lim_b))

    def _target(self, s_now, gap, cap):
        if gap <= -self.th_enter and (s_now >= 0 or gap <= -self.th_flip):
            return cap
        if gap >= self.th_enter and (s_now <= 0 or gap >= self.th_flip):
            return -cap
        return max(-cap, min(cap, s_now))

    def quote(self, orders, market, portfolio):
        return {}

    def hedge(self, market, portfolio):
        prices = market.get("prices", {})
        if not all(p in prices and prices[p] > 0 for p in PRODUCTS):
            return []

        pos = (portfolio or {}).get("positions", {})
        c_pos = float(pos.get("C", 0.0) or 0.0)
        gap = prices["C"] - (prices["A"] + prices["B"])

        cap = self._cap(market)
        target_s = self._target(c_pos, gap, cap)

        # Target portfolio: C = target_s, A = -target_s, B = -target_s
        want = {
            "C": float(target_s),
            "A": -float(target_s),
            "B": -float(target_s),
        }

        trades = []
        for p in PRODUCTS:
            curr = float(pos.get(p, 0.0) or 0.0)
            diff = want[p] - curr
            if abs(diff) >= 1.0:
                side = "BUY" if diff > 0 else "SELL"
                trades.append((p, side, float(abs(diff))))
        return trades

    def on_fill(self, fill, portfolio=None, exchange=None):
        pass

    def on_customer_result(self, res):
        pass
