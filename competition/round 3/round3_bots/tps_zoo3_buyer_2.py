"""zoo3_buyer_2: Round 3 zoo opponent (Claude-built). edge ~ U(-0.08, 0.0), hedge = full."""
import random

from rfq.sdk import round_lot, round_quote


class Dealer:
    def __init__(self, lo=-0.08, hi=0.0, hedge="full", seed=1001):
        self.lo, self.hi, self.hedge_mode, self.rng = lo, hi, hedge, random.Random(seed)

    def quote(self, orders, market, portfolio):
        out = {}
        try:
            px, prods = market["prices"], market["products"]
            for o in orders:
                p = o["product_id"]
                e = self.rng.uniform(self.lo, self.hi)
                side = o["side"]
                ref = px[p]
                out[o["order_id"]] = round_quote(ref + e if side == "BUY" else ref - e, prods[p]["tick_size"], side)
        except Exception:
            return {}
        return out

    def hedge(self, market, portfolio):
        try:
            if self.hedge_mode == "none":
                return []
            pos = portfolio["positions"]
            f = 1.0 if self.hedge_mode == "full" else 0.5
            dA = pos.get("A", 0.0) + pos.get("C", 0.0)
            dB = pos.get("B", 0.0) + pos.get("C", 0.0)
            out = []
            closing = market.get("closing")
            for p, d in (("A", dA), ("B", dB)):
                spec = market["products"][p]
                q = round_lot(abs(f * d), spec["lot_size"])
                if q > 0:
                    out.append((p, "SELL" if d > 0 else "BUY", q))
            if closing and abs(pos.get("C", 0.0)) > 25:
                c = pos["C"]
                out.append(("C", "SELL" if c > 0 else "BUY", round_lot(abs(c) - 25, 1)))
            return out
        except Exception:
            return []
