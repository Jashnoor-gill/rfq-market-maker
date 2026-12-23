"""zr_smart_3: Round 3 realistic-field opponent (Claude-built). a_q={2: -0.072, 4: -0.032, 10: 0.005}, w=0.03, hedge=full, inform=trade."""
import random

from rfq.sdk import round_lot, round_quote

INF = {'H3VN': 0.02044, 'FK5S': 0.01988, 'VG2P': 0.01344, 'B7TR': 0.0133}
SIG = {"A": 0.38, "B": 0.202}
LOAD = {"A": (1, 0), "B": (0, 1), "C": (1, 1)}


class Dealer:
    def __init__(self):
        self.a, self.w, self.hedge_mode, self.inform = {2: -0.072, 4: -0.032, 10: 0.005}, 0.03, "full", "trade"
        self.rng, self.cap, self.k, self.avoid = random.Random(7101), 100, 240.0, 0
        self.sig, self.seen, self.v0 = [], set(), None

    def _b(self, q):
        return 2 if q <= 3 else (4 if q <= 7 else 10)

    def quote(self, orders, market, portfolio):
        out = {}
        try:
            px, prods = market["prices"], market["products"]
            iid = int(market.get("interval_id") or 1)
            for o in orders:
                if o["order_id"] not in self.seen:
                    self.seen.add(o["order_id"])
                    kk = INF.get(o.get("customer_id"), 0.0)
                    if kk:
                        s = 1.0 if o["side"] == "BUY" else -1.0
                        la, lb = LOAD[o["product_id"]]
                        q = float(o["quantity"]) / 5.33
                        t0 = (iid - 1) * 10
                        self.sig.append((t0, t0 + 210, kk * SIG["A"] * s * la * q, kk * SIG["B"] * s * lb * q))
                p, side, q = o["product_id"], o["side"], float(o["quantity"])
                e = self.a[self._b(q)] + self.w * self.rng.uniform(-1, 1)
                if self.inform == "avoid" and o.get("customer_id") in INF:
                    e += self.avoid
                ref = px[p]
                out[o["order_id"]] = round_quote(ref + e if side == "BUY" else ref - e, prods[p]["tick_size"], side)
        except Exception:
            return {}
        return out

    def hedge(self, market, portfolio):
        try:
            v = int(market.get("price_version") or 0)
            if self.v0 is None:
                self.v0 = v
            t = v - self.v0
            pos = portfolio["positions"]
            if self.hedge_mode == "none":
                tgt = {"A": pos.get("A", 0) + pos.get("C", 0), "B": pos.get("B", 0) + pos.get("C", 0)}
            else:
                tgt = {"A": 0.0, "B": 0.0}
            if self.inform == "trade":
                ma = sum(da * max(0, min(t1, 123) - max(t, t0)) for t0, t1, da, db in self.sig if t1 > t)
                mb = sum(db * max(0, min(t1, 123) - max(t, t0)) for t0, t1, da, db in self.sig if t1 > t)
                tgt = {"A": max(-self.cap, min(self.cap, self.k * ma)), "B": max(-self.cap, min(self.cap, self.k * mb))}
            closing = market.get("closing")
            out = []
            c = pos.get("C", 0.0)
            if closing and abs(c) > 25:
                c2 = 25 if c > 0 else -25
                out.append(("C", "SELL" if c > c2 else "BUY", round_lot(abs(c - c2), 1)))
                c = c2
            for p in ("A", "B"):
                cur = pos.get(p, 0.0)
                want = tgt[p] - c
                L = 50 if closing else 100
                want = max(-L, min(L, want))
                q = round_lot(abs(want - cur), 1)
                if q >= 1:
                    out.append((p, "BUY" if want > cur else "SELL", q))
            return out
        except Exception:
            return []
