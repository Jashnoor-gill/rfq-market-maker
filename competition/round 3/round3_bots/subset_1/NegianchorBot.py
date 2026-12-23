"""Round 3 dealer (A, B, C; C settles at A + B). Written from scratch; no code shared with earlier bots.

Four independent ideas, switched by CFG at the bottom of the file:
 1. ALPHA: A and B trend (variance ratio ~3 at 100 ticks). Target exposure x*_X = cap * tanh(z), where
    z = (shrunk EMA drift + informed-RFQ drift) / (0.17 sigma). Informed RFQs (H3VN, FK5S, VG2P, B7TR, MR8Y,
    ZP9C, weighted) add an expected drift of w * side * qty * kappa per interval, in the product they name
    (a C RFQ loads half on A and half on B). Exposures x_A = q_A + q_C, x_B = q_B + q_C. Held to settlement.
 2. DIVIDEND GOVERNOR: customer-flow subsidy (edge paid beyond a small neutral edge) is limited to
    seed + share * max(0, gross PnL so far). Spend ahead of that pace -> quotes step back toward the neutral
    edge (floor 10 % of aggression, never fully off). No alpha -> no subsidy -> PnL cannot be run into the ground.
 3. EDGE CONTROLLER per (product, size): TFT (lose -> step toward the winner's price + 1 tick; win -> creep back)
    or WINRATE (hold a target win rate). Heavier in the last 2 intervals, lighter in the first 2.
 4. ANCHOR (optional): C is quoted off min / max(C, A + B) (the cheaper way to cover it); C packages
    (short C + long A + long B) are held to settlement, where C = A + B exactly.
SPECIALIST (optional): quote only the cheap-to-win RFQs (all size 2/4 on A, C; size 2 on B; size 10 on A, C).
Every callback is wrapped; no I/O; stdlib + rfq.sdk only.
"""
import math

from rfq.sdk import round_lot, round_quote

CFG = {'alpha': 'both', 'anchor': True, 'seed': 30.0, 'share': 0.4}

DEFAULTS = dict(
    alpha="both", anchor=False, select="all", ctl="tft",
    cap_dir=72.0, shrink=0.6, zdiv=0.35, band=3.0, hl_fast=12.0, hl_mid=40.0, c_dir=22.0, c_dev=10.0, c_dev_flat=4.0,
    flow_kappa=0.85e-4, flow_shrink=0.6,
    e_n=0.03, init={2: -0.085, 4: -0.05, 10: -0.025}, depth={2: 0.22, 4: 0.13, 10: 0.09},
    lr=0.2, win_step=0.006, target_win=0.65, eta=0.01,
    seed=30.0, share=0.4, floor=0.10, late_mult=1.4, early_mult=0.7, n_int=10,
    c_hold=18.0, c_flat=8.0, c_cap=24.0)
SIGMA = {"A": 31e-4, "B": 39.5e-4}
W = {"H3VN": 1.0, "FK5S": 0.9, "VG2P": 0.5, "B7TR": 0.5, "MR8Y": 0.4, "ZP9C": 0.2}
LEGS = {"A": {"A": 1.0}, "B": {"B": 1.0}, "C": {"A": 0.5, "B": 0.5}}


def _bucket(q):
    return 2 if q <= 3 else (4 if q <= 7 else 10)


class Dealer:
    def __init__(self, **kw):
        c = dict(DEFAULTS)
        c.update(CFG)
        c.update(kw)
        self.c = c
        self.af = 1.0 - 0.5 ** (1.0 / c["hl_fast"])
        self.am = 1.0 - 0.5 ** (1.0 / c["hl_mid"])
        self.adj = {}
        self._reset()

    def _reset(self):
        self.ver = self.iid = None
        self.n = 0
        self.last = {}
        self.mf = {"A": 0.0, "B": 0.0}
        self.mm = {"A": 0.0, "B": 0.0}
        self.S = {"A": 0.0, "B": 0.0}
        self.seen = set()
        self.lastq = {}
        self.spent = 0.0

    # ------------------------------------------------------------------ state
    def _tick(self, market):
        iid, ver = market.get("interval_id"), market.get("price_version")
        if (self.iid is not None and isinstance(iid, int) and iid < self.iid) or \
                (self.ver is not None and ver is not None and ver < self.ver):
            self._reset()
        if isinstance(iid, int):
            self.iid = iid
        if ver is not None and ver == self.ver:
            return
        self.ver = ver
        for k in ("A", "B"):
            p = market["prices"].get(k)
            if not p or p <= 0:
                continue
            if self.last.get(k):
                r = math.log(p / self.last[k])
                self.mf[k] += self.af * (r - self.mf[k])
                self.mm[k] += self.am * (r - self.mm[k])
            self.last[k] = p
        self.n += 1

    def _see(self, orders):
        if self.c["alpha"] not in ("flow", "both"):
            return
        for o in orders:
            oid = o["order_id"]
            if oid in self.seen:
                continue
            self.seen.add(oid)
            w = W.get(o.get("customer_id"), 0.0)
            if not w:
                continue
            sgn = 1.0 if o["side"] == "BUY" else -1.0
            d = w * sgn * o["quantity"] * self.c["flow_kappa"] * self.c["flow_shrink"] / 10.0   # log drift per tick
            for leg, share in LEGS[o["product_id"]].items():
                self.S[leg] += d * share

    def _target(self, k):
        c = self.c
        if c["alpha"] == "none":
            return 0.0
        mu = 0.0
        if c["alpha"] in ("trend", "both"):
            mu += c["shrink"] * 0.5 * (self.mf[k] + self.mm[k])
        if c["alpha"] in ("flow", "both"):
            mu += self.S[k]
        warm = min(1.0, max(0, self.n - 1) / 20.0)
        return c["cap_dir"] * math.tanh(warm * mu / (0.17 * SIGMA[k]) / c["zdiv"])

    # ------------------------------------------------------------------ hedging
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        self._tick(market)
        c = self.c
        prods = market["products"]
        pos = {k: float(portfolio["positions"].get(k, 0.0)) for k in ("A", "B", "C")}
        closing = bool(market.get("closing"))
        end = {k: float(min(prods[k]["max_long"], prods[k]["max_short"])) for k in pos}
        intl = {k: float(min(prods[k].get("interval_max_long", prods[k]["max_long"]),
                             prods[k].get("interval_max_short", prods[k]["max_short"]))) for k in pos}
        pc = pos["C"]
        xa, xb = self._target("A"), self._target("B")
        pdir = 0.0
        if c["alpha"] != "none" and xa * xb > 0:
            pdir = math.copysign(min(abs(xa), abs(xb), c["c_dir"], end["C"] - 1), xa)
        if c["anchor"] and abs(pc - pdir) <= (c["c_dev"] if not closing else 0.0):
            pcT = pc
        elif c["anchor"] and not closing:
            pcT = pdir + math.copysign(c["c_dev_flat"], pc - pdir)
        else:
            pcT = pdir
        pcT = max(-(end["C"] - 1), min(end["C"] - 1, pcT)) if closing else pcT
        trades = []
        dC = pcT - pc
        q = round_lot(abs(dC), prods["C"]["lot_size"])
        if q and prods["C"].get("tradable_against_exchange", True):
            trades.append(("C", "BUY" if dC > 0 else "SELL", q))
        band = c["band"] if c["alpha"] != "none" else 1.0
        for k in ("A", "B"):
            if not prods[k].get("tradable_against_exchange", True):
                continue
            lim = end[k]
            tgt = max(-lim, min(lim, (xa if k == "A" else xb) - pcT))
            d = tgt - pos[k]
            if abs(pos[k]) > end[k] and closing:
                band_k = 1.0
            else:
                band_k = band
            if abs(d) >= band_k:
                q = round_lot(abs(d), prods[k]["lot_size"])
                if q:
                    trades.append((k, "BUY" if d > 0 else "SELL", q))
        return trades

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            return {}

    def _quote(self, orders, market, portfolio):
        self._tick(market)
        if market.get("closing"):
            return {}
        self._see(orders)
        c = self.c
        P, prods = market["prices"], market["products"]
        iid = self.iid or 1
        pos = {k: float(portfolio["positions"].get(k, 0.0)) for k in ("A", "B", "C")}
        pnl = float(portfolio.get("pnl", 0.0) or 0.0)
        allowed = c["seed"] + c["share"] * max(0.0, pnl + self.spent)
        ratio = self.spent / max(allowed, 5.0)
        gov = 1.0 if ratio <= 0.8 else max(c["floor"], 1.0 - (ratio - 0.8) / 0.4 * (1.0 - c["floor"]))
        phase = c["early_mult"] if iid <= 2 else (c["late_mult"] if iid >= c["n_int"] - 1 else 1.0)
        m = gov * phase
        out = {}
        for o in orders:
            oid, prod, side, q = o["order_id"], o["product_id"], o["side"], o["quantity"]
            key = (prod, _bucket(q))
            if c["select"] == "specialist" and prod == "B" and key[1] >= 4:
                out[oid] = None
                continue
            after = pos[prod] - q if side == "BUY" else pos[prod] + q
            spec = prods[prod]
            if after > spec.get("interval_max_long", spec["max_long"]) or \
                    after < -spec.get("interval_max_short", spec["max_short"]):
                out[oid] = None
                continue
            if c["anchor"] and prod == "C" and abs(after) > c["c_cap"] and abs(after) > abs(pos["C"]):
                out[oid] = None
                continue
            ref = P[prod]
            if c["anchor"] and prod == "C":
                ab = P["A"] + P["B"]
                ref = min(ref, ab) if side == "BUY" else max(ref, ab)
            ec = self.adj.setdefault(key, c["init"][key[1]])
            e = max(c["e_n"] + m * (ec - c["e_n"]), -c["depth"][key[1]])
            price = round(ref + e if side == "BUY" else ref - e, 6)
            if price <= 0:
                out[oid] = None
                continue
            price = round_quote(price, spec["tick_size"], side)
            used = (price - ref) if side == "BUY" else (ref - price)
            self.lastq[oid] = (price, side, key, used, iid, spec["tick_size"])
            out[oid] = price
        if len(self.lastq) > 600:
            self.lastq = {k: v for k, v in self.lastq.items() if v[4] >= iid - 1}
        return out

    # ------------------------------------------------------------------ feedback
    def on_customer_result(self, result):
        try:
            info = self.lastq.get(result.get("order_id"))
            if not info:
                return
            price, side, key, used, iid, tick = info
            c = self.c
            ec = self.adj.get(key, c["init"][key[1]])
            traded = bool(result.get("traded"))
            filled = result.get("status") == "filled" and result.get("price") is not None
            if traded:
                self.spent += max(0.0, c["e_n"] - used) * float(result.get("quantity", 0))
            if c["ctl"] == "winrate":
                if traded or filled:
                    ec += c["eta"] * ((1.0 if traded else 0.0) - c["target_win"])
            else:
                if traded:
                    ec += c["win_step"]
                elif filled:
                    wp = float(result["price"])
                    gap = (price - wp) if side == "BUY" else (wp - price)
                    if gap > 0:
                        ec -= c["lr"] * (gap + tick)
            self.adj[key] = max(-c["depth"][key[1]], min(c["e_n"], ec))
        except Exception:
            pass

    def on_fill(self, fill, portfolio=None, exchange=None):
        pass
