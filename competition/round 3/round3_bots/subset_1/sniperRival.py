"""RIVAL 1 - SNIPER (Round 3, products A, B, C).
An ultra-tight, honest, fee-clearing quoter with online markup learning,
capacity-aware limit controls, size-scaled toxic protection, and basis arbitrage.

Key Design:
1. Tight honest quoting: Learns online base markup per product using stochastic approximation
   toward target win rate (tw), with adaptive undercutting when rivals win.
2. Size-scaled toxic protection: Informed customers (H3VN, VG2P, FK5S, B7TR) receive wider
   markups scaled by order size (2, 4, 10 lots) to neutralize adverse selection.
3. Concurrent order capacity tracking: Prevents interval limit breaches when multiple RFQs arrive.
4. Zero directional inventory: Aggressive flattening against the exchange at every tick.
5. Statistical basis arbitrage: Captures risk-free mispricings between C and (A + B).
"""
import math
from rfq.sdk import round_lot, round_quote

TOXIC_IDS = {"FK5S": 1.0, "H3VN": 1.1, "VG2P": 1.0, "B7TR": 0.9, "MR8Y": 0.3}


class Dealer:
    def __init__(self, target_win=0.50, step=0.006, start_markup=0.025, floor_pad=0.003, max_markup=0.30,
                 pull=0.20, undercut=0.01, tox_base=0.008, limit_use=0.85, expired_step=0.002):
        self.tw = float(target_win)            # Target win rate
        self.step = float(step)                # Step size for win rate stochastic approximation
        self.start = float(start_markup)
        self.floor_pad = float(floor_pad)      # Margin above exchange fee
        self.max_m = float(max_markup)
        self.pull = float(pull)                # Weight toward winning price on loss
        self.undercut = float(undercut)        # Undercut margin
        self.tox_base = float(tox_base)        # Base toxic markup
        self.limit_use = float(limit_use)      # Capacity fraction of interval limit
        self.expired_step = float(expired_step)
        
        self.m = {}                            # product -> current base markup
        self.floor_of = {}                     # product -> fee floor
        self.live = {}                         # order_id -> (product, side, markup)
        self.prev_live = {}
        self.seen = {}                         # order_id -> (product, side, qty, customer)
        self.ref_by_interval = {}              # interval_id -> prices
        self.cur_iid = None
        self.errors = 0
        self.pos_cache = {"A": 0.0, "B": 0.0, "C": 0.0}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _f(x, default=0.0):
        try:
            x = float(x)
            return x if x == x and abs(x) != float("inf") else default
        except Exception:
            return default

    def _interval_limits(self, spec):
        def g(key, fallback_key):
            v = spec.get(key, spec.get(fallback_key))
            try:
                return abs(float(v))
            except Exception:
                return 100.0
        return g("interval_max_long", "max_long"), g("interval_max_short", "max_short")

    def _session_limits(self, spec):
        return self._f(spec.get("max_long"), 50.0), self._f(spec.get("max_short"), 50.0)

    # ------------------------------------------------------------------ quoting
    def quote(self, orders, market, portfolio):
        try:
            return self._quote(orders, market, portfolio)
        except Exception:
            self.errors += 1
            try:
                return {o["order_id"]: None for o in (orders or []) if isinstance(o, dict) and "order_id" in o}
            except Exception:
                return {}

    def _quote(self, orders, market, portfolio):
        if not orders or market.get("closing"):
            return {}
        prices = market.get("prices") or {}
        products = market.get("products") or {}
        positions = (portfolio or {}).get("positions") or {}
        
        for k in ("A", "B", "C"):
            self.pos_cache[k] = self._f(positions.get(k, 0.0))

        iid = market.get("interval_id")
        if iid != self.cur_iid:
            self.prev_live = self.live
            self.live = {}
            self.cur_iid = iid

        self.ref_by_interval[iid] = dict(prices)
        if len(self.ref_by_interval) > 8:
            for k in list(self.ref_by_interval)[:-8]:
                del self.ref_by_interval[k]
        if len(self.seen) > 4000:
            self.seen = {}

        # Capacity tracking per product: prevent over-quoting and interval limit breach
        virt_long = {k: self.pos_cache[k] for k in ("A", "B", "C")}
        virt_short = {k: self.pos_cache[k] for k in ("A", "B", "C")}

        quotes = {}
        for o in orders:
            oid = o.get("order_id")
            try:
                product = o.get("product_id")
                side = str(o.get("side", "")).upper()
                qty = self._f(o.get("quantity"))
                cid = str(o.get("customer_id"))
                spec = products.get(product)
                ref = self._f(prices.get(product), 0.0)
                
                if spec is None or ref <= 0.0 or side not in ("BUY", "SELL") or qty <= 0.0:
                    quotes[oid] = None
                    continue

                self.seen[oid] = (product, side, qty, cid)
                long_lim, short_lim = self._interval_limits(spec)
                
                # Check capacity including previously quoted orders in this batch
                if side == "BUY":
                    # Customer buys -> we sell -> short exposure increases
                    if virt_short[product] - qty < -short_lim * self.limit_use:
                        quotes[oid] = None
                        continue
                    virt_short[product] -= qty * 0.5  # Expect ~50% fill probability
                else:
                    # Customer sells -> we buy -> long exposure increases
                    if virt_long[product] + qty > long_lim * self.limit_use:
                        quotes[oid] = None
                        continue
                    virt_long[product] += qty * 0.5

                fee = self._f(spec.get("fee_per_unit"), 0.01)
                floor = fee + self.floor_pad
                self.floor_of[product] = floor
                
                m = max(self.m.get(product, self.start), floor)
                
                # Sized toxic customer markup: large orders from informed customers face higher spreads
                if cid in TOXIC_IDS:
                    tox_weight = TOXIC_IDS[cid]
                    size_mult = 1.8 if qty >= 8.0 else (1.2 if qty >= 3.5 else 0.7)
                    m += self.tox_base * tox_weight * size_mult

                tick = self._f(spec.get("tick_size"), 0.01) or 0.01
                price = round_quote(ref + m if side == "BUY" else ref - m, tick, side)
                
                if price <= 0.0:
                    quotes[oid] = None
                    continue

                quotes[oid] = float(price)
                self.live[oid] = (product, side, m)
            except Exception:
                self.errors += 1
                if oid is not None:
                    quotes[oid] = None
        return quotes

    # ------------------------------------------------------------------ learning from results
    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            mine = self.live.get(oid) or self.prev_live.get(oid)
            if mine is None:
                return
            product, side, my_m = mine
            floor = self.floor_of.get(product, 0.0)
            base = self.m.get(product, self.start)
            won = bool(result.get("traded"))
            
            if result.get("status") == "expired":
                # Expired -> all dealers quoted outside customer limit -> creep tighter
                base -= self.expired_step
            else:
                # Stochastic approximation step: if we won, widen; if lost, tighten
                base += self.step * ((1.0 if won else 0.0) - self.tw)
                price = result.get("price")
                if (not won) and price is not None:
                    ref = (self.ref_by_interval.get(result.get("interval_id")) or {}).get(product)
                    if ref:
                        win_m = (float(price) - ref) if side == "BUY" else (ref - float(price))
                        aim = win_m - self.undercut
                        if aim > floor:
                            base = (1.0 - self.pull) * base + self.pull * aim
            self.m[product] = min(max(base, floor), self.max_m)
        except Exception:
            self.errors += 1

    def on_fill(self, fill, portfolio, market):
        """Track customer fills immediately to update local positions."""
        try:
            pid = fill.get("product_id")
            side = fill.get("side")
            qty = self._f(fill.get("quantity"))
            if pid in self.pos_cache and side in ("BUY", "SELL"):
                # Customer BUY -> we sold -> pos decreases
                self.pos_cache[pid] += (-qty if side == "BUY" else qty)
        except Exception:
            pass

    # ------------------------------------------------------------------ hedging
    def hedge(self, market, portfolio):
        try:
            return self._hedge(market, portfolio)
        except Exception:
            self.errors += 1
            return []

    def _hedge(self, market, portfolio):
        products = market.get("products") or {}
        prices = market.get("prices") or {}
        closing = bool(market.get("closing", False))
        positions = (portfolio or {}).get("positions") or {}
        trades = []

        # 1. Statistical Basis Arbitrage: C = A + B
        if not closing and all(k in prices for k in ("A", "B", "C")):
            pA, pB, pC = prices["A"], prices["B"], prices["C"]
            basis = pC - (pA + pB)
            # Total roundtrip fee: 0.01 (A) + 0.01 (B) + 0.02 (C) = 0.04
            if basis > 0.06:
                # C is rich: sell C, buy A and B
                c_lim = self._f(products.get("C", {}).get("interval_max_short", 25), 25)
                c_pos = self._f(positions.get("C", 0.0))
                room = min(5.0, c_lim - abs(c_pos))
                if room >= 1.0:
                    trades.append(("C", "SELL", float(int(room))))
                    trades.append(("A", "BUY", float(int(room))))
                    trades.append(("B", "BUY", float(int(room))))
            elif basis < -0.06:
                # C is cheap: buy C, sell A and B
                c_lim = self._f(products.get("C", {}).get("interval_max_long", 25), 25)
                c_pos = self._f(positions.get("C", 0.0))
                room = min(5.0, c_lim - abs(c_pos))
                if room >= 1.0:
                    trades.append(("C", "BUY", float(int(room))))
                    trades.append(("A", "SELL", float(int(room))))
                    trades.append(("B", "SELL", float(int(room))))

        # 2. Flatten Customer Fills Back to Zero (Stay Flat)
        for product, pos in positions.items():
            spec = products.get(product)
            if not spec or spec.get("tradable_against_exchange", True) is False:
                continue
            pos = self._f(pos)
            lot = self._f(spec.get("lot_size"), 1.0) or 1.0
            qty = round_lot(abs(pos), lot)
            if qty > 0.0:
                side = "SELL" if pos > 0.0 else "BUY"
                # Check if trade already queued in basis arb
                existing = sum(t[2] * (1 if t[1] == side else -1) for t in trades if t[0] == product)
                rem_qty = qty - existing if side == "BUY" else qty + existing
                if rem_qty > 0.0:
                    trades.append((product, side, float(rem_qty)))

        return trades