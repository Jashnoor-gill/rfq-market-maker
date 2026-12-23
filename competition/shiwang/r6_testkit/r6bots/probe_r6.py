"""Gate probe for sim_r6: random but deterministic behaviour that exercises every engine path the sim must reproduce.

Its random stream advances once per callback, so the sim and the real demo agree only if they call it in exactly the
same order with the same arguments. Paths: quotes through and outside customer limits, withdrawals, exchange trades that
walk the book (impact, prices updates, deferred hedges), interval-limit breaches, max-risk breaches up to the halt
(careful=1 keeps quotes and trades within max_risk; careful=0 or halt_after = interval from which it buys past
max_risk every hedge), trades from on_market/on_fill (offcb), group products.
"""
import random
import zlib

from rfq.sdk import round_quote


class Dealer:
    def __init__(self, seed=7, p_trade=0.3, max_lots=40, halt_after=0, offcb=0, edge_bps=(-4.0, 12.0), careful=1):
        self.rng = random.Random(seed)
        self.p_trade, self.max_lots, self.halt_after, self.offcb = p_trade, max_lots, halt_after, offcb
        self.edge_bps, self.careful = edge_bps, careful
        self.calls = 0

    def mix(self, *xs):                               # fold what the bot saw into the stream: any difference diverges
        self.calls += 1
        self.rng.seed(zlib.crc32(repr((self.rng.random(), self.calls) + tuple(xs)).encode()))   # str hash() is salted per process

    def quote(self, orders, market, portfolio):
        self.mix(market["price_version"], len(orders), round(portfolio["cash"], 4))
        out, seen = {}, set()
        grouped = {k for g in market.get("groups") or () for k in g["weights"]} if self.careful else set()
        for o in orders:
            if self.careful and (o["product_id"] in seen or o["product_id"] in grouped):   # one fill per product, no groups
                out[o["order_id"]] = None
                continue
            seen.add(o["product_id"])
            if self.rng.random() < 0.15:
                out[o["order_id"]] = None
                continue
            spec = market["products"][o["product_id"]]
            after = portfolio["positions"][o["product_id"]] + (-o["quantity"] if o["side"] == "BUY" else o["quantity"])
            if self.careful and abs(after) > spec["max_risk"]:
                out[o["order_id"]] = None
                continue
            px = market["prices"][o["product_id"]]
            e = px * self.rng.uniform(*self.edge_bps) / 1e4
            out[o["order_id"]] = round_quote(px + e if o["side"] == "BUY" else px - e, 0.01, o["side"])
        return out

    def hedge(self, market, portfolio):
        self.mix(market["price_version"], round(portfolio["cash"], 4), portfolio.get("breach_count", 0))
        pos = portfolio["positions"]
        keys = sorted(pos)
        trades = []
        if self.halt_after and market["interval_id"] >= self.halt_after:
            k = keys[self.rng.randrange(50)]          # an independent, past max_risk 150 every call
            trades.append((k, "BUY", 160 - min(pos[k], 0) if pos[k] < 155 else 2))
        if self.rng.random() < self.p_trade:
            for _ in range(self.rng.randint(1, 3)):
                k = self.rng.choice(keys)
                if self.careful and any(k in g["weights"] for g in market.get("groups") or ()):
                    continue
                lots = self.rng.randint(1, self.max_lots)
                if self.careful:                      # within max_risk: the session runs to the end
                    lots = self.rng.randint(1, max(1, int(market["products"][k]["max_risk"] * 0.4)))
                if pos[k] and self.rng.random() < 0.6:   # mostly unwind, so limits stay in play both ways
                    trades.append((k, "SELL" if pos[k] > 0 else "BUY", min(abs(pos[k]), lots)))
                else:
                    side = self.rng.choice(("BUY", "SELL"))
                    if self.careful and abs(pos[k] + (lots if side == "BUY" else -lots)) > market["products"][k]["max_risk"]:
                        continue
                    trades.append((k, side, lots))
        return trades

    def on_market(self, market, portfolio, exchange):
        self.mix(market["interval_id"], len(market["active_orders"]), len(market.get("events") or []))
        if self.offcb and self.rng.random() < 0.1:
            exchange.buy(sorted(market["prices"])[self.rng.randrange(300)], 1)

    def on_fill(self, fill, portfolio, exchange):
        self.mix(fill["product_id"], fill["side"], fill["quantity"], round(fill["price"], 6))
        if self.offcb and fill["source"] == "customer" and self.rng.random() < 0.2:
            exchange.sell(fill["product_id"], 1) if fill["side"] == "BUY" else exchange.buy(fill["product_id"], 1)

    def on_customer_result(self, result):
        self.mix(result["order_id"], str(result["winner"]), result["price"] or 0.0)

    def on_ack(self, ack):
        self.mix(ack["status"], ack.get("code") or "", len(ack.get("executions") or []))
