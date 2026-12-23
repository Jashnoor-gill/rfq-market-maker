"""Example opponent for Rounds 6-9 (the demo's default there): markups in basis points, sliced hedging.

It is deliberately simple, a sparring partner rather than a strategy:
  - Quotes every RFQ at fair x (1 +- markup), with fair the exchange price and a random markup per
    order in edge_bps_range, plus what hedging that order at once would cost (walking the book, the
    fee). It declines an order that would take it past a max-risk limit.
  - Hedges in slices: each hedge() call trades at most enough lots to move the price
    max_slice_bps, so its impact can decay between slices. A position beyond the interval limit,
    or anything in the final window, is traded in full.
Group limits, price events and customer accuracy are ignored. It also runs in Rounds 1-5: without
a liquidity index it simply flattens.

    python r6/r6_demo.py --bot mybot.py                                   # 2 of these, by default
    python r6/r6_demo.py --bot mybot.py --opponent examples/impact_dealer.py \
        --opponent-params '{"edge_bps_range": [2, 6], "max_slice_bps": 3}'   # a tougher one
"""
import random

from rfq.sdk import impact_cost, round_lot, round_quote


class Dealer:
    def __init__(self, edge_bps_range=(4.0, 20.0), max_slice_bps=8.0, impact_weight=1.0, seed=None):
        self.edge_bps_range = tuple(edge_bps_range)   # markup per order, drawn uniformly, in bps
        self.max_slice_bps = max_slice_bps            # largest impact of one hedge order, in bps
        self.impact_weight = impact_weight            # share of the immediate hedge cost added to quotes
        self.rng = random.Random(seed)
        self.order_edges = {}

    def quote(self, orders, market, portfolio):
        active = {order["order_id"] for order in orders}
        self.order_edges = {k: v for k, v in self.order_edges.items() if k in active}
        positions = portfolio["positions"]
        quotes = {}
        for order in orders:
            key = order["product_id"]
            product = market["products"][key]
            signed = -order["quantity"] if order["side"] == "BUY" else order["quantity"]
            max_risk = product.get("max_risk")
            if max_risk is not None and abs(positions.get(key, 0.0) + signed) > max_risk:
                quotes[order["order_id"]] = None
                continue
            fair = market["prices"][key]
            if order["order_id"] not in self.order_edges:
                self.order_edges[order["order_id"]] = self.rng.uniform(*self.edge_bps_range)
            edge = fair * self.order_edges[order["order_id"]] / 10_000
            hedge_side = order["side"]          # sell to a customer BUY, then buy it back
            cost = impact_cost(fair, hedge_side, order["quantity"], product.get("liquidity"), product["lot_size"])
            edge += self.impact_weight * cost / order["quantity"] + fair * product.get("fee_rate", 0.0)
            price = fair + edge if order["side"] == "BUY" else fair - edge
            quotes[order["order_id"]] = round_quote(price, product["tick_size"], order["side"]) if price > 0 else None
        return quotes

    def hedge(self, market, portfolio):
        closing = bool(market.get("closing"))
        trades = []
        for key, position in portfolio["positions"].items():
            product = market["products"][key]
            if not position or not product["tradable_against_exchange"]:
                continue
            lot = product["lot_size"]
            quantity = round_lot(abs(position), lot)
            limit = product.get("interval_max_long" if position > 0 else "interval_max_short")
            k = product.get("liquidity")
            if k and not closing and not (limit is not None and abs(position) > limit):
                # At most max_slice_bps of impact now: n lots move the price by n/k.
                slice_lots = max(1, int(self.max_slice_bps * k / 10_000))
                quantity = min(quantity, round_lot(slice_lots * lot, lot))
            if quantity:
                trades.append((key, "SELL" if position > 0 else "BUY", quantity))
        return trades
