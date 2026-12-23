"""A single-file participant submission; works for arbitrary product IDs."""
import random

from rfq.sdk import round_lot, round_quote


class Dealer:
    def __init__(self, edge=0.10, hedge=True, edge_range=None, seed=None):
        # Markup in price units added to (asks) or subtracted from (bids) the exchange price.
        self.edge = edge
        self.hedging = hedge
        # With a (low, high) range, each order gets its own random markup, kept for the interval.
        self.edge_range = edge_range
        self.rng = random.Random(seed)
        self.order_edges = {}

    def edge_for(self, order_id):
        if self.edge_range is None:
            return self.edge
        if order_id not in self.order_edges:
            self.order_edges[order_id] = self.rng.uniform(*self.edge_range)
        return self.order_edges[order_id]

    def quote(self, orders, market, portfolio):
        """Return {order_id: price or None}; None withdraws, and an omitted order keeps its old quote.

        Called for each new interval and after every price move; unchanged quotes are not resent.
        """
        # Orders last one interval, so markups for orders no longer active can be dropped.
        active = {order["order_id"] for order in orders}
        self.order_edges = {k: v for k, v in self.order_edges.items() if k in active}
        quotes = {}
        for order in orders:
            fair = market["prices"][order["product_id"]]
            edge = self.edge_for(order["order_id"])
            price = fair + edge if order["side"] == "BUY" else fair - edge
            tick = market["products"][order["product_id"]]["tick_size"]
            quotes[order["order_id"]] = round_quote(price, tick, order["side"])
        return quotes

    def hedge(self, market, portfolio):
        """Return [(product_id, side, quantity)] exchange trades; here, flatten every position.

        Called after customer fills and price moves, never while earlier trades are in flight.
        Trades execute at the latest exchange price.
        """
        if not self.hedging:
            return []
        trades = []
        for product_id, position in portfolio["positions"].items():
            product = market["products"][product_id]
            quantity = round_lot(abs(position), product["lot_size"])
            if quantity and product["tradable_against_exchange"]:
                trades.append((product_id, "SELL" if position > 0 else "BUY", quantity))
        return trades
