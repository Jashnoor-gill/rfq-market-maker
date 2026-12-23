"""Round 3 starter submission (products A-C): copy it, rename it <team>_round3.py, and fill in the logic.

Test it end to end against the Round 3 demo exchange (from the kit folder, venv active):

    python r3/r3_demo.py                                  # this file vs 2 example dealers
    python r3/r3_demo.py --bot myteam_round3.py --intervals 12
    python r3/r3_demo.py --bot myteam_round3.py --check-only

Round 3 settlement (r3_settlement_rules.csv): A and B settle at their last price, C at A + B. On the
exchange, C trades NEAR A + B, with a gap that reverts to zero.

Customers: every RFQ has a customer_id from a fixed roster, the same in r3_rfqs.csv (300 intervals of
history, in step with r3_data.csv) and in every session. Some customers are informed: after they ask,
the price tends to move their way over the following intervals, whether or not anyone fills them. Use
the history to work out who they are; CUSTOMER_EDGE below is where to price that in.

Two position limits per product, both in market["products"][product_id]:
    interval_max_long / interval_max_short   during the session, checked at every interval
                                             boundary; exchange trades beyond them are rejected
    max_long / max_short                     at the end of the session (settlement), half as large
Units beyond a limit at a checkpoint cost breach_penalty_per_unit each.

Allowed imports: Python standard library, numpy, rfq.sdk. Every method must return within one
second and must never raise; an exception or timeout disconnects your dealer for the session.
Submissions may not read files: put numbers you estimate offline into the constructor defaults.
"""
from rfq.sdk import round_lot, round_quote

# Settlement value of each product in terms of the others (from r3_settlement_rules.csv).
SETTLES_AS = {"C": {"A": 1.0, "B": 1.0}}


# Extra edge (price units) per customer_id, on top of base_edge; negative quotes tighter. Fill it in from
# r3_rfqs.csv offline. Unlisted customers get 0.
CUSTOMER_EDGE = {}


def limit_pair(product, closing):
    """(long, short) limit that binds now: end-of-session in the final window, else during-session."""
    if closing:
        return product.get("max_long"), product.get("max_short")
    long_ = product.get("interval_max_long", product.get("max_long"))
    short = product.get("interval_max_short", product.get("max_short"))
    return long_, short


class Dealer:
    def __init__(self, base_edge=0.01, settlement_weight=0.0, inventory_fraction=0.0, closing_fraction=0.0):
        # Every parameter needs a default; override with --params '{"base_edge": 0.08}'.
        # Edges are in price units: an ask is fair + edge, a bid is fair - edge.
        self.base_edge = base_edge
        # 0 = fair is the exchange price; 1 = fair is the settlement formula on other exchange prices.
        self.settlement_weight = settlement_weight
        # Inventory kept during the session, as a fraction of the during-session limit (0 = flatten).
        self.inventory_fraction = inventory_fraction
        # Inventory kept into settlement, as a fraction of the end-of-session limit (0 = flatten).
        self.closing_fraction = closing_fraction
        self.wins = self.losses = self.expired = 0

    # ------------------------------------------------------------------------------------------
    # 1. FAIR VALUE
    # ------------------------------------------------------------------------------------------
    def fair_value(self, product_id, market, portfolio):
        # === YOUR LOGIC HERE ===
        prices = market["prices"]
        price = prices[product_id]
        formula = SETTLES_AS.get(product_id)
        if not formula or not self.settlement_weight or not all(k in prices for k in formula):
            return price
        implied = sum(weight * prices[k] for k, weight in formula.items())
        return (1 - self.settlement_weight) * price + self.settlement_weight * implied

    # ------------------------------------------------------------------------------------------
    # 2. QUOTING
    # ------------------------------------------------------------------------------------------
    def quote_price(self, order, fair, market, portfolio):
        # === YOUR LOGIC HERE ===
        # Decline an order that would take us past the during-session limit if we won it.
        product = market["products"][order["product_id"]]
        position = portfolio["positions"].get(order["product_id"], 0.0)
        after = position - order["quantity"] if order["side"] == "BUY" else position + order["quantity"]
        long_, short = limit_pair(product, closing=False)
        if (long_ is not None and after > long_) or (short is not None and after < -short):
            return None
        # Baseline: the same fixed markup on every order, plus any per-customer edge.
        edge = self.base_edge + CUSTOMER_EDGE.get(order["customer_id"], 0.0)
        return fair + edge if order["side"] == "BUY" else fair - edge

    def quote(self, orders, market, portfolio):
        """Called each new interval and after every price move. Return {order_id: price or None}."""
        quotes = {}
        for order in orders:
            fair = self.fair_value(order["product_id"], market, portfolio)
            price = self.quote_price(order, fair, market, portfolio)
            if price is None or price <= 0:
                quotes[order["order_id"]] = None    # None withdraws; leaving it out keeps an old quote
                continue
            tick = market["products"][order["product_id"]]["tick_size"]
            quotes[order["order_id"]] = round_quote(price, tick, order["side"])
        return quotes

    # ------------------------------------------------------------------------------------------
    # 3. HEDGING
    # ------------------------------------------------------------------------------------------
    def hedge(self, market, portfolio):
        """Return [(product_id, "BUY" | "SELL", quantity), ...] at the latest exchange prices.

        During the session, trade each position back inside inventory_fraction of its during-session
        limit; in the final window (market["closing"]), inside closing_fraction of its end-of-session
        limit. With both fractions 0 (the default) this flattens every position.
        """
        closing = bool(market.get("closing"))
        fraction = self.closing_fraction if closing else self.inventory_fraction
        trades = []
        for product_id, position in portfolio["positions"].items():
            product = market["products"][product_id]
            if not product["tradable_against_exchange"]:
                continue
            # === YOUR LOGIC HERE ===
            long_, short = limit_pair(product, closing)
            keep_long = position if long_ is None else min(position, fraction * long_)
            keep_short = position if short is None else max(position, -fraction * short)
            target = keep_long if position > 0 else keep_short
            quantity = round_lot(abs(position - target), product["lot_size"])
            if quantity:
                trades.append((product_id, "SELL" if position > target else "BUY", quantity))
        return trades

    # ------------------------------------------------------------------------------------------
    # 4. RESULTS (optional)
    # ------------------------------------------------------------------------------------------
    def on_customer_result(self, result):
        if result["status"] == "expired":
            self.expired += 1
        elif result["traded"]:
            self.wins += 1
        else:
            self.losses += 1
