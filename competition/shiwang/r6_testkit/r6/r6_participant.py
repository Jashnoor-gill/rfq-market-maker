"""Round 6 starter submission: copy it, rename it <team>_round6.py, and fill in the logic.

Test it end to end against the Round 6 demo exchange (from the kit folder, venv active):

    python r6/r6_demo.py                                  # this file vs 2 example dealers
    python r6/r6_demo.py --bot myteam_round6.py --intervals 12
    python r6/r6_demo.py --bot myteam_round6.py --check-only
    python r6/r6_demo.py --bot myteam_round6.py --rfq-mode max      # the busiest possible intervals

Read r6/note.md first: it lists what changed in Rounds 6-9. In short:
  - Customers: each customer_id is right (its side agrees with where the product's fair value goes
    next) some hidden fraction of the time. RFQs don't move prices. r6_rfqs.csv has the history.
  - RFQs per interval vary at random from 0 to MAX_RFQS_PER_INTERVAL. With 0 RFQs, quote() is not
    called and no results arrive; hedge() still runs on every price update.
  - Exchange trades walk the book: market["products"][p]["liquidity"] (k) and
    ["impact_half_life"] (mean seconds). The impact decays with a random half-life.
    rfq.sdk.impact_fill_price / impact_price_after / impact_cost.
  - Price events: rfq.sdk.price_events(market), announced with a window and an expected size.
  - Settlement: independent products at their fair price SETTLE_DELAY_INTERVALS after the close
    (no dealer impact); formula products on their formula (r6_settlement_rules.csv). No rand().
  - Limits, per product and per group (rfq.sdk.risk_groups / group_position):
        interval_max_long / interval_max_short, group interval_limit   end of every interval
        max_long / max_short, group limit                               end of the session
        max_risk (products and groups)                                  after every trade and fill
    Nothing is ever rejected for limits: you are charged at the checkpoints. Every fill that leaves
    you beyond a max_risk is a breach (charged max_risk_penalty_per_unit per unit beyond); more than
    MAX_BREACHES breaches in a session halt your bot for the rest of it (rfq.sdk.breach_count).

Allowed imports: Python standard library, numpy, rfq.sdk. Every method must return within one
second, even with MAX_RFQS_PER_INTERVAL RFQs, and must never raise; an exception or timeout
disconnects your dealer for the session. Submissions may not read files: put numbers you estimate
offline into the constructor defaults.
"""
from rfq.sdk import (group_position, impact_cost, price_events, risk_groups, round_info,  # noqa: F401
                     round_lot, round_quote)

# Settlement value of each product in terms of the others, e.g. {"B": {"A": 2.0}}.
# Fill it in from r6_settlement_rules.csv offline.
SETTLES_AS = {}

# Extra edge (price units per unit) per customer_id, on top of base_edge; negative quotes tighter.
# Fill it in from r6_rfqs.csv offline. Unlisted customers get 0.
CUSTOMER_EDGE = {}


def limit_pair(product, closing):
    """(long, short) limit that is checked next: end-of-session in the final window, else the interval one."""
    if closing:
        return product.get("max_long"), product.get("max_short")
    long_ = product.get("interval_max_long", product.get("max_long"))
    short = product.get("interval_max_short", product.get("max_short"))
    return long_, short


def within_max_risk(market, positions, product_id, signed):
    """Would a fill of `signed` units keep the product and all its groups within max_risk?"""
    cap = market["products"][product_id].get("max_risk")
    if cap is not None and abs(positions.get(product_id, 0.0) + signed) > cap:
        return False
    for group in risk_groups(market):
        if product_id in group["weights"] and group.get("max_risk") is not None:
            if abs(group_position(group, positions, (product_id, signed))) > group["max_risk"]:
                return False
    return True


class Dealer:
    def __init__(self, base_edge_bps=12.0, settlement_weight=0.0, inventory_fraction=0.0, closing_fraction=0.0,
                 impact_weight=1.0):
        # Every parameter needs a default; override with --params '{"base_edge_bps": 10}'.
        # Edges are in basis points of the price: an ask is fair x (1 + edge), a bid fair x (1 - edge).
        self.base_edge_bps = base_edge_bps
        # 0 = fair is the exchange price; 1 = fair is the settlement formula on other exchange prices.
        self.settlement_weight = settlement_weight
        # Inventory kept during the session, as a fraction of the interval limit (0 = flatten).
        self.inventory_fraction = inventory_fraction
        # Inventory kept into settlement, as a fraction of the end-of-session limit (0 = flatten).
        self.closing_fraction = closing_fraction
        # Share of the cost of hedging an order straight away (walking the book) added to its edge.
        self.impact_weight = impact_weight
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
        product = market["products"][order["product_id"]]
        positions = portfolio["positions"]
        signed = -order["quantity"] if order["side"] == "BUY" else order["quantity"]
        # Never quote a fill that would breach a max-risk limit (each breach costs, too many halt you).
        if not within_max_risk(market, positions, order["product_id"], signed):
            return None
        # Decline an order that would take us past the interval limit if we won it.
        after = positions.get(order["product_id"], 0.0) + signed
        long_, short = limit_pair(product, closing=False)
        if (long_ is not None and after > long_) or (short is not None and after < -short):
            return None
        edge = fair * self.base_edge_bps / 10_000 + CUSTOMER_EDGE.get(order["customer_id"], 0.0)
        # Hedging this fill at once walks the book; price that in (per unit), plus the fee.
        hedge_side = "BUY" if order["side"] == "BUY" else "SELL"     # we sell to a BUY, then buy back
        cost = impact_cost(market["prices"][order["product_id"]], hedge_side, order["quantity"],
                           product.get("liquidity"), product["lot_size"])
        edge += self.impact_weight * cost / order["quantity"] + fair * product.get("fee_rate", 0.0)
        return fair + edge if order["side"] == "BUY" else fair - edge

    def quote(self, orders, market, portfolio):
        """Called each new interval with RFQs and after every price move. Return {order_id: price or None}."""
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

        Trades each position back inside inventory_fraction of its interval limit (closing_fraction of
        its end-of-session limit in the final window). Both 0 (the default) flatten every position.
        Interval limits are checked at the END of each interval, after its RFQs are matched, so a
        fill you can't hedge in time is charged at that checkpoint. Group limits are not handled here.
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
