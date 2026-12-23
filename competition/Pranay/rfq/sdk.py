"""Participant-facing handles. Actions are sent by the organiser runner."""
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR


class Exchange:
    def __init__(self, actions):
        self.actions = actions

    def buy(self, product_id, quantity):
        self.actions.append({"type": "trade", "product_id": str(product_id),
                             "side": "BUY", "quantity": float(quantity)})

    def sell(self, product_id, quantity):
        self.actions.append({"type": "trade", "product_id": str(product_id),
                             "side": "SELL", "quantity": float(quantity)})

    def snapshot(self):
        self.actions.append({"type": "get_snapshot"})


class Customers:
    def __init__(self, actions):
        self.actions = actions

    def quote(self, order_id, price):
        self.actions.append({"type": "quote", "order_id": str(order_id),
                             "price": None if price is None else float(price)})

    def withdraw(self, order_id):
        self.quote(order_id, None)


def round_quote(price, tick_size, customer_side):
    """Round asks upward and bids downward to a valid quote tick.

    customer_side is the RFQ's side: "BUY" (you quote an ask) or "SELL" (you quote a bid).
    """
    if customer_side not in ("BUY", "SELL"):
        raise ValueError(f'customer_side must be "BUY" or "SELL" (the RFQ\'s side), got {customer_side!r}')
    tick = Decimal(str(tick_size))
    rounding = ROUND_CEILING if customer_side == "BUY" else ROUND_FLOOR
    ticks = (Decimal(str(float(price))) / tick).to_integral_value(rounding=rounding)
    return float(ticks * tick)


def round_lot(quantity, lot_size):
    """Round a quantity toward zero to a whole number of lots."""
    lot = Decimal(str(lot_size))
    lots = (Decimal(str(float(quantity))) / lot).to_integral_value(rounding=ROUND_DOWN)
    return float(lots * lot)


def quotes_action(quotes):
    """Convert Dealer.quote()'s {order_id: price or None} into one batched action."""
    if not quotes:
        return []
    if not isinstance(quotes, dict):
        raise TypeError("quote() must return a dict of {order_id: price or None}")
    return [{"type": "quotes", "quotes": {str(k): None if v is None else float(v)
                                          for k, v in quotes.items()}}]


def trades_action(trades):
    """Convert Dealer.hedge()'s trades into one batched action.

    Each trade is (product_id, side, quantity), (product_id, side, quantity, limit_price), or a
    dict with those keys. Zero quantities are dropped.
    """
    result = []
    for trade in trades or ():
        if not isinstance(trade, dict):
            trade = dict(zip(("product_id", "side", "quantity", "limit_price"), trade))
        if trade.get("quantity"):
            # Plain types only: numpy scalars cannot be sent to the exchange.
            item = {"product_id": str(trade.get("product_id")), "side": trade.get("side"),
                    "quantity": float(trade["quantity"])}
            if trade.get("limit_price") is not None:
                item["limit_price"] = float(trade["limit_price"])
            result.append(item)
    return [{"type": "trades", "trades": result}] if result else []
