"""Participant-facing handles. Actions are sent by the organiser runner."""
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR
import math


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


# Exchange liquidity impact (Round 6) and price events
# ----------------------------------------------------------------------------------------------
def _direction(side):
    if side not in ("BUY", "SELL"):
        raise ValueError(f'side must be "BUY" or "SELL" (your side), got {side!r}')
    return 1.0 if side == "BUY" else -1.0


def impact_fill_price(price, side, quantity, liquidity, lot_size=1.0):
    """Average price of an exchange order of `quantity` at pre-trade `price`, for a product with
    liquidity index k = `liquidity` (market["products"][product_id].get("liquidity")).

    Lot i (i = 1..n, n = quantity / lot_size) fills at price x e^(+i/k) for a BUY, e^(-i/k) for a
    SELL; the order fills at their average:  price x e^(s/k) x (e^(s n/k) - 1) / (n (e^(s/k) - 1)),
    s = +1 for BUY, -1 for SELL. With no liquidity (None) it is just `price`. Fees come on top.
    """
    s = _direction(side)
    if not liquidity:
        return float(price)
    n = float(quantity) / float(lot_size)
    if n <= 0:
        return float(price)
    step = s / float(liquidity)
    return float(price) * math.exp(step) * math.expm1(n * step) / (n * math.expm1(step))


def impact_price_after(price, side, quantity, liquidity, lot_size=1.0):
    """The product's exchange price right after that order: price x e^(+-n/k), permanently."""
    s = _direction(side)
    if not liquidity:
        return float(price)
    return float(price) * math.exp(s * float(quantity) / float(lot_size) / float(liquidity))


def impact_cost(price, side, quantity, liquidity, lot_size=1.0):
    """What walking the book costs against trading the whole order at `price`, in cash (>= 0)."""
    fill = impact_fill_price(price, side, quantity, liquidity, lot_size)
    return abs(fill - float(price)) * float(quantity)


def price_events(market):
    """This round's announced price events ([] in rounds without events), sorted by first_interval:
    [{"product_id", "first_interval", "last_interval", "mean_abs_pct"}, ...]. Each event happens at
    the start of one interval in [first_interval, last_interval] (uniform), up or down (50/50),
    and its size |x| averages mean_abs_pct percent; the price is then multiplied by (1 + x/100) for
    good. When, which way and how much are not announced."""
    return list(market.get("events") or [])


def round_info(market):
    """Published round constants (Rounds 6-9; {} otherwise): NUM_INTERVALS, NUM_SESSIONS,
    MAX_RFQS_PER_INTERVAL, VARIABLE_RFQS, MAX_BREACHES, SETTLE_DELAY_INTERVALS."""
    return dict(market.get("round") or {})


def intervals_left(market):
    """Intervals still to come after this one (None if the round does not publish NUM_INTERVALS)."""
    total = round_info(market).get("NUM_INTERVALS")
    return None if total is None else max(0, total - market["interval_id"])


def risk_groups(market):
    """Combination risk limits (Rounds 6-9; [] otherwise): [{"group_id", "weights": {product: w},
    "measure": "net" | "gross", "interval_limit", "limit", "max_risk", "breach_penalty_per_unit",
    "max_risk_penalty_per_unit"}, ...]."""
    return list(market.get("groups") or [])


def group_position(group, positions, change=None):
    """A group's position: sum of weight x position (net) or of |weight x position| (gross).
    change = (product_id, signed quantity) gives the position after that trade or fill."""
    total = 0.0
    for key, w in group["weights"].items():
        q = positions.get(key, 0.0) + (change[1] if change and change[0] == key else 0.0)
        total += abs(w * q) if group.get("measure") == "gross" else w * q
    return total


def breach_count(portfolio):
    """Max-risk breaches so far this session (Rounds 6-9; 0 otherwise)."""
    return int(portfolio.get("breach_count", 0))


def is_halted(portfolio):
    """True once trading is halted for the session (more than MAX_BREACHES max-risk breaches). The
    runner stops calling a halted bot, so a bot never sees True in a callback: watch
    breach_count(portfolio) against round_info(market)["MAX_BREACHES"] instead. Kept for tools that
    read portfolios (e.g. results.json)."""
    return bool(portfolio.get("halted", False))
