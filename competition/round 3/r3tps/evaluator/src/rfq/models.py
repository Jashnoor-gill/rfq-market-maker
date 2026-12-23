"""Public extension points for organiser price and customer models."""
from dataclasses import asdict, dataclass, field
from typing import Protocol
import math
from pathlib import Path
import random


@dataclass(frozen=True)
class Product:
    product_id: str
    initial_price: float
    tick_size: float = 0.01
    lot_size: float = 1.0
    multiplier: float = 1.0
    tradable_against_exchange: bool = True
    # Position limits in units (None = unlimited); a short limit of 50 allows positions down to -50.
    # max_long/max_short are the end-of-session limits, checked at settlement.
    max_long: float | None = None
    max_short: float | None = None
    # Limits during the session: checked at every interval checkpoint, and the limit exchange
    # trades are rejected against. None = the same as max_long/max_short.
    interval_max_long: float | None = None
    interval_max_short: float | None = None
    # Charged per unit beyond a limit at every penalty checkpoint (see HostConfig.penalty_checkpoints).
    breach_penalty_per_unit: float = 0.0

    def limits(self, checkpoint="interval"):
        """(long, short) limits at an "interval" or "settlement" checkpoint; None = unlimited."""
        if checkpoint == "settlement":
            return self.max_long, self.max_short
        return (self.max_long if self.interval_max_long is None else self.interval_max_long,
                self.max_short if self.interval_max_short is None else self.interval_max_short)
    # Exchange-trade fees: per unit traded plus a fraction of traded notional. Customer trades are free.
    fee_per_unit: float = 0.0
    fee_rate: float = 0.0


@dataclass(frozen=True)
class CustomerOrder:
    order_id: str
    customer_id: str
    product_id: str
    side: str
    quantity: float
    expires_interval: int
    reservation_price: float | None = None
    # Hidden limit: the furthest a quote may be from the reference price at matching time,
    # in price units (e.g. 0.10 accepts an ask up to reference + 0.10).
    limit_offset: float | None = None

    def public(self):
        result = asdict(self)
        result.pop("reservation_price")
        result.pop("limit_offset")
        return result


class PriceModel(Protocol):
    def initialise(self, products: dict, rng: random.Random) -> tuple[object, dict]: ...
    def step(self, state: object, dt_seconds: float, rng: random.Random) -> tuple[object, dict]: ...
    # Optional: def settle(self, state) -> dict, final settlement prices for every product.
    # Without it, the session settles at the last reference prices.


class CustomerModel(Protocol):
    def generate(self, interval_id: int, market: dict, state: object,
                 rng: random.Random) -> tuple[object, list[CustomerOrder]]: ...


@dataclass
class HostConfig:
    products: list[Product]
    price_model: PriceModel
    customer_model: CustomerModel
    interval_seconds: float = 5.0
    seed: int = 42
    starting_cash: float = 100_000.0
    # Prices move this many times per interval; the last move happens at the boundary.
    price_ticks_per_interval: int = 10
    # A trade may reference a price at most this many versions old; it executes at the latest price.
    max_trade_lag_versions: int = 2
    # After the final matching, dealers may hedge for this long while prices keep moving.
    final_hedge_seconds: float = 2.0
    # Reject exchange trades that would take a position further beyond its limit.
    reject_breaching_trades: bool = True
    # Ignore a customer quote at matching if winning it would take the dealer further beyond a limit.
    customer_fills_respect_limits: bool = False
    # When breaches are charged: "interval" (each boundary, before matching, and at settlement)
    # or "settlement" (only once, at the end).
    penalty_checkpoints: str = "interval"
    # Local development credentials. Change these before allowing remote access.
    dealers: dict = field(default_factory=lambda: {
        "dealer_1": "local-1", "dealer_2": "local-2", "dealer_3": "local-3",
    })


LAST_PRICE = "LAST_PRICE"
CONSTANT = "CONSTANT"


class ReplayPrices:
    """Replays a price history CSV (the data.csv format) one row per price update.

    columns: time_s, round, price_version, then one column per product. When the file runs out,
    prices hold at the last row. settlements maps product -> LAST_PRICE or a combination dict. Rules
    are evaluated top to bottom; a formula may use any LAST_PRICE product, and formula products
    listed above it.
    """
    def __init__(self, rows, settlements=None, start_row=0):
        if not rows:
            raise ValueError("price history is empty")
        if not 0 <= start_row < len(rows):
            raise ValueError(f"start row {start_row} is outside the price history (0-{len(rows) - 1})")
        products = list(rows[0])
        reserved = [key for key in products if key.upper() in (LAST_PRICE, CONSTANT)]
        if reserved:
            raise ValueError(f"product names {reserved} are reserved; rename those columns")
        given = dict(settlements or {})
        unknown = [key for key in given if key not in products]
        if unknown:
            raise ValueError(f"settlement rules name products that are not in the price history: {unknown}")
        self.settlements = {**given, **{key: LAST_PRICE for key in products if key not in given}}
        check_formula_order(self.settlements, products)
        self.all_rows = rows
        self.rows = rows[start_row:]
        # Settlement may happen at any row the session reaches: every one must give positive prices.
        for index, row in enumerate(rows):
            settled = settle_with(self.settlements, row)
            bad = next((k for k, v in settled.items() if not v > 0), None)
            if bad:
                raise ValueError(f"{bad}: settlement formula gives {settled[bad]:.6g} at data row {index + 1}; "
                                 f"settlement prices must be positive")

    @classmethod
    def from_csv(cls, data_path, rules_path=None, start_row=0):
        import csv
        from rfq.settlement import parse_settlement
        with open(data_path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = {"time_s", "round", "price_version"} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{Path(data_path).name}: missing columns {sorted(missing)}; the header must be "
                                 f"time_s,round,price_version,<products>")
            products = [c for c in reader.fieldnames if c not in ("time_s", "round", "price_version")]
            rows = []
            for row in reader:
                try:
                    rows.append({k: float(row[k]) for k in products})
                except (TypeError, ValueError):
                    raise ValueError(f"{Path(data_path).name} line {reader.line_num}: every price must be a "
                                     f"number") from None
        settlements = {}
        if rules_path:
            name = Path(rules_path).name
            with open(rules_path, newline="", encoding="utf-8-sig") as handle:
                reader = csv.reader(handle)
                header = [h.strip().lower() for h in next(reader, [])]
                if header[:2] != ["product", "settlement"]:
                    raise ValueError(f"{name} line 1: the header must be 'product,settlement', got {','.join(header)!r}")
                for row in reader:
                    if not any(cell.strip() for cell in row):
                        continue
                    line = reader.line_num
                    if len(row) < 2 or not row[0].strip():
                        raise ValueError(f"{name} line {line}: expected 'product,settlement', got {','.join(row)!r}")
                    key = row[0].strip()
                    if key in settlements:
                        raise ValueError(f"{name} line {line}: {key} has more than one settlement rule")
                    try:
                        settlements[key] = parse_settlement(row[1])
                    except ValueError as exc:
                        raise ValueError(f"{name} line {line}: {exc}") from None
        return cls(rows, settlements, start_row)

    def initialise(self, products, rng):
        if set(products) != set(self.rows[0]):
            raise ValueError("price history columns must match the configured products exactly")
        return 0, dict(self.rows[0])

    def step(self, state, dt_seconds, rng):
        index = min(state + 1, len(self.rows) - 1)
        return index, dict(self.rows[index])

    def settle(self, state):
        return settle_with(self.settlements, self.rows[state])


def check_formula_order(settlements, products):
    """Formulas may use LAST_PRICE products anywhere, and formula products listed above them."""
    available = {key for key, rule in settlements.items() if rule == LAST_PRICE}
    for key, rule in settlements.items():
        if rule == LAST_PRICE:
            continue
        for ref in rule:
            if ref == CONSTANT:
                continue
            if ref not in products:
                raise ValueError(f"{key}: settlement formula uses unknown product {ref!r}")
            if ref == key:
                raise ValueError(f"{key}: settlement formula refers to itself")
            if ref not in available:
                raise ValueError(f"{key}: settlement formula uses {ref!r}, whose own formula is listed below it; "
                                 f"list {ref!r} first")
        available.add(key)


def settle_with(settlements, last):
    """Evaluate settlement rules (in order) against the last prices."""
    result = {key: last[key] for key, rule in settlements.items() if rule == LAST_PRICE}
    for key, rule in settlements.items():
        if rule != LAST_PRICE:
            result[key] = sum(weight if ref == CONSTANT else weight * result[ref] for ref, weight in rule.items())
    return result


class RandomCustomers:
    def __init__(self, orders_per_interval=3, quantities=(2, 4, 10), product_weights=None,
                 limit_offset=None):
        self.count = orders_per_interval
        self.quantities = tuple(quantities)
        self.product_weights = product_weights
        # (low, high): each customer accepts quotes up to a uniform random price distance from mid.
        self.limit_offset = limit_offset

    def generate(self, interval_id, market, state, rng):
        keys = list(market["prices"])
        weights = None if self.product_weights is None else [self.product_weights[k] for k in keys]
        orders = []
        for i in range(self.count):
            key = rng.choices(keys, weights=weights, k=1)[0]
            orders.append(CustomerOrder(
                order_id=f"r{interval_id}-{i+1}", customer_id=f"customer-{i+1}",
                product_id=key, side=rng.choice(["BUY", "SELL"]),
                quantity=rng.choice(self.quantities), expires_interval=interval_id,
                limit_offset=None if self.limit_offset is None else rng.uniform(*self.limit_offset),
            ))
        return state, orders


class ReplayCustomers:
    """Replays customer RFQs from an RFQ history CSV (the rN_rfqs.csv format).

    columns: interval_id, order_id, customer_id, product_id, side, quantity. Session interval i
    replays history interval i + start_interval; once the history runs out there are no RFQs.
    Hidden limits are not in the file: each RFQ draws one from limit_offset, like RandomCustomers.
    """
    def __init__(self, rows, start_interval=0, limit_offset=None):
        self.by_interval = {}
        for row in rows:
            self.by_interval.setdefault(int(row["interval_id"]), []).append(row)
        self.start_interval = start_interval
        self.limit_offset = limit_offset

    @classmethod
    def from_csv(cls, path, start_interval=0, limit_offset=None):
        import csv
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = {"interval_id", "customer_id", "product_id", "side", "quantity"} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{Path(path).name}: missing columns {sorted(missing)}")
            rows = list(reader)
        return cls(rows, start_interval, limit_offset)

    def generate(self, interval_id, market, state, rng):
        orders = []
        for i, row in enumerate(self.by_interval.get(interval_id + self.start_interval, [])):
            if row["product_id"] not in market["prices"]:
                raise ValueError(f"RFQ history names product {row['product_id']!r}, which is not traded")
            orders.append(CustomerOrder(
                order_id=f"r{interval_id}-{i+1}", customer_id=row["customer_id"], product_id=row["product_id"],
                side=row["side"], quantity=float(row["quantity"]), expires_interval=interval_id,
                limit_offset=None if self.limit_offset is None else rng.uniform(*self.limit_offset)))
        return state, orders
