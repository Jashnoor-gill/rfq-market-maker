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
    # Liquidity index k (Round 6): each lot traded on the exchange moves the price by a factor
    # e^(1/k) in the trade's direction, permanently, and the order fills at the average over its
    # lots (rfq.sdk.impact_fill_price). None = no impact: trades fill at the price, which stays put.
    liquidity: float | None = None
    # Mean half-life in seconds of that impact (Rounds 6-9): each trade's impact decays back towards
    # the unimpacted price with its own random half-life around this mean. None = permanent impact.
    impact_half_life: float | None = None
    # Max-risk limit on |position| (Rounds 6-9), checked after every exchange trade and customer fill:
    # nothing is blocked, but each fill that leaves the position beyond it is a breach, charged
    # max_risk_penalty_per_unit per unit beyond (HostConfig.max_breaches halts a dealer).
    max_risk: float | None = None
    # Charged per unit beyond max_risk at each breach (Rounds 6-9).
    max_risk_penalty_per_unit: float | None = None


OPTIONAL_FIELDS = ("liquidity", "impact_half_life", "max_risk", "max_risk_penalty_per_unit")


def product_info(product):
    """A product's public fields. The optional Round 6-9 fields are left out when they are None, so
    earlier rounds send exactly the fields they always did."""
    result = asdict(product)
    for key in OPTIONAL_FIELDS:
        if result.get(key) is None:
            result.pop(key, None)
    return result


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
    # Where the interval checkpoint sits at a boundary: "before_match" (positions held through the
    # interval) or "after_match" (Rounds 6-9: the end of the interval, including its customer fills).
    interval_checkpoint: str = "before_match"
    # Optional price events (Round 6, rfq.events.PriceEvents): a per-session schedule of permanent
    # price jumps, drawn from the session seed and published to every dealer. None = no events.
    events: object | None = None
    # Rounds 6-9 options (None/defaults = earlier behaviour):
    # seeds: live sessions only (organiser): every random stream gets its own seed (config.seed is
    #        then unused). Local and demo runs leave it None.
    seeds: object | None = None
    # groups: combination risk limits, a list of {"group_id", "weights": {product: weight},
    #         "measure": "net" | "gross", "interval_limit", "limit", "breach_penalty_per_unit",
    #         "max_risk"}; the group's position is the sum of weight x position (net) or of
    #         |weight x position| (gross). Limits and penalties work as a product's, and max_risk
#         (with "max_risk_penalty_per_unit") as a product's max_risk.
    groups: list | None = None
    # Spread (log-sd) of each trade's random impact half-life around the product's mean.
    impact_half_life_sigma: float = 0.5
    # More max-risk breaches than this in a session halt the dealer: its quotes are withdrawn and
    # ignored, its trades rejected (TRADING_HALTED); positions are kept and settle. None = never.
    max_breaches: int | None = None
    # Whether interval/session checkpoint breaches also count towards max_breaches (default: no).
    checkpoint_breaches_count: bool = False
    # What customers judge quotes against at matching: "price" (the exchange price) or "fair" (the
    # price model's impact-free reference_prices(), Rounds 6-9).
    customer_reference: str = "price"
    # Publish prices rounded to each product's tick (Rounds 6-9): market and price updates, portfolio
    # valuation during the session, fills' price_before/after. Fill prices and settlement stay exact.
    round_published_prices: bool = False
    # Reject dealer numbers (prices, quantities) above this as INVALID (Rounds 6-9: 1e12). None = no cap.
    max_number: float | None = None
    # Published round constants (NUM_INTERVALS, NUM_SESSIONS, MAX_RFQS_PER_INTERVAL, ...), sent in
    # every market as market["round"]. None = not sent.
    round_info: dict | None = None
    # Local development credentials. Change these before allowing remote access.
    dealers: dict = field(default_factory=lambda: {
        "dealer_1": "local-1", "dealer_2": "local-2", "dealer_3": "local-3",
    })


LAST_PRICE = "LAST_PRICE"
CONSTANT = "CONSTANT"
# Key of a settlement formula's rand(lo, hi) term; its value is (lo, hi), not a weight.
RANDOM = "RANDOM"
RESERVED = (LAST_PRICE, CONSTANT, RANDOM)
def base_exposures(settlements):
    """Each product's settlement formula expanded into weights on LAST_PRICE products."""
    # LAST_PRICE products may be listed anywhere (check_formula_order); formulas in their order.
    exposures = {key: {key: 1.0} for key, rule in settlements.items() if rule == LAST_PRICE}
    for key, rule in settlements.items():
        if rule == LAST_PRICE:
            continue
        total = {}
        for ref, weight in rule.items():
            if ref in (CONSTANT, RANDOM):
                continue
            for base, inner in exposures[ref].items():
                total[base] = total.get(base, 0.0) + weight * inner
        exposures[key] = {base: w for base, w in total.items() if w}
    return exposures


# Decaying exchange impacts (Rounds 6-9): {product: [(log amount, half-life seconds), ...]}.
# Impacts whose half-lives are within HALF_LIFE_BUCKET of each other are merged into one entry (the
# first one's half-life), and vanished ones are dropped, so each product holds a few dozen entries at
# most however much it is traded (half-lives are random draws anyway: a <10% change is immaterial).
HALF_LIFE_BUCKET = 1.1
TINY_IMPACT = 1e-12


def _bucket(half_life):
    return "inf" if math.isinf(half_life) else round(math.log(half_life) / math.log(HALF_LIFE_BUCKET))


def add_impact(impacts, key, amount, half_life, cap=None):
    """impacts plus one trade's log impact on key (a new dict; the input is not changed). If decay
    has left key's raw total beyond cap, its entries are first scaled back onto the cap, so the new
    outstanding impact is exactly the clipped one plus amount."""
    entries = list(impacts.get(key, ()))
    if cap is not None:
        raw = sum(a for a, _ in entries)
        if abs(raw) > cap:
            entries = [(a * cap / abs(raw), h) for a, h in entries]
    bucket = _bucket(half_life)
    for i, (a, h) in enumerate(entries):
        if _bucket(h) == bucket:
            entries[i] = (a + amount, h)
            break
    else:
        entries.append((amount, half_life))
    new = dict(impacts)
    new[key] = [(a, h) for a, h in entries if abs(a) > TINY_IMPACT]
    return new


def decay(impacts, dt_seconds):
    """Impacts after dt_seconds; vanished entries are dropped."""
    result = {}
    for key, entries in impacts.items():
        kept = [(a * 0.5 ** (dt_seconds / h), h) for a, h in entries]
        kept = [(a, h) for a, h in kept if abs(a) > TINY_IMPACT]
        if kept:
            result[key] = kept
    return result


def outstanding_impacts(impacts, caps):
    """Each product's outstanding log impact, clipped to caps[product] where there is one."""
    result = {}
    for key, entries in impacts.items():
        total = sum(a for a, _ in entries)
        cap = caps.get(key)
        result[key] = total if cap is None else max(-cap, min(cap, total))
    return result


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
        reserved = [key for key in products if key.upper() in RESERVED]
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
        self.draws = {}
        # Settlement may happen at any row the session reaches: every one must give positive prices,
        # whatever the rand() terms draw.
        for index, row in enumerate(rows):
            settled = settle_with(self.settlements, row, bound="low")
            bad = next((k for k, v in settled.items() if not v > 0), None)
            if bad:
                raise ValueError(f"{bad}: settlement formula can give {settled[bad]:.6g} at data row {index + 1}; "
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
        self.draws = draw_settlement(self.settlements, rng)
        return 0, dict(self.rows[0])

    # The state is the row index. Once exchange impact or a price event moves a price (Rounds 6-9),
    # it becomes {"row": index, "factor": {...}, "impacts": [...]}: an overlay on the history, as
    # the live rounds' price model does on its fair path. Per LAST_PRICE product a permanent event
    # factor; per product a list of decaying log impacts (clipped to caps[product]). A LAST_PRICE
    # product's impact reaches its formula products damped by `damping`; a formula product's impact
    # is its own and multiplicative.
    damping = 1.0
    caps = {}
    # Rows after the last one seen that settlement looks ahead to (Rounds 6-9: the history goes on
    # unobserved after trading closes). 0 = the last row seen, as before.
    settle_steps = 0

    def outstanding(self, state):
        return outstanding_impacts(state["impacts"], self.caps)

    def unimpacted(self, state, key, own):
        raw = self.rows[state["row"]]
        if self.settlements[key] == LAST_PRICE:
            return raw[key] * state["factor"].get(key, 1.0)
        return raw[key] + sum(w * raw[b] * (state["factor"].get(b, 1.0) * math.exp(self.damping * own.get(b, 0.0)) - 1)
                              for b, w in self.exposures[key].items())

    def row(self, state, impacts=True):
        if not isinstance(state, dict):
            return dict(self.rows[state])
        own = self.outstanding(state) if impacts else {}
        return {k: self.unimpacted(state, k, own) * math.exp(own.get(k, 0.0)) for k in self.rows[state["row"]]}

    def reference_prices(self, state):
        return self.row(state, impacts=False)

    def impact_position(self, state, key):
        state = self.overlay(state)
        own = self.outstanding(state)
        return own.get(key, 0.0), self.unimpacted(state, key, own), self.caps.get(key)

    def step(self, state, dt_seconds, rng):
        if not isinstance(state, dict):
            index = min(state + 1, len(self.rows) - 1)
            return index, dict(self.rows[index])
        new = {**state, "row": min(state["row"] + 1, len(self.rows) - 1),
               "impacts": decay(state["impacts"], dt_seconds)}
        return new, self.row(new)

    def settle(self, state):
        if not isinstance(state, dict) and not self.settle_steps:
            return settle_with(self.settlements, self.rows[state], self.draws)
        later = self.overlay(state)
        later["row"] = min(later["row"] + self.settle_steps, len(self.rows) - 1)
        # Exchange impact is left out: settlement is on the unimpacted path.
        return settle_with(self.settlements, self.row(later, impacts=False), self.draws)

    @property
    def exposures(self):
        if not hasattr(self, "_exposures"):
            self._exposures = base_exposures(self.settlements)
        return self._exposures

    def overlay(self, state):
        if isinstance(state, dict):
            return {**state, "factor": dict(state["factor"]), "impacts": dict(state["impacts"])}
        return {"row": state, "factor": {}, "impacts": {}}

    def move_price(self, state, key, factor, half_life=None):
        """Exchange impact on the replayed history: the price moves to price x factor at once, then
        decays back with half_life seconds (None: never)."""
        new = self.overlay(state)
        new["impacts"] = add_impact(new["impacts"], key, math.log(factor),
                                    math.inf if half_life is None else float(half_life), self.caps.get(key))
        return new, self.row(new)

    def price_event(self, state, key, factor, ticks=1, apportion=None):
        """A permanent price event on a LAST_PRICE product of the replayed history."""
        if self.settlements[key] != LAST_PRICE:
            raise ValueError(f"{key}: price events are on independent (LAST_PRICE) products only")
        new = self.overlay(state)
        new["factor"][key] = new["factor"].get(key, 1.0) * factor
        return new, self.row(new)


def check_formula_order(settlements, products):
    """Formulas may use LAST_PRICE products anywhere, and formula products listed above them."""
    available = {key for key, rule in settlements.items() if rule == LAST_PRICE}
    for key, rule in settlements.items():
        if rule == LAST_PRICE:
            continue
        for ref in rule:
            if ref in (CONSTANT, RANDOM):
                continue
            if ref not in products:
                raise ValueError(f"{key}: settlement formula uses unknown product {ref!r}")
            if ref == key:
                raise ValueError(f"{key}: settlement formula refers to itself")
            if ref not in available:
                raise ValueError(f"{key}: settlement formula uses {ref!r}, whose own formula is listed below it; "
                                 f"list {ref!r} first")
        available.add(key)


def draw_settlement(settlements, rng):
    """One uniform draw per formula with a rand(lo, hi) term: {product: value}. No rand(), no draws."""
    return {key: rng.uniform(*rule[RANDOM]) for key, rule in settlements.items()
            if rule != LAST_PRICE and RANDOM in rule}


def settle_with(settlements, last, draws=None, bound=None):
    """Evaluate settlement rules (in order) against the last prices.

    A rand(lo, hi) term takes its value from draws, else its mean (lo + hi) / 2. bound="low" gives
    instead the lowest price each product can settle at, over every possible draw.
    """
    result = {key: last[key] for key, rule in settlements.items() if rule == LAST_PRICE}
    # (lowest, highest) settlement over every possible draw, for bound="low".
    ranges = {key: (value, value) for key, value in result.items()}
    for key, rule in settlements.items():
        if rule == LAST_PRICE:
            continue
        value = low = high = 0.0
        for ref, weight in rule.items():
            if ref == RANDOM:
                value += (draws or {}).get(key, (weight[0] + weight[1]) / 2)
                low, high = low + weight[0], high + weight[1]
            elif ref == CONSTANT:
                value, low, high = value + weight, low + weight, high + weight
            else:
                value += weight * result[ref]
                ends = (weight * ranges[ref][0], weight * ranges[ref][1])
                low, high = low + min(ends), high + max(ends)
        result[key], ranges[key] = value, (low, high)
    return {key: low for key, (low, _) in ranges.items()} if bound == "low" else result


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
    def __init__(self, rows, start_interval=0, limit_offset=None, limit_bps=None):
        self.by_interval = {}
        for row in rows:
            self.by_interval.setdefault(int(row["interval_id"]), []).append(row)
        self.start_interval = start_interval
        self.limit_offset = limit_offset
        # Rounds 6-9: (low, high) basis points of the price instead of limit_offset's price units.
        self.limit_bps = limit_bps

    @classmethod
    def from_csv(cls, path, start_interval=0, limit_offset=None, limit_bps=None):
        import csv
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = {"interval_id", "customer_id", "product_id", "side", "quantity"} - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{Path(path).name}: missing columns {sorted(missing)}")
            rows = list(reader)
        return cls(rows, start_interval, limit_offset, limit_bps)

    def generate(self, interval_id, market, state, rng):
        orders = []
        for i, row in enumerate(self.by_interval.get(interval_id + self.start_interval, [])):
            if row["product_id"] not in market["prices"]:
                raise ValueError(f"RFQ history names product {row['product_id']!r}, which is not traded")
            if self.limit_bps is not None:
                # Sized on impact-free prices where the engine gives them (Rounds 6-9).
                reference = market.get("reference_prices") or market["prices"]
                limit = reference[row["product_id"]] * rng.uniform(*self.limit_bps) / 10_000
            else:
                limit = None if self.limit_offset is None else rng.uniform(*self.limit_offset)
            orders.append(CustomerOrder(
                order_id=f"r{interval_id}-{i+1}", customer_id=row["customer_id"], product_id=row["product_id"],
                side=row["side"], quantity=float(row["quantity"]), expires_interval=interval_id,
                limit_offset=limit))
        return state, orders
