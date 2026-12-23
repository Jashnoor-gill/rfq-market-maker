"""Replay exchange shared by the round kits: replays a price history CSV, settles with a rules CSV.

Each round's exchange (r1/r1_exchange.py, r2/r2_exchange.py, ...) calls build() with its own data,
settlement rules and product specifications; kit/run_demo.py starts one of them. Prices follow the CSV
row by row, one row per price update (10 per 5-second interval), and hold at the last row if the file
runs out. Products come from the CSV's columns, so any product set can be practised. Customers are
demo customers: real customers and opponents behave differently.

Environment variables (set by kit/run_demo.py):
    RFQ_DEMO_DATA, RFQ_DEMO_RULES   the CSV files to replay (override the round's own files)
    RFQ_DEMO_START                  first data row to replay (0 = the first row)
    RFQ_DEMO_SEED                   seed for the demo customers (RFQs) and tie-breaks
    RFQ_DEMO_PRODUCTS               JSON overrides per product, e.g. {"C": {"max_long": 10}}
    RFQ_DEMO_RFQS                   customer RFQs per interval (default 3)
    RFQ_DEMO_DEALERS                dealers allowed to connect: dealer_1 ... dealer_N (default 3)
"""
import json
import os
from pathlib import Path

from rfq.models import HostConfig, Product, RandomCustomers, ReplayPrices

# Specification for any product a round's specs don't list.
DEFAULT_SPEC = {"tick_size": 0.01, "lot_size": 1, "max_long": 50, "max_short": 50,
                "breach_penalty_per_unit": 1.0, "fee_per_unit": 0.01}
SPEC_FIELDS = {"tick_size", "lot_size", "multiplier", "tradable_against_exchange", "max_long", "max_short",
               "interval_max_long", "interval_max_short", "breach_penalty_per_unit", "fee_per_unit", "fee_rate",
               "liquidity", "impact_half_life", "max_risk", "max_risk_penalty_per_unit"}
POSITIVE = {"tick_size", "lot_size", "multiplier"}
POSITIVE_OR_NONE = {"liquidity", "impact_half_life", "max_risk", "max_risk_penalty_per_unit"}
NONNEGATIVE_OR_NONE = {"max_long", "max_short", "interval_max_long", "interval_max_short", "breach_penalty_per_unit",
                       "fee_per_unit", "fee_rate"}


def check_spec(product_id, spec):
    """Readable errors for --products settings, before anything runs."""
    bad = set(spec) - SPEC_FIELDS
    if bad:
        raise ValueError(f"{product_id}: unknown product settings {sorted(bad)}; allowed: {sorted(SPEC_FIELDS)}")
    for field, value in spec.items():
        if field == "tradable_against_exchange":
            if not isinstance(value, bool):
                raise ValueError(f"{product_id}: tradable_against_exchange must be true or false, got {value!r}")
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if field in POSITIVE and not (number and value > 0):
            raise ValueError(f"{product_id}: {field} must be a positive number, got {value!r}")
        if field in NONNEGATIVE_OR_NONE and value is not None and not (number and value >= 0):
            raise ValueError(f"{product_id}: {field} must be a number >= 0 (or null), got {value!r}")
        if field in POSITIVE_OR_NONE and value is not None and not (number and value > 0):
            raise ValueError(f"{product_id}: {field} must be a number > 0 (or null), got {value!r}")


def build(data, rules, specs, default_spec=None, customers=None):
    """Replay data with rules; specs per product (DEFAULT_SPEC for others); customers replaces the demo
    customers. Called by each round's exchange (r1/r1_exchange.py, r2/r2_exchange.py, ...)."""
    default_spec = DEFAULT_SPEC if default_spec is None else default_spec
    start = int(os.environ.get("RFQ_DEMO_START", "0"))
    seed = int(os.environ.get("RFQ_DEMO_SEED", "42"))
    rfqs = int(os.environ.get("RFQ_DEMO_RFQS", "3"))
    dealers = int(os.environ.get("RFQ_DEMO_DEALERS", "3"))
    if rfqs < 0:
        raise ValueError("the number of RFQs per interval must be 0 or more")
    overrides = json.loads(os.environ.get("RFQ_DEMO_PRODUCTS", "{}"))
    if not isinstance(overrides, dict) or not all(isinstance(v, dict) for v in overrides.values()):
        raise ValueError('product settings must look like {"C": {"max_long": 10}}')
    prices = ReplayPrices.from_csv(data, rules, start_row=start)
    first = prices.rows[0]
    unknown = set(overrides) - set(first)
    if unknown:
        raise ValueError(f"product overrides for products not in {Path(data).name}: {sorted(unknown)}")
    products = []
    for product_id, initial in first.items():
        spec = {**specs.get(product_id, default_spec), **overrides.get(product_id, {})}
        check_spec(product_id, spec)
        products.append(Product(product_id, initial, **spec))
    return HostConfig(
        products=products,
        price_model=prices,
        # Demo customers only; competition customers are configured separately.
        customer_model=customers or RandomCustomers(orders_per_interval=rfqs, quantities=(2, 4, 10),
                                                    limit_offset=(0.03, 0.30)),
        interval_seconds=5.0, price_ticks_per_interval=10, final_hedge_seconds=2.0, seed=seed,
        dealers={f"dealer_{i}": f"local-{i}" for i in range(1, max(dealers, 1) + 1)},
    )
