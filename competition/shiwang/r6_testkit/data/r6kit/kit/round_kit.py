"""Demo exchange for the Round 6-9 kits (r6/r6_exchange.py ... r9/r9_exchange.py all use this).

It replays the round's published history (rN_data.csv) and RFQs (rN_rfqs.csv) with the round's rules:
exchange liquidity impact (walk the book, capped, decaying with a random half-life, reaching formula
products damped), price events on independent products, combination-group limits, max-risk limits with
the breach counter, interval limits checked at the end of each interval, customers judging quotes
against impact-free prices, and settlement on the history SETTLE_DELAY_INTERVALS after the close
(without dealer impact).

Every hidden setting (customer limits, damping, impact caps, half-life spread, event rules) comes from
the round's hidden_demo_config_rN.py: MADE-UP values with the live structure, not the live ones.

Environment variables: those of kit/replay_exchange.py (RFQ_DEMO_DATA, RFQ_DEMO_RULES, RFQ_DEMO_START,
RFQ_DEMO_SEED, RFQ_DEMO_PRODUCTS), plus
    RFQ_DEMO_RFQ_HISTORY   the RFQ file to replay
    RFQ_DEMO_EVENTS        the price events to announce (default: rN_events.csv, the history's own,
                           unless RFQ_DEMO_DATA is another file; without one, made-up events from
                           hidden_demo_config_rN.EVENT_RULES are applied on top of the prices)
    RFQ_DEMO_INTERVALS     the demo session's length (run_demo sets it): published as NUM_INTERVALS,
                           and event windows are fitted inside it
    RFQ_DEMO_RFQ_MODE      "history" (default): replay the RFQs; "zero": no RFQs at all;
                           "max": MAX_RFQS_PER_INTERVAL random RFQs every interval (load test)
"""
import math
import os
from pathlib import Path

from kit.replay_exchange import build as build_replay
from rfq.events import FixedEvents, PriceEvents, fit_rules, read_events
from rfq.models import CustomerOrder, ReplayCustomers, base_exposures

TICKS_PER_INTERVAL = 10
SESSION = {"reject_breaching_trades": False, "customer_fills_respect_limits": False,
           "penalty_checkpoints": "interval", "interval_checkpoint": "after_match",
           "customer_reference": "fair", "round_published_prices": True, "max_number": 1e12}


class FullCustomers:
    """MAX_RFQS_PER_INTERVAL random RFQs every interval, from the history's customer IDs."""
    def __init__(self, count, customers, limit_bps):
        self.count, self.customers, self.limit_bps = count, sorted(customers), limit_bps

    def generate(self, interval_id, market, state, rng):
        keys = list(market["prices"])
        reference = market.get("reference_prices") or market["prices"]
        return state, [CustomerOrder(f"r{interval_id}-{i + 1}", rng.choice(self.customers), key,
                                     rng.choice(["BUY", "SELL"]), rng.choice([2, 4, 10]), interval_id,
                                     limit_offset=reference[key] * rng.uniform(*self.limit_bps) / 10_000)
                       for i, key in enumerate(rng.choice(keys) for _ in range(self.count))]


class NoCustomers:
    def generate(self, interval_id, market, state, rng):
        return state, []


def caps_for(specs, cap_range):
    """Log caps per product, interpolated on log k (as the live rounds do, with the demo's range)."""
    low, high = cap_range
    logs = {key: math.log(spec["liquidity"]) for key, spec in specs.items()}
    lo, hi = min(logs.values()), max(logs.values())
    return {key: high * (low / high) ** (0.0 if hi == lo else (v - lo) / (hi - lo)) for key, v in logs.items()}


def history_events(events, start_interval, intervals):
    """The history's realised events (rN_events.csv) as a demo starting at history interval
    start_interval + 1 sees them: shifted into demo intervals, kept when the jump lands in
    intervals 2..intervals (one at interval 1 or before is already in the opening prices), the window
    clipped to the session, and pct 0, because the replayed prices already contain the jump."""
    shown = []
    for e in events:
        interval = e["interval"] - start_interval
        if 2 <= interval <= intervals:
            shown.append({**e, "first_interval": max(e["first_interval"] - start_interval, 2),
                          "last_interval": min(e["last_interval"] - start_interval, intervals),
                          "interval": interval, "pct": 0.0})
    return shown


def build(here, prefix, specs, groups, info, hidden):
    here = Path(here)
    data = os.environ.get("RFQ_DEMO_DATA", str(here / f"{prefix}_data.csv"))
    rules = os.environ.get("RFQ_DEMO_RULES", str(here / f"{prefix}_settlement_rules.csv"))
    history = os.environ.get("RFQ_DEMO_RFQ_HISTORY", str(here / f"{prefix}_rfqs.csv"))
    mode = os.environ.get("RFQ_DEMO_RFQ_MODE", "history")
    intervals = int(os.environ.get("RFQ_DEMO_INTERVALS", "12"))
    start = int(os.environ.get("RFQ_DEMO_START", "0"))
    replay = ReplayCustomers.from_csv(history, start_interval=start // TICKS_PER_INTERVAL, limit_bps=hidden.LIMIT_BPS)
    if mode == "zero":
        customers = NoCustomers()
    elif mode == "max":
        ids = {row["customer_id"] for rows in replay.by_interval.values() for row in rows}
        customers = FullCustomers(info["MAX_RFQS_PER_INTERVAL"], ids, hidden.LIMIT_BPS)
    elif mode == "history":
        customers = replay
    else:
        raise ValueError("RFQ_DEMO_RFQ_MODE must be history, zero or max")
    config = build_replay(data, rules, specs, default_spec={}, customers=customers)
    ids = {p.product_id for p in config.products}
    if ids != set(specs):
        raise ValueError(f"{Path(data).name} must have exactly the products in PRODUCT_SPECS; "
                         f"missing {sorted(set(specs) - ids)}, unexpected {sorted(ids - set(specs))}")
    prices = config.price_model
    prices.settle_steps = info["SETTLE_DELAY_INTERVALS"] * TICKS_PER_INTERVAL
    prices.damping = hidden.DAMPING
    prices.caps = caps_for(specs, hidden.IMPACT_CAP)
    base_exposures(prices.settlements)     # fail early on a bad rules file
    # Price events: the history's own (rN_events.csv), announced as the live exchange would, when
    # replaying the published history; otherwise (another --data file, or no events file) made-up
    # ones from the demo rules, applied on top of the replayed prices.
    events = os.environ.get("RFQ_DEMO_EVENTS")
    own = here / f"{prefix}_data.csv"
    if events is None and Path(data).resolve() == own.resolve() and (here / f"{prefix}_events.csv").is_file():
        events = str(here / f"{prefix}_events.csv")
    if events:
        config.events = FixedEvents(history_events(read_events(events), start // TICKS_PER_INTERVAL, intervals))
    else:
        config.events = PriceEvents(fit_rules(hidden.EVENT_RULES, intervals), intervals=intervals)
    config.groups = groups
    config.max_breaches = info["MAX_BREACHES"]
    # The demo publishes its own session length, so intervals_left() is right in the demo.
    config.round_info = {**info, "NUM_INTERVALS": intervals}
    config.impact_half_life_sigma = hidden.HALF_LIFE_SIGMA
    for key, value in SESSION.items():
        setattr(config, key, value)
    return config
