"""Price events (Rounds 6-9): permanent price jumps, announced in part.

Each session draws its events from an organiser rules file, one rule per row:

    products,count,earliest,latest,window,min_mean_pct,max_mean_pct
    independent,4,20,380,10,0.5,1.5
    A007 A012,1,100,300,20,1.0,2.0

    products        who can be hit: "independent" (every LAST_PRICE product; "*" means the same) or
                    product IDs separated by spaces, all independent: events never hit a formula
                    product directly, they reach it through its formula
    count           events drawn from this row in every session
    earliest,latest the announced window [first_interval, last_interval] lies within these intervals
                    (earliest >= 2, so every event is announced at least one interval ahead)
    window          the announced window's length in intervals (last - first + 1)
    min_mean_pct,   the announced expected size m = E[|move|] in percent, uniform over this range
    max_mean_pct    (rounded to 0.01)

PUBLISHED to every dealer from the start (market["events"], rfq.sdk.price_events):
    {"product_id", "first_interval", "last_interval", "mean_abs_pct"}
HIDDEN until it happens (drawn from the session's own random stream):
    the interval   uniform over [first_interval, last_interval]
    the direction  up or down, 50/50
    the size |x|   lognormal with mean m and log-sd MAGNITUDE_SIGMA (0.5): |x| = m e^(0.5 z - 0.125)

The realised events are written to the session's organiser output (events.csv) only; the per-team
outputs get the published fields (events_public.csv).

An event of x% multiplies the product's price by (1 + x/100), permanently, at the start of its
interval: in the price move at the boundary between intervals y - 1 and y, after interval y - 1's
penalty check and matching, before interval y's RFQs are generated and its market is sent. It is part
of that boundary's price update (no extra price_version).

The independent product's fair path itself jumps (and settles there), so every formula product on it
moves with its formula. The published list is sorted by its published fields only, so its order says
nothing about the hidden draws.
"""
import csv
import math
from pathlib import Path
import random

from rfq.models import LAST_PRICE

COLUMNS = ["products", "count", "earliest", "latest", "window", "min_mean_pct", "max_mean_pct"]
GROUPS = ("*", "independent")
PUBLIC = ("product_id", "first_interval", "last_interval", "mean_abs_pct")
PUBLIC_ORDER = ("first_interval", "product_id", "last_interval", "mean_abs_pct")
MAGNITUDE_SIGMA = 0.5


def public(event):
    return {key: event[key] for key in PUBLIC}


class PriceEvents:
    # Kept for the engine's price_event call; Rounds 6-9 events have no convergence.
    convergence_intervals, apportion = 1, None

    def __init__(self, rules, magnitude_sigma=MAGNITUDE_SIGMA, intervals=None):
        if not math.isfinite(magnitude_sigma) or magnitude_sigma < 0:
            raise ValueError("magnitude_sigma must be finite and >= 0")
        self.magnitude_sigma, self.intervals = magnitude_sigma, intervals
        self.rules = []
        for n, rule in enumerate(rules, 1):
            label = f"event rule {n}"
            products = rule["products"]
            if isinstance(products, str):
                products = products.strip() if products.strip() in GROUPS else products.split()
            if not products:
                raise ValueError(f"{label}: products is empty")
            count, earliest, latest, window = (int(rule[k]) for k in ("count", "earliest", "latest", "window"))
            low, high = float(rule["min_mean_pct"]), float(rule["max_mean_pct"])
            if count < 0 or window < 1 or not 2 <= earliest <= latest - window + 1:
                raise ValueError(f"{label}: need count >= 0, window >= 1 and 2 <= earliest <= latest - window + 1")
            if intervals is not None and latest > intervals:
                raise ValueError(f"{label}: latest {latest} is after the session's last interval ({intervals})")
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high < 20):
                raise ValueError(f"{label}: need 0 < min_mean_pct <= max_mean_pct < 20")
            self.rules.append({"products": products, "count": count, "earliest": earliest, "latest": latest,
                               "window": window, "min_mean_pct": low, "max_mean_pct": high})

    @classmethod
    def from_csv(cls, path, **options):
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(row for row in handle if row.strip() and not row.lstrip().startswith("#"))
            missing = set(COLUMNS) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{Path(path).name}: missing columns {sorted(missing)}; the header must be "
                                 f"{','.join(COLUMNS)}")
            return cls(list(reader), **options)

    @staticmethod
    def eligible(rule, products, settlements):
        group = rule["products"]
        if group in GROUPS:
            return [k for k in products if settlements.get(k, LAST_PRICE) == LAST_PRICE]
        unknown = [k for k in group if k not in products]
        if unknown:
            raise ValueError(f"event rule names unknown products {unknown}")
        formula = [k for k in group if settlements.get(k, LAST_PRICE) != LAST_PRICE]
        if formula:
            raise ValueError(f"event rule names formula products {formula}: events are on independent products only")
        return list(group)

    def draw(self, products, settlements, rng):
        """This session's events: the published fields plus the hidden "interval" and "pct"."""
        events = []
        s = self.magnitude_sigma
        for rule in self.rules:
            pool = self.eligible(rule, products, settlements)
            if not pool:
                if rule["count"]:
                    raise ValueError(f"event rule {rule['products']!r} matches no product")
                continue
            for _ in range(rule["count"]):
                key = rng.choice(pool)
                first = rng.randint(rule["earliest"], rule["latest"] - rule["window"] + 1)
                last = first + rule["window"] - 1
                mean = round(rng.uniform(rule["min_mean_pct"], rule["max_mean_pct"]), 2)
                interval = rng.randint(first, last)
                size = mean * math.exp(s * rng.gauss(0, 1) - s * s / 2)
                pct = size if rng.random() < 0.5 else -size
                events.append({"product_id": key, "first_interval": first, "last_interval": last,
                               "mean_abs_pct": mean, "interval": interval, "pct": round(pct, 4)})
        # Sorted by the published fields only (stable), so the order leaks nothing hidden.
        events.sort(key=lambda e: tuple(e[k] for k in PUBLIC_ORDER))
        return events


def session_rng(seed, seeds=None):
    """The events' own random stream: keyed from the secret session seeds (Rounds 6-9), else a
    Mersenne Twister on seed + 3 (the engine's other streams use seed, seed + 1 and seed + 2)."""
    return seeds.rng("events") if seeds is not None else random.Random(seed + 3)


def write_events(path, events, realised=True):
    columns = list(PUBLIC) + (["interval", "pct"] if realised else [])
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for e in events:
            writer.writerow([e[c] for c in columns])


def read_events(path):
    """Events as write_events wrote them (with the realised interval and pct when present)."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    events = []
    for r in rows:
        e = {"product_id": r["product_id"], "first_interval": int(r["first_interval"]),
             "last_interval": int(r["last_interval"]), "mean_abs_pct": float(r["mean_abs_pct"])}
        if r.get("interval") not in (None, ""):
            e.update(interval=int(r["interval"]), pct=float(r["pct"]))
        events.append(e)
    return events


def fit_rules(rules, intervals):
    """Event rules with their windows squeezed inside a session (or history) of `intervals`."""
    fitted = []
    for rule in rules:
        latest = min(int(rule["latest"]), intervals)
        window = min(int(rule["window"]), max(latest - 1, 1))
        earliest = min(int(rule["earliest"]), latest - window + 1)
        if earliest >= 2:
            fitted.append({**rule, "earliest": earliest, "latest": latest, "window": window})
    return fitted


class FixedEvents:
    """A given list of events in place of PriceEvents: draw() returns it as it is. The demo uses it
    to announce a published history's events (rN_events.csv), whose jumps are already in the
    replayed prices (so each is given pct 0: announced, not applied a second time)."""
    convergence_intervals, apportion = 1, None

    def __init__(self, events):
        self.events = [dict(e) for e in events]

    def draw(self, products, settlements, rng):
        return [dict(e) for e in self.events]
