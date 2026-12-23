"""Rounds 6-9: what an exchange order costs, and how splitting it over time changes that.

It runs the demo exchange's own impact code (walk the book, the impact cap, decay with a random
half-life) on one product, with nothing else moving, and compares execution schedules:

    python kit/impact_explorer.py --round 6 --product A018 --side BUY --lots 40
    python kit/impact_explorer.py --round 6 --product A018 --side BUY --lots 40 "40" "10x4@1" "10x4@48"
    python kit/impact_explorer.py --round 6 --product A018 --side BUY --lots 40 "20,0,0,0,20" --path
    python kit/impact_explorer.py --round 6 --list          # every product's cost for one order

A schedule is a list of lots per price update (one update every 0.5 s):
    "40"          all 40 lots now
    "20,0,0,20"   20 now, 20 three updates (1.5 s) later
    "10x4@8"      4 orders of 10, one every 8 updates (4 s)
Without schedules it compares: everything now, a quarter per update, and a quarter every mean half-life.

For each schedule it prints:
    avg fill      the average price you paid (BUY) or got (SELL)
    impact        what walking the book cost, against trading everything at the starting price
    fees          fee_rate x notional (+ fee_per_unit)
    left          the impact still on the price after your last order (bps): whoever trades this
                  product next, you included, starts from there; it decays back toward fair
    risk 1sd      the price risk of the lots you have NOT traded yet, while you wait: one standard
                  deviation, in cash, from the history's volatility. Waiting cuts impact but adds risk.

Not modelled: other dealers' orders on the same product (their impact moves the same price), the
market itself, price events, and the small part of an independent product's impact that reaches the
formula products built on it. The cap and the half-life spread are the demo's MADE-UP values from
hidden_demo_config_rN.py; the live ones are hidden. With --draws N, each order's half-life is drawn
as the exchange draws it, and the results are averaged over N draws; by default every order uses the
mean half-life.
"""
import argparse
import csv
import importlib
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kit.round_kit import caps_for  # noqa: E402
from rfq.engine import walk_the_book  # noqa: E402
from rfq.models import add_impact, decay, outstanding_impacts  # noqa: E402

TICK_SECONDS = 0.5


def load_round(number):
    exchange = importlib.import_module(f"r{number}.r{number}_exchange")
    hidden = importlib.import_module(f"r{number}.hidden_demo_config_r{number}")
    return exchange.PRODUCT_SPECS, hidden, ROOT / f"r{number}" / f"r{number}_data.csv"


def history(path, products):
    """Each product's first price and robust volatility per price update (log returns)."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    first, vol = {}, {}
    for key in products:
        prices = [float(r[key]) for r in rows]
        returns = [math.log(b / a) for a, b in zip(prices, prices[1:]) if a > 0 and b > 0]
        first[key] = prices[0]
        # Median absolute return x 1.4826: a standard deviation that the price events don't inflate.
        vol[key] = 1.4826 * statistics.median(abs(r) for r in returns) if returns else 0.0
    return first, vol


def parse_schedule(text, total):
    text = text.strip()
    if "x" in text:
        size, rest = text.split("x", 1)
        count, every = (rest.split("@", 1) + ["1"])[:2]
        size, count, every = float(size), int(count), int(every)
        if count < 1 or every < 1:
            raise ValueError(f"{text!r}: need COUNT >= 1 and EVERY >= 1")
        lots = []
        for i in range(count):
            lots += [size] + [0.0] * (every - 1 if i < count - 1 else 0)
    else:
        lots = [float(x) for x in text.split(",")]
    if any(q < 0 for q in lots):
        raise ValueError(f"{text!r}: lots must be >= 0 (the side is --side)")
    if abs(sum(lots) - total) > 1e-9:
        raise ValueError(f"{text!r} trades {sum(lots):g} lots, not --lots {total:g}")
    return lots


def default_schedules(total, half_life):
    quarter = total / 4
    every = max(1, round(half_life / TICK_SECONDS))
    shown = f"{quarter:g}"
    return [f"{total:g}", f"{shown}x4@1", f"{shown}x4@{every}"]


def run(schedule, spec, cap, side, price, sigma, rng=None):
    """One schedule on one product, with the fair price held at `price`. Returns the cost figures
    and the per-update path [(update, lots, fill, price after, outstanding impact)]."""
    k, lot_size = spec["liquidity"], spec["lot_size"]
    s = 1.0 if side == "BUY" else -1.0
    impacts, key, caps = {}, "p", {"p": cap}
    paid = fees = 0.0
    remaining = sum(schedule)
    risk_var, path = 0.0, []
    for t, lots in enumerate(schedule):
        if t:
            impacts = decay(impacts, TICK_SECONDS)
        x0 = outstanding_impacts(impacts, caps).get(key, 0.0)
        fill = None
        if lots:
            fill, x_after = walk_the_book(price, x0, cap, side, lots, k)
            half_life = spec["impact_half_life"]
            if rng is not None:
                sd = rng.sigma
                half_life *= math.exp(sd * rng.gauss(0, 1) - sd * sd / 2)
            # The engine adds e^(x_after - x0) to the outstanding impact (after rescaling any decayed
            # excess onto the cap), so the new outstanding is exactly x_after.
            impacts = add_impact(impacts, key, x_after - x0, half_life, cap)
            quantity = lots * lot_size
            paid += quantity * fill
            fees += quantity * spec.get("fee_per_unit", 0.0) + quantity * fill * spec.get("fee_rate", 0.0)
            remaining -= lots
        x = outstanding_impacts(impacts, caps).get(key, 0.0)
        path.append((t, lots, fill, price * math.exp(x), x))
        if t < len(schedule) - 1:
            # Risk carried to the next update: the lots still to trade, one update of volatility.
            risk_var += (remaining * lot_size * price * sigma) ** 2
    quantity = sum(schedule) * lot_size
    avg = paid / quantity
    return {"avg": avg, "impact": s * (avg - price) * quantity, "fees": fees,
            "left_bps": 1e4 * s * path[-1][4], "risk": math.sqrt(risk_var),
            "seconds": (len(schedule) - 1) * TICK_SECONDS, "path": path}


def average(results):
    out = {k: statistics.fmean(r[k] for r in results) for k in ("avg", "impact", "fees", "left_bps", "risk")}
    return {**out, "seconds": results[0]["seconds"], "path": results[0]["path"]}


def list_products(specs, caps, first, vol, lots, side):
    print(f"{side} {lots:g} lots now, on each product (demo cap; history volatility)\n")
    print(f"{'product':8} {'price':>9} {'k':>8} {'half-life':>9} {'cap':>6} {'impact':>9} {'bps':>6} {'tick vol':>8}")
    rows = []
    for key, spec in specs.items():
        if not spec.get("liquidity"):
            continue
        fill, _ = walk_the_book(first[key], 0.0, caps[key], side, lots, spec["liquidity"])
        cost = abs(fill - first[key]) * lots * spec["lot_size"]
        rows.append((1e4 * abs(fill / first[key] - 1), key, spec, cost))
    for bps, key, spec, cost in sorted(rows, reverse=True):
        print(f"{key:8} {first[key]:9.2f} {spec['liquidity']:8.0f} {spec['impact_half_life']:8.1f}s "
              f"{100 * caps[key]:5.2f}% {cost:9.2f} {bps:6.1f} {1e4 * vol[key]:6.1f}bp")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("schedules", nargs="*", help='e.g. "40", "20,0,0,20", "10x4@8" (default: three to compare)')
    p.add_argument("--round", type=int, default=6, choices=(6, 7, 8, 9))
    p.add_argument("--product", help="product ID, e.g. A018")
    p.add_argument("--side", default="BUY", choices=("BUY", "SELL"), help="YOUR side on the exchange")
    p.add_argument("--lots", type=float, default=20, help="lots to trade in total (default 20)")
    p.add_argument("--price", type=float, help="starting price (default: the history's first price)")
    p.add_argument("--draws", type=int, default=0,
                   help="average over N random half-lives per order (default 0: the mean half-life)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--path", action="store_true", help="print each schedule's price path")
    p.add_argument("--list", action="store_true", help="every product's cost for --lots now, most expensive first")
    args = p.parse_args()

    specs, hidden, data = load_round(args.round)
    caps = caps_for({k: s for k, s in specs.items() if s.get("liquidity")}, hidden.IMPACT_CAP)
    first, vol = history(data, specs)
    if args.list:
        list_products(specs, caps, first, vol, args.lots, args.side)
        return
    if args.product not in specs:
        p.error(f"--product: pick one of {next(iter(specs))} ... {list(specs)[-1]} (or use --list)")
    spec = specs[args.product]
    if not spec.get("liquidity"):
        p.error(f"{args.product} has no liquidity index: its exchange trades don't move the price")
    if args.lots <= 0 or abs(args.lots - round(args.lots)) > 1e-9:
        p.error("--lots must be a positive whole number of lots")
    price = args.price or first[args.product]
    cap, sigma = caps[args.product], vol[args.product]
    try:
        schedules = [(t, parse_schedule(t, args.lots))
                     for t in (args.schedules or default_schedules(args.lots, spec["impact_half_life"]))]
    except ValueError as error:
        p.error(str(error))

    print(f"Round {args.round} {args.product}: price {price:.4f}, k = {spec['liquidity']:,.0f}, "
          f"mean half-life {spec['impact_half_life']} s, demo cap {100 * cap:.2f}% (made up), "
          f"fee_rate {spec.get('fee_rate', 0.0):g}, volatility {1e4 * sigma:.1f} bp per update")
    one_lot = 1e4 / spec["liquidity"]
    print(f"Each lot moves the price {one_lot:.2f} bp; the cap is reached after "
          f"{math.floor(cap * spec['liquidity']):,} lots of outstanding impact.")
    print(f"{args.side} {args.lots:g} lots in total. Nothing else moves the price here.\n")
    print(f"{'schedule':16} {'takes':>6} {'avg fill':>10} {'impact':>9} {'bps':>6} {'fees':>7} "
          f"{'left':>7} {'risk 1sd':>9}")
    rng = random.Random(args.seed)
    rng.sigma = hidden.HALF_LIFE_SIGMA
    for text, schedule in schedules:
        if args.draws > 0:
            r = average([run(schedule, spec, cap, args.side, price, sigma, rng) for _ in range(args.draws)])
        else:
            r = run(schedule, spec, cap, args.side, price, sigma)
        notional = args.lots * spec["lot_size"] * price
        print(f"{text:16} {r['seconds']:5.1f}s {r['avg']:10.4f} {r['impact']:9.2f} "
              f"{1e4 * r['impact'] / notional:6.1f} {r['fees']:7.2f} {r['left_bps']:5.1f}bp {r['risk']:9.2f}")
        if args.path:
            for t, lots, fill, after, _ in r["path"]:
                if lots or t == len(r["path"]) - 1:
                    shown = f"fill {fill:.4f}" if fill is not None else "no order"
                    print(f"    +{t * TICK_SECONDS:5.1f}s  {lots:5g} lots  {shown:16}  price after {after:.4f}")
    print("\nimpact + fees is the cost you pay for certain; risk 1sd is how far the price could move "
          "against the lots you haven't traded yet. Splitting helps when the impact saved is bigger than "
          "the risk you take on by waiting.")


if __name__ == "__main__":
    main()
