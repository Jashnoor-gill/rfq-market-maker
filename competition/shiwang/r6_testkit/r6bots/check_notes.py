"""Checks every mechanical claim of r6/note.md against what our setup actually runs: their engine as sim_r6 builds it
(history and generated sessions, demo and live-like hidden settings), and our generator's data. One line per claim.
usage: python r6bots/check_notes.py
"""
import copy, csv, collections, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_r6                                                   # noqa: E402  (asserts the kit copy is the organisers')
from rfq.engine import Engine                                   # noqa: E402
from rfq.models import decay                                    # noqa: E402
from rfq.sdk import impact_fill_price, impact_price_after       # noqa: E402
from kit.round_kit import caps_for                              # noqa: E402

ROOT = sim_r6.ROOT
HIST = (sim_r6.KIT / "r6" / "r6_data.csv", sim_r6.KIT / "r6" / "r6_rfqs.csv")
GEN = ROOT / "data" / "r6gen" / "live100"
LIVE = str(ROOT / "r6bots" / "hidden_live_r6.py")
fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def engine(data, rfqs, intervals, seed=1, hidden=None, mode="history"):
    return Engine(sim_r6.build_config(data, rfqs, 0, intervals, seed, 5.0, hidden, mode), sim_r6.MemStore())


print("Round constants (market['round'])")
e = engine(GEN / "data_0.csv", GEN / "rfqs_0.csv", 400, hidden=LIVE)
rd = e.market()["round"]
check("NUM_INTERVALS 400 / NUM_SESSIONS 1000 / MAX_RFQS 300 / MAX_BREACHES 10 / SETTLE_DELAY 1",
      (rd["NUM_INTERVALS"], rd["NUM_SESSIONS"], rd["MAX_RFQS_PER_INTERVAL"], rd["MAX_BREACHES"], rd["SETTLE_DELAY_INTERVALS"]) == (400, 1000, 300, 10, 1), str(rd))
check("a demo/sim session publishes its own length as NUM_INTERVALS",
      engine(*HIST, 37).market()["round"]["NUM_INTERVALS"] == 37)

print("RFQs: 0..300 per interval, 0-RFQ intervals give no quote() and no customer_results")
cnt = [collections.Counter(int(r["interval_id"]) for r in csv.DictReader(open(GEN / f"rfqs_{k}.csv"))) for k in range(10)]
zeros = sum(1 for c in cnt for i in range(1, 401) if c[i] == 0)
check("generator: counts span 0..300, some 0-RFQ intervals", max(max(c.values()) for c in cnt) <= 300 and zeros > 0, f"{zeros} zero intervals in 10 sessions")
e = engine(GEN / "data_1.csv", GEN / "rfqs_1.csv", 400, hidden=LIVE)          # session 1 has 0 RFQs in intervals 26 and 400
for _ in range(25):
    e.advance()
ev = e.advance()                                                               # match of interval 26
check("engine: a 0-RFQ interval publishes no customer_results and an empty active_orders",
      not any(p.get("type") == "customer_results" for _, p in ev) and e.interval_id == 27, f"orders now {len(e.orders)}")

print("Customers: limits in bp of the FAIR (impact-free) price; RFQs do not move prices")
cfg = e.config
check("customer_reference = fair", cfg.customer_reference == "fair")
check("limits are bp of price (demo 3-25 bp)", getattr(cfg.customer_model, "limit_bps", None) == (3.0, 25.0))
e = engine(*HIST, 20)
o = next(iter(e.orders.values()))
before = dict(e.prices)
e.register("d")
e.set_quote("d", o.order_id, round(e.prices[o.product_id] * (1.001 if o.side == "BUY" else 0.999), 2))
for _ in range(9):
    e.tick()
e.advance()
row1 = e.config.price_model.rows[10]
check("prices follow the data rows whatever customers do (no push)", e.price_state == 10 and all(abs(e.prices[k] - row1[k]) < 1e-9 for k in row1))
e = engine(*HIST, 20)
e.register("d")
e.action("d", {"type": "trades", "action_id": "x", "price_version": e.price_version,
               "trades": [{"product_id": "A001", "side": "BUY", "quantity": 100}]})
ref = e.config.price_model.reference_prices(e.price_state)
check("after our impact, the customer reference stays the unimpacted price",
      abs(ref["A001"] - 160.27) < 1e-9 and e.prices["A001"] > 160.5, f"screen {e.prices['A001']:.4f} ref {ref['A001']:.4f}")

print("Walk the book (worked example: P 160.27, k 21,200, half-life 11.2 s)")
check("buy 10: average 160.3116", round(impact_fill_price(160.27, "BUY", 10, 21200), 4) == 160.3116)
check("buy 10: price after 160.3456", round(impact_price_after(160.27, "BUY", 10, 21200), 4) == 160.3456)
x = decay({"A001": [(10 / 21200, 11.2)]}, 11.2)["A001"][0][0]
check("one half-life later ~160.3078", round(160.27 * math.exp(x), 4) == 160.3078)
check("buy 20: average 160.3494, ends 160.4213",
      (round(impact_fill_price(160.27, "BUY", 20, 21200), 4), round(impact_price_after(160.27, "BUY", 20, 21200), 4)) == (160.3494, 160.4213))
e = engine(*HIST, 20)
e.register("d")
ack = e.action("d", {"type": "trades", "action_id": "y", "price_version": e.price_version,
                     "trades": [{"product_id": "A001", "side": "BUY", "quantity": 10}]})[-1][1]
fill = ack["executions"][0]
check("engine fills the same: 160.3116 + 2 bp fee, published price 160.35 (tick)",
      round(fill["price"], 4) == 160.3116 and abs(fill["fee"] - 10 * fill["price"] * 2e-4) < 1e-9 and fill["price_after"] == 160.35,
      f"fill {fill['price']:.6f} fee {fill['fee']:.4f} after {fill['price_after']}")
check("impact updates do not count towards staleness (trade at the pre-impact version accepted)",
      e.action("d", {"type": "trades", "action_id": "z", "price_version": e.price_version - 1,
                     "trades": [{"product_id": "A002", "side": "SELL", "quantity": 1}]})[-1][1]["status"] == "accepted")
pm = e.config.price_model
k = {p.product_id: p.liquidity for p in e.config.products}
caps = pm.caps
most, least = max(k, key=k.get), min(k, key=k.get)
check("impact cap smaller for more liquid products", caps[most] < caps[least], f"{most} k {k[most]:.0f} cap {caps[most]:.4f}; {least} k {k[least]:.0f} cap {caps[least]:.4f}")
e = engine(*HIST, 20)
e.register("d")
p0, kk, cap = e.prices[least], k[least], caps[least]
n = int(cap * kk) + 40                                                         # well past the cap
f = e.action("d", {"type": "trades", "action_id": "c", "price_version": e.price_version,
                   "trades": [{"product_id": least, "side": "BUY", "quantity": n}]})[-1][1]["executions"][0]
check("lots past the cap fill AT the cap, price stays at the cap",
      abs(e.prices[least] - p0 * math.exp(cap)) < 1e-6 and f["price"] < p0 * math.exp(cap), f"{n} lots, cap {cap:.4f}")
hl = [e.impacted_prices("A001", "BUY", 1)[2] for _ in range(4000)]
check("random half-life averages impact_half_life (11.2 s on A001)", abs(sum(hl) / len(hl) - 11.2) < 0.3, f"mean {sum(hl) / len(hl):.2f}")
rules = pm.settlements
child = next(p for p, r in rules.items() if r != "LAST_PRICE" and "A001" in r and len(r) == 1)
e = engine(*HIST, 20)
e.register("d")
c0, a0 = e.prices[child], e.prices["A001"]
e.action("d", {"type": "trades", "action_id": "i", "price_version": e.price_version,
               "trades": [{"product_id": "A001", "side": "BUY", "quantity": 100}]})
own = math.log(e.prices["A001"] / a0)
w = rules[child]["A001"]
want = c0 + w * a0 * (math.exp(cfg.price_model.damping * own) - 1)
check(f"independent trade moves formula products slightly (damping {pm.damping}): {child}", abs(e.prices[child] - want) < 1e-9 and e.prices[child] > c0)
before = dict(e.prices)
e.action("d", {"type": "trades", "action_id": "j", "price_version": e.price_version,
               "trades": [{"product_id": child, "side": "BUY", "quantity": 5}]})
moved = [p for p in before if abs(e.prices[p] - before[p]) > 1e-12]
check("formula trade moves only that product", moved == [child], str(moved))
check("published prices rounded to the tick, exact internally",
      all(abs(v * 100 - round(v * 100)) < 1e-6 for v in e.market()["prices"].values()))

print("Events")
e = engine(GEN / "data_0.csv", GEN / "rfqs_0.csv", 400, hidden=LIVE)
pub = e.market()["events"]
check("published fields only", all(set(x) == {"product_id", "first_interval", "last_interval", "mean_abs_pct"} for x in pub), str(pub[:1]))
check("events on independents only", all(rules[x["product_id"]] == "LAST_PRICE" for x in e.events))
check("live-like rules spread events over the session (20-380)", all(20 <= x["first_interval"] and x["last_interval"] <= 380 for x in e.events),
      str([(x["product_id"], x["first_interval"], x["interval"], x["pct"]) for x in e.events]))
x = e.events[0]
while e.interval_id < x["interval"] - 1:
    for _ in range(9):
        e.tick()
    e.advance()
for _ in range(9):
    e.tick()
pre = e.config.price_model.rows[(x["interval"] - 1) * 10][x["product_id"]]
e.advance()                                                                    # the boundary move that opens the event interval
check("event lands at the start of its interval, fair x (1 + x/100) for good",
      abs(e.prices[x["product_id"]] - pre * (1 + x["pct"] / 100)) < 1e-6, f"{x['product_id']} {pre:.4f} -> {e.prices[x['product_id']]:.4f}")
sizes = []
from rfq.events import PriceEvents
import random
pe = PriceEvents([{"products": "independent", "count": 400, "earliest": 20, "latest": 380, "window": 10, "min_mean_pct": 1.0, "max_mean_pct": 1.0}], intervals=400)
d = pe.draw(list(rules), rules, random.Random(5))
check("size averages mean_abs_pct, direction 50/50, interval uniform in the window",
      abs(sum(abs(x["pct"]) for x in d) / len(d) - 1.0) < 0.06 and abs(sum(x["pct"] > 0 for x in d) / len(d) - .5) < .07
      and all(x["first_interval"] <= x["interval"] <= x["last_interval"] for x in d))

print("Settlement: fair 1 interval after the close, no dealer impact; formulas on those prices")
e = engine(GEN / "data_0.csv", GEN / "rfqs_0.csv", 400, hidden=LIVE)
rows = e.config.price_model.rows
check("generated sessions hold the settle rows (400 x 10 + 3 closing + 10 settle)", len(rows) >= 4014, f"{len(rows)} rows")
e = engine(*HIST, 12)
e.register("d")
for i in range(12):
    e.advance(final=i == 11)
for _ in range(3):
    e.tick()
e.action("d", {"type": "trades", "action_id": "s", "price_version": e.price_version,
               "trades": [{"product_id": "A001", "side": "BUY", "quantity": 50}]})
seen = e.price_state["row"]
ev = {x["product_id"]: 1 + x["pct"] / 100 for x in e.events if x["interval"] <= 12}
e.finish()
raw = e.config.price_model.rows[seen + 10]
check("independents settle at the unimpacted row 10 updates after the last one seen (events included)",
      all(abs(e.prices[p] - raw[p] * ev.get(p, 1)) < 1e-9 for p in raw if rules[p] == "LAST_PRICE"))
check("formula products settle on their formula of those prices (no gap)",
      all(abs(e.prices[p] - sum(w * e.prices[q] for q, w in r.items())) < 1e-6 for p, r in rules.items() if r != "LAST_PRICE"))

print("Limits and halting (engine settings; behaviour is gated in gate_r6.sh)")
check("nothing blocked: reject_breaching_trades False, customer_fills_respect_limits False",
      cfg.reject_breaching_trades is False and cfg.customer_fills_respect_limits is False)
check("interval checkpoint after matching", cfg.interval_checkpoint == "after_match" and cfg.penalty_checkpoints == "interval")
check("checkpoint breaches do not count, max_breaches 10", cfg.checkpoint_breaches_count is False and cfg.max_breaches == 10)

print("Generator vs the note's customer definition (side vs the FAIR move over the horizon)")
e = engine(GEN / "data_0.csv", GEN / "rfqs_0.csv", 400)
pm = e.config.price_model
st = pm.overlay(0)
same = all(abs(pm.reference_prices({**st, "row": r})[p] - pm.rows[r][p]) < 1e-9 for r in (0, 50, 1234) for p in ("A001", "A200"))
check("without impact or events the engine's fair is the data row the generator scores sides on", same)

print("Generator with --hidden: customers know the session's events (the note's FAIR includes them)")
EV = ROOT / "data" / "r6gen" / "evchk"
if (EV / "truth.json").exists():
    import json
    import numpy as np
    sys.path.insert(0, str(ROOT / "r6gen"))
    from gen_r6 import fair_path
    from r6lib import resolve, load_rules
    t = json.loads((EV / "truth.json").read_text())
    e = engine(EV / "data_0.csv", EV / "rfqs_0.csv", t["intervals"], seed=sim_r6.session_seed(t["sim_seed"], 0), hidden=LIVE)
    check("generator draws exactly the events the engine draws for that session", e.events == t["events"]["0"],
          str([(x["product_id"], x["interval"], x["pct"]) for x in e.events]))
    pm = e.config.price_model
    prods = list(pm.rows[0])
    ix = {q: i for i, q in enumerate(prods)}
    P = np.array([[r[q] for q in prods] for r in pm.rows])
    F = fair_path(P, e.events, prods, ix, resolve(load_rules()))
    worst = 0.0
    for r in (0, 1500, 2600, 3500, 4005):
        fac = {}
        for x in e.events:
            if (x["interval"] - 1) * 10 <= r:
                fac[x["product_id"]] = fac.get(x["product_id"], 1.0) * (1 + x["pct"] / 100)
        ref = pm.reference_prices({"row": r, "factor": fac, "impacts": {}})
        worst = max(worst, max(abs(F[r, ix[q]] - ref[q]) / ref[q] for q in prods))
    check("generator's fair path (with events) = the engine's reference prices", worst < 1e-12, f"max rel diff {worst:.1e}")
else:
    print("  (skipped: run gen_r6.py --out data/r6gen/evchk --sessions 3 --hidden r6bots/hidden_live_r6.py)")

print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASS")
sys.exit(1 if fails else 0)
