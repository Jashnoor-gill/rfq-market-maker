"""Round 6 session generator, calibrated to r6_data.csv / r6_rfqs.csv (ROUND6_FINDINGS 2-3b). Writes the organisers'
formats, so the real demo (run_r6.py --gen) and sim_r6 replay them through their engine.

  independents  Gaussian log walks, each product's own per-tick sd from the history, no drift, no jumps (events are the
                engine's, from the hidden config); start at the history's first row
  formula       formula on the referenced products' prices x (1 + g), g relative AR(1), phi .931 per tick, each product's
                gap sd from the history
  RFQs          count per interval uniform 0..300; customer, product (all 300), qty {2,4,10} uniform; side: customer c
                agrees with the sign of the product's FAIR move from its interval's first row over HORIZON intervals
                with probability x_c (the joint fit, --scale stretches x - .5), else 50/50 for noise customers
  events        note.md: customers are right about the FAIR value, and fair includes price events. The engine draws a
                session's events from its seed (Random(seed + 3)) and the hidden rules, so with --hidden the generator
                draws the same events (session k runs at seed --sim-seed + k, sim_r6.session_seed) and scores sides on
                the fair path with them. The data rows stay event-free: the engine applies the events itself.
                Without --hidden, sides ignore events (the old behaviour). check_notes.py verifies the draw matches.
  rows          intervals * 10 + 20 (closing window, the settle delay's 10 unseen rows, slack)

usage: python r6gen/gen_r6.py --out data/r6gen/<set> --sessions 50 [--intervals 400] [--seed 6001] [--scale 1.0]
           [--hidden r6bots/hidden_live_r6.py --sim-seed 1]
       python r6gen/check_r6.py data/r6gen/<set>
"""
import argparse, csv, importlib.util, json, random, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r6lib import load_prices, load_rules, load_rfqs, resolve   # noqa: E402
KIT = Path(__file__).resolve().parent.parent / "data" / "r6kit"

ACC = {"UU9Y": .561, "FR3J": .556, "CJ2K": .536, "CE3M": .434, "TJ3G": .435, "TN8B": .452,
       "AC8U": .5, "QH3B": .5, "SV6O": .5, "VZ2N": .5, "WC8J": .5, "ZB2X": .5}     # binomial fit, h = 5 (findings 3b)
HORIZON, PHI, TICKS, MAX_RFQS = 5, .931, 10, 300


def calibrate():
    prods, t, rnd, P = load_prices()
    rules = load_rules()
    ix = {p: i for i, p in enumerate(prods)}
    L = np.log(P)
    R = np.diff(L[:, :50], axis=0)
    ev = Path(__file__).resolve().parent.parent / "r6" / "r6_events.csv"
    if ev.exists():                                               # the history's events are jumps, not volatility:
        for e in csv.DictReader(open(ev)):                        # the engine adds them itself (--hidden)
            if ix.get(e["product_id"], 99) < 50:
                R[(int(e["interval"]) - 1) * TICKS - 1, ix[e["product_id"]]] = np.nan
    vol = np.nanstd(R, axis=0)                                    # per tick, independents
    fair = np.zeros_like(P)
    for p, f in rules.items():
        fair[:, ix[p]] = P[:, ix[p]] if f is None else sum(w * P[:, ix[q]] for q, w in f.items())
    g = P[:, 50:] / fair[:, 50:] - 1
    return prods, rules, ix, P[0], vol, g.std(0)


def engine_events(prods, rules, intervals, hidden, seed):
    """The events the engine will draw for a session at this seed: round_kit.build's PriceEvents(fit_rules(...)) and
    Engine's draw(products, settlements, session_rng(seed)) = Random(seed + 3)."""
    sys.path.insert(0, str(KIT))
    from rfq.events import PriceEvents, session_rng
    from kit.round_kit import fit_rules
    spec = importlib.util.spec_from_file_location("hidden_cfg", hidden)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    settlements = {p: "LAST_PRICE" if f is None else f for p, f in rules.items()}
    return PriceEvents(fit_rules(mod.EVENT_RULES, intervals), intervals=intervals).draw(prods, settlements, session_rng(seed))


def fair_path(P, events, prods, ix, res):
    """Fair prices with events, as ReplayPrices.unimpacted: an independent's event factors multiply from row (y - 1) * 10
    on (the boundary move that opens interval y); a formula product = its row + sum w x base row x (factor - 1)."""
    fac = np.ones((len(P), 50))
    for e in events:
        fac[(e["interval"] - 1) * TICKS:, ix[e["product_id"]]] *= 1 + e["pct"] / 100
    F = P.copy()
    F[:, :50] = P[:, :50] * fac
    for p, expo in res.items():
        j = ix[p]
        if j >= 50:
            F[:, j] = P[:, j] + sum(w * P[:, ix[b]] * (fac[:, ix[b]] - 1) for b, w in expo.items())
    return F


def session(rng, prods, rules, ix, p0, vol, gsd, intervals, acc, events=(), res=None):
    n = intervals * TICKS + 20
    P = np.zeros((n, len(prods)))
    steps = rng.standard_normal((n - 1, 50)) * vol
    P[:, :50] = p0[:50] * np.exp(np.vstack([np.zeros(50), np.cumsum(steps, 0)]))
    g = np.zeros((n, 250))
    g[0] = rng.standard_normal(250) * gsd
    eps = rng.standard_normal((n, 250)) * gsd * (1 - PHI ** 2) ** .5
    for i in range(1, n):
        g[i] = PHI * g[i - 1] + eps[i]
    for p, f in rules.items():                                    # file order: references come first
        if f is not None:
            j = ix[p]
            P[:, j] = sum(w * P[:, ix[q]] for q, w in f.items()) * (1 + g[:, j - 50])
    P = np.round(P, 4)
    F = fair_path(P, events, prods, ix, res) if events else P
    cust = sorted(acc)
    rfqs = []
    for it in range(1, intervals + 1):
        r0 = (it - 1) * TICKS                                     # the interval's first row: its market's prices
        r1 = min(r0 + HORIZON * TICKS, n - 1)
        for k in range(rng.integers(0, MAX_RFQS + 1)):
            c, j = cust[rng.integers(len(cust))], rng.integers(len(prods))
            up = F[r1, j] > F[r0, j]
            right = rng.random() < acc[c]
            side = "BUY" if up == right else "SELL"
            rfqs.append((it, f"r{it}-{k + 1}", c, prods[j], side, int(rng.choice((2, 4, 10)))))
    return P, rfqs


def write(out, k, prods, P, rfqs):
    with open(out / f"data_{k}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "round", "price_version"] + prods)
        for i, row in enumerate(P):
            w.writerow([f"{i * .5:.1f}", i // TICKS + 1, i + 1] + [f"{x:.4f}" for x in row])
    with open(out / f"rfqs_{k}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["interval_id", "order_id", "customer_id", "product_id", "side", "quantity"])
        w.writerows(rfqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=50)
    ap.add_argument("--intervals", type=int, default=400)
    ap.add_argument("--seed", type=int, default=6001)
    ap.add_argument("--scale", type=float, default=1.0, help="customer informedness: x = .5 + scale (x_fit - .5)")
    ap.add_argument("--hidden", help="hidden-settings module whose events the sides should know (run sim_r6 with the same)")
    ap.add_argument("--sim-seed", type=int, default=1, help="sim_r6 --seed the set will be run with (session k = seed + k)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prods, rules, ix, p0, vol, gsd = calibrate()
    acc = {c: .5 + a.scale * (x - .5) for c, x in ACC.items()}
    rng = np.random.default_rng(a.seed)
    res = resolve(rules)
    evs = {}
    for k in range(a.sessions):
        ev = engine_events(prods, rules, a.intervals, a.hidden, a.sim_seed + k) if a.hidden else []
        evs[k] = ev
        P, rfqs = session(rng, prods, rules, ix, p0, vol, gsd, a.intervals, acc, ev, res)
        write(out, k, prods, P, rfqs)
        print(f"session {k}: {len(P)} rows, {len(rfqs)} RFQs, {len(ev)} events", flush=True)
    (out / "truth.json").write_text(json.dumps({"sessions": a.sessions, "intervals": a.intervals, "seed": a.seed,
                                                "scale": a.scale, "acc": acc, "horizon": HORIZON, "phi": PHI,
                                                "hidden": a.hidden and Path(a.hidden).name, "sim_seed": a.sim_seed if a.hidden else None,
                                                "events": evs}, indent=1))


if __name__ == "__main__":
    main()
