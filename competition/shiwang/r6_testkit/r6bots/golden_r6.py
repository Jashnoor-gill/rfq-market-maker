"""Gate for sim_r6: replay sessions that run_r6.py ran through the REAL demo and require identical results: every dealer's
PnL, cash, orders, notional, fees, penalties, positions and breach count/halt; every dealer's trade list (interval, version,
product, side, qty, exact price); dealer_1's rejected items and whether it was stopped. Exits non-zero on any mismatch.
usage: python r6bots/golden_r6.py <run_r6 out>/<variant> --bot <bot> [--params '{...}'] [--intervals 12 | --gen <set>]
       [--opponents N as in run_r6]
"""
import argparse, csv, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_r6                                         # noqa: E402

KEYS = ("pnl", "cash", "customer_trades", "customer_notional", "exchange_trades", "exchange_notional", "fees_paid",
        "penalties_paid", "breach_count")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--bot", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--intervals", type=int, help="default 12 (history) or the --gen set's length; with --gen, a prefix")
    ap.add_argument("--gen")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--opponents", type=int, default=0)
    ap.add_argument("--rfq-mode", default="history", choices=("history", "zero", "max"))
    a = ap.parse_args()
    params = json.loads(a.params)
    a.intervals = a.intervals or (None if a.gen else 12)
    if a.gen:
        a.intervals = a.intervals or json.loads((Path(a.gen) / "truth.json").read_text())["intervals"]
    bad = 0
    sessions = sorted(Path(a.dir).glob("s*/results.json"), key=lambda p: int(p.parent.name[1:]))
    for res in sessions:
        k = int(res.parent.name[1:])
        if a.gen:
            data, rfqs, start = Path(a.gen) / f"data_{k}.csv", Path(a.gen) / f"rfqs_{k}.csv", 0
        else:
            data, rfqs, start = sim_r6.KIT / "r6" / "r6_data.csv", sim_r6.KIT / "r6" / "r6_rfqs.csv", k
        tr = []
        mine, e = sim_r6.run_session(a.bot, params, data, rfqs, start, a.intervals, sim_r6.session_seed(a.seed, k),
                                     "demo" if a.opponents == 2 else "none", rfq_mode=a.rfq_mode, trades=tr)
        demo = json.loads(res.read_text(encoding="utf-8"))["results"]
        diffs = [f"{d}.{x} {mine[d].get(x)} vs {demo[d].get(x)}" for d in demo for x in KEYS
                 if abs((mine[d].get(x) or 0) - (demo[d].get(x) or 0)) > 1e-6]
        diffs += [f"{d}.halted {mine[d].get('halted')} vs {demo[d].get('halted')}" for d in demo if mine[d].get("halted") != demo[d].get("halted")]
        diffs += [f"{d} positions differ at {[p for p in demo[d]['positions'] if mine[d]['positions'][p] != demo[d]['positions'][p]][:5]}"
                  for d in demo if mine[d]["positions"] != demo[d]["positions"]]
        key = lambda r: (int(r["interval_id"]), int(r["price_version"]), r["product_id"], r["side"], float(r["quantity"]), round(float(r["price"]), 9))
        rows = list(csv.DictReader(open(res.parent / "trades.csv", encoding="utf-8")))
        for d in demo:
            t_mine = [key(r) for r in tr if r["dealer_id"] == d]
            t_demo = [key(r) for r in rows if r["dealer_id"] == d]
            if t_mine != t_demo:
                i = next((i for i, (x, y) in enumerate(zip(t_mine, t_demo)) if x != y), min(len(t_mine), len(t_demo)))
                diffs.append(f"{d} trades differ at #{i} of {len(t_mine)}/{len(t_demo)}: {t_mine[i:i + 2]} vs {t_demo[i:i + 2]}")
        text = (res.parent / "stdout.txt").read_text(encoding="utf-8")
        rj = re.search(r"rejected items\s+(\d+)", text)
        if (int(rj.group(1)) if rj else 0) != mine["dealer_1"]["rejects"]:
            diffs.append(f"rejected items sim {mine['dealer_1']['rejects']} vs demo {rj.group(1) if rj else 0}")
        stopped = any(s in text for s in ("BOT STOPPED", "SESSION PROBLEM"))
        if stopped != bool(mine["dealer_1"]["crash"]):
            diffs.append(f"dealer_1 ended: sim {mine['dealer_1']['crash']!r} vs demo stopped={stopped}")
        late = re.search(r"late messages\s+(\d+)", text)
        note = "" if late and late.group(1) == "0" else "  (demo had late messages: timing, not a sim bug)"
        note += "  (dealer_1 skipped stale updates in the demo)" if "skipped" in text else ""
        m = mine["dealer_1"]
        print(f"s{k}: {'ok' if not diffs else 'MISMATCH'}  pnl {m['pnl']:+.4f} orders {m['customer_trades']} exch {m['exchange_trades']} "
              f"pen {m['penalties_paid']:.2f} breaches {m['breaches']} halted {m['halted_at']} rej {m['rejects']}{note}")
        for d in diffs[:6]:
            print("   ", d)
        bad += bool(diffs)
    print(f"{len(sessions) - bad}/{len(sessions)} sessions identical")
    sys.exit(1 if bad or not sessions else 0)


if __name__ == "__main__":
    main()
