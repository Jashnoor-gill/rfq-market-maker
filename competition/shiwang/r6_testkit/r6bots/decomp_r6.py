"""Decompose one sim session's PnL per dealer against the TRUE fair (the engine's impact-free reference) at every trade:
  cust_edge   customer fills: sq x (fair - price)            what the quote earned or gave away vs fair
  exch_cost   exchange trades: sq x (fair - price) - fee     walking the book, everyone's outstanding impact, fees
  carry       every trade: sq x (settle - fair)              the position's move to settlement (lean, information, noise)
  penalties
Customer edge and carry also by customer group (smart / dumb / noise).
usage: python r6bots/decomp_r6.py --bot r6bots/r6_bot.py --session 0 [--field spec:...] [--me-last] [--params '{...}']
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_r6   # noqa: E402

GROUP = {"UU9Y": "smart", "FR3J": "smart", "CJ2K": "smart", "CE3M": "dumb", "TJ3G": "dumb", "TN8B": "dumb"}


def decompose(trades, settle, results):
    out = {}
    for t in trades:
        d = out.setdefault(t["dealer_id"], collections.defaultdict(float))
        sq = t["quantity"] if t["side"] == "BUY" else -t["quantity"]
        carry = sq * (settle[t["product_id"]] - t["fair"])
        if t["counterparty"] == "customer":
            g = GROUP.get(t["customer_id"], "noise")
            e = sq * (t["fair"] - t["price"])
            d["cust_edge"] += e
            d[f"edge_{g}"] += e
            d[f"carry_{g}"] += carry
            d[f"n_{g}"] += 1
        else:
            d["exch_cost"] += sq * (t["fair"] - t["price"]) - t["fee"]
            d["carry_exch"] += carry
        d["carry"] += carry
    for n, d in out.items():
        d["pnl"] = results[n]["pnl"]
        d["penalties"] = results[n]["penalties_paid"]
        d["check"] = d["cust_edge"] + d["exch_cost"] + d["carry"] - d["penalties"] - d["pnl"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--gen", default="data/r6gen/live100")
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--intervals", type=int)
    ap.add_argument("--field", default="none")
    ap.add_argument("--me-last", action="store_true")
    ap.add_argument("--hidden", default="r6bots/hidden_live_r6.py")
    a = ap.parse_args()
    g = Path(a.gen)
    n = a.intervals or json.loads((g / "truth.json").read_text())["intervals"]
    tr = []
    res, e = sim_r6.run_session(a.bot, json.loads(a.params), g / f"data_{a.session}.csv", g / f"rfqs_{a.session}.csv", 0, n,
                                sim_r6.session_seed(1, a.session), a.field, hidden=a.hidden, trades=tr, me_last=a.me_last, diag=True)
    dec = decompose(tr, e.prices, res)
    keys = ["pnl", "cust_edge", "exch_cost", "carry", "carry_exch", "penalties", "check"]
    print(f"{'dealer':>22} " + " ".join(f"{k:>10}" for k in keys) + "   by group: n / edge / carry")
    for name, d in sorted(dec.items(), key=lambda kv: -kv[1]["pnl"]):
        lab = res[name]["label"]
        print(f"{lab + ':' + name:>22} " + " ".join(f"{d[k]:10.0f}" for k in keys) + "   " +
              "  ".join(f"{gr} {d['n_' + gr]:.0f}/{d['edge_' + gr]:.0f}/{d['carry_' + gr]:.0f}" for gr in ("smart", "dumb", "noise")))


if __name__ == "__main__":
    main()
