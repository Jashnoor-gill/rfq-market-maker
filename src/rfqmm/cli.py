"""Command line: ``python -m rfqmm demo | leaderboard | ablation | info-sweep``."""
from __future__ import annotations

import argparse

from . import tournament as T


def _fmt(rows, cols):
    head = " | ".join(f"{c:>18s}" for c in cols)
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(" | ".join(f"{r[c]:>18.1f}" if isinstance(r[c], float) else f"{str(r[c]):>18s}" for c in cols))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rfqmm", description=__doc__)
    ap.add_argument("command", choices=["demo", "leaderboard", "ablation", "info-sweep"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--intervals", type=int, default=60)
    ap.add_argument("--rfq", type=int, default=60)
    ap.add_argument("--out", default=None, help="write the result table to this CSV path")
    a = ap.parse_args(argv)
    seeds = range(a.seeds)

    if a.command == "demo":
        a.seeds, seeds = 3, range(3)
        rows = T.leaderboard(seeds, a.intervals, a.rfq)
        cols = ["dealer", "pnl_mean", "pnl_sd", "fills", "penalties", "edge_bps_of_volume"]
    elif a.command == "leaderboard":
        rows = T.leaderboard(seeds, a.intervals, a.rfq)
        cols = ["dealer", "pnl_mean", "pnl_sd", "sharpe_per_session", "pct_positive", "fills", "penalties"]
    elif a.command == "ablation":
        rows = T.ablation(seeds, a.intervals, a.rfq)
        cols = ["variant", "pnl_mean", "delta_vs_full", "delta_se", "penalties", "max_drawdown", "pnl_per_drawdown"]
    else:
        rows = T.info_sweep(seeds, n_intervals=a.intervals, rfq=a.rfq)
        cols = ["impact_k", "pnl_mean", "pnl_without", "delta_vs_without", "delta_se"]
    print(_fmt(rows, cols))
    if a.out:
        T.write_csv(a.out, rows)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
