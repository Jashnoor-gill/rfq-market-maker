"""Tournament and ablation harness. Every number in ``docs/RESULTS.md`` comes from here."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from .dealers import Dealer, FixedSpreadDealer, MarketMaker, MMConfig
from .session import Session


def default_rivals(seed: int) -> list[Dealer]:
    """The fixed competition every focal dealer is measured against."""
    return [
        FixedSpreadDealer("aggressive", 4.5, respect_limits=False, seed=seed),
        FixedSpreadDealer("safe_tight", 5.5, seed=seed + 1),
        FixedSpreadDealer("safe_hedged", 7.5, hedge=True, seed=seed + 2),
        FixedSpreadDealer("wide_hedged", 10.0, hedge=True, seed=seed + 3),
    ]


ABLATIONS: dict[str, dict] = {
    "full": {},
    "no_informedness": {"use_informedness": False},
    "no_gap_fair": {"use_gap_fair": False},
    "no_win_learning": {"learn_win_curve": False},
    "no_inventory_skew": {"inventory_skew": False},
    "no_governor": {"use_governor": False},
    "no_hedge": {"use_hedge": False},
    # the simplest sensible dealer: win-curve pricing only (no customer model, gap, skew, governor or hedge)
    "baseline_pricing_only": {"use_informedness": False, "use_gap_fair": False,
                              "inventory_skew": False, "use_governor": False, "use_hedge": False},
}


def run_focal(factory: Callable[[], Dealer], seeds, n_intervals: int = 60, rfq: int = 60,
              rivals=default_rivals, **customer_kwargs) -> list[dict]:
    rows = []
    for s in seeds:
        res = Session([factory()] + rivals(s), seed=s, n_intervals=n_intervals, rfq_per_interval=rfq,
                      **customer_kwargs).run()
        rows.extend(res.table())
    return rows


def summarize(rows: list[dict], dealer: str) -> dict:
    sel = [r for r in rows if r["dealer"] == dealer]
    pnl = np.array([r["pnl"] for r in sel])
    vol = np.array([r["volume"] for r in sel])
    sd = float(pnl.std(ddof=1)) if len(pnl) > 1 else float("nan")
    return {
        "dealer": dealer, "sessions": len(pnl), "pnl_mean": float(pnl.mean()),
        "pnl_median": float(np.median(pnl)), "pnl_sd": sd,
        "pnl_se": sd / np.sqrt(len(pnl)) if len(pnl) > 1 else float("nan"),
        "sharpe_per_session": float(pnl.mean() / sd) if sd and sd > 0 else float("nan"),
        "pct_positive": float((pnl > 0).mean()),
        "fills": float(np.mean([r["fills"] for r in sel])),
        "edge_bps_of_volume": float(1e4 * pnl.sum() / vol.sum()) if vol.sum() > 0 else float("nan"),
        "penalties": float(np.mean([r["penalties"] for r in sel])),
        "max_drawdown": float(np.mean([r["max_drawdown"] for r in sel])),
        "pnl_per_drawdown": float(pnl.mean() / max(np.mean([r["max_drawdown"] for r in sel]), 1e-9)),
    }


def leaderboard(seeds, n_intervals: int = 60, rfq: int = 60) -> list[dict]:
    rows = run_focal(lambda: MarketMaker("mm"), seeds, n_intervals, rfq)
    names = ["mm"] + [d.name for d in default_rivals(0)]
    return [summarize(rows, n) for n in names]


def _paired(rows_a: list[dict], rows_b: list[dict], dealer: str = "mm") -> tuple[float, float]:
    """Mean and standard error of the per-seed PnL difference a - b (same seed = same market)."""
    a = {r["seed"]: r["pnl"] for r in rows_a if r["dealer"] == dealer}
    b = {r["seed"]: r["pnl"] for r in rows_b if r["dealer"] == dealer}
    d = np.array([a[k] - b[k] for k in sorted(a)])
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")


def ablation(seeds, n_intervals: int = 60, rfq: int = 60, keep_sessions: list | None = None) -> list[dict]:
    """Switch each component off in turn. Differences are paired by seed against the full dealer."""
    seeds = list(seeds)
    raw = {}
    for label, kw in ABLATIONS.items():
        raw[label] = run_focal(lambda kw=kw: MarketMaker("mm", **kw), seeds, n_intervals, rfq)
        if keep_sessions is not None:
            keep_sessions.extend({**r, "variant": label} for r in raw[label] if r["dealer"] == "mm")
    out = []
    for label, rows in raw.items():
        s = summarize(rows, "mm")
        s["variant"] = label
        s["delta_vs_full"], s["delta_se"] = _paired(rows, raw["full"]) if label != "full" else (0.0, 0.0)
        out.append(s)
    return out


def info_sweep(seeds, impacts=(0.0, 0.08, 0.15, 0.30), n_intervals: int = 60, rfq: int = 60) -> list[dict]:
    """Value of the informedness model as the strength of adverse selection changes (paired by seed)."""
    seeds = list(seeds)
    out = []
    for k in impacts:
        with_i = run_focal(lambda: MarketMaker("mm"), seeds, n_intervals, rfq, impact_k=k)
        without = run_focal(lambda: MarketMaker("mm", use_informedness=False), seeds, n_intervals, rfq, impact_k=k)
        delta, se = _paired(with_i, without)
        s = summarize(with_i, "mm")
        s.update({"impact_k": k, "variant": "with_informedness", "pnl_without": summarize(without, "mm")["pnl_mean"],
                  "delta_vs_without": delta, "delta_se": se})
        out.append(s)
    return out


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
