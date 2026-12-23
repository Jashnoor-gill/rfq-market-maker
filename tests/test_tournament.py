import numpy as np

from rfqmm import MarketMaker
from rfqmm.tournament import ABLATIONS, default_rivals, run_focal, summarize


def test_governor_prevents_limit_breaches():
    seeds = range(3)
    full = summarize(run_focal(lambda: MarketMaker("mm"), seeds, 30, 40), "mm")
    no_gov = summarize(run_focal(lambda: MarketMaker("mm", use_governor=False), seeds, 30, 40), "mm")
    assert full["penalties"] <= no_gov["penalties"]


def test_full_dealer_beats_the_all_off_baseline_on_average():
    seeds = range(4)
    full = summarize(run_focal(lambda: MarketMaker("mm"), seeds, 40, 50), "mm")
    base = summarize(run_focal(lambda: MarketMaker("mm", **ABLATIONS["baseline_pricing_only"]), seeds, 40, 50), "mm")
    assert full["pnl_mean"] > base["pnl_mean"]


def test_rivals_have_unique_names():
    names = [d.name for d in default_rivals(0)]
    assert len(names) == len(set(names))


def test_summarize_is_consistent():
    rows = run_focal(lambda: MarketMaker("mm"), range(3), 20, 30)
    s = summarize(rows, "mm")
    pnl = [r["pnl"] for r in rows if r["dealer"] == "mm"]
    assert np.isclose(s["pnl_mean"], np.mean(pnl)) and s["sessions"] == 3
