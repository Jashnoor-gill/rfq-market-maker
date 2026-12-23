import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]


def test_make_report_rebuilds_figures_and_results_md(tmp_path):
    """Run scripts/make_report.py on a copy of results/ and check what it writes."""
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    shutil.copytree(ROOT / "results", tmp_path / "results")
    r = subprocess.run([sys.executable, str(tmp_path / "scripts" / "make_report.py")],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    for fig in ("leaderboard", "ablation", "info_sweep", "pnl_distribution"):
        png = tmp_path / "docs" / "figures" / f"{fig}.png"
        assert png.exists() and png.stat().st_size > 5_000, fig
    md = (tmp_path / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    assert md.startswith("# Results")
    for variant in ("no_hedge", "no_gap_fair", "baseline_pricing_only"):
        assert variant in md


def test_committed_results_match_the_csvs():
    """The numbers quoted in docs/RESULTS.md are the ones in results/ablation.csv."""
    import csv
    rows = {r["variant"]: float(r["delta_vs_full"]) for r in csv.DictReader((ROOT / "results" / "ablation.csv").open())}
    md = (ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    assert f"{abs(rows['no_gap_fair']):,.0f}" in md
