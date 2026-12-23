import csv

import pytest

from rfqmm.cli import main

SMALL = ["--seeds", "2", "--intervals", "8", "--rfq", "10"]


def test_leaderboard_prints_all_dealers_and_writes_csv(tmp_path, capsys):
    out = tmp_path / "lb.csv"
    assert main(["leaderboard", *SMALL, "--out", str(out)]) == 0
    text = capsys.readouterr().out
    for name in ("mm", "aggressive", "safe_tight", "safe_hedged", "wide_hedged"):
        assert name in text
    rows = list(csv.DictReader(out.open()))
    assert [r["dealer"] for r in rows] == ["mm", "aggressive", "safe_tight", "safe_hedged", "wide_hedged"]
    assert all(float(r["sessions"]) == 2 for r in rows)


def test_ablation_has_every_variant_and_zero_delta_for_full(tmp_path):
    out = tmp_path / "ab.csv"
    main(["ablation", *SMALL, "--out", str(out)])
    rows = {r["variant"]: r for r in csv.DictReader(out.open())}
    assert {"full", "no_hedge", "no_gap_fair", "baseline_pricing_only"} <= set(rows)
    assert float(rows["full"]["delta_vs_full"]) == 0.0


def test_info_sweep_covers_all_impact_levels(tmp_path):
    out = tmp_path / "info.csv"
    main(["info-sweep", *SMALL, "--out", str(out)])
    ks = [float(r["impact_k"]) for r in csv.DictReader(out.open())]
    assert ks == [0.0, 0.08, 0.15, 0.30]


def test_demo_runs_three_sessions(capsys):
    assert main(["demo", "--intervals", "8", "--rfq", "10"]) == 0
    assert "pnl_mean" in capsys.readouterr().out


def test_cli_is_deterministic(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    main(["leaderboard", *SMALL, "--out", str(a)])
    main(["leaderboard", *SMALL, "--out", str(b)])
    assert a.read_text() == b.read_text()


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit):
        main(["nonsense"])
