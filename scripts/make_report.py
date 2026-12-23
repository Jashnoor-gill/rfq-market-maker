"""Regenerate docs/RESULTS.md and docs/figures/*.png from results/*.csv.

    python scripts/make_report.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, DOCS, FIG = ROOT / "results", ROOT / "docs", ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, BLUE, GREY, RED = "#16324f", "#3b7dd8", "#9aa5b1", "#c0392b"


def read(name):
    with (RES / name).open() as f:
        return [{k: (float(v) if v.replace('.', '', 1).replace('-', '', 1).replace('e', '', 1).isdigit() else v)
                 for k, v in r.items()} for r in csv.DictReader(f)]


lead, abl, info = read("leaderboard.csv"), read("ablation.csv"), read("info_sweep.csv")
sessions = read("ablation_sessions.csv")

# ---- figure 1: leaderboard (symlog because the naive dealer's breach penalties are huge)
fig, ax = plt.subplots(figsize=(7, 3.4))
names = [r["dealer"] for r in lead]
vals = [r["pnl_mean"] for r in lead]
ax.bar(names, vals, color=[BLUE if n == "mm" else GREY for n in names])
ax.set_yscale("symlog", linthresh=1000)
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("mean PnL per session (symlog)")
ax.set_title("Leaderboard vs fixed-spread rivals (30 seeded sessions)")
fig.tight_layout(); fig.savefig(FIG / "leaderboard.png", dpi=160); plt.close(fig)

# ---- figure 2: ablation, PnL and drawdown (paired delta with SE)
a = [r for r in abl if r["variant"] != "baseline_pricing_only"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
y = np.arange(len(a))
axs[0].barh(y, [r["delta_vs_full"] for r in a], xerr=[r["delta_se"] for r in a], color=NAVY, ecolor=RED)
axs[0].set_yticks(y, [r["variant"] for r in a]); axs[0].invert_yaxis(); axs[0].axvline(0, color="k", lw=0.6)
axs[0].set_title("PnL change vs full dealer (paired, ±1 SE)")
axs[1].barh(y, [r["max_drawdown"] for r in a], color=BLUE)
axs[1].set_yticks(y, [r["variant"] for r in a]); axs[1].invert_yaxis(); axs[1].set_xscale("log")
axs[1].set_title("Mean max drawdown (log scale)")
fig.tight_layout(); fig.savefig(FIG / "ablation.png", dpi=160); plt.close(fig)

# ---- figure 3: value of the informedness model vs impact strength
fig, ax = plt.subplots(figsize=(6, 3.4))
k = [r["impact_k"] for r in info]
ax.errorbar(k, [r["delta_vs_without"] for r in info], yerr=[r["delta_se"] for r in info], marker="o",
            color=NAVY, ecolor=RED, capsize=3)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("adverse-selection strength (impact_k)"); ax.set_ylabel("PnL gain from customer model")
ax.set_title("When does modelling customers pay?")
fig.tight_layout(); fig.savefig(FIG / "info_sweep.png", dpi=160); plt.close(fig)

# ---- figure 4: per-session PnL distribution, full vs no_hedge
fig, ax = plt.subplots(figsize=(6, 3.4))
for v, c in (("full", BLUE), ("no_hedge", RED)):
    ax.hist([r["pnl"] for r in sessions if r["variant"] == v], bins=12, alpha=0.7, color=c, label=v)
ax.set_xlabel("session PnL"); ax.legend(); ax.set_title("Hedging narrows the PnL distribution")
fig.tight_layout(); fig.savefig(FIG / "pnl_distribution.png", dpi=160); plt.close(fig)


def table(rows, cols, fmt):
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt[c](r[c]) if c in fmt else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


n0 = lambda v: f"{v:,.0f}"
text = f"""# Results

All numbers are produced by `python -m rfqmm ...` on the synthetic market in `src/rfqmm/market.py`
(20 base assets, 80 formula-derived products, 12 hidden customers, 60 intervals x 60 RFQs per session,
30 seeded sessions per row). They show **how the components of the dealer behave in this simulator**; they are
not competition scores. Regenerate with `python scripts/make_report.py`.

## 1. Leaderboard vs fixed-spread rivals

![leaderboard](figures/leaderboard.png)

{table(lead, ["dealer", "pnl_mean", "pnl_sd", "pct_positive", "fills", "penalties"],
       {"pnl_mean": n0, "pnl_sd": n0, "pct_positive": lambda v: f"{v:.0%}", "fills": n0, "penalties": n0})}

The `aggressive` rival quotes tightly and ignores limits: it wins plenty of flow and then pays position-limit
breach penalties every interval, which is the failure mode the governor exists to prevent.

## 2. Ablation (what each component is worth)

![ablation](figures/ablation.png)

{table(abl, ["variant", "pnl_mean", "delta_vs_full", "delta_se", "penalties", "max_drawdown", "pnl_per_drawdown"],
       {"pnl_mean": n0, "delta_vs_full": n0, "delta_se": n0, "penalties": n0, "max_drawdown": n0,
        "pnl_per_drawdown": lambda v: f"{v:.1f}"})}

`delta_vs_full` is the mean of the **per-seed** PnL difference against the full dealer (same seed = same market),
with its standard error. Reading it honestly:

* **Win-curve learning is essential** (without it the dealer quotes from a mis-calibrated prior and almost never wins).
* **Gap-aware fair value is worth about 2,200 per session** - hedged derived inventory earns the AR(1) gap reversion.
* **The customer (informedness) model adds ~340 per session**, within the base setting; see section 3 for when it matters.
* **Inventory skew costs about 720 of mean PnL per session but cuts drawdown by about 45%**: it is a risk control,
  not an alpha source. PnL per unit of drawdown is 29 with it and 18 without.
* **Hedging does not raise mean PnL here** (removing it is +1,370 +/- 950, not significant) but multiplies the drawdown
  roughly 17x. This is a variance reduction, as designed.
* The governor matters little for this dealer's mean (limit breaches are rare once skew and hedging keep inventory
  flat) but it is the only protection against the tail: the pricing-only baseline loses ~97k through breach penalties.

![pnl](figures/pnl_distribution.png)

## 3. When does the customer model pay?

![info](figures/info_sweep.png)

{table(info, ["impact_k", "pnl_mean", "pnl_without", "delta_vs_without", "delta_se"],
       {"pnl_mean": n0, "pnl_without": n0, "delta_vs_without": n0, "delta_se": n0})}

With no adverse selection (`impact_k = 0`) the model *costs* about 360 per session: it sees spurious signal in noise
and declines or reprices good flow. It breaks even around weak impact and its value grows with the strength of the
effect (+970 at `impact_k = 0.30`). The shrinkage prior (`prior_n = 40`) is what keeps the cost small.

## 4. Caveats

* Synthetic market with parameters chosen to mimic the structure of the competition data, not calibrated to a real venue.
* Rivals are simple fixed-spread dealers with random jitter; a stronger, adaptive rival field would shrink all margins.
* 30 sessions per row: standard errors are shown; differences below ~2 SE should not be over-read.
"""
(DOCS / "RESULTS.md").write_text(text, encoding="utf-8")
print("wrote docs/RESULTS.md and figures")
