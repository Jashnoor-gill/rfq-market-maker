# Results

All numbers are produced by `python -m rfqmm ...` on the synthetic market in `src/rfqmm/market.py`
(20 base assets, 80 formula-derived products, 12 hidden customers, 60 intervals x 60 RFQs per session,
30 seeded sessions per row). They show **how the components of the dealer behave in this simulator**; they are
not competition scores. Regenerate with `python scripts/make_report.py`.

## 1. Leaderboard vs fixed-spread rivals

![leaderboard](figures/leaderboard.png)

| dealer | pnl_mean | pnl_sd | pct_positive | fills | penalties |
|---|---|---|---|---|---|
| mm | 5,608 | 945 | 100% | 1,205 | 0 |
| aggressive | -122,371 | 36,398 | 0% | 1,337 | 120,144 |
| safe_tight | -1,484 | 4,480 | 40% | 580 | 614 |
| safe_hedged | -192 | 556 | 37% | 130 | 149 |
| wide_hedged | 14 | 109 | 53% | 13 | 0 |

The `aggressive` rival quotes tightly and ignores limits: it wins plenty of flow and then pays position-limit
breach penalties every interval, which is the failure mode the governor exists to prevent.

## 2. Ablation (what each component is worth)

![ablation](figures/ablation.png)

| variant | pnl_mean | delta_vs_full | delta_se | penalties | max_drawdown | pnl_per_drawdown |
|---|---|---|---|---|---|---|
| full | 5,608 | 0 | 0 | 0 | 194 | 28.8 |
| no_informedness | 5,266 | -342 | 92 | 0 | 216 | 24.4 |
| no_gap_fair | 3,423 | -2,185 | 106 | 0 | 269 | 12.7 |
| no_win_learning | 8 | -5,601 | 171 | 0 | 10 | 0.8 |
| no_inventory_skew | 6,331 | 722 | 85 | 0 | 348 | 18.2 |
| no_governor | 5,406 | -202 | 69 | 187 | 221 | 24.5 |
| no_hedge | 6,975 | 1,367 | 955 | 0 | 3,242 | 2.2 |
| baseline_pricing_only | -96,631 | -102,239 | 5,907 | 98,399 | 96,748 | -1.0 |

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

| impact_k | pnl_mean | pnl_without | delta_vs_without | delta_se |
|---|---|---|---|---|
| 0.0 | 5,762 | 6,119 | -357 | 90 |
| 0.08 | 5,645 | 5,725 | -80 | 88 |
| 0.15 | 5,608 | 5,266 | 342 | 92 |
| 0.3 | 4,542 | 3,569 | 974 | 104 |

With no adverse selection (`impact_k = 0`) the model *costs* about 360 per session: it sees spurious signal in noise
and declines or reprices good flow. It breaks even around weak impact and its value grows with the strength of the
effect (+970 at `impact_k = 0.30`). The shrinkage prior (`prior_n = 40`) is what keeps the cost small.

## 4. Caveats

* Synthetic market with parameters chosen to mimic the structure of the competition data, not calibrated to a real venue.
* Rivals are simple fixed-spread dealers with random jitter; a stronger, adaptive rival field would shrink all margins.
* 30 sessions per row: standard errors are shown; differences below ~2 SE should not be over-read.
