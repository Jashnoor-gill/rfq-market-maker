# Pranay — Round 5 Synthetic Generator and Backtester

**Target GitHub path:** `iitmgold/IMC-HP01/main/Pranay/`  
**Purpose:** Local-only synthetic-data generation and multi-bot Round 5 research testing.

This folder has **exactly two main Python programs**:

1. **`R5_SYNTHETIC_GENERATOR.py`** — a single, consolidated generator for all **eight** scenario families: calibrated Gaussian, stationary bootstrap, weak/reversed customer information, reversed informed/dumb ratio, volatility spike, correlated crash, and pretrained conditional-GAN customer sides.
2. **`R5_BACKTEST.py`** — uses the supplied sequential `rfq.engine.Engine` and Round 5 product specifications to run multiple bots head-to-head and write CSV rankings and risk metrics.

Supporting files are the supplied `rfq/` engine modules, the Round 5 product-specification file `r5/r5_exchange.py`, and the small pretrained `gan_model/round5_cgan.npz` checkpoint. **There is no second GAN generator or separate training script**; GAN *inference* is integrated into the single generator program.

**Documentation:** [SYNTHETIC_DATA_METHODOLOGY.md](SYNTHETIC_DATA_METHODOLOGY.md) explains the empirical R5 calibration, formula dependencies, RFQ information model, the eight scenarios, GAN diagnostics, prior team-log findings and limitations.

## Prerequisite original data (local only)

To run the generator, put these *original released Round 5* inputs in the `Pranay/r5/` folder on your local computer:

- `r5_data.csv`
- `r5_rfqs.csv`
- `r5_settlement_rules.csv`

They are **not included in the GitHub upload**. `.gitignore` explicitly excludes them, along with large generated tapes, backtest results and user-specific files. The generator does **not** work without those three original files.

If your prior testing kit is at the path discussed earlier, in PowerShell:

```powershell
$source = 'D:\R5_ALL_8_COMPLETE_FRESH\R5_EIGHT_LOCAL_ONLY\r5'
Copy-Item "$source\r5_data.csv", "$source\r5_rfqs.csv", "$source\r5_settlement_rules.csv" -Destination .\r5\
```

If your file layout differs, point `--input-dir` to the folder containing these three files instead.

## Install

```powershell
py -3.13 -m pip install -r .\requirements.txt
```

Python 3.10+ supported. **PyTorch is not needed** for generation using the saved GAN weights.

## Generate eight scenarios locally

From inside the `Pranay` folder:

```powershell
py -3.13 .\R5_SYNTHETIC_GENERATOR.py --sessions 8 --profile balanced --output .\R5_SYNTHETIC_OUTPUT
```

This writes 8 sessions, 100 intervals × 150 RFQs each (120,000 RFQs in total). Every session has `r5_data.csv`, `r5_rfqs.csv`, and `r5_settlement_rules.csv` with engine-compatible schemas. Data generated locally is **not** committed.

For a single customer GAN scenario:

```powershell
py -3.13 .\R5_SYNTHETIC_GENERATOR.py --sessions 1 --scenario conditional_gan_customers --output .\MY_GAN_TEST
```

For a 1,000-session *schedule only*, with no big files:

```powershell
py -3.13 .\R5_SYNTHETIC_GENERATOR.py --sessions 1000 --profile competition --plan-only --output .\R5_SCHEDULE_ONLY
```

To generate the full 1,000 sessions, remove `--plan-only` and choose a **different** output directory. The workload creates 15 million RFQs and needs substantial storage. The proportions are chosen for stress testing, **not** estimated probabilities of the hidden evaluation.

## Backtest bots already stored in GitHub `/R5`

From inside `Pranay`:

```powershell
py -3.13 .\R5_BACKTEST.py --data-root .\R5_SYNTHETIC_OUTPUT --bots '../R5/*.py' --output .\R5_RESULTS
```

Or point `--bots` to any folder containing standalone `Dealer` implementation `.py` files. This runner uses sequential engine matching but not the official wall-clock runner or network latency; its outcome is a **local approximation of competition execution**.

### CSV outputs

- `R5_RESULTS/ranking_summary.csv` — `ps_rank`, `pnl_rank`, `avg_pnl`, `customer_volume_rank`, customer fill rank, `sharpe_per_session`, max drawdown, cumulative drawdown, PS points and penalties.
- `R5_RESULTS/overall_leaderboard.csv` — complete bot aggregates and quadratic PS components.
- `R5_RESULTS/session_details.csv` — each bot/session PnL, fills, notional, fees, penalties, drawdown and errors.
- `R5_RESULTS/by_scenario/` — scenario-specific rankings and summaries.
- `R5_RESULTS/session_counts.csv` — completed sessions by scenario.

**Quadratic PS score:** `1000 * ((N-r_pnl)/N)^2 + 500 * ((N-r_volume)/N)^2 + 500 * ((N-r_fills)/N)^2`, with **zero-based** competition ranks `r`, averaged within ties per implemented rule. Eligibility and local-field ranks are explained in the methodology; scores depend on which bots you test together.

**Sharpe:** mean session PnL / sample standard deviation of session PnL, unannualized; undefined for just one session. **Drawdown:** peak-to-trough absolute PnL in exchange currency units; separate session and cumulative-session measures.

## GitHub upload

Use the `PUSH_PRANAY_TO_GITHUB.ps1` script provided **one level above** this folder in the ZIP. It clones `iitmgold/IMC-HP01`, copies this `Pranay/` folder into the main branch, and stages **only `Pranay/`**. It does not change existing `/R5` bots. A GitHub login with repository write access is required.

**No upload has been performed automatically.**
