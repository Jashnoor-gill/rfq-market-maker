# R3 evaluator

Runs every bot in one arena folder together, in the same sessions, on the official IMC Round 3 engine (`src/rfq`, unchanged from the kit), and ranks them by IMC Round 3 points.

## Quick start
1. `pip install -r requirements.txt` (Python >= 3.11)
2. Copy bot files (each with a top-level `class Dealer`) directly into `arena/arena/` (the default arena)
3. `python evaluator.py`
4. Read `results/<run>/summary.txt` (all scenarios) and `results/<run>/<scenario>/report.txt` (one scenario)

## Arenas
Every folder inside `arena/` is one arena, a separate set of bots that play against each other:
```
arena/
  arena/      default arena: python evaluator.py
  test2/      python evaluator.py --arena test2
  strong/     python evaluator.py --arena strong
```
- Create a new arena by making a new folder inside `arena/` and copying bot files directly into it (subfolders inside an arena and files starting with `_` are ignored).
- `--arena` takes the folder name; `test2`, `arena/test2` and `arena\test2` all work. Paths outside `arena/` are refused.
- A wrong name prints the arenas that exist. `.py` files lying directly in `arena/` are not used (a note is printed).
- The arena name appears in the console, in every report and summary, and in the default run name (`run_<arena>_<timestamp>`).

## What it does
- **Rule check before running.** Each bot is parsed as Python 3.11 and checked against the kit pre-flight rules (allowed imports: stdlib, numpy, rfq.sdk; no forbidden modules, file calls etc.). A failing file is skipped with the reason printed.
- **Live-runner behaviour.** A bot that raises, takes longer than `--call-limit` per call, or returns an invalid quote/hedge (NaN, negative, wrong type) is disconnected for the rest of that session, as on the live server.
- **All scenarios by default.** Every folder in `dataset/` is run and scored as its own round:
  - `v2k_post`, `v2k_swap`, `v2k_weak`, `v2k_true4`, `v2k_none` (40 sessions each; prices + customer RFQs, informed customers included in the replay).
- **Scoring = IMC R3 rules (PARTICIPANTS.md section 9, linear in rank), P = 1000:**
  - PnL: all N bots ranked by net PnL summed over the sessions: (N - i)/N * P
  - Volume: the N_p bots with summed PnL > 0, by customer notional: (N_p - i)/N_p * P/2
  - Orders: the same N_p bots, by customer RFQs filled: (N_p - i)/N_p * P/2
  - i counts from 0; tied bots share points. Maximum 2000.
- **Resumable.** Re-running with the same `--name` skips sessions already finished. If the bots, arena or settings changed, it refuses and asks for a new `--name`, so results are never mixed.

## Options
| Option | Default | Meaning | Example |
|---|---|---|---|
| `--dataset NAME` | all of `dataset/` | run one scenario only: its name or path; a wrong one lists what exists | `--dataset v2k_post` |
| `--only IDS` | all bots | comma list of bot ids (file names without `.py`) in the arena to run; unknown names are reported | `--only botA,botB` |
| `--arena NAME` | `arena` | run the bots in `arena/NAME/` | `--arena test2` |
| `--name NAME` | `run_<arena>_<timestamp>` | results go to `results/<NAME>/`; re-use to resume | `--name test1` |
| `--limit N` | 0 (all) | only the first N sessions of each scenario (quick test) | `--limit 5` |
| `--workers N` | 4 | sessions run in parallel, capped at 6 | `--workers 2` |
| `--seeds N` | 1 | engine seeds per session (hidden customer limits, tie-breaks); N > 1 replays each session N times | `--seeds 3` |
| `--seed-base N` | 43000 | first engine seed | `--seed-base 50000` |
| `--intervals N` | 12 | intervals per session (R3 = 12) | `--intervals 6` |
| `--limit-offset LOW HIGH` | 0.05 0.25 | each customer's hidden limit is a uniform distance from mid in [LOW, HIGH] | `--limit-offset 0.03 0.20` |
| `--call-limit S` | 1.0 | seconds allowed per bot call; slower call disconnects the bot | `--call-limit 0.5` |
| `--hard-call-limit S` | 5.0 | seconds after which a stuck call is interrupted | `--hard-call-limit 3` |
| `--session-timeout S` | 900 | seconds before a whole session is marked failed | `--session-timeout 600` |
| `--no-graphs` | off | skip the PNG graphs | `--no-graphs` |
| `--no-paths` | off | do not store per-session PnL paths (smaller results) | `--no-paths` |
| `-h`, `--help` | | list the options | |

Invalid values (e.g. `--limit -1`, `--seeds 0`, `--intervals 20`, `--limit-offset 0.3 0.1`) stop with a clear message before anything runs. The evaluator works from any current folder (`python path/to/evaluator.py ...`).

Common runs:
```
python evaluator.py                                   # full evaluation, all scenarios
python evaluator.py --limit 2 --no-graphs --name quick # quick smoke test
python evaluator.py --dataset dataset/v2k_weak --only botA,botB
python evaluator.py --arena test2                     # bots from arena/test2/
python evaluator.py --name full1                      # stopped half-way? run the same line again to resume
```

## Outputs
`results/<run>/summary.txt`: points per scenario per bot plus the mean (all-scenario runs).

`results/<run>/<scenario>/` (or `results/<run>/` with `--dataset`):
- `report.txt`:
  1. Points leaderboard: total, PnL / volume / orders points, 95% session-bootstrap interval, PnL, orders and notional per session.
  2. PnL per session: mean, 95% CI, sd, P(loss), CVaR 5%, fees, penalties, disconnects, slowest call.
  3. Failed sessions and disconnects with reasons.
- `per_session.csv`: one row per bot per session (PnL, fees, penalties, fills, notional, final positions, rank, disconnects, slowest call).
- `per_customer.csv`: fills per bot per customer id.
- `points.json`: points and totals in machine-readable form.
- `graphs/`: `points.png` (points by component), `pnl_boxplot.png` (session PnL), `cumulative_pnl.png` (top 10). Needs matplotlib.

`requirements.txt` installs the evaluator's libraries: numpy 2.3.5 (the competition version, since bots run on it), matplotlib (graphs) and scipy (exact t quantiles). If matplotlib or scipy is missing the run still completes (no graphs; 1.96 used for t). The competition import rule (stdlib, numpy, rfq.sdk) applies to bot files only and is checked per bot.

## Own scenarios
Put a folder in `dataset/` with pairs `<id>.csv` (price rows: `time_s,round,price_version,A,B,C`) and `<id>_rfqs.csv` (`interval_id,order_id,customer_id,product_id,side,quantity`). It is picked up automatically.
