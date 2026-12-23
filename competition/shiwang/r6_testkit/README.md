# Round 6 test kit (team 1960)

Everything needed to generate Round 6 sessions and test a bot on the **organisers' own engine**, plus our bot and the
rival fields we test it against. Unzip anywhere and run the commands below from this folder (the one holding this
README). Nothing outside this folder is needed.

## 1. Set up (one time, ~1 minute)

Python 3.12 recommended (the organisers run 3.12, and their pre-flight rejects newer syntax). The organisers' versions:

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # numpy 2.3.5, websockets 16.0 (only the real demo needs websockets)
```

On Windows run the `.sh` script from Git Bash. Everything else is plain Python.

## 2. Make test sessions (~3 min for 100)

The history (`r6/r6_data.csv`) is only 300 intervals; a live session is 400. The generator writes 400-interval sessions
in the organisers' file formats, calibrated to the history:
- independent products: Gaussian walks with each product's own volatility
- formula products: their formula x (1 + an AR(1) relative gap), phi .931
- 0-300 RFQs per interval
- every customer's accuracy as fitted on the history: UU9Y .561, FR3J .556, CJ2K .536 smart; CE3M .434, TJ3G .435,
  TN8B .452 dumb; the other 6 are noise

```bash
python r6gen/gen_r6.py --out data/r6gen/live100 --sessions 100 --seed 6201
python r6gen/check_r6.py data/r6gen/live100          # must print PASS
```

Options:
- `--scale 0.8` gives weaker customers (x - .5 scaled).
- `--hidden r6bots/hidden_live_r6.py --sim-seed 1` gives customers who foresee the price events. The new history says
  they do NOT, so the default above is the right world.

## 3. Run a bot

```bash
# one bot alone (orders/notional are then ceilings: nobody competes)
python r6bots/sim_r6.py --bot r6bots/r6_bot.py --gen data/r6gen/live100 --starts 0-9 --jobs 4 \
    --hidden r6bots/hidden_live_r6.py --field none

# paired variants (same sessions, so differences are precise): any Dealer() parameter
python r6bots/sim_r6.py --bot r6bots/r6_bot.py --gen data/r6gen/live100 --starts 0-9 --jobs 4 \
    --hidden r6bots/hidden_live_r6.py --field none --variants '{"base":{}, "nolean":{"lean_mult":0}}'

# against rivals (always --latency; add --me-last for the worst case: rivals win every tie)
python r6bots/sim_r6.py --bot <your_bot.py> --gen data/r6gen/live100 --prefix 150 --starts 0-5 --jobs 4 \
    --hidden r6bots/hidden_live_r6.py --field spec:r6bots/rivals/field_hot.json --latency
```

Output:
- a line per session
- a summary: mean PnL, its se, orders, notional, fees, penalties, breaches, halts, and the paired difference to the
  first variant with how many sessions it won
- a field table with every team's averages and points
- our fills by customer
- a timing line: `(exact)`, or `NOT EXACT` with the reason
- `--out results/r6/x.jsonl` saves every session

Speed (our bot, one worker): 2-4 minutes per 400-interval session alone, 15-25 minutes in a 7-bot field, ~1 minute
for 150 intervals alone. `--prefix 150` runs the first 150
intervals. Each worker uses ~350 MB of RAM, so size `--jobs` to your memory.

Other inputs:
- History windows (real customers, but in-sample, at most ~296 intervals):
  `python r6bots/sim_r6.py --bot <bot> --starts 0,1000,2000 --intervals 90 --field none`
- `--rfq-mode max`: 300 RFQs every interval, the organisers' load test. `--rfq-mode zero`: none.

## 4. What is exact, and the gate

`r6bots/sim_r6.py` runs the organisers' Engine (`data/r6kit/rfq`, unmodified) in-process:
- the config comes from their `r6.r6_exchange.build()`, exactly as their demo builds it
- the exchange clock is theirs: 9 ticks plus the boundary per interval, a 2 s closing window
- a line-by-line port of their runner (`rfq/runner.py`) runs each bot: an inbox per dealer, JSON on the wire

**Exact for one dealer trading from `hedge()`.** `bash r6bots/gate_r6.sh 15` runs sessions through the REAL demo
(their websockets exchange, separate processes; ~2 min), then `golden_r6.py` replays them in the sim. Every number
and every trade price must match, and the script prints `GATE DONE: 0 case(s) failed`. Run it after changing anything
in `r6bots/sim_r6.py`.

These are models, not replays (the sim says `NOT EXACT`):
- **several dealers**: the live order between processes is random; `--latency` models reaction time. Against the
  demo's 2 impact dealers over 15 intervals: our PnL 1,661 in the sim vs 1,593 in the real demo, orders 1,409 vs 1,410
- **trades sent from `on_market`/`on_fill`**: live, they race their own replies
- **slow bots**: the sim times every callback and flags bursts over 0.25 / 0.5 s

`python r6bots/check_notes.py` tests every mechanical claim of `r6/note.md` against the engine as the sim builds it
(34 checks, must print ALL PASS; needs `data/r6gen/live100`).

## 5. The real demo (the organisers' latest kit, in `data/r6kit/`)

```bash
cd data/r6kit
python r6/r6_demo.py --bot ../../r6bots/r6_bot.py --check-only      # the organisers' pre-flight check (Python 3.12 syntax)
python r6/r6_demo.py --bot ../../r6bots/r6_bot.py --intervals 12 --opponents 0
python r6/r6_demo.py --bot ../../r6bots/r6_bot.py --intervals 12    # vs 2 x examples/impact_dealer.py (the R6 default)
python r6/r6_demo.py --bot ../../r6bots/r6_bot.py --intervals 12 --opponents 0     --opponent ../../r6bots/archive/r6_bot_v2.py --opponent-params '{"lean_mult": 1.5}'   # any bot as a rival (up to 6)
python kit/impact_explorer.py --round 6 --product A018 --side BUY --lots 40     # cost of slicing an order over time
cd ../..
python r6bots/run_r6.py --bot r6bots/r6_bot.py --starts 0,1500 --intervals 30 --out results/r6/demo_x   # in parallel
python r6bots/run_r6.py --bot r6bots/r6_bot.py --starts 0 --intervals 30 --opponent <rival.py> --out results/r6/demo_y
```

Notes on the demo:
- **Events.** On the published history (`r6_data.csv`) the demo announces the history's own events (`r6_events.csv`),
  whose jumps are already in the prices. On any other data file (our generated sessions) it applies made-up events from
  the hidden config.
- **Report.** It ends with an "execution" line (what walking the book cost, and your costliest order) and, with
  opponents, a table of every dealer. Each opponent's output is in `<output>/dealer_N.log`.

Keep 5-second intervals (the default): impact decays per second. Against rivals, our bot shows `LIMIT` rejects: those
are lean entries refusing a price another dealer already pushed (by design).

## 6. Rival fields (`r6bots/rivals/`)

| field | who |
|---|---|
| `field_base.json` / `--field demo` | 2 x the organisers' `impact_dealer.py` (their R6 demo opponent: 4-20 bp markup plus hedging cost, hedges in slices of at most 8 bp of impact). `--field demo` uses the demo's own seeds |
| `field_hot.json` | 2 whales quoting 15-25 bp through the price with budgets, a volume bidder, a racer that leans on informed customers from `hedge()`, a clone of our v2 bot, the starter |
| `field_extreme.json` | bigger whales, two racers, and a FAST clone (leans from `on_market`, 2x size); use with `--me-last` |

The aggressive rivals (`rivals/aggro.py`) are calibrated on the real Round 5 bidders. They spent 48-133% of their PnL
on customers, ~1.1e-4 of the top PnL per order, and won 19-39% of all RFQs each.

## 7. Analysis scripts (`r6gen/`)

| script | what |
|---|---|
| `cust_joint.py` | joint fit of all 12 customers' accuracy (which are smart and which are dumb) |
| `alpha_scan.py` | momentum, lead-lag, gap, volatility and customer-flow checks, each sized in bp against costs |
| `r6lib.py` | loaders for the history, rules, specs and groups |

## 8. What we know about Round 6 (details in our ROUND6_FINDINGS.md)

Scoring: squared, ((N - r) / N)^2 x P (challenge PDF; R5's official totals match it). The sim's field tables use it.

1. The only real edge is the six informed customers. Each RFQ predicts its product's fair move over 5 intervals,
   ~13-21 bp, against a 150-240 bp random move.
2. Exchange trades cost 2 bp of notional each way plus the book walk (each lot moves the price by e^(1/k)). So the best
   position per signal is a few lots, not the limit.
3. The exchange is first come, first served and impact is shared: whoever trades first on a signal gets the clean
   price. Trading from `on_market` beats trading from `hedge()`.
4. An informed RFQ on a formula product also predicts that product's legs (independents). Trading the legs ("pooling")
   nearly doubled the exchange PnL in our tests.
5. Fair (what customers judge quotes against, and what settles) = screen minus everyone's impact. You can read every
   trade's impact off the price updates: a tick moves ~all 300 prices, a trade moves only what it traded.
6. Momentum, lead-lag, formula gaps and volatility clustering: nothing tradeable (`alpha_scan.py`).
7. Customers do not foresee the price events (new history: every RFQ side before the −5.5% A018 jump is unchanged).
