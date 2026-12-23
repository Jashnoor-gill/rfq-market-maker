# Round 6 findings

Organiser files in `r6/` (first zip 2026-11-07; history with events, `r6_events.csv`, `impact_dealer.py`, PARTICIPANTS.md
2026-11-12) and the kit in `r6_rfq_kit/` (2026-11-11; `rfq/events.py` and all of `kit/` updated 2026-11-12). Analysis
scripts in `r6gen/` (`r6lib.py` loads history, rules, specs and groups). Rounds 6-9 share one rule set; only products
and numbers change.

**Where to look:**
- 0: what changed from R5
- 1-3c: specs, prices, customers, groups
- 3e-3k: the kit and organiser files, and what each update changed
- 5: the real R5 logs
- 6-8: our bot, its tests, and the submission candidate
- 4: open items
- Scoring is **squared**, ((N - r)/N)^2 x P with P = 2,500 (decided 2026-11-12, section 3i).

## 0. Summary: what is different from Round 5

| | Round 5 | Round 6 |
|---|---|---|
| kit | rfq_r4 engine, R5 files are a drop-in | **new kit** (`r6_rfq_kit/`, sections 3e, 3k): walk-the-book engine, events, groups, max-risk halts; the demo's opponents are `examples/impact_dealer.py`; pre-flight checks Python 3.12 syntax |
| products | 300 = 50 bases + 250 derived (P001-P300) | 300 = 50 independent + 250 formula (**A001-A300**) |
| formulas | depth to 12, rand() terms | **linear, no rand, no constants**; depth 1-6 (144 at depth 1); 1-5 terms, weights {.25,.5,1,1.5,2,3}; 1-15 resolved bases. No nonlinear formula in the file |
| derived prices | 28 - 183,508 | 27 - 3,977 (10 above 2,000) |
| session | 100 intervals, 1000 sessions | **400 intervals**, 1000 sessions; history is 300 intervals x 10 ticks of 0.5 s (interval = 5 s) |
| RFQs | fixed 100 (history) / 150 (live) per interval | **random 0-300 per interval** (uniform, iid, mean 150); 0 RFQs = no quote() call |
| customers | 12, informed ones push prices (0.0695 bp per unit per tick, 20 ticks) | 12 NEW ids; **RFQs no longer move prices**; each customer is right with hidden probability x about the fair move over a hidden horizon |
| customer limits | fixed amount | **a few bp of price**, judged vs the FAIR price (no dealer impact), not the screen |
| exchange | fill at the screen price + fee per unit (.01-.05) | **walk the book**: lot i fills at P e^(+-i/k), whole order at the average; price moves to P e^(+-n/k) and decays with a random half-life (mean 5-30 s); hidden cap on outstanding impact; fee **2 bp of notional** (all products) |
| cross impact | none | trading an independent moves formula products built on it by a small hidden fraction (demo 1%); trading a formula product moves only itself |
| events | none | **announced price events** on independents only: window [first, last] interval and mean |size| known, direction 50/50, size random; fair x (1 + x/100) for good. The history holds 6 in 300 intervals (`r6_events.csv`, section 3j); customers do not foresee them |
| settlement | last closing price, rand drawn per session | independent at its **fair price 1 interval after the close** (unobserved, no dealer impact); formula on its formula of those |
| limits | interval (2x) checked at boundaries before matching, end limit | **three tiers** per product AND per group: interval limit checked at the END of each interval after matching (that interval's fills count), session limit at the end, **max_risk** after every trade and fill |
| breaches | penalty only | max_risk breach = penalty + 1 breach count per product/group; **11th breach halts the bot** for the session (runner stops calling it; positions still settle and are checked). Nothing is ever rejected for limits |
| groups | none | 50 groups of 3 formula products (92 distinct), `net` measure sum(w x pos); interval 100, session 50, max_risk 150 for all; A123 is in 7 groups |
| scoring | P = 1,000 | **P = 2,500** per Difficult round (max 5,000: PnL P, orders P/2, notional P/2), squared ranks; **best 3 of R6-R9 count** (PDF) |

## 1. Specs (`r6gen/structure.py`)
- Every product: tick .01, lot 1, fee_rate 2e-4, fee_per_unit 0; breach penalty = 1.0% of price per unit;
  max_risk = 3 x session limit; interval limit = 2 x session limit; max_risk penalty = 5 x breach penalty.
- Independent A001-A050: session limit 50, interval 100, max_risk 150; liquidity k 2,480-21,200 (median 7,605): one lot
  moves 0.5-4.0 bp; half-life 5.1-29.7 s.
- Formula A051-A300: session limits {5: 74, 10: 49, 15: 35, 20: 17, 25: 75}; k set so that **a full session-limit walk
  is exactly 15 bp** (k = limit / .0015); half-life 5.0-29.5 s.
- Capacity: session-limit notional 0.30M on independents, 1.25M on formula products.
- Impact of a full interval-limit trade at once: A001 avg walk 24 bp (cost 38), A002 132 bp (197), formula products
  ~16 bp. Impact cap (hidden, demo .3-1.2%) limits the worst cases.

## 2. Prices (`r6gen/prices.py`, `r6gen/gaps.py`)
- `r6_data.csv`: 3001 rows, 0.5 s apart; column `round` = interval id (1-300 with 10 rows each, 301 = one final row);
  `price_version` = row number.
- Independent: Gaussian random walks, 19-47 bp per tick (median 34), kurtosis 3.0, no autocorrelation at tick or
  interval, cross-corr < .08, volatility stable over all ten 30-interval blocks. The FIRST history file had no jumps
  (no |z| > 6). The updated file (2026-11-12) is the same path with 6 price events added (section 3j).
- Formula products: price = formula on the exchange prices x (1 + g), g a **relative** gap (abs gap sd scales with price,
  slope 1.07), AR(1) phi .931 per tick (.911-.951), sd 1.6-3.4 bp (median 2.2; grows slightly with depth), Gaussian.
  R5's gap was ~5 bp and absolute. With a 2 bp fee plus impact, gap trading is close to dead.
- Formula weights hold: regressing each formula product's moves on its legs gives coefficients 1.00 (sd .10), R2 .99+.
  No relationship break or regime change is visible in the history (block means and sds within noise). The
  "regime changes / breaks" of the tier must come from events or live-only effects. Sections 2-3b were measured on the
  first history file. The new file differs only by the 6 event jumps, so every number stands (customer accuracies
  re-measured on it agree to .003, section 3j).

## 3. RFQs and customers (`r6gen/rfq_dist.py`, `r6gen/cust_acc.py`, `r6gen/cust_scan.py`)
- 47,534 RFQs over intervals 1-300 (interval 162 has 0). Count per interval uniform 0-300, lag-1 autocorr .08.
  Products uniform over all 300 (independents 16.9%), qty {2, 4, 10} equal, sides 50/50, 12 customers ~3,960 each.
- Accuracy = P(side agrees with the sign of the product's move from the first row of the RFQ interval over h
  intervals). Peak at **h = 5 intervals** (50 ticks), from the RFQ interval's first row:

| customer | accuracy at 5 intervals | signed move (bp) | role |
|---|---|---|---|
| UU9Y | .561 | +19.6 | smart |
| FR3J | .556 | +18.2 | smart |
| CJ2K | .536 | +12.3 | smart |
| TJ3G | .435 | -19.4 | contrarian (wrong side) |
| CE3M | .434 | -16.7 | contrarian |
| TN8B | .452 | -12.8 | contrarian |
| AC8U, QH3B, SV6O, VZ2N, WC8J, ZB2X | .495-.513 | -4.4 to +3.4 | noise |

  se of each rate ~.008, so the six informed ones are 4-8 se from .5. The edge arrives evenly over intervals 0-4 after the
  RFQ (3-4 bp per interval), nothing before or after. Same on independent and formula products, on every qty, and in
  each third of the history (smart .548/.558/.548, contrarian .444/.439/.436). Smart on formula products agrees equally
  with the product's own price and with its formula on the legs (.55).
- Value at fair, holding 5 intervals, no edge (`r6gen/value_bounds.py`): taking the other side of every contrarian RFQ
  +4.1 per RFQ, +159 per interval, 15.8 bp of notional; every smart RFQ -3.7 per RFQ (-14.5 bp); noise +0.5 bp.
  Mean notional per RFQ 2,566 (median 1,265), ~407k per interval. Per-RFQ sd ~55: noisy, so this is volume edge.
- Measured from the FILL (end of the RFQ interval, row +10) to row +50 (`r6gen/value_fill.py`): about 1/5 of the
  move has already happened. Contrarian **+3.2 per RFQ, +124 per interval, 12.4 bp**; smart -3.0 per RFQ, -11.8 bp.
  If every contrarian RFQ were won at fair and held, that is ~50k per 400-interval session, before spread, limits
  and the 2 bp fee + book walk to unwind.
- Design consequence: customer limits are a few bp (demo 3-25 bp), but the information edge is 12-18 bp. A smart
  customer can never be charged enough to cover what it knows, while contrarian flow is worth paying for, even
  quoting through fair. **Choosing which customers to fill is the main quoting decision.**
- Customer profiles are identical (qty mix, independent share, product liquidity, price, buy share). Nothing in the
  history marks a liquidity-driven customer.

## 3b. Joint 12-customer fit (`r6gen/cust_joint.py`, 2026-11-07)
R3 method: standardised per-interval product returns regressed on all 12 customers' flows at once (sum of sides),
both sides demeaned. Conversion x = 0.5 + beta / 0.714: H = 5 and Gaussian moves give E[side x z_u] = (2x - 1) x .357.
- **Window fit** (flow in the 5 intervals ending at the return interval): FR3J .567 (t 6.6), UU9Y .563 (6.3),
  CJ2K .546 (4.6); TJ3G .440 (-5.9), CE3M .441 (-5.9), TN8B .446 (-5.4). The six others .489-.516, all |t| < 1.7.
  Joint = one-at-a-time to within .002. Customers' flows are independent (no push), so there is no borrowed signal,
  unlike R3.
- **Lag profile**: the signal sits exactly at lags 0-4 (the RFQ's own interval and the next 4). Group t 3.7-4.9 for
  smart and -3.8 to -5.4 for contrarian at each of those lags, ~0 at leads -3..-1 and at 5. 84 placebo t-stats
  (leads and lags 5-8, all customers) have sd .98 and max |t| 2.8, i.e. pure noise. Smart at lag 6, t -2.6, is
  within that range.
- **Stability**: every informed customer keeps its role in both halves (lowest .544, highest .461). Noise customers
  swing ±.03 between halves (ZB2X .523 / .461), the size of chance. Qty-weighted flow fits worse than counting
  sides (smart t 3.6-6.0 vs 4.6-6.6), matching section 3: accuracy does not depend on qty, so weight RFQs by count.
- **Binomial fit with a common horizon** (side vs sign of the move from the RFQ interval's first row): the
  likelihood peaks sharply at h = 50 rows = 5 intervals (gain 151 over all x = .5; 117 at 5.5 and 96 at 4.5).
  x: UU9Y .561, FR3J .556, CJ2K .536 (±.016; +4.6 to +7.6 se); CE3M .434, TJ3G .435, TN8B .452 (-6.1 to -8.3 se).
  Noise .495-.513, chi2 vs .5 = 5.7 on 6 dof.
- **Equal strength not rejected**: smart chi2 5.1 (2 dof, p ~.08), pooled .551; contrarian chi2 3.1 (p ~.2), pooled
  .440. The design can use one strength per group, about x = .55 and .44, with CJ2K/TN8B possibly a bit weaker.
- Lag 0 counts: the move starts during the RFQ's own interval, before customer matching at its end. An exchange
  lean placed at the first tick catches it; a customer fill does not (see section 3, ~1/5 of the move).

## 3c. Group limits (`r6gen/group_bind.py`)
Group limits rarely bind on one product alone: 92 products sit in groups, and only A233 (weight 18 in AG28/AG31:
interval 5.6, max_risk 8.3, end 2.8 units, against its own 10/15/5) and A276 (weight 12.75: 7.8 / 11.8 / 3.9) hit
a group limit first. A065 (6 groups) is close. Groups are net, so positions of opposite sign in a group cancel.
Correction to an earlier chat note: limits count units, so a price event cannot cause a breach. It only adds PnL
variance.

## 3d. Simple strategy plan (2026-11-08, before the kit; superseded by the bot in sections 6-8)
Kept as written. The built bot differs:
- Lean: an exchange lean on informed RFQs sent from `on_market`, with pooling onto formula legs.
- Quotes: no per-RFQ position-value term. Customers are PnL-first by group.
- Events: no event de-risking (variance only; ranks use mean PnL).
One wanted position per product, not a rule per customer label (R3 winner / R4 side selection):
- Signal: informed RFQs on the product over the last 5 intervals (dumb BUY = down, smart BUY = up), counted not
  qty-weighted, giving a wanted position clipped to the free room.
- Quote every RFQ off fair (screen minus our own decaying impact). Price = few-bp edge + value of moving the book
  toward or away from wanted + cost of the room used. Dumb fills tight (through fair if needed), noise on the side
  that shrinks the book, smart ones priced as a bought order (~3 per order at 12 bp x ~2.5k notional) only when they
  reduce the book.
- Limits: check all open quotes on a product (and its groups) as if they all fill, against the interval limit (the
  check is after matching) and max_risk with a margin. Own breach counter, stop quoting near the cap.
- Exchange: small trades only, trickled over the impact half-life (splitting over time is cheaper, at the same
  moment it is not). Free room on thin formula products with opposite customer flow first: a 10-lot exit on a
  limit-5 product walks ~16.5 bp + 2 bp fee, more than the ~12 bp a dumb fill earns.
- Events: smaller positions in the product, and in formula products and groups built on it, around its window.
- Carry over: the R4/R5 price-to-beat learner and budget tied to PnL (check that `on_customer_result` still gives
  the winner's price), PLAYBOOK test method, `r5gen/gen_r5.py` as a generator skeleton (sides = Bernoulli(x)
  agreement with the realised 5-interval move), and R5's min-norm base resolution for pooling.
- Dropped: full-limit engine, gap LP (gap 2 bp < fee + walk), holding over the interval limit, closing-gap trades.

## 3e. The R6 kit (arrived 2026-11-11, `r6_rfq_kit/`): engine facts read from the code
- `kit/round_kit.py` builds the demo from `hidden_demo_config_r6.py` (events: since the 2026-11-12 kit, a replay of the
  published history announces the history's own events, section 3k; any other data file gets made-up events from
  `EVENT_RULES`):
  - customers limit at `LIMIT_BPS` (3-25 bp) of the **impact-free** price (`customer_reference="fair"`)
  - `DAMPING` .01 is confirmed as the cross-impact fraction: an independent's own impact reaches its formula products x .01
  - impact caps interpolate on log k from `IMPACT_CAP` (.3% for the most liquid to 1.2% for the least)
  - half-life lognormal around the mean, sd .4
  - session settings: `reject_breaching_trades False`, `customer_fills_respect_limits False`,
    `interval_checkpoint "after_match"`, `round_published_prices True`
- Walk the book (`engine.walk_the_book`):
  - lot i fills at unimpacted x e^(x0 + i/k), clipped at the cap; lots beyond the cap fill AT the cap
  - one order or its split at the same moment cost the same
  - a formula product's own impact is multiplicative on its own price
  - its fair = history row + sum w x base x (event factor x e^(.01 x base impact) - 1)
- Every exchange `trades` action publishes one `prices` update to EVERY dealer (`impact_update`). The runner treats it as a
  new price, so every dealer's `quote()` and `hedge()` run again after anyone's trade. The trading dealer sees that update
  before its own ack, so its hedge is deferred and re-run right after the ack.
- Match order at a boundary:
  1. step prices, then the event of the next interval lands in that boundary move
  2. generate the next interval's RFQs
  3. match on impact-free references
  4. max-risk check after each fill
  5. interval checkpoint (after matching)
  6. new market, then fills, then `customer_results` with every RFQ's winner and price (so the price-to-beat learner
     carries over), then portfolios
  - A dealer halted at this match gets `halted` before the market and is never called again.
- Settlement = the unimpacted history row `SETTLE_DELAY_INTERVALS` x 10 rows after the last one seen, with event factors.
- Events (`rfq/events.py`): size |x| = m e^(.5 z - .125) (lognormal, mean m), direction 50/50, interval uniform in the
  window. The engine's own streams: prices `seed`, customers `seed+1`, ties `seed+2`, events `seed+3`, impact half-lives
  `seed+4`.

## 3f. Test setup on their engine (`r6bots/README.md`, 2026-11-11)
- `data/r6kit/` holds `r6_rfq_kit/{kit,rfq}` + `r6/` + `examples/` (the old kit's `dealer.py` and the organisers'
  `impact_dealer.py`). `sim_r6.py` asserts byte equality with the organiser files on every start (it skips folders
  that do not exist, as in the teammate kit).
- **`r6bots/sim_r6.py`**: their Engine in-process, config from `r6.r6_exchange.build()` exactly as the demo, the exchange
  server's clock, and a line-by-line port of `rfq/runner.py`'s message handling (inbox per dealer, JSON on the wire,
  pickled callback args). The R5 sim's fixed quote/hedge schedule would be wrong in R6 (see the impact broadcast above).
- **Golden gate** (`r6bots/gate_r6.sh`: real demo via `run_r6.py`, then `golden_r6.py`):
  - **identical** on every dealer number and every trade price (1e-9): 6/6 sessions at 15 intervals, 5/5 at 40, and a
    generated session
  - cases: probe on two windows, one of them with the 0-RFQ history interval; probe halting at its 11th breach; book
    walks to the impact cap; the starter
  - speed: 400 intervals in ~50 s against 33 min live
  - not exact:
    - trades from `on_market`/`on_fill` race their own replies live: diverged at interval 12 of 40, flagged by the sim
    - several dealers: live order between processes is nondeterministic, so the sim is a model.
      - old demo opponents (`dealer.py`): 42 vs 39 and 65 vs 65 orders
      - current ones (2 `impact_dealer.py`, 2026-11-12): our PnL 1,661 vs 1,593 and orders 1,409 vs 1,410 over 15
        intervals
- **Generator** `r6gen/gen_r6.py` + `check_r6.py`: 400-interval sessions in the organisers' formats.
  - Generated set `data/r6gen/live100` (100 sessions, seed 6201, customers blind to events) passes every fingerprint:
    vol ratio 1.000, gap sd .996, phi .930, 150.7 RFQs per interval, all 12 accuracies within 3 se.
  - `r6bots/hidden_live_r6.py`: live-like hidden settings. Since 2026-11-12, 8 events per session over intervals 20-390,
    the history's rate (it was 4); the demo's own config squeezes its events into intervals 3-12.
- Keep `--interval 5`: impact decays per second.
- The starter alone on a generated session earns +31.6k in 400 intervals (18k orders, no rivals). History windows of
  290 intervals: +21.5k alone, +18.6k against the 2 example dealers.

## 3g. r6/note.md checked against the setup (`r6bots/check_notes.py`, 2026-11-11): 34/34 PASS
Every mechanical claim in the note was tested on the engine as the sim builds it, and on our generated data:
- round constants in `market["round"]`
- 0-RFQ intervals (no `quote()`, no `customer_results`)
- customer limits in bp of the impact-free fair; RFQs never move prices
- the worked example (160.3116 / 160.3456 / 160.3078 / 160.3494 / 160.4213; the engine's own fill matches to the cent,
  with the 2 bp fee and a published 160.35)
- impact updates not stale; a smaller cap for more liquid products (A001 .30%, A022 1.20%); lots past the cap fill at it
- random half-life mean 11.13 s against 11.2
- cross impact x .01 to formula products; a formula trade moves only itself; prices published to the tick
- events: published fields only, independents only, landing at the interval start for good, mean size and 50/50 sign
- settlement on the unimpacted row 10 updates after the last one seen, formulas on those prices
- nothing blocked; interval checkpoint after matching; checkpoint breaches not counted; halt after 10

Changes this made to the setup:
- **Generator option: customers who know events** (`gen_r6.py --hidden <module> --sim-seed 1`). (Superseded as the
  default: the new history shows customers do NOT foresee events, section 3j.)
  - The note defines accuracy against the FAIR value, and fair includes price events. The generator now draws exactly
    the events the engine will draw for each session (verified equal) and scores sides on the fair path with them.
    That path is verified identical to the engine's reference prices.
  - That event-aware set is now `data/r6gen/live100_evaware` (seed 6201, PASS; run it with
    `--hidden r6bots/hidden_live_r6.py --seed 1`, sim_r6 warns otherwise). It was the working set from 2026-11-11 until
    3j. `data/r6gen/live100` is again the event-blind set.
- **`--rfq-mode zero|max`** in sim_r6, run_r6 and golden_r6 (the note's two load checks). Both are gated identical to
  the demo (12 intervals each) and are part of `gate_r6.sh` now. The starter at 300 RFQs every interval for 400
  intervals: max call 6 ms.
- `check_r6.py`: accuracy is scored on the fair path, and the RFQ-mean tolerance is now 3 se.

**What the note means for our bot** (each point uses the engine's exact behaviour, section 3e):
1. **Time.** Track it with `market["interval_id"]` / `intervals_left`, never by RFQs. `quote()` is skipped in 0-RFQ
   intervals (the last interval can be one), while `hedge()` runs on every update.
2. **Speed budget.** It is tighter than "1 s per call":
   - every exchange trade by ANY dealer triggers another `quote()` + `hedge()` for every dealer
   - a bot that falls behind skips stale updates
   - keep `quote()` with 300 RFQs at a few ms; wrap every callback in try/except
3. **Fair, not screen.** Customers accept only within LIMIT_BPS (demo 3-25 bp) of the impact-free fair price.
   - Quote off fair = screen minus outstanding impact, everyone's. Our own impact is known exactly from our fills
     (`price_before`/`price_after`).
   - **Rivals' exchange trades can be read off the price stream** (correction, tested on the engine 2026-11-11):
     - every rival trade publishes a `prices` update between clock ticks
     - that update changes only the traded products, plus ±1 tick on a few formula children from the x .01 cross impact
     - a clock tick moves 299 of 300 prices
     - lots = k x ln(after / before): read 10.6 for a true 10 on A001 (one tick = 1.3 lots) and -3.5 for a true -4 on
       A105 (one tick = 0.7 lots)
   - We see the product, direction and size, but not who traded.
   - Limits on that estimate:
     - tick rounding
     - the decay (each trade's half-life is a hidden random draw around the published mean, log-sd .4 in the demo)
     - the cap
     - updates merged when our bot lags behind a tick
   - Rivals' CUSTOMER fills are public in full, as in R5: `customer_results` gives every RFQ's winner (dealer id),
     price, qty and product. Per-rival inventory from customer flow can therefore be tracked, and a big fill on a thin
     product predicts that rival's hedge (and its push on the screen).
   - The edge we can charge is capped by the customer's limit: a few bp, against 12-18 bp of information on informed
     customers.
4. **Hedging cost.**
   - Every exchange order walks the book: average P·e^(n/2k) roughly, plus 2 bp of notional.
   - Formula products are thin (a full session limit walks 15 bp) and their impact stays local. Independents move
     their formula products only x .01.
   - Hedge a formula product through its legs when that is cheaper. The 2 bp gap risk is small.
   - Split over time (decay), never at the same moment (same cost).
5. **Limits.**
   - **Interval limit**: checked right after each interval's matching, so that interval's fills count. Keep positions
     plus all open quotes' possible fills inside it.
   - **Max_risk**: after EVERY fill. One fill can give up to 1 + (number of groups) breaches. Check all open quotes on
     a product, and its groups, as if they all fill.
   - Watch `breach_count` against 10 and stop risk-adding quotes well before it.
   - **Session limit** (half the interval limit) applies at settlement: the book must come inside it by the end.
   - Nothing is ever rejected; it is only charged.
6. **Settlement.** One interval after the close, on the unimpacted fair, so:
   - pushing the price at the end earns nothing
   - every open position carries one more unseen interval of risk
   - the closing window's trades still walk the book
7. **Events.**
   - Windows and mean size are known from the start, and the direction is a coin flip.
   - Size risk: hold less in the product, its formula products and its groups through the window.
   - Customers do not foresee events (3j), so the informed flow says nothing about an event's direction.
8. **Quotes.** `None` withdraws; an omitted order keeps its old quote; unchanged quotes are not resent by the runner.

## 3h. Organiser answers (`r6/IMC-R6-doubts.txt`, 2026-11-11)
The file stops mid-sentence in answer 7. Every complete answer agrees with the engine and with the setup; none changes
the sim, the generator or the gate.
1. **Exchange fills: first come, first served, one message at a time.**
   - Each trade starts from the impact the earlier ones left (after decay). One bot's batch fills in list order, with one
     price update for the whole message. Splitting an order at the same moment costs the same.
   - This is `Engine.action` exactly. Our multi-dealer sim fixes one arrival order, so it is still a model.
   - Bot consequence: everyone sees the same RFQs and prices at the same moment. On a shared signal, the first trader
     gets the unimpacted price and later ones pay on top of its impact (up to the cap). Speed is worth money again, as
     R5's tick-0 trading was.
2. **Only max-risk breaches count towards the 10.** As assumed (`checkpoint_breaches_count False`).
3. **Events: as `rfq/events.py` and section 3e.**
   - The jump lands before that interval's RFQs are generated, so those customers' limits already use the post-event
     price.
   - Settlement includes it. Our generator places it at row (y - 1) x 10, the same move.
4. **Sessions are 400 intervals.** As set (NUM_INTERVALS, generator).
5. **"Customer behaviour remains the same in given data and test data."**
   - This confirms the fitted roles, accuracies and the 5-interval horizon (sections 3, 3b) as the live customers. It is
     stronger than in R3-R5, where roles carried over but strength drifted .8-1.2x.
   - Keep the fitted values as the default (`--scale 1`); .8x and 1.2x become robustness checks rather than the plan.
   - Event foresight was settled later by the new history: customers do not foresee events (3j).
6. **Bots get only the exchange price, never the fair price.**
   - Confirms that fair has to be estimated: screen minus our impact (known exactly) minus rivals' impact (read off
     their price updates, section 3g).
   - Customers judge quotes against fair, so this estimate decides which quotes are eligible.
7. **Half-life: each product's mean is drawn log-uniform over 5-30 s** when the universe is built (published,
   `impact_half_life`; matches section 1's 5.0-30 s). The per-trade spread was cut off in the file. Our engine copy
   draws each trade's half-life lognormal around that mean (demo sd .4, engine default .5); the live sd is unknown.
   - The answer cites `rfq/rounds.py:312`, an organiser file we do not have. The live sessions are built by code
     outside the kit.

## 3i. `r6/PARTICIPANTS.md`, `README.md`, `environment.json` (added 2026-11-12)
- **Scoring formula conflict.**
  - PARTICIPANTS §9 gives LINEAR points: (N_t - i)/N_t x P for PnL (all teams), (N_p - i)/N_p x P/2 for volume and
    orders (teams with PnL > 0); ties share.
  - The challenge PDF gives SQUARED: ((N - r)/N)^2, and R5's official totals match the squared formula to 0.1.
  - Under linear, R5 re-scores very differently: our actual 304k spend wins (1,466 vs 9786 1,464, 2152 1,388), zero
    spend falls to rank 10, and doubling our orders at our price gives 1,425 (rank 2). Under squared, the 2152-like
    token layer is best (section 5).
  - **Decided 2026-11-12 (user): squared**, as the PDF and R5's totals. The bot stays PnL-first, with order buying off
    (`buy=0`). The sim's points tables already use squared.
- **The guide documented a newer kit than ours** (since received: sections 3j and 3k):
  - `run_demo --opponent FILE / --opponent-params`, and an `execution` report
  - `examples/impact_dealer.py`, the R6-9 demo opponent: markup 4-20 bp plus hedging cost, hedging in slices of at
    most 8 bp of impact
  - `kit/impact_explorer.py`
  - `rN_events.csv`: the price events IN the history, which the demo announces on replay
  - Section 2's "no jumps" used |z| > 6, and a 1% event is ~3 tick sd. The new history does hold events (3j).
- **Live compute**: one session = 6 cores shared by the exchange and every team's bot, each in its own process, so each
  bot gets a fraction of a core. Every callback is a pipe round trip, so 300 `on_customer_result` calls per interval
  cost real time before `hedge()` runs. The `on_market` lean avoids that queue.
- Python **3.12**, numpy **2.3.5**, websockets 16.0 (was 3.11). Our bots are checked with 3.11 syntax (stricter) and
  pass the organisers' 3.12 pre-flight. v4 was tested on numpy 2.3.5 (section 8).
- Confirmed:
  - customer RFQs: speed doesn't matter, the best eligible quote at the match wins, random tie-break
  - exchange: first come, first served, a batch is never interleaved
  - `hedge()` also runs on other dealers' trades
  - a new random dealer ID per session
  - (PDF) a session where the bot didn't connect counts as 0; a crash counts at its actual PnL

## 3j. The updated organiser files (2026-11-12, second batch)
- **New history**:
  - `r6_data.csv` is exactly the old path with **6 events** multiplied in from the first row of each event's interval
    (row (y-1) x 10, the engine's boundary). Products with no exposure to an event are identical to the old file to the
    last digit.
  - `r6_events.csv`: A011 +1.09% (interval 54), A009 +0.83% (145), **A018 -5.49% (156; announced mean 1.5, a z ~2.9
    lognormal draw)**, A014 -0.74% (206), A018 -0.57% (252), A040 -1.65% (288). Windows of 10 intervals, announced means
    .62-1.5%.
  - Section 2's "no jumps in the history" was about the old file. The events are 3-23 tick-sd moves.
- **Customers do NOT foresee events.**
  - `r6_rfqs.csv` is the old file except 4 sides at intervals 267-300, none with an event in its window (3 of them noise
    customers).
  - Every RFQ before the -5.49% A018 jump kept its side. The sides were drawn on the event-free path.
  - Accuracies on the new history equal the old fit to .003 (UU9Y .559, FR3J .557, CJ2K .537, CE3M .434, TJ3G .435,
    TN8B .451; noise .494-.512). The 182 informed RFQs whose 5-interval window held a jump on an exposed product agree
    with the jump .505 of the time.
  - So the event-blind world is the right one. `data/r6gen/live100` is now the blind set (it was `live100_noev`); the
    event-aware set is `live100_evaware`.
- **Event rate for tests**: 6 in 300 intervals, so ~8 per 400. `r6bots/hidden_live_r6.py` now has 8 per session,
  windows of 10, means .6-1.5%. Sizes are lognormal with sd .5 in logs, so a 3-4x the mean jump happens.
- **`rfq/events.py`**: adds `read_events`, `fit_rules` and `FixedEvents` (so the demo can announce a history's events
  with pct 0, the jumps being in the prices already). The engine and every other kit file are unchanged.
  - At that point `kit/round_kit.py` and `run_demo.py` were still the old ones. The updated `kit/` followed the same
    day (section 3k).
- **`impact_dealer.py`**, the R6-9 demo opponent:
  - quotes every RFQ at screen x (1 +- a random 4-20 bp) plus the immediate hedging cost (walk and fee)
  - declines fills that would pass max_risk
  - hedges in slices of at most 8 bp of impact, in full beyond the interval limit and in the closing window
  - ignores groups, events and customer accuracy
  - Added as `r6bots/rivals/field_base.json` (2 of them).
- **Re-checked**: our kit copy updated, the sim's byte-equality check passes, the gate passes on the new history (7/7
  identical), `check_notes.py` ALL PASS.
  - The generator now leaves the event ticks out of its volatility estimate (A018 20.5 bp per tick, as the event-free
    path).
  - The bot's baked VOL5 and customer accuracies are unaffected.

## 3k. The updated `kit/` (2026-11-12, every file except `__init__.py`)
- **`round_kit.py`**: replaying the published history (`--data` = `r6_data.csv`) now announces the history's own events
  (`FixedEvents`, shifted into demo intervals, pct 0 because the jumps are already in the prices). Any other data file
  (our generated sessions) gets made-up events from `hidden_demo_config_r6.EVENT_RULES`. `RFQ_DEMO_EVENTS` overrides.
  `fit_rules` moved to `rfq/events.py`.
- **`replay_exchange.py`**: the demo allows dealers `dealer_1..N` (`RFQ_DEMO_DEALERS`, default 3).
- **`run_demo.py`**:
  - **R6-9 example opponents are `examples/impact_dealer.py`** (params `{"seed": seed + i + 2}`), not `dealer.py`
  - `--opponent FILE` / `--opponent-params JSON` (any bot as a rival, up to 6 opponents in all; each one's output in
    `<output>/dealer_N.log`)
  - an "execution" line (book-walk cost in bp, and the costliest order with an `impact_explorer` command)
  - with opponents, a table of every dealer
  - **pre-flight checks Python 3.12 syntax** (was 3.11)
- **`impact_explorer.py`** (new): runs the demo's impact code on one product to compare slicing schedules. For example,
  A018 BUY 40: all at once 11.1 bp, 10 x 4 over 24 s 5.9 bp (plus the price risk of waiting).
- **What we changed:**
  - `data/r6kit` updated
  - the sim's `--field demo` = 2 `impact_dealer.py` with the demo's seeds
  - `run_r6.py --opponent/--opponent-params` passes rivals through to the real demo
  - Gate on the new kit: 7/7 identical. The submission file passes the new pre-flight.
  - With rivals in the real demo, our lean entries refused by their limit price show as `LIMIT` rejects (32 in 12
    intervals against our v2 clone). That is by design.
- **Teammate kit** `share/r6_testkit/` (+ `.zip`): round files, `data/r6kit`, generator, sim, gate, `check_notes`,
  fields, our bot, analysis scripts, README.
  - Tested from a fresh unzip with numpy 2.3.5 / websockets 16.0: data PASS, sim alone and in fields, check_notes ALL
    PASS, gate 0 failed, `--opponent` and `impact_explorer` work.
  - Rebuild it after changing the sim or the bot.

## 6. The bot (`r6bots/r6_bot.py`, dev copy `r6_bot_dev.py`, versions in `r6bots/archive/`, 2026-11-12)
Decisions from the user: deadline 13 Nov, PnL-first customer layer, ideas from both earlier bots (JSv14, r5_v90),
squared scoring.

**Test world caveat:** every bot result in sections 6-8 ran on what is now `data/r6gen/live100_evaware`. There the
customers foresee the events, with `hidden_live_r6.py` at 4 events per session. The new history shows customers are
blind to events and the rate is ~8 per session (3j). The full-length v4 confirmation was re-launched on the blind set
with 8 events (section 8). Few RFQs fall in event windows, so earlier differences between variants should stand;
absolute levels may move.
What carried over: the callback skeleton (setup from the market, per-version update, try/except everywhere), the learned
price to beat from `customer_results`, joint sizing of quotes. Not carried: R5's push engine and order-buying budget.

**PnL engine** (exchange):
- **Lean on informed RFQs.**
  - An RFQ from customer c (accuracy x_c, findings 3b) predicts its product's fair move over 5 intervals:
    e = .8 x (2 x_c - 1) x sqrt(2/pi) x VOL5_p, signed by the side. VOL5 is baked per product from the history.
  - The move arrives evenly over the RFQ's interval and the next 4, so after j intervals (5 - j)/5 of it is left.
- **Fair = screen x e^(-I)**, I = everyone's outstanding impact, read off the price stream (section 3g).
  - A clock move shifts nearly every independent (>= 45 of 50 change); a trade batch shifts only what it traded.
  - The first version used "more than 30 prices changed", which mistook a whale's batch for a clock tick: 7.1k of
    premium paid per 100 intervals.
- **Value of holding**: G = E_rem - rho x I, with rho = 1 - 0.5^(12.5 s / half-life), the part of the push that decays
  over the hold.
  - The lean target is a band: enter up to (|G| - 4 fee) k/2 lots, keep up to (|G| + fee) k/2.
  - So it does not buy into a push, it fades rivals' pushes when there is no signal, and our own impact never makes it
    oscillate.
- **Trading discipline**: at most one exchange trade per clock move. Without it, the bot's own impact update re-called
  `hedge()`, and it ping-ponged to the 500-message limit and got disconnected (interval 398 of a test session).
- **Inventory** from customers is held (variance only) and unwound in ~2 bp chunks past 60% of the interval limit,
  only into a screen that is not against us (unless past 85%). At the end it goes inside 90% of the session limit.
- **fast=1** sends the lean from `on_market`. The runner calls that when the new interval's market arrives, before
  `quote()`, the fills, up to 300 `on_customer_result` round trips and the portfolio. Under first come, first served
  that wins races against bots that lean from `hedge()`.
- **adapt=1** marks the lean book to the screen on every update and charges each fill's real walk and fee
  (`on_fill`). While that PnL is negative the lean shrinks, down to 20% (a probe that keeps measuring).

**Customer layer** (PnL-first; the R5 comparison is in the chat of 2026-11-12):
- smart declined; dumb +2 bp (floor -6 bp through fair); noise +6 bp (floor +2)
- priced off fair, with joint room per product and group (every open quote assumed to fill)
- the learner undercuts rivals' winning edges (30th percentile, by group), never past the floor

**The aggressive field** (`r6bots/rivals/`, calibrated on R5 section 5):
- **R5 numbers used**: heavy bidders spent 48-133% of their engine PnL, paid ~1.1e-4 of the top PnL per order and won
  19-39% of all RFQs each, with no selection.
- **Scaled to R6** (our PnL ~65k alone): ~25 bp through fair per ticket, budgets 30-250k.
- **hot**:
  - whale25 (25 bp through, 90k budget, flattens every fill)
  - whale15 (50k)
  - vol8 (35k)
  - racer (selects customers, leans 2x on informed RFQs from `hedge()`)
  - clone (our v2 bot, leaning 1.5x)
  - starter
- **extreme**: whale40 (+3 per order, 250k), whale25 (150k), vol12, two racers (3x and 2x) and a FAST clone (our
  bot, `on_market` lean, 2x), plus the starter.
- The rivals check joint quote room and skip heavy-weight group products. The first version did not, and lost
  ~160k per session to AG28/AG31 penalties.
- The rivals reproduce R5's shape: whales lose 45-115k per session while taking nearly every RFQ (whale25: 20k orders
  in 150 intervals); the racer earns when it trades first.

**Results so far** (150-interval prefixes of `live100`, hidden_live, se of the paired difference):

| test | lean on | no lean | lean's value |
|---|---|---|---|
| alone, sessions 0-3 | +22.9k | +19.3k | +3.6k (1.9k) |
| hot, we trade first (default order), 6 sessions | +9.8k | +1.2k | +8.6k (1.0) |
| hot, rivals trade first (`--me-last`), 12 sessions | -5.6k | -0.5k | -5.1k (0.7) |

- Entering only if E - I (all of the visible push) pays: -5.0k → -3.6k on sessions 4-7. The self-check: -4.0k.
- The customer layer is about break-even in the hot field: the whales take the flow at prices we refuse.
- The lean is a race. Leaning first earns, and the racer loses 10k. Leaning last loses, because the crowd pushes
  before we buy and sells before we sell.

## 6b. The race, the exchange ceiling, and v3 (2026-11-12)
- **Latency model** (`sim_r6 --latency`, same results as the default for one dealer).
  - Runners work in parallel. Each callback costs a pipe round trip (0.3 ms), `quote()` 0.03 ms per RFQ, each
    exchange message 0.5 ms; the exchange is first come, first served.
  - This models what the default order cannot: a lean sent from `on_market` lands before a lean sent from `hedge()`,
    which waits behind the fills, up to 300 `on_customer_result` round trips and the portfolio.
- **Hot field, latency mode**, 8 sessions of 150 intervals (s4-11), dev bot:

| variant | PnL | vs fast (se, wins) |
|---|---|---|
| fast lean (`on_market`) | **+9.0k** (se .6) | |
| slow lean (`hedge()`) | +1.1k | -7.9k (.7), 0/8 |
| no lean | +0.8k | -8.2k (.7), 0/8 |
| fast + self-check tol 1k | +8.2k | -0.8k (.4) |

  We top that field; the racer lost 6.9k and the clone 4.9k. A tighter self-check switches off a lean that pays, so
  tol stays at 2.5k.
- **Exchange-only ceiling** (customers off, alone, full 400 intervals, s0-2):
  - Analytical sum over informed RFQs of (E - 4 bp)^2 k P / 4: 15.3k (the bot's .8 haircut on E) to 27.8k (E as
    fitted). E per RFQ is ~21 bp on independents and ~13 bp on formula products, against a 5-interval sd of
    150-240 bp. Mean lean 4.5-6 lots.
  - Empirical: edge_k .8 16.7k, x1.5 size 18.8k, x2 12.9k; **edge_k 1.0 20.5k** (+3.8k, every session), 1.0 x 1.5
    16.0k, 1.0 x 2 8.3k. **Max from the exchange alone ~20k per session.**
  - Why R6 PnL is small next to R5's 2.7M: no push (only 55/45 odds), a 2 bp fee each way, and a book walk that makes
    the best size a few lots instead of the limit. Gaps of 2 bp are below the fee.
- **Bug found on the real demo**: `exchange.buy()` from `on_market` sends one message per product, so the bot "skipped"
  ~2,000 stale updates per 30 intervals. More than 200 actions from one call stops the bot, and a 300-RFQ interval
  can get there.
  - Fixed in v3b by returning one batched `trades_action`. The demo then shows 0 skipped, 0 late, 0 rejects, and
    `--rfq-mode max` runs clean.
  - Lesson: in R6 every exchange message is also a price update for every dealer. Always batch.

## 7. Where else is there PnL? (`r6gen/alpha_scan.py`, `results/r6/alpha_scan.txt`, 2026-11-12)
Each effect is sized in bp against the ~4 bp round trip plus walk, and checked across the two halves of the history
(the first history file; the new one differs only by 6 event jumps).

| check | result | tradeable |
|---|---|---|
| momentum / reversion, tick lags 1-10, interval lags 1-5 | every autocorrelation within +-0.01 (se .003-.008). Variance ratio of independents .996 at 5 and 10 ticks, .978 at 50, .949 at 100 ticks: a hint of slow reversion (~3 se), a few bp at best | no |
| lead-lag, all 89,700 ordered pairs, ticks and intervals | 1 pair beyond 4 se (chance ~5). The top-20 first-half pairs reverse sign in the second half (-.03 ticks, +.05 intervals) | no |
| formula products lagging their legs | slope 0.000 | no |
| formula gaps | sd 2.2 bp, reversion .069 per tick, 99th percentile 5.6 bp, below 4 bp + walk | no |
| volatility clustering | squared-return autocorrelation ~0 | no |
| jumps | first history file: 8 ticks with z > 4 against 9.4 Gaussian, none at boundaries, i.e. no events. The new file adds 6 events (3j) | - |
| noise customers / all-customer net side | +1.1 bp (se 1.2) / +0.4 bp | no |
| RFQ count vs volatility | corr +.07 | no |
| several informed RFQs on a product in one interval | net 1: +15.5 bp, 2: +37.5, 3: +65.2 (n 99). They add (and more) | already summed |
| informed by qty | smart 16.5 / 17.5 / 16.1; dumb -22.0 / -13.4 / -13.4 (q2 / q4 / q10) | counted, not qty-weighted |
| **pooling: an informed RFQ on a formula product predicts its resolved legs** | each leg **+9.3 bp** (se .9, n 78k); legs >= 30% of the product's value **+19.6 bp** (n 22k) | **yes** |

**Pooling** (`pool` in the dev bot): a formula RFQ's expected move e_p also goes to each leg b as
beta x e_p, beta = s_b sigma_b^2 / sigma_p^2 (s_b = w_b P_b / P_p, independent legs). That model gives 8.2 bp per leg and
16.4 bp on big legs (history 9.3 / 19.6). 83% of informed RFQs are on formula products, so the independents (liquid, k
2.5-21k) get several times more signal than their own RFQs give.

## 8. Bot v4 = the submission candidate (`submit/r6/1960_round6.py` = `r6bots/archive/r6_bot_v4.py`, 2026-11-12)
Defaults: edge_k 1.0, pool 1.0, fast 1, limit 1, adapt 1 (tol 2.5k, min .2), buy 0 (off), lean_mult 1, rho_in 1.
- **Pooling** (section 7):
  - Exchange-only alone, 400 intervals (s0-2): pool 0 20.5k, **pool 1 37.5k**, pool .5 30.9k, 1.5 39.1k, 2 38.0k;
    1.5x lean with pooling 38.9k. Flat past 1, so pool stays at the model's 1.0.
  - Hot field, latency mode, 150 intervals (s4-9): pool 1 +14.5k vs pool 0 +11.5k, **+3.0k (se 1.3), 4/6**. Smaller
    than alone because the whales' and racers' impact crowds the independents.
- **edge_k 1.0** (customers as fitted; the organisers say customer behaviour stays the same, 3h):
  - exchange-only alone +3.8k per session, better in every session
  - hot field, full 400 intervals (v3b, s20-22): k1 31.5 / 34.3 / 18.6k vs k .8 23.1 / 26.8 / 17.9k, **+5.6k per session**
- **Limit prices on lean entries**:
  - extreme field (a tie-winning fast twin, `--me-last`), s4-7: +2.6k vs -2.6k, **+5.2k (se .5), 4/4**
  - hot field s4-7: identical in 3, -2.8k in one (mean -0.7k); kept
  - Alone they never bind (identical to the cent), once the slack has the walk's +1 lot and one tick of price rounding.
- **Room for pending fills**:
  - Pooling made the `on_market` lean bigger. The runner delivers the match's customer fills AFTER the market, so the
    lean was sized on a stale position and caused max-risk breaches (1-2 a session) and higher penalties.
  - `on_market` now assumes every quote of the interval just matched filled.
  - On the two sessions that breached: 0 breaches, penalties 70 / 86 (was 234 / 273), PnL +16.6k / +14.4k (was
    +14.0k / +15.3k).
- **Extreme field before the limit fix** (v3, s4-9, 150 intervals): lean -2.6k, no lean +1.0k, order buying (buy=1)
  -4.0k for +230 orders. The fast clone, our own v2 with a 2x lean winning every tie, made +20.2k. Whoever is first can
  lean bigger and win.
- **Checks on v4**:
  - pre-flight passed (incl. 300 RFQs)
  - real demo alone, 30 intervals: +4.6k / +3.3k (v3 +3.3 / +2.3k), 0 rejects, 0 late, 0 skipped
  - `--rfq-mode max` clean
  - numpy 2.3.5 + websockets 16.0 (the organisers' versions, venv in the scratchpad): real demo and sim clean, with
    DeprecationWarnings raised as errors
  - Python 3.11 syntax (stricter), and the organisers' new 3.12 pre-flight
- **Running** (results go to section 8b): full 400 intervals, latency mode, on the event-blind `live100` with 8 events
  per session, s30-32
  - hot: v4 vs no pooling (`results/r6/hot400_v4.*`)
  - extreme `--me-last`: v4 vs no lean (`results/r6/ext400_v4.*`)
  - The first launch (s30-33) died with the session before reporting.

**Insights so far**:
1. R6 rewards **information x speed x size discipline**, not limits. The only edge is the informed customers (~13-21 bp
   per RFQ against a 150-240 bp 5-interval sd); fees and the walk make a few lots per signal optimal.
2. **The exchange is a race.** First come, first served plus shared impact means the lean pays only when we trade before
   other leaners. Trading from `on_market` (before the fills, results and portfolio) and a limit price (never pay a push)
   are the two things that made it robust.
3. **Pooling through formula legs** nearly doubles what the same information is worth, because the liquid independents
   absorb size at much lower cost.
4. **Read everyone's impact off the price stream**: fair = screen x e^(-I) drives quoting (customers judge fair), entry
   decisions (don't buy a push) and fading rivals' pushes. Detect clock ticks by the independents (>= 45 of 50 move): a
   whale's batch looks like a tick to a "> 30 prices changed" rule.
5. **Every exchange message is a price update for everyone**: batch trades, at most one trade per clock move, never
   `exchange.buy()` per product (a message each, and > 200 actions in one call stops the bot).
6. The customer layer is about break-even against whales and earns ~45k alone. It is PnL-first by design. Scoring is
   squared (3i), so order buying stays off: a token layer at a top PnL rank won R5 under squared (section 5).
7. Customers do not foresee events (3j). Events add variance only, and ranks use mean PnL, so the bot does not
   de-risk around them.

## 4. Open (updated 2026-11-12, evening)
- Full-length confirmation of v4 on the event-blind set (8b), then the final gate on the submission file.
- Live speed: one session runs on 6 cores shared by every bot, so our callbacks will be slower than locally. `quote()`
  with 300 RFQs measured up to 80 ms in the 7-bot sim. Consider lighter `on_customer_result` work if live is slow.
- "Percentage PnL" for teams that submit all 4 rounds: still undefined.
- Hidden: customer limit bps, impact caps, damping, live event rules, live accuracies (history .44-.56; R5 live was
  1.16x the history).
- Resolved on 2026-11-12:
  - scoring is squared (3i)
  - the newer kit arrived (3j, 3k)
  - customers do not foresee events (3j)

## 5. The real Round 5 logs: what the teams above us did (`r5_results/`, 2026-11-11)
Data: 1000 sessions x 23 teams, 100 intervals, 150 RFQs per interval, every RFQ filled (21 of 23 teams quote each).
- Scripts:
  - `r5gen/r5live_reduce.py`: all 1000 sessions to `results/r5/live/reduce.jsonl`
  - `r5gen/r5live_teams.py`: tables in `results/r5/live/teams.txt`
  - `r5gen/r5live_push.py`: push grade in `results/r5/live/push.txt`
- Every trade is marked at settlement: PnL = edge (customer price vs the screen at the match) + hold (the rest) - fees -
  penalties. engine = hold - fees - penalties is what the book made, with the customer edge left out. Money is per session.

**Final table** (R5 points rank; scale was PnL 1000 + orders 500 + notional 500):

| # | team | pts | PnL | engine | d engine vs 5709 | customer edge | orders | edge / order | exch qty at tick 0 / 1 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2152 | 1102 | 2,669k | 2,675k | -2.9k (se .9) | -6.4k | 30 | -213 | .78 / .06 |
| 2 | 9786 | 1077 | 2,405k | 2,633k | -45.6k (2.4) | -227.5k | 372 | -611 | **.51 / .34** |
| 3 | **1960 (us)** | 1075 | 2,376k | **2,680k** | **+1.8k (1.3)** | **-304.3k** | 379 | **-804** | .80 / .03 |
| 4 | 7114 | 1021 | 2,648k | 2,652k | -26.1k (2.0) | -4.5k | 2 | -2,948 | .81 / .03 |
| 5 | 5709 | 1010 | 2,678k | 2,678k | 0 | 0 | 0 | | .81 / .04 |
| 6 | 5624 | 1006 | 2,574k | 2,680k | +2.2k (.7) | -106.4k | 53 | -2,004 | .81 / .04 |
| 7 | 8511 | 981 | 1,170k | 2,657k | -21.6k (1.4) | -1,486k | 2,785 | -534 | .80 / .05 |
| 8 | 9309 | 961 | 1,348k | 2,607k | -71.2k | -1,259k | 1,327 | -948 | .62 / .06 |
| 9 | 7669 | 859 | 2,626k | 2,627k | -51.8k (2.5) | -0.3k | 1 | -175 | **.51 / .35** |
| 10 | 4389 | 846 | 946k | 2,619k | -59.6k | -1,673k | 1,501 | -1,114 | .27 / .54 |
| 23 | 8914 | 2 | -745k | 2,233k | -445k | -2,979k | 5,809 | -513 | .63 / .10 |

1. **Our engine was level with the best in the round** (2,680k: +1.8k vs 5709, se 1.3; 5624 +2.2k). Our whole PnL gap to #1
   (-302k) was the customer subsidy. Every top engine sat at .99 of the interval limit all session (bases and derived).
   Engines converged: eleven teams within 3% of each other.
2. **Speed is the likely cause of the rest of the engine ranking.**
   - 9786 and 7669 placed half their exchange quantity one tick late (tick 1, not tick 0, when pushes start). Each lost
     ~50k per session. That is consistent with findings 9 (~92k for a full tick), but it is a correlation, not a test.
     9309 and 4389, also late-heavy, lost 60-70k.
   - They are also the two slow teams in `timeouts.csv`: 9786 1,641 slow calls, 7669 1,320. 7669 was stopped in 2
     sessions, one of which settled at 0.
3. **2152 won the round with the top engine and a token order layer.**
   - It bought 30 orders per session at ~-213 each (6.4k, 0.24% of PnL), the cheapest price per order in the field.
   - Small tickets (7.3k notional), spread over all customer groups with no selection, mostly in the first and last
     deciles.
   - It finished PnL #2 (915 points) plus 103 orders points and 84 notional points.
   - 7114 did the same with 1.5 huge-notional orders per session (~380k notional each, -2.9k per order) for 103
     notional points. 5709 bought nothing: PnL #1, 1,010.
Prices by ticket size (`r5gen/r5live_tickets.py`, `results/r5/live/tickets.txt`, 100 sessions). Orders are priced
per ORDER for small and mid tickets: a <500-notional order cost ~300 (about 100x its notional). Large tickets are priced
in bp: 50k+ at ~174 bp. Means over all orders therefore mostly reflect the ticket mix.

| bucket (fill notional) | field orders per session | field edge per order | bp | ours: n, per order | 9786: n, per order |
|---|---|---|---|---|---|
| <500 | 2,405 | -300 | -10,591 | 99, -347 | 95, -261 |
| 500-5k | 7,008 | -438 | -2,145 | 185, -378 | 218, -365 |
| 5k-50k | 4,238 | -748 | -458 | 53, -622 | 52, -483 |
| 50k+ | 1,349 | -3,404 | -174 | 41, -3,916 | 23, -4,278 |

4. **9786 and we scored the same (1,077 vs 1,075) by trading notional against PnL.**
   - Same order count. We bought 41 50k+ tickets per session against 23, which gave us notional 10.4M (rank 7) against
     7.5M (rank 8).
   - That cost ~70k of PnL, so our PnL was rank 7 against rank 6.
5. **JSv14's intervals 31-60 were its notional purchase, at about the market rate.** Correction: not mistimed.
   - It bought nothing in intervals 1-30. In 31-60 it bought 96 large tickets per session (70-570k notional each) at
     -95 to -231 bp. That came to 9.66M of our 10.26M notional for 193k.
   - From interval 61 on it bought small tickets (1.4-5k) at -337 to -457 per order.
   - Rescoring with each part's real notional, every team kept as it was:
     - dropping the burst gives 1,010 points (round rank 5)
     - the burst alone gives 1,052
     - dropping only the 50k+ tickets gives 970
     - the actual mix, 1,075, was the best of these
6. **Field aggression was 2-5x the fitted fields, not more.**
   - Small orders (<500) cost ~300 live; 8511 paid 271, us 347, 9786 261. The fitted fields priced them at 87 (hot),
     67 (mid) and 163 (22-bot crowd), which is 1.8-4.5x too cheap.
   - Price setters: 8914 (5,809 orders per session at -513, PnL -745k, ineligible) and 8511 (2,785 at -534). Six
     teams spent over 1M per session.
   - The pooled price per order (23k notional per order in every decile, so ticket mix is constant) was cheapest in
     intervals 1-10 (-567, -243 bp). It plateaued at -810 to -838 in 41-90 and eased to -762 in 91-100.
   - Heavy bidders fade late (8511: 536 orders in decile 1, 51 in decile 10; 8914 847 → 123), but the late discount is
     small.
7. **Heavy buyers still scored close to the top.**
   - 8511 (orders #1, notional #3) 981, 9309 961, 4389 846, against the winner's 1,102.
   - So a volume strategy with PnL > 0 is competitive on points.
8. **Selection did nothing for money.**
   - 20-tick markouts per order were tiny next to the subsidies: ours +9 smart, +26 dumb, +15 noise, against -765 to
     -1,048 edge per order.
   - We actually filled more smart (87 per session) than dumb (61) customers. So did 9786 (108 vs 66).
   - In R5, orders were a pure points purchase, as the R4 logs said.
9. **The push model was right.**
   - Live fit, same estimator as on the history (`push.txt`, 196 sessions): 1.50 bp over 20 ticks, all six roles exact
     (t ~139), the six noise customers |t| <= 2.
   - Live / history = 1.16, inside the ±20% working range. R3 was .82-.91 and R4 1.04-1.16.
   - The top PnL with no subsidy was 2.68M, where we had expected 2.43-2.47M on generated sessions.
10. **Points what-ifs for us**, recomputing every team's points with the PDF formula; it reproduces the official totals
    to 0.1. The rows replace only our team's numbers; buckets and deciles use their real notional (100-session sample).

| our choice | spend | orders | notional | PnL | points | round rank |
|---|---|---|---|---|---|---|
| actual | 299k | 378 | 10.26M | 2,381k | 1,075 | 3 |
| zero spend | 0 | 0 | 0 | 2,680k | 1,033 | 3 |
| 2152-like (30 small orders) | 6.4k | 30 | 0.22M | 2,674k | **1,102** | 1 |
| only the 31-60 large-ticket burst | 193k | 96 | 9.66M | 2,487k | 1,052 | 2 |
| without the burst | 106k | 282 | 0.60M | 2,574k | 1,010 | 5 |
| without 50k+ tickets | 137k | 337 | 1.14M | 2,543k | 970 | 7 |

   - Every option lands within 1,000-1,100. Rank crossings decide, so small changes matter.
   - The weakest choices spend enough to lose PnL ranks without reaching a notional or order rank that pays.
   - PnL points use N = 23 (all teams); orders and notional use N = 22 (eligible teams).
   - Near the top, one PnL rank was worth 70-85 points. A 6.4k token layer that keeps PnL rank 2 beat everything we did.

**Takeaways for Round 6** (P = 2,500 against R5's 1,000, so every points number above x 2.5):
- **Build the engine first and fast.** R5 engines converged on full limits. The engine differences left were
  consistent with speed (teams trading a tick late lost ~50k). In R6, impact and walk-the-book reward trading early
  and small. Keep every callback well under 0.25 s with 300 RFQs: 7669 lost whole sessions to timeouts.
- **Customer spend is a points decision, priced against PnL rank.**
  - Shapes that scored: a token layer at a top PnL rank (2152 1,102, 7114 1,021, 5709 1,010 with zero), a priced
    notional purchase (ours and 9786's, ~1,076), and order leadership with PnL > 0 (8511 981).
  - In R6 customers carry information (accuracy .44-.56, fills earn or lose ~12 bp, section 3), so R5's "selection is
    worthless" does not carry over. The R6 customer layer can earn money on dumb flow, unlike R5's.
- **Expect an aggressive field again, and measure it in the right unit.**
  - In R5, small orders cost ~300 each, large tickets ~174 bp, and every RFQ was filled. A team with negative PnL set
    the price.
  - Price orders per order and notional in bp. Never compare means over all orders: they mostly reflect the ticket mix.
  - Our fitted fields were 2-5x too cheap. Measure the price live with the learner: `customer_results` still carry the
    winner and price.
- **History-fitted customer roles transfer.** R3, R4 and R5 all kept their roles live, at .8-1.2x the strength. For R6
  the organisers say customer behaviour stays the same (3h), so the fitted values are the default. .8x and 1.2x
  (`gen_r6.py --scale`) are robustness checks.
