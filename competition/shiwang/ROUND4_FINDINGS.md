# Round 4 findings

Organiser files: `r4/` (from `r4.zip`, 2026-10-31): `r4_data.csv`, `r4_rfqs.csv`, `r4_settlement_rules.csv`,
`r4_exchange.py`, `r4_demo.py`, `r4_participant.py`. The demo imports `kit.replay_exchange` (present in `IMC-r2/IMC/kit`).
Analysis scripts so far are ad hoc (`r4gen/r4lib.py`: load data, parse rules, resolve formulas to base weights, load RFQs).

## 1. Setup (from the organiser files)
- 200 products P001-P200. P001-P030 are `LAST_PRICE` base products; P031-P200 settle at a linear formula of other
  products (+ constant, 30 of them + a hidden `rand(lo, hi)` uniform drawn once per session).
- Dependency depth up to 12 (counts by depth 0..12: 30,49,32,19,22,19,10,5,5,3,3,2,1). Formulas reference derived
  products, not only base ones.
- Biggest rand term: P132 `rand(-776, 777)` (sd 448 per unit, unhedgeable; penalty 155/unit). Others are small (width 10-86).
- Specs (`PRODUCT_SPECS` in `r4_exchange.py`): tick .01, lot 1, all tradable on the exchange. End limits 5/10/15/20/25/50
  (86 products at 5), interval limit = 2x end. Limits fall with price: end 50 = cheap base (53-198), end 5 = 397-19887.
  Fee .01-.05 rising with price (.05 for 88 products, price 397+). Breach penalty = 1% of price per unit (pen/price .0099-.0101).
- History: 3001 price rows (0.5 s, 300 intervals x 10 ticks), 15000 RFQs = exactly 50 per interval.
- Starter bot (`r4_participant.py`) GIVES customer types: smart AU3P, WX2F, ZE1K; dumb CJ4N, DQ2W, RT3B; the other 6
  normal. "The move happens whether or not anyone fills the RFQ" (as R3's push). To verify and size from the data.

### 1a. LIVE R4 FORMAT (organisers, 2026-11-01)
- 50 RFQs per interval, **100 intervals per session** (read as per session; "per round" in the message), 100 sessions.
  That is 10x the 10 intervals assumed so far: every "per 10 intervals" number below scales about 10x per session.
- Generated set `data/r4gen/live100_hist` (100 sessions x 100 intervals, push hist, check_r4 PASS).
- `r4_gap.py` on it (vs the example dealers; 100 sessions): +119,832 per session (se 404), 5,000/5,000 orders,
  notional 45.6M, fees 15.1k, no penalties.
  - room costs 1,867 (se 61) in kit mode. In respect mode it is worth 3,110 -> 4,995 orders and 24.3M -> 45.2M notional
    for -2,627: still cheap insurance.
  - The subsidy costs ~0.39 per order = ~1,950 per session (1.6% of PnL).
- Max call 95 ms (271 ms in one variant at 10 parallel jobs: CPU contention, not the 1 s limit, but keep an eye on it).
- **Exchange only (no customer orders: edge_a 100, room off), same 100 sessions:** +124,283 (se 375) vs +119,832 for
  the full bot. Winning all 5,000 RFQs costs 4,450 (se 137) per session, ~0.89 per order: subsidy ~1,950 + room
  ~1,870 + unwinding the fills ~600. The customer side is a pure points purchase (orders/notional ranks), not a profit
  source. 59 rejected items over 100 sessions in this variant, not yet looked at (base 0).
- Golden gate at 100 intervals: live100_hist s0, real demo at live pace (507 s), identical to the sim, 0 late messages.
- Consequences:
  - Over 100 intervals the end of a session is a small part of it. The closing logic (end limits, rand neutrality)
    still keys on `market["closing"]`, not on the length.
  - History windows of 100 intervals: only 3 disjoint ones (r4_data has 300 intervals). Use the generated sets for
    tuning.
  - P025 momentum, if it exists live, would be worth ~1,500 per session.

## 2. Prices
- Base: 30 independent random walks, per-tick log-ret sd 20-47 bp, |cross-corr| < .07, lag-1 autocorr ~0,
  boundary tick no different from in-interval ticks.
- Derived: exchange price = formula on the REFERENCED products' exchange prices (rand at its midpoint) + gap.
  (Gap sd vs refs <= vs fully resolved base formula in 169/170.) Gap mean ~0 for all, also for rand products.
- Gap is RELATIVE: sd = 5.0e-4 x price (5-95%: 4.6e-4 .. 5.7e-4), stationary, AR(1) phi .915-.945 per tick
  (median .931, half-life ~10 ticks = 1 interval), Gaussian innovations (kurtosis 3.03). Same mechanism as R2/R3.
- => package "p minus its formula legs" is riskless at settlement except the rand term, and earns its entry gap.

### 2b. Lead-lag and clustering (`r4gen/leadlag.py`, 2026-11-01, history, in-sample)
Bonferroni threshold over each family, plus the family's sum of z^2 vs its count.
- **base -> base lead-lag** (lags 1-5 ticks; 900 tests each): sum z^2 = 900-924, chi2 p .29-.49. Only hits: P025 -> P025
  (lags 2 and 4). Interval returns at lag 1 interval: again only P025 -> P025 (z 4.7). No cross-product lead-lag.
- **derived price vs its formula:** r_p(t) on formula-implied returns f(t), f(t-1), f(t-2): beta 1.000 [.974, 1.012],
  +0.000 [-.013, .017], -0.000. Derived prices follow their legs in the same tick, no lag. The gap is pure AR(1) noise.
- **gaps -> base returns** (does a gap close through its legs?): direct legs, 290 tests, sum z^2 289. Over all
  170 x 30 the excess (5,423 vs 5,100) is an artefact. A circular-shift null that keeps the autocorrelation gives
  5,367 +- 108 (p .31), and P025's autocorrelation alone supplies most of it. Gaps close only through the derived price
  itself (corr(own gap, own next return) -.03 per tick).
- **gap shocks:** cross lead-lag (28,900 tests) sum z^2 29,124 (p .18). Shock vs base return (same tick, either lag):
  nothing. Contemporaneous: 14,365 pairs, max |corr| .078, 0 beyond Bonferroni. PCA: 0 eigenvalues above the
  Marchenko-Pastur noise edge (top 1.53 vs edge 1.53). Shock correlation is unrelated to shared legs (corr with the
  cosine of resolved base weights -.009). Hierarchical clustering at 1 - |corr|: 121-170 clusters of size <= 2. NO
  hidden common factors, every gap independent.
- **base returns:** max |corr| .064. PCA: 1 eigenvalue at the noise edge (1.211 vs 1.210). Clustering: 29 groups of 30.
  Independent walks, as the generator assumes.
- **THE ONE REAL RELATION: P025 trends (momentum).**
  - Tick ACF +.06 to +.08 at lags 1-8 (se .018). Variance ratio 1.5 / 3.4 / 5.3 / 10.5 at 10 / 50 / 100 / 300 ticks;
    the other base products have a median VR(100) of 0.96 (next highest P027 1.71).
  - Interval ACF +.27 / +.37 / +.24 at lags 1-3. The past 3-interval return predicts the next interval: corr +.40.
  - Weaker in the second half of the history (interval ACF1 .385 vs .097).
  - Not explained by customer flow on P025 exposure (4,701 RFQs touch it). Smart flow over 20 intervals -> next
    interval +.10, dumb -.14, normal -.09 (se .058).
  - Price 64.5 -> 45.3 (min) -> 53.7, swings of +-20-30% over 30 intervals.
  - Momentum rule at the full interval limit (100 units, EWMA half-life 5-20 ticks, fee .01): +130 to +160 per 10
    intervals (se ~46, t 3.3-3.5). The same rule on the other 29 base products: median t -0.5, max +1.8 (+2.4 at
    half-life 50). So it is P025-specific; t 3.5 as the best of 30 is still p ~ .01.
  - Worth ~1% of the gap engine, and it competes for capacity: P025 is a leg of many packages, so in the LP it would
    be a target base exposure instead of 0. Unknown whether the live path has it; the generator (independent walks)
    has none.
  - => an optional knob (target P025 exposure = k x momentum), test after the R3 logs. Low priority.

## 3. Gap-package economics (offline, `r4_data.csv`, in-sample)
- Package fee = fee_p + sum |w_q| fee_q. Gap sd / package fee: min 1.5, median 4.0, max 53 (157/170 above 2).
  Expensive products dominate: P182 E|gap| - fee = 7.4 per unit, P193 7.2, P132 6.2 (but rand sd 448), P191 5.2.
- Band backtest per package (enter at |g| > k x fee, exit at sign flip, cut to end limit in last 3 ticks,
  29 non-overlapping 100-tick = 10-interval windows):
  - legs unlimited, package at its own interval limit: ~7,600-8,300 per session (k 1.5-4 x fee; higher k slightly better).
  - package capped by every leg's limit / |weight|, each package alone: ~6,600 +- 440 per session.
  - Shared legs will cut this (P021 is a leg of 15 packages, P017/P009 13, P006/P010/P003/P023 12): needs a joint
    allocation (LP over packages subject to all product limits). Still the order of thousands per session,
    vs R3 bots' ~+400. Top packages: P182 515, P193 423, P191 371, P132 367 (rand risk!), P140 316.
  - Engine: exchange trades are market orders at the LATEST price (`rfq/engine.py` `check_price_version`, lag <= 2
    versions accepted), fee only, no spread or size impact. So a slow bot executes at the next tick's gap.

### 3b. Joint gap engine (`r4gen/gap_lp.py`, offline, in-sample, per 10 intervals = 100 ticks, 29 windows)
- Accounting identity: let F_p = formula resolved to BASE prices (rand at midpoint), D_p = price_p - F_p (resolved gap;
  sd 6.0e-4 x price, phi .931, like the own gap). Buying dx of p changes fair value by -dx D_p - fee|dx|; a book with zero
  net base exposure (sum_p x_p W_pb = 0, base products included) has constant fair value sum x_p C_p. So ALL edge is
  taken at trade time; no need to pair a product with its own formula legs: any mix of products, hedged on net.
  Checked: explicit cash PnL (settle at the formula on last base prices) = fair-value PnL exactly.
- Base capacity is the binding constraint: holding every derived product at its interval limit needs a median 462
  (max 3241) units of net exposure per base product vs the base limit 100. Netting across products is the game.
  Base units per unit derived: median 5.2, max 138. Hedging one unit's exposure with base costs ~1.2x its own fee.
- Per-tick LP (max -D.dx - (fee + hurdle) |dx|, all 200 limits, end limits in the last 3 ticks, net base exposure 0):
  hurdle 0 / 2 / 4 x fee: 11,860 / 12,680 / 12,870 per 10 intervals (sd ~1,120, worst window ~10,800). That is ~2x
  the per-package figure in section 3 (6,600, which also ignored shared legs).
  Trades per tick: mean 42-52, max 195-200 (the first tick builds the book); fine, since a hedge() list is one action.
  Integer positions (round derived, base = -round(exposure)): -20 PnL, residual exposure <= 14 units.
- Rand terms: at the end limit the book carries rand settlement sd ~2,200 per session (mostly P132). Flattening every
  rand product in the closing window costs ~200 (12,680 -> 12,470) and removes it; only width > 15: -150, worst sd 210.
  A 10-tick closing window instead of 3 costs another ~550.
- One-tick execution lag (trade decided on tick t, executed at t+1's gap): -1,100 (12,660 -> 11,540 at hurdle 4).
- numpy-only solver (`r4gen/gap_dual.py`, bot-ready): Mehrotra primal-dual interior point on the bounded LP (u/v split
  per product, 30 exposure equalities with costly slacks so it is always feasible; each Newton step is a 30x30 solve).
  Matches HiGHS: 12,646 vs 12,655 (hurdle 4, rand flattened), max 10 ms per solve, max residual exposure 21 units
  after integer rounding. Its equality duals = shadow prices of base exposure (capacity-adjusted fair value for RFQs).
  A dual-Newton on a smoothed problem FAILED (bang-bang optimum, near-singular Hessian, exposure 3,140): don't retry.
- Allowing net base exposure |e_b| <= tol (HiGHS, hurdle 4, rand kept): tol 0 12,870; tol 25 13,230 (+360);
  tol 100 13,860 (+1,000). Rough risk (not simulated): ~3.75 per unit per base per session, so +-100 on all 30 could
  add ~2,000 sd. Tune in the sim; default tol 0.
- A naive greedy (each product alone vs fee + base hedge fee, then clip base) is WRONG: base caps bind every tick and
  clipping left 700-1,000 units unhedged (cash PnL 1,000-2,800 below fair value). The bot needs a real joint solve.

## 4. RFQs
- 50 per interval, 12 customers ~1250 RFQs each, sides 50/50, qty uniform on {2, 4, 10}, products ~uniform over all 200
  (14.5% on base = 30/200). No customer differs in product mix, side or size. A qty-10 RFQ on an end-limit-5 product
  fills the whole interval limit.

### 4a. Informedness in the history (signed move of the RFQ product after the RFQ; interval-start prices)
- Per customer, own product, signed relative return: only CJ4N is clearly informed (dumb): -15 bp at h=10,
  -27.5 bp at h=20 (t -2.9), -37 at h=40. Every other customer is within noise at every horizon (SE ~9 bp at h=20).
- Pooled by the starter's labels (n ~3700 each):
  - smart: +4.9 bp at h=3 (t 2.6), +4.4 at h=5, then fades: +1.9 at h=20, -2.5 at h=30.
  - dumb: -4.9 bp at h=5 (t -2.0), -9.6 at h=20 (t -1.8); without CJ4N, DQ2W+RT3B give -0.8 at h=20 (t -0.1).
  - normal: nothing (|t| < 1.5).
  So the label signs hold, but the effect is tiny: an R3-size push (0.85 bp x qty 5.3 x 20 intervals = ~90 bp at
  h=20) is ruled out for every customer. Smart = ~5 bp over 3 intervals, gone by 20.
- Not visible elsewhere either (all checked jointly over 12 customers, demeaned, distributed lags 0-40):
  flow mapped onto base products via resolved formula weights (in units or value share) finds nothing but CJ4N;
  the RFQ product's GAP does not respond (all signed gap means within +-0.5 bp, SE 0.17 bp; SF7C +0.54 already at
  tick 0, so not caused by the RFQ). No clear per-unit scaling (per-RFQ t-stats >= per-unit ones).
- Label check per customer (signed own-product move, bp, t in brackets), ranked at h=3: AU3P +5.9 (1.7), GY8M +5.4
  (1.5, labelled normal), WX2F +5.0 (1.5), ZE1K +3.9 (1.2), SF7C 2.8, PL9D 1.9, RT3B 1.8, NB5T 1.3, KM7Q 1.1, DQ2W 0.0,
  HV6S -0.8, CJ4N -7.3 (-2.2). Permutation test over all 12C3 x 9C3 labelings of the smart-minus-dumb mean:
  p = .003 at h=3, .019 at h=5, .044 at h=10. So the labels beat random labels, but only via: the 3 smart are near the
  top (none individually significant), and CJ4N is the one strong dumb customer (-27.5 bp at h=20, t -2.9).
  DQ2W and RT3B look like normal customers in this history; GY8M (normal) looks as smart as the smart three.
  Verdict: trust the label directions (organiser-stated, data agree), size them from the data:
  smart ~ +5 bp over 3 intervals then gone; CJ4N ~ -1.4 bp per interval, sustained over 20+; DQ2W/RT3B ~ 0.
- Caveat: the live generator may be stronger than the history (in R3 the history matched our push model). Re-test on the
  live/demo sessions when we have them. The demo replays THIS history, so it will show the same weak effect.

### 4b. Customer fills carry the gap
- Customer limit (kit `rfq/engine.py` `matches`): ABSOLUTE offset U(0.05, 0.25) around the product's EXCHANGE price
  at matching. On derived products the gap (sd 5e-4 x price = 5-9 on the 10k-20k products) dwarfs that offset, so a
  quote near the exchange price is worth gap + offset against settlement (formula) value, and p's exchange fee is saved.
- => fair value for derived RFQs = formula on the legs (starter's `settlement_weight=1`), not the exchange price; win
  RFQs whose side is favourable to the gap (customer BUY when p is rich), skip / quote wide on the other side.
- Customers do NOT select on the gap (signed gap at tick 0 ~0). Over the history, at the matching tick:
  sum qty x max(gap in our favour, 0) = ~900 per 10 intervals (sum qty x |gap| = 1,760); 44% of RFQs favourable
  (base products have no gap); top 10% of RFQs carry 84% of the value (expensive products, qty 10). Before limits and
  competition; rivals quoting the formula fair will compete exactly for these.

- **SUPERSEDED for a bot that runs the joint gap engine (4d).** The ~900 is a standalone value; on top of the engine
  the gap of a fill is worth ~0.

### 4d. Customer fills ON TOP of the gap engine are worth ~0 (`r4gen/fill_value.py`, 2026-11-01, in-sample, 29 windows)
- Test: every history RFQ is filled at the exchange price (edge 0) at its match tick, after that tick's LP trade, and the
  LP (gap_dual.session, hurdle 4) carries on from the new book. Baseline without fills: 12,646 per 10 intervals.
  - all fills: incremental -95 (se 34); standalone gap value of the same fills +100;
  - gap-favourable only: +55 (se 35) vs standalone +1,349;
  - gap-unfavourable only: -134 (se 25) vs standalone -1,249.
- Why: base capacity binds, and the engine already trades every product's gap through the exchange. A customer fill at
  about the exchange price is the same trade, and the LP reverses or absorbs it at the next tick for about a fee.
  Per fill (~225 per side): favourable about +0.25, unfavourable about -0.6. That is the reduced cost of the LP
  (d_p - W_p.lambda, within +-fee x (1 + hurdle) for products inside their limits) plus the fee to unwind.
- => Quote EVERY RFQ off the exchange price (the price the customer's limit is checked against), with a small shift
  from the LP shadow prices. There is no gap-favourable "jackpot", and the gap-unfavourable expensive qty-10 RFQs
  (the notional) are cheap to win. Orders and notional cost only the subsidy we choose, about qty x edge vs exchange.
  Retracts 4b's "skip / quote wide on the other side" and section 5's "quote derived RFQs off the formula fair".
- Tracking (asked by the user): `sim_r4.py` now records every win (price, reference_price = the exchange price at
  match, edge = our signed price minus reference per unit). It prints the share of RFQs quoted, the win edge by qty and
  price level, and a fit edge/unit = a + b/qty, to hold against rivals' winning edges in the R3/R4 logs. The jsonl
  rows carry `wins`, `quoted` and `rfqs`.

### 4c. Session shape and runner limits (kit `environment.json`, `PARTICIPANTS.md`)
- Kit default 12 intervals (`run_demo.py --intervals 12`), 10 ticks each, 2 s final window. Live R4 length unknown
  (R3 live was 10). Per-session numbers in section 3 are PER 10 INTERVALS.
- `maximum_actions_per_callback` 200, `maximum_actions_per_dealer_per_second` 500, 1 s per callback.
  CORRECTED after reading `rfq/runner.py` (and confirmed in the demo, section 6): `hedge()`'s whole trade list becomes
  ONE `trades` action (split into messages of 500 items), `quote()`'s dict one `quotes` action, so the 200 cap only
  binds on lists returned from `on_*` callbacks / helper calls. The 500/s cap is on websocket messages (exchange side).
  So a full 200-product rebalance per tick is fine; the action limits do not constrain the gap engine.

## 5. What this means for a bot (first take)
- Round 4's money is in the GAPS: exchange gap packages (upper bound ~6,600 per 10 intervals, each package alone at
  leg-capped size, before shared legs and action limits) plus gap-favourable customer fills (~900 per 10 intervals
  available). Customer information is worth a few bp.
  Priority 1: a joint package/limit allocator over 170 packages (LP or greedy by |gap| / fee, shared leg limits,
  end-limit cut in the closing window), within 1 s with 200 products. DONE offline: section 3b (joint LP ~12,700,
  numpy interior point in <= 10 ms).
- Quote derived RFQs off the formula fair; a customer fill is a package leg (hedge with the formula legs, hold to
  settlement or until the gap closes) rather than something to flatten on the exchange.
- Customers: the smart drift is ~1 bp after 1 interval; a small extra edge vs smart / CJ4N is enough. A follower is not
  worth it on this evidence.
- RFQ sizing: qty 10 on end-limit-5 products: quote against the interval limit and whatever the package book holds.
- Rand products: the package p - formula legs carries the rand noise into settlement (P031 rand sd 2.9 vs gap sd .155,
  P032 17 vs .33, P132 448 vs 7.9): flatten such packages before settlement, don't just cut to the end limit
  (the section-3 backtest kept them, so it understates variance; mean unaffected). Holding a rand product as a leg
  of a downstream package (P034 = 2 x P031) is riskless, since the rand cancels.
- Scoring still needs customer orders/notional rank among eligible teams (R2: every RFQ went to subsidisers).

## 6. Testing environment (2026-10-31; full detail in `r4bots/README.md`)
- `r4bots/sim_r4.py` (in-process sim on the kit's real Engine), `run_r4.py` (parallel real demo), `golden_r4.py` (gate),
  `probe_r4.py` (probe bot), `r4kit.py` (rand glue); `r4gen/gen_r4.py` + `check_r4.py` (synthetic sets `data/r4gen/live_none`,
  `live_hist`, `live_r3`, `live12_none`; all PASS). Organiser files copied to `IMC-r2/IMC/r4/`.
- **The kit cannot parse `rand(lo, hi)`**: `r4_demo.py` (also `--check-only`) fails on the shipped rules file. We settle each session
  with the rand terms replaced by one uniform draw per session (`truth.json`/`draws.json`), in the sim and, via `--rules` with a
  derived file, in the real demo. Verified: sim == demo given the draws; the rand layer by a unit check (dPnL = sum position x
  d settle over all 200 products, independent evaluator). NOT verified: how the organisers' exchange draws/propagates it.
- Golden: 31 real-demo sessions identical to the sim (starter flattening and holding inventory, probe bot with packages, rand
  products, interval and settlement penalties, POSITION_LIMIT rejections, history windows at `--interval 2` and generated
  sessions at `--interval 5`, 10 and 12 intervals). Speed: sim 7.5 / 14 / 19 sessions per second at 4 / 8 / 12 jobs; demo
  25 s per 10-interval session at `--interval 2`, 12 parallel demos gave 0 late messages.
- Engine facts: a callback returning more than 200 ACTIONS ends the bot (`BOT STOPPED`), but `quote()`/`hedge()` always become
  one batched action, so only `Exchange`/`Customers` helper calls can reach it (201 `exchange.buy()` in `on_market` does); the 500
  messages/s cap is enforced by `rfq/exchange.py` on incoming websocket messages (tumbling 1 s window, the 501st closes the
  connection and the bot is gone: `SESSION PROBLEM: action rate exceeded`), the runner splits batches at 500 and drops unchanged
  quotes. With 200 products a 200-trade hedge is ONE message. So the section-4c worry about 200/500 caps only bites bots that use
  the per-call helpers or send many separate quote actions.

### 6a. Review of the testing environment (2026-10-31)
- Re-ran the gate on sessions the builder never used: probe on history 1800 and 2600 (seed 3) and the starter holding
  inventory on generated `live_hist` session 5 (seed 4): 3/3 identical (all dealers' PnL, positions, trades, rejects).
  `--rand-selftest` PASS, `check_r4.py live_hist` PASS.
- Independent gap check of `live_none` (own code, 40 sessions): gap sd/price 5.39e-4 vs history 5.42e-4; phi .895
  within 104-row sessions = the history's .931 minus the expected short-sample bias (~.037). OK.
- History row 0 has all gaps exactly 0 (max 2e-6); the generator starts every session at gap 0 too. If live sessions
  also start at 0, the first ~7 ticks have small gaps; the section-3b history windows (mid-history starts) slightly
  overstate session 1.
- Open: the organisers' rand engine is not in our kit (we fold draws into constants); `--interval 2` demo is too tight
  for heavy bots (confirm them at `--interval 5`); push in `gen_r4` is weaker than designed for constant-dominated
  derived products (smart +3.0 bp vs +5 designed) and stronger for dumb (-6.4 vs -4.2).

## 7. First R4 bot `r4bots/r4_gap.py` (2026-11-01)
- hedge(): the joint gap LP every call (numpy IPM copied from `r4gen/gap_dual.py`, rules baked as `RULES`, limits/fees
  read from `market["products"]`). End limits in the closing window, end limit 0 for rand products wider than 0.5.
- quote(): EVERY RFQ, every call, from interval 1. Edge per unit vs the exchange price = edge_a + edge_b/qty - shift
  (defaults -0.02 - 0.30/qty: -0.38 per order on average). shift = the LP's marginal value of the fill, clipped to
  +-shift_cap x fee. It makes no difference at cap 1 (noshift is +2 vs base). No limit-based declines (customer fills
  may exceed limits; the LP trades the excess back at the next call). Brake: the subsidy is off while the fair-value
  PnL is below brake_pnl (-500).
- Golden gate: 5/5 real-demo sessions identical to the sim (history 0, 1200, 2400 at `--interval 2`; live_hist 0-1 at
  live pace; 0 late messages). Max call 11-57 ms; 1 action and 2 messages per update.
- Sim, vs the 2 example dealers only (they win nothing against us), so orders/notional ranks are NOT measured:
  - history, 29 windows, in-sample: +12,417 (se 354), 500/500 orders, notional 4.52M; no subsidy +12,656 (472
    orders): the subsidy costs ~240 per session.
  - live_hist, 300 generated sessions (out of sample for the LP knobs): +12,315 (se 114).
    - hurdle 2: -183 (se 26) vs hurdle 4; hurdle 6: -66 (se 26).
    - keeping rand products into settlement (flat_rand off): -193, se 172 vs 114.
- Our win edge as the sim records it: fit -0.015 - 0.301/qty per unit. By qty: q2 -0.165/u (-0.33/order),
  q4 -0.090/u (-0.36), q10 -0.045/u (-0.45), flat across price levels. Hold this against the rivals' winning edges from
  the R3 logs (same metric: fill price vs trades.csv reference_price).
- Open:
  - the subsidy level. It needs the rivals' edges from the logs; with a gap PnL of ~12k we can afford ~1 per order
    (500 orders = 500 per session, ~4% of PnL).
  - rivals that also run gap engines don't hurt us (replayed prices, no impact) but pull the PnL ranks closer.
  - the organisers' rand engine; the live session length (the closing logic uses `market["closing"]`, so the length
    doesn't matter).

### 7a. Limit-respecting fills and rand leakage (2026-11-01, live_hist generated sets, paired)
- **If live customer fills respect limits** (kit `HostConfig.customer_fills_respect_limits`, default False; live unknown;
  `sim_r4.py --respect-limits`): a fill that would worsen an interval-limit breach is ineligible. The gap book sits at
  its limits on most products, so without precautions orders fall from 500 to 317 and notional from 4.54M to 2.47M.
  That is the R3 symptom (good PnL, few orders).
  - => **FIRST CHECK IN THE R3 LOGS**: customer trades whose |position_after| exceeds that product's interval
    limit. Any means fills ignore limits live.
  - Fix `room`: in the last room_ticks ticks before each match, the LP holds each open RFQ's product back by its qty
    on the side the fill would push. Cost vs no room (100 sessions, kit mode / respect mode):

    | room_ticks | cost, kit mode | cost, respect mode | orders, respect mode |
    |---|---|---|---|
    | 1 | -69 | -125 | 499 (vs 317) |
    | 2 | -142 | -196 | 499 |
    | 3 | -230 | -287 | 499 |
    | 10 (whole interval) | -713 | -770 | 499 |

    Default room_ticks = 2 (one skipped update before the match is still covered).
- **Rand leakage:** zeroing the end limit of products with their OWN rand term (flat_rand 0.5) left the inherited
  rand terms (P034 = 2 P031, P037 has 1.5 P036, ...). In the final books (gap_v1_gen, 300 sessions) the settlement
  deviation from the draws had sd 1,587, out of a PnL sd of 1,977. With flat_rand off it was 2,824 of 2,982.
  - Fix `rand_neutral`: every rand term is a pseudo base factor (column "~p" of W). In the closing window the LP
    also requires zero net exposure to each of them, so the settled book does not depend on the draws.
  - 300 sessions: rn +12,037 (sd 1,244) vs flat05 +12,159 (sd 1,993), d -122 (se 91, not significant). This also
    removes our dependence on the organisers' (unverified) rand engine. Default rand_neutral on, flat_rand off.
- Golden gate re-run on the final defaults: live_hist 2-4 at live pace, 3/3 identical, 0 late messages.
- Current defaults (`r4bots/r4_gap.py`): hurdle 4, rand_neutral, room_ticks 2, edge -0.02 - 0.30/qty, shift cap 1 x fee,
  brake -500. live_hist: ~+12,040 per 10 intervals, 500/500 orders vs the example dealers.
- For the log comparison: on R3's product C (which had a gap), split the rivals' winning edge vs reference_price by the
  sign of C's gap at the match. If it tracks the gap, rivals price off the formula fair, and in R4 they would take the
  gap-favourable derived RFQs from us unless we bid up there (a gap-side knob on top of a + b/qty).

### 7b. Selective room: hold room only where the LP's capacity is cheap (2026-11-01, live100_hist s0-39, 100 intervals)
`room_max`: keep room for an open RFQ only if qty x (the LP's marginal value of that capacity: reduced cost beyond
fee x (1 + hurdle), in the fill's direction) <= room_max. Products the LP does not hold at a limit cost 0.
Paired vs no room:

| room_max | kit mode: d PnL | respect mode: d PnL | orders (noroom 3,111) | notional (noroom 24.3M) | cost per extra order |
|---|---|---|---|---|---|
| 0 | -148 | -440 | 3,824 | 28.8M | 0.62 |
| 0.5 | -215 | -741 | 4,127 | 29.6M | 0.73 |
| 2 | -356 | -1,007 | 4,425 | 31.0M | 0.77 |
| 10 | -665 | -1,512 | 4,777 | 35.1M | 0.91 |
| all (current default) | -1,835 | -2,698 | 4,995 | 45.3M | 1.43 |

- In kit mode (fills may exceed limits) room is pure cost. Orders are 5,000 with or without it.
- In respect mode, the cheap orders are on products the LP is not using: +713 orders for 440. The NOTIONAL sits on the
  expensive products whose capacity the LP does use (the last ~200 orders carry +10M notional and cost ~1,200).
- The idea of "others won't quote there" probably points the other way in respect mode. Every gap trader sees the same
  gaps and holds the same side on the same products, so the RFQs that push further into that side (customer SELL on
  a cheap product, customer BUY on a rich one) are the ones rival gap books CANNOT fill. They go to whoever kept room,
  or expire. Check in the R3 logs: on C, were RFQs on the side that adds to the gap position filled less often or at
  worse prices?
- Live, `on_customer_result` gives the winner and the winning price of every RFQ: 5,000 per session is enough to
  learn per product / side / qty where rivals are absent or weak, and to spend the subsidy and room there.
- Decision rule: first settle respect vs kit mode from the logs. Kit mode -> room off. Respect mode -> choose room_max
  by points (orders and notional ranks against the PnL cost) once the rivals' numbers are known.

## 8. Live limits confirmed; the obvious rival field (2026-11-01)
- USER (from the organisers): customer fills MAY breach limits, with penalties (= kit `customer_fills_respect_limits`
  False). => room is pure cost: `r4_gap.py` default `room=False` (+~1,835 per 100-interval session). Section 7b's
  respect-mode numbers are moot.
- **What the obvious team does with the given files.** The starter asks for SETTLES_AS and settlement_weight=1, so
  fair = the ONE-LEVEL formula on the referenced products' exchange prices (rand at mid) +- edge. Add CUSTOMER_EDGE from
  the starter's smart/dumb labels and, if they learned R2/R3, a per-order subsidy. History, at the match tick (15,000
  RFQs), for a formula-fair rival with edge 0.05:
  - eligible (quote inside the customer's limit around the exchange) on 70% of RFQs: base 100%, derived 65%;
    price < 100: 97%; 100-500: 82%; 500-2000: 61%; > 2000: 54%;
  - where eligible on expensive products, its quote is THROUGH the exchange by the gap: median -1.32/unit at > 2000
    (-0.17 at 500-2000). Matching it costs us a median 5.5 per order (p90 30, max 189) at > 2000, 0.6 at 500-2000,
    ~0 below 500;
  - on the other ~45% of derived RFQs (the gap's wrong side) it is outside the customer's limit: never competes.
- Rival model `r4bots/rivals/starter_plus.py` (generated from r4_participant.py: SETTLES_AS, label edges smart +0.10 /
  dumb -0.05, knobs per_order / type_scale / decline). Field `sim_r4.py --field obvious`, 6 teams:
  - starter as is;
  - formula_flat (settlement_weight 1, flattens);
  - formula_hold (formula, edge .05 - .20/qty, holds);
  - formula_hard (formula, -.02 - .30/qty, holds, no decline);
  - exch_sub (exchange fair, -.02 - .25/qty);
  - exch_hard (exchange fair, -.05 - .50/qty).
  A GUESS until the logs calibrate it.
- Our bot vs that field (live_hist, 100 sessions x 10 intervals): defaults (-.02 - .30/qty) win only 53/500 (11%).
  exch_hard takes 299 and formula_hard 148, both losing money (ineligible), but they still take the orders.
- New knob `beat_max`: our quote models the formula-fair rival exactly (one-level formula + form_a + form_b/qty,
  default -.02 - .30/qty) and outbids it by a tick when that costs at most beat_max per order beyond our own edge.
  Paired vs defaults:

  | variant (edge_a, edge_b, beat_max) | d PnL | orders | notional | our win edge |
  |---|---|---|---|---|
  | defaults (-.02, -.30, 0) | 0 | 53 | 0.43M | -.006 - .40/qty |
  | hard (-.06, -.55, 0) | -188 | 231 | 1.20M | -.062 - .55/qty |
  | hard + beat 1 | -225 | 264 | 1.33M | |
  | hard + beat 3 | -307 | 290 | 1.54M | |
  | hard + beat 10 | -458 | 310 | 1.91M | |
  | very hard (-.10, -.80, 3) | -640 | 430 (86%) | 2.66M | -.099 - .87/qty |

  86% of orders for ~5% of PnL (x10 at 100 intervals: ~-6,400 per session for ~4,300 orders). Order count follows
  the exchange-relative subsidy level; beat_max buys the notional (expensive formula-contested RFQs).
- Defaults left unchanged until the R3 logs give the real rivals' winning edges. Then: set edge_a/edge_b just past the
  strongest eligible rival's fitted a + b/qty, and form_a/form_b to the formula rivals' fitted edge.

### 8a. Which RFQs the obvious rivals leave alone (history, match tick, formula rival edge .05; 2026-11-01)

| pool | orders | notional | who competes |
|---|---|---|---|
| base P001-P030 | 14.5% | 1.0% | EVERYONE (formula = exchange): the most contested per order |
| derived, gap on the formula rival's side | 43.7% | 51.6% | formula rivals quote THROUGH the exchange by the gap (expensive to beat) |
| derived, wrong side, gap big enough that formula rivals are outside the customer's limit | 29.6% | 43.6% | only exchange-fair quoters |
| derived, wrong side, small gap | 12.2% | 3.8% | everyone |
| qty 10 on interval-limit-10 products | 13.9% | 54.4% | starter-logic bots decline unless flat; breach penalty median 17/unit (max 199) scares the rest |
| carries rand (own 30 + inherited 76 = 106 products) | 52.9% | 91.2% | holders must price rand risk |
| rand sd > 5/unit (64 products; P132 448, P182 325, P193/P191 244, P176/P118/P090/P080 162) | 31.8% | 69.7% | as above, and stronger |
| smart-labelled customers | 25.4% | 24.5% | label-followers widen |
| dumb-labelled customers | 25.3% | 25.7% | label-followers tighten (only CJ4N is really dumb) |

- The formula-out share rises with price: 15% of RFQs below 500, 39% at 500-2000, 46% above 2000.
- The top gap products (P182, P193, P191) carry the biggest INHERITED rand, so naive holders face big settlement risk
  there. We close rand-neutral.
- Least contested = intersections, each filter removing a class of rivals: expensive derived, wrong gap side, qty 10
  on a limit-10 product, heavy rand, smart-labelled customer. Most contested: base products, cheap derived products,
  dumb-labelled customers, and the gap-favourable side of expensive products (formula rivals there are not even
  subsidising in their own eyes).
- Caveat: exchange-fair order-buyers (the R2/R3 style subsidisers) compete in every pool, so "less contested" means
  fewer rival TYPES, not none. The logs must say which types exist.
- Spending logic: the cost of an order = the subsidy needed to beat the best eligible rival in its pool. Buy orders
  cheapest-first, i.e. win nearly all of the thin pools (where the price to beat is near the exchange) and, in thick
  pools, only the orders that cost <= the marginal points value per order. An order taken from a money-LOSING rival
  does not change its rank (only eligible teams rank), so contested orders count +1 like any other, just pricier.
  Exception: taking orders from an ELIGIBLE rival near us in the orders rank is a 2-order swing.
- **Eligibility** (kit `rfq/engine.py` `matches`): a quote counts at the match only if it is inside the customer's
  hidden limit, measured from the exchange price AT THE MATCH:
  - customer BUY: our ask <= exchange + offset; customer SELL: our bid >= exchange - offset;
  - offset U(0.05, 0.25), ABSOLUTE, drawn per RFQ, never shown;
  - one-sided: a quote better for the customer than the exchange price is always eligible;
  - no eligible quote -> the RFQ expires unfilled; otherwise the best eligible price wins (ties random).
  P(inside) for an edge e vs the exchange: e <= .05 100%, .10 75%, .15 50%, .20 25%, >= .25 0%.
- Why a rival can be ineligible:
  1. formula fair on a product whose gap is on the wrong side and bigger than ~offset - edge (the formula-out pool);
  2. a wide edge: the starter's .10 + the smart label's .10 = .20 is inside only 25% of the time; edges in bp of price
     (1 bp of a 10k product = 1.0) are never inside on expensive products unless the gap helps;
  3. no quote: limit declines (starter logic), None for risk or rand reasons;
  4. **stale quotes**: per-tick |price move| median .12 (< 100), .30 (100-500), .72 (500-2000), 2.32 (> 2000); P(move >
     .25) 21% / 57% / 80% / 93%. A quote set one tick before the match is OUTSIDE the limit when the price moved
     against the customer, or deep THROUGH the exchange (we get picked off) when it moved for the customer. Only bots
     that requote on the last update before the match (ours does: the match uses the tick-9 price, and quote() runs
     on tick 9) price expensive RFQs sanely; slow or lagging bots drop out there or lose money.
- Using the pools: the bot can tag every RFQ live (base / formula gap side / formula-out wrong side / qty-10 on
  limit-10 / rand sd / customer label) from prices it already has. Per-pool winning prices come from
  `on_customer_result` (winner and price of every RFQ) -> per-pool edges learned in-session. First calibrate on the R3
  logs: A/B = base pool, C split by gap side (formula-in vs formula-out).

## 9. R3 logs and the submission (2026-11-01)
- R3 (`r4/r3_sessions`, 23 teams, 500 sessions): top PnL 7669 307.9k (20.5k orders), us (1960) 269.8k, 6th on PnL
  with 6 orders. Winning edges vs reference_price, fit a + b/qty per unit (first 150 sessions):
  8511 -.45 - .21/qty (20.7% of fills), 2259 -.44 - .18, 4860 -.35 - .17, 2152 -.51 - .12, 7114 -.32 - .19,
  7669 -.57 - .24, 6522 -.37 - .59, 9309 -.49 - .17, 5624 -.54 - .23, 5709 -.32 - .18.
  So the field pays about -0.5 per UNIT, far beyond the R2 -0.2 per order.
- Submitted `submit/r4_final/1960_round4.py` = r4_gap with edge -.65 - .30/qty, beat_max 5 (see its README).
- Not yet done with the logs: the C split by gap side, the pool analysis, whether the per-unit edges scale with price.

## 10. R3 live logs, full analysis: how the teams above us won orders AND PnL (`r4gen/r3_load.py`, `r3_an1-4.py`)
Data: `r4/r3_sessions`, 500 sessions x 23 teams, 10 intervals x 50 RFQs, products A, B (base) and C = A + B (gap).
Every session has a different price path, all starting at 100 / 50 / 150.
- **Per-team decomposition** (per session): customer edge vs reference, customer PnL to settlement
  (sum sign x qty x (settle - fill price)), and the rest (exchange trading).

  | team | PnL | orders | customer edge | customer PnL to settle | exchange part |
  |---|---|---|---|---|---|
  | 7669 | 616 | 41.0 | -116 | **+253** | 363 |
  | 5709 | 610 | 16.8 | -29 | -33 | 643 |
  | 2152 | 594 | 47.8 | -85 | **+108** | 486 |
  | 9786 | 584 | 12.1 | -60 | **+97** | 488 |
  | 4389 | 577 | 0 | 0 | 0 | 577 |
  | **1960 (us)** | 540 | 0 | 0 | 0 | 539 (fees 23 vs ~14) |
  | 8511 | 74 | 103.4 | -233 | -475 | 549 |
  | 4860 | 146 | 59.2 | -155 | -372 | 518 |
  | 7114 | 206 | 42.8 | -101 | -384 | 590 |
  | 2259 | -104 | 63.9 | -170 | -376 | 271 |

- Every top team ends at its end limits (|A| 50, |B| 50, |C| 25 on average) and opens a 100-unit position (the
  interval limit) ON THE EXCHANGE IN INTERVAL 1. A directional follower: in R3 live, informed customers'
  (FK5S/H3VN/VG2P/B7TR) cumulative signed flow predicts the rest-of-session return (corr +.47, 4.6 bp per unit of
  flow, n 3,000). Our history fit (kappa .85 bp per unit per interval) matched live, so HISTORY FITS TRANSFER TO LIVE.
- **The top teams' order strategy = win ONLY the RFQs that add to the follower position, and pay up for those:**
  - 7669: 100% of customer fills add to the existing position, 98% agree with the informed flow; edge -0.64/unit.
    Customer markout to settlement +363/session when the fill agrees with the flow, +6 when not.
  - 9786: 100% / 99%, edge -0.82/unit, +155.
  - 2152: 76% / 73%, +207 agreeing vs -15 not.
  - Their fills are profitable already 1 interval later (7669: +33/session on A). The markout is the follower's
    direction, NOT customer selection: informed and uninformed customers' fills are about equally good per order.
  - The customer fills come when the position is already >= the end limit (100%): they top up beyond 50 toward the
    interval limit 100 (7669 paid 7.75/session in penalties, i.e. occasionally beyond).
  - Timing: 7669 wins in intervals 3-9 (flow known), none in interval 1 or 10; 9786 mostly in intervals 7-9.
- Pure aggressors (8511, 4860, 7114, 2259) fill both sides: customer PnL -372 to -475/session, PnL ranks 17-23.
- => The lesson: an order is free when the fill moves the book toward where it wants to be anyway and the expected
  move pays the subsidy. Quote hard on the side your book wants, stay off the other side.
- **R3 points** (PDF rule on total_pnl.csv, N 23):

  | team | points (PnL / orders / notional) |
  |---|---|
  | 7669 | 168 (100/34/34) |
  | 2152 | 152 (83/42/27) |
  | 5709 | 131 (91/21/19) |
  | 9786 | 113 (76/16/21) |
  | 8511 (pure aggression: top orders and notional) | 103 (3/50/50) |
  | **1960 (us)** | 70.5 (61/5/5) |

  The PnL rank is steep at the top: 100, 91, 83, 76, 68, 61 for ranks 1-6. The top six were within 13% of each other.
  => spending ~15% of PnL could cost several PnL ranks (~8 points each) if rivals are as close in R4. The winner
  was PnL #1 with mid-table orders and notional.

## 11. The R4 analog of R3's "fill only what adds to the book" (`r4gen/fill_value2.py`, history, 29 x 10 intervals)
- Injected fills (at the exchange price, at the match tick) split by whether they ADD to the LP's current position.
  Variant hold = a customer-fill breach may stay until the last tick before the next boundary check. That is legal:
  penalties are checked only at boundaries, before matching, and only breach-WORSENING exchange trades are rejected.
  Per 10 intervals:

  | fills | trim at the next tick (the old LP) | hold until the check |
  |---|---|---|
  | add + gap-favourable (152 fills) | +78 (+0.51/fill) | **+559 (+3.69/fill)** |
  | add (227) | +47 | +543 |
  | gap-favourable (195) | +55 | +543 |
  | reduce (218) | -119 (-0.55/fill) | -119 |
  | gap-unfavourable (255) | -134 | -119 |
  | all | -95 | +376 |

  Finding 4d's "fills are worth ~0" was an artefact of trimming the breach at once.
- Bot v2 (`r4bots/r4_gap.py`, knobs `hold`, `hold_end`, `add_a`, `add_b`, `val_k`, `val_share`):
  - hedge() keeps limits at max(L, |x|) in the breach direction until `hold_end` (8) ticks into the interval.
  - quote(), on RFQs whose fill adds to the book on the gap's good side: e = min(e, add_a + add_b/qty,
    -val_share x (val_k x |gap| - fee)), val_k .47 = 1 - phi^9.
- Sims (live_hist, 100 x 10 intervals, paired vs the first submission = edge -.65 - .30/qty everywhere, beat 5, no
  hold):
  - **r3cal field** (= obvious + two rivals at the R3 fits, 8511 -.45 - .21/qty and 7669 -.57 - .24/qty, both
    sides): v2f (same edges plus hold and value pricing) +39 (se 23), 474 vs 470 orders, notional 3.53M vs 3.33M.
    hold_end 9: +43; val_share 1.0: -31.
  - Cutting the non-adding side's subsidy to -.30 earns +744 to +1,351 BUT loses the orders against R3-level rivals
    (144 orders in r3cal vs 469 in obvious).
  - Why the hold value shows up only weakly in competition: formula-fair rivals bid the FULL gap on the favourable
    side (they value a fill at d; we value it at ~.47 d), so on expensive products they take most of those RFQs.
  - 100 intervals (live100_hist s0-9, r3cal): +106.9k, 4,729 orders, 34.7M notional, max call 13 ms, 0 penalties
    (first submission: +105.9k / 4,686 / 32.6M).
- Candidate: `submit/r4_v2/1960_round4.py` (v2 + the first submission's edges). Pre-flight passes.
- NOT transferable from R3: the follower. R4's informed flow is ~1/20 of R3's over 200 products, and R3's history
  fit matched R3 live, so expect R4 live to match the R4 history.
- Open ideas, ranked (2026-11-01; old bots are frozen in `r4bots/archive/`, v1 and v2 so far):
  1. Live price-to-beat. on_customer_result gives EVERY RFQ's winner and winning price (PARTICIPANTS.md), ~5,000
     per session. Keep a per-pool (product price band x qty x gap side) running quantile of the winning edge vs the
     exchange price; quote one tick inside it when that beats our value, skip pools where it is far past our cap.
     This replaces the guessed rival model with the real one, and the subsidy goes only where it buys an order.
  2. Notional is cheap on expensive products: the subsidy is absolute (per unit), notional is qty x price, so a unit
     of subsidy buys ~10x more notional at price 2000 than at 200. Make the subsidy cap price-aware for notional and
     qty-aware for orders (cost per order = a q + b), instead of one a + b/q everywhere.
  3. Full hold value on the fav side where no formula rival can be eligible (their full-gap quote is outside the
     customer's limit), instead of val_share .8 x .47 x gap everywhere.
  4. Set the overall subsidy by points once R4 PnL spacing is known (R3: ~8 points per PnL rank near the top).
  5. Interval-end and session-end fills: a fill late in the session settles at the formula (gap fully closes), so its
     value is the whole gap, not .47 of it; check val_k by ticks left to settlement.

## 12. Idea 1: the live price-to-beat learner (`r4_gap.py` knobs `learn*`, `wtp_*`; 2026-11-01)
- on_customer_result has every RFQ's winner and price, no side or reference: the bot keeps (bucket, z, side, exchange
  price) per order_id from its last quote() (= the match prices). Lost RFQ -> exact best-rival edge B; won -> censored
  (B > our edge). Sign check (scratchpad sign_check.py logic): the censored edges equal sim wins() edges exactly (469/469).
- Buckets qty (2/4/10) x price band (<300, <2000, more), learn_k 25 nearest in z = side x one-level gap, learn_min 10.
  Edge = argmax P(win at e) x (e - wtp) over e in {v2 edge, B_j - tick, won probe levels}: a first-price auction at
  our willingness to pay wtp = -.90 - .40/qty per unit. learn_shade adds probes (10% of RFQs by order-id hash at
  +.1/.25/.5) so it can also pay LESS where we overpay.
- New test fields (sim_r4.py): `hard` = r3cal + two rivals past our v2 edge (-.80 - .40/q exchange, -.30 - .40/q formula);
  `rand` = obvious + 4 rivals drawn per session (edge -.2 to -.95, per order -.1 to -.5, a third formula-fair).
- 100-interval sessions (live100_hist s0-9), paired vs v2 (archive/r4_gap_v2.py settings):

  | field | variant | d PnL | orders | notional |
  |---|---|---|---|---|
  | obvious (r3cal identical: its R3 rivals never win vs v2) | v2 | 106.9k | 4,729 | 34.7M |
  | | learn | -81 | 4,733 | 34.7M |
  | | shade | **+3,134 (10/10)** | 4,406 | 30.1M |
  | rand | v2 | 120.6k | 1,046 | 9.8M |
  | | learn | -9,517 | 3,145 | 23.0M |
  | | shade | -6,735 | 2,719 | 18.8M |
  | | blanket -.75 - .35/q | -4,752 | 2,095 | 15.4M |
- 10-interval runs (100 sessions) agree: hard field v2 8 orders, learn 194 (-922), blanket -.9 - .4/q 451 (-2,289),
  blanket -.75 - .35/q 12; obvious: blanket wastes -666 for +5 orders, learn -8.
- Reading: the learner buys orders at about the same marginal cost as a blanket subsidy (~4.5 PnL per extra order)
  but only where they are for sale, and with shade it stops overpaying where nobody competes. Its total spend is set by
  wtp: that is the points knob (idea 4). Shading drops notional more than orders (-13% vs -7% in obvious): the wtp is
  per unit, price-blind, so it gives up expensive RFQs; a price-aware wtp (idea 2) is the fix.
- hard (100 int): v2 124.0k / 82 orders / 4.0M; learn -12,034 / 2,626 / 19.9M; shade -9,224 / 2,203 / 15.7M.
- Golden gate learn+shade 2/2 identical; pre-flight passes. Candidate `submit/r4_v3` (frozen `r4bots/archive/r4_gap_v3.py`).
- Points rule (IMC_TRADING.pdf): the orders and notional ranks count ONLY teams with positive average PnL. Outbidding a
  money-losing aggressor buys no rank; the teams to beat on orders are the profitable ones.
- Learner vs learner (`--field dir:data/r4_field_ll` = archive v2 + two archive v3 copies, all gap engines, 100 x 10 int).
  New knob learn_outbid=False = shading only (never below the v2 edge):

  | ME | PnL | orders | notional | points among the 4 (PnL/orders/notional) |
  |---|---|---|---|---|
  | v2 | 12,201 | 79 | 1.05M | **125 (100/12/12)** |
  | shade_only | 12,310 (+109) | 38 | 0.42M | 106 (100/3/3) |
  | v3 | 11,931 (-270) | 132 | 0.97M | 78 (25/50/3) |

  - All gap-engine teams land within ~4% on PnL, so the PnL rank turns on small differences such as the subsidy.
  - Learners bid each other down: v3's expensive q2 cell sits at the wtp (-1.10/u).
  - shade_only loses its orders to learners that learn to beat v2's level by a tick.
  - So the learner is not a clear win. It pays in soft fields (shade +3.1k) and costs points when rivals learn too.
    v2 stays the submission. Next: a damper (outbid to a quantile, or only after repeated losses), and a points-aware
    wtp once R4 results show the field.

## 13. Damper + idea 2 (price-aware edge), all variants frozen in `r4bots/archive/variants/` (2026-11-01)
- New knobs (all neutral at default; frozen variants reproduce earlier runs exactly):
  - learn_lossmin: outbid only where the neighbourhood is mostly losses. It never binds (we lose most contested pools anyway).
  - learn_q: outbid candidates no lower than that quantile of the observed winners. 0.5 is the useful damper.
  - edge_n / wtp_n: edge per unit += edge_n x price (idea 2). A per-unit subsidy buys ~25x more notional at 5,000
    than at 200.
- Field `dir:data/r4_field_ll6` = frozen v2, blanket_lo, two v3 (shade) copies and shade_only. All profitable, so
  they count for the orders/notional ranks. 100 sessions x 10 intervals, paired vs v2 (v2: 12,421 / 11 orders / 0.32M):

  | variant | ll6 d PnL | orders | notional | obvious d | rand d (orders, notional) | hard d (orders) |
  |---|---|---|---|---|---|---|
  | v3 (learner alone) | -419 | 100 | 0.66M | | | |
  | damp_q (v3 + learn_q .5) | -287 | 75 | 0.57M | | | |
  | n2_v2 (v2 + edge_n -1e-4) | -612 | 109 | 3.03M | | | |
  | n2h_v2 (v2 + edge_n -5e-5) | -306 | 64 | 2.45M | -147 | -252 (197, 2.44M) | -193 (39) |
  | dqn_h (learner + q .5 + n -5e-5) | -494 | 110 | 1.95M | +95 | -522 (260, 2.37M) | -833 (183) |
  | v3n_1 (learner + n -1e-4) | -836 | 171 | 2.71M | -46 | -732 (295, 2.74M) | -1,004 (205) |
  | **dqn_lo** (learner, q .5, wtp -.75 - .35/q, n -5e-5 on edge and wtp) | **-215** | 48 | 1.69M | **+104** | -215 (200, 2.16M) | -223 (49) |
  | oq_lo (dqn_lo without probes) | -295 | 65 | 1.90M | +4 | -286 (220, 2.31M) | -246 (55) |

  (static-field v2: obvious 10,613 / 474 / 3.53M; rand 11,818 / 153 / 1.28M; hard 12,371 / 8 / 0.40M)
- Reading:
  - Idea 2 is the cheap lever: notional x5-8 in contested fields for ~2% PnL.
  - Idea 1 + 2 at a LOW wtp (dqn_lo) beats either alone. It never costs more than ~1.8% PnL in any field, gains
    +1% where nobody competes (shading), and buys orders and notional where pools are contested.
  - A high wtp turns learners into a bidding war (v3, v3n_1: last on PnL).
  - Probes pay for themselves (dqn_lo vs oq_lo).
- 100 intervals (10 sessions), paired vs v2:

  | field | n2h_v2 | dqn_lo |
  |---|---|---|
  | ll6 (v2 124.2k / 131 / 3.8M) | -2,466 / 540 / 22.4M | -1,037 / 342 / 9.6M |
  | rand (120.6k / 1,046 / 9.8M) | -2,755 / 1,480 / 22.7M | -3,151 / 1,844 / 18.8M |
  | obvious (106.9k / 4,729 / 34.7M) | -1,458 / 4,758 / 35.5M | +2,374 / 4,428 / 30.3M |
- Stronger idea 2 on dqn_lo (edge_n/wtp_n -1e-4, or wtp_n -1.5e-4) buys about +1M notional per -2% PnL. It is a
  linear trade with no free lunch.
- Candidate v4 = dqn_lo (`submit/r4_v4`, frozen `r4bots/archive/r4_gap_v4.py`): golden 2/2, pre-flight passes.
  The high-notional alternative is variants/n2h_v2.py.

## 14. Ideas 3 and 5 on v4: no gain (2026-11-01; variants frozen as variants/i3*, i5*, i35*)
- Idea 3 `wtp_val_share` (default = val_share): the learner may pay up to that share of the add+fav hold value
  (val_k x |gap| - fee). i3 = 1.0; i3b = also val_share 1.0 in the base quote.
- Idea 5 `last_iv` (0 = off; the market message has no session length, live would need 100): from that interval on, an
  add+fav fill's value is val_last (1.0) x gap for the units within the end limit (they settle at the formula), and
  val_lastb (.25) for the rest (dumped in the closing window). So it can also LOWER the bid.
- Defaults reproduce v4 exactly (10/10 sessions). 100 x 10 intervals, paired vs v4:

  | variant | ll6 | obvious | rand | hard |
  |---|---|---|---|---|
  | i3 | -0.1 | -4 | +2 | -3 |
  | i3b | -82 (orders 55 vs 48, notional 2.03M vs 1.69M) | -38 | -20 | -14 |
  | i5 (last_iv 10) | 0.0 | -0.1 | +0.6 | +1.7 |
  | i35 | +0.1 | -4 | +4 | -0.4 |
- Why nothing: on the add+fav side the formula-fair rivals bid the FULL gap plus their subsidy. Our value is .47 x gap
  (idea 3 only raises our share of it), or 1.0 x gap only for end-limit room in the final interval (idea 5). We stay
  outbid there, and winning that pool would cost more than it is worth.
- Idea 5 touches only the final interval: 10% of RFQs in these sets, 1% live, so live it is smaller still.
- i3b is the same orders/notional-for-PnL dial as before at no better rate. Not adopted; v4 unchanged.

## 15. R3's best teams as R4 rivals (`r4bots/rivals/r3style.py`, fields `r3best` and `r3agg`; 2026-11-01)
- r3style = our frozen v2 gap engine (so R4-level gap PnL: profitable, counts for the orders/notional ranks) + the R3
  winners' order strategy:
  - `add`: quote only RFQs that add to the position (7669, 9786);
  - `lean`: add side hard, other side soft (2152);
  - `both`: 8511-type aggression.
  - No quotes in interval 1.
- `r3best` = formula_flat, formula_hard, r3_7669 add -.57 - .24/q, r3_9786 add -.82 - .20/q, r3_2152 lean -.51 - .12
  (other -.10 - .12), r3_8511g both -.45 - .21.
- `r3agg` = the same escalated (add -.90 - .35, add -1.20 - .30, lean -.80 - .20 / other -.30 - .15, both -.80 - .35)
  + copies of variants/dqn_lo (v4) and variants/n2h_v2.
- 100 x 10 intervals:

  | ME | r3best PnL / orders / notional / pts | r3agg PnL / orders / notional / pts | ll6 pts (13) |
  |---|---|---|---|
  | v2 | 11,343 / 284 / 2.44M / 118.4 (18/50/50) | 12,426 / 7 / 0.13M / 109.9 (79/15/15) | 80.6 |
  | v4 (dqn_lo) | 11,410 / 262 / 2.36M / 118.4 | 12,340 / 30 / 0.35M / 91.4 (60/15/15) | 106.9 |
  | n2h_v2 | 11,202 / 295 / 2.77M / 118.4 | 12,303 / 30 / 0.73M / 106.2 (60/15/30) | 106.9 |
  | **dqn_lo_w1** | 11,330 / 274 / 2.49M / 118.4 | 12,138 / 66 / 0.97M / **111.1 (31/30/50)** | 106.9 |
  | R3 style add/lean as ME | 11,480 / 190 / 0.92M / 91.8 (18/37/37) | 12,426 / 4 / 0.07M / 104.3 | |
- Reading:
  - In R4 the R3-winner style (add side only) keeps the most PnL but wins few orders, because everyone with a gap engine
    outbids it. In these fields the PnL ranks go to whoever subsidises least: all engines are the same, so PnL
    differences are only the subsidy (within ~1%).
  - The variant ranking flips with the field. dqn_lo_w1 is never below the others on points in the three
    profitable-rival fields (ll6, r3best, r3agg). v4 keeps more PnL but drops in r3agg.
  - Points in 5-9-team fields are coarse: one rank swap = 10-25 points. Treat them as direction, not size.
- Caveat: every rival here has OUR engine. Real teams' engines differ. If ours earns more than theirs by more than our
  subsidy, our PnL rank is safe and the aggressive variants (w1, n2h) win on points.
  Next test: a weaker "obvious" engine (per-product one-level gap, no joint LP) as the rivals' engine.
- Candidate v5 = dqn_lo_w1 (`submit/r4_v5`, frozen `r4bots/archive/r4_gap_v5.py`): golden 2/2, pre-flight passes.

## 16. Joint customer fit with t values (`r4gen/cust_fit.py`; outputs `results/r4/cust_fit_*.txt`; 2026-11-01)
- Two joint fits over all 12 customers (demeaned; weighted by 1/variance; t values; Wald tests). Horizons H = 1/3/5/10/20
  intervals. RFQs on base products and on derived products get separate coefficients.
  - A = the R3 box fit at base level: the signed flow of the last H intervals, mapped onto each RFQ product's resolved
    bases. Three mappings (`--map=`):
    - gen = the generator's: every base +1;
    - sign = each base in the direction of its formula weight;
    - share = sign x the base's value share.
  - B = own-product event study: the RFQ product's signed move, with the other customers' same-product flow as
    controls.
- Validation on generated sessions with known pushes (`data/r4gen/cust300_hist`, generator model hist, gen mapping):
  - Fit A recovers the truth. Over 6 x 300 intervals: smart +4.5 to +5.1 bp at H3 (truth +5), CJ4N -27.7 at H20
    (truth -28), the rest ~0.
  - Even one 300-interval session gives CJ4N t -9.7 and smart t 4-6.
  - Fit B recovers only ~half the size (partial pass-through on derived products).
- History (300 intervals, 15,000 RFQs), per RFQ:
  - A with the generator's mapping: NOTHING. Wald p .12-.98 at every H, where the generator's model would give
    CJ4N t ~ -10. So the generator's push mechanism is rejected by the history.
  - A with the sign mapping: significant. Wald (24 = 0) p .017 at H5, .005 at H10, .0001 at H20; survives a 15-spec
    Bonferroni. Only derived-product RFQs carry it; base-product RFQs: nothing.
    Cumulative bp per RFQ on each base leg (t):

    | customer (label) | H3 | H5 | H10 | H20 |
    |---|---|---|---|---|
    | ZE1K (smart) | +3.9 (3.4) | +4.7 (3.1) | +5.6 (2.6) | +9.4 (3.0) |
    | AU3P (smart) | +2.5 (2.1) | +3.7 (2.4) | +4.1 (1.8) | +6.5 (1.9) |
    | CJ4N (dumb) | -1.6 (-1.5) | -3.6 (-2.5) | -6.0 (-3.0) | -7.6 (-2.7) |
    | WX2F (smart) | +0.9 (0.8) | +0.8 (0.6) | +0.3 (0.1) | -1.0 (-0.3) |
    | DQ2W / RT3B (dumb) | ~0 | -1.3 / -1.3 | -2.3 / -1.3 | +0.3 / -5.3 (-1.8) |
    | GY8M (normal) | +0.8 (0.7) | +2.3 (1.6) | -0.8 | -0.3 |

    Other normal customers show scattered |t| 2-2.3 (HV6S H5, PL9D/SF7C H20), about the number expected by chance
    over 120 tests.
  - B (weighted, derived RFQs): Wald p .036/.014/.012 at H5/10/20. ZE1K +3.5 at H3 (t 2.4), +12.8 at H20 (t 3.2);
    CJ4N -5.6 at H5 (t -2.9); AU3P +3.1 at H5 (t 1.7). Base RFQs: nothing. Unweighted B is noisier and differs
    (dominated by the volatile products), so read the weighted one.
  - Per unit vs per RFQ: per-RFQ fits A as well; per-unit is a bit stronger in B (derived Wald p .006 at H5). No clear
    winner, as section 4a found.
- Corrections to section 4a:
  - The robust informed customers are ZE1K (smart, PERSISTENT: still growing at H20, not fading) and CJ4N (dumb),
    with AU3P weaker.
  - WX2F is labelled smart but shows nothing; DQ2W/RT3B look normal; GY8M's earlier "smart" look does not survive the
    joint fit.
  - The effect runs through the bases in their formula-weight direction (the derived product's value moves, the gap
    does not).
  - The generator's `hist` push (all bases the same direction, AU3P/WX2F/ZE1K fade after 3 intervals) is therefore
    wrong in mechanism and in who is smart. NOT refitted yet, as the user asked.
- Size for the bot: ~4-5 bp per RFQ over 3-5 intervals for ZE1K, ~-4 to -6 for CJ4N. Our engine hedges base exposure
  at the next update, so a fill feels ~1 interval of it (~1-2 bp, under 1 per fill at typical sizes).

## 17. Generator refit and the organisers' recipe (2026-11-01; `r4gen/cust_refit.py`, `cust_validate.py`, `r3_orgcheck.py`)
- The informed customers follow the R3 ORGANISER MODEL (`cust_refit.py` on the history; base and derived RFQs pooled):
  - per unit, one 20-interval box: D2 = 20 is the best slow window in every grid; per unit fits slightly better
    than per RFQ;
  - equal strength: kappa 0.119 bp per unit per interval for 20 intervals (t 5.4), about 1/7 of R3's 0.85;
  - informed set ZE1K, AU3P, SF7C (+, in the customer's favour) and CJ4N (-).
- Mapping: an RFQ on product p moves EVERY resolved base of p by side x qty x kappa x sign(its formula weight). This
  fits best: weighted SSE 8963 vs share 8970, split 8974, R3-style tree split 8982, and the old generator's "all bases
  the same way" shows nothing at all.
- Model comparison:
  - 4-informed equal kappa: SSE 8965.1 with 9 params vs the free 12-kappa model's 8963.2;
  - the starter labels (AU3P/WX2F/ZE1K vs CJ4N/DQ2W/RT3B): 8976.1, worse;
  - a fast extra box (3 intervals) improves the fit by p ~ .02 (mostly AU3P); not modelled.
- Validation (`cust_validate.py`): where the history's statistics fall among 24 generated 300-interval sessions
  (rank /24):

  | statistic (history) | hist2 (new) | labels | hist (old, /6) |
  |---|---|---|---|
  | equal kappa .119 | 11 | 24 | 6 |
  | its t 5.4 | 9 | 24 | 6 |
  | kappa ZE1K .163 / AU3P .082 / SF7C .104 / CJ4N -.113 | 21 / 3 / 10 / 14 | 24 / 19 / 24 / 3 | 6 / 6 / 6 / 6 |
  | max abs t of the 8 others 1.6 | 9 | 0 | 1 |
  | SSE share - sign / split - sign | 1 / 5 | 8 / 15 | 3 / 3 |

  So hist2 reproduces the history; labels and the old hist are rejected.
- New generator options (defaults unchanged, so old sets still mean what they meant):
  - `gen_r4.py --push hist2`: the model above.
  - `--push labels`: the same mechanism on the starter labels, kappa .068 (fitted under that restriction), as a
    robustness world.
  - `--gap abs`: see below.
- The organisers' recipe, learned from R3 (`r3_orgcheck.py`: R3 history vs the 500 real live sessions):
  - every live session starts at the history's first prices (100/50/150), with the gap at 0;
  - per-product tick vol equal to the history's (A 31.96 vs 31.75 bp, B 39.79 vs 39.88) and constant across
    sessions; Gaussian (kurtosis ~0), no autocorrelation, relative steps, no drift;
  - the same customer roster, customers/qty {2,4,10}/sides/products uniform; only the RFQ count changed (20 -> 50
    per interval, as announced);
  - the informed push matched the history fit (section 10).
  - R4 history vs our generator matches every one of these (vol median 31.85 bp both, kurtosis 0, autocorr 0,
    uniform mix).
- Gaps are ABSOLUTE (price units):
  - The gap-shock sd does not scale with the product's own price level over time: elasticity 0.04 +- 0.05 over 63
    products (1 = relative). R3's C gap was the same (abs shock .036, elasticity .04).
  - Our relative gap is right on average (live-equivalent sd / ours: median 0.995) but off by > 10% on 7% of
    products (P089 -15%, P053 +16%), and it drifts with the price inside a session.
  - Short-session phi is biased the same way in our sets as in R3 live (-0.017 vs -0.019), so AR(1) from 0 is right.
  - Fix: `--gap abs` (phi and stationary sd of price - formula per product, fitted on the history).
- New sets on the faithful model: `data/r4gen/live_v2` (100 x 10) and `live100_v2` (10 x 100), both `--push hist2
  --gap abs`; check_r4 PASS. Long validation sets: `cust300_hist2`, `cust300_labels`.
- check_r4 prints the abs-mode gap sd under its "bp" label x 1e4 (cosmetic).
- The candidates on the faithful world (live_v2, 100 x 10 intervals). d PnL vs v2, orders, notional, points:

  | ME | obvious | ll6 | r3agg |
  |---|---|---|---|
  | v2 | 10,451 / 474 / 3.46M | 12,092 / 13 / 0.37M / 69.4 | 12,128 / 7.5 / 0.13M / 91.4 |
  | v4 | +104 / 451 / 3.19M | -103 / 47 / 1.63M / 106.9 | -99 / 29 / 0.34M / 91.4 |
  | v5 (dqn_lo_w1) | +76 / 452 / 3.20M | -267 / 83 / 2.01M / 106.9 | -295 / 65 / 0.93M / 100.6 |
  | n2h_v2 | -144 / 476 / 3.54M | -205 / 63 / 2.37M / 106.9 | -107 / 30 / 0.69M / 106.2 |

  The same ordering as on the old sets. Absolute PnL is ~2-3% lower: the absolute gaps are a little smaller where
  prices rose. Conclusions unchanged; the variant choice is still a points bet that the field decides.

## 18. Teammates' JSv5 / JSv4: why they out-rank us (2026-11-02; 27-bot run `r4_teammates_bots/results/ours_live100_v2*`)
- The run: all 27 teammate bots + dqn_lo (= v4) in one field, `live100_v2_s100` (100 x 100 intervals, hist2 + abs
  gaps). JSv5 158.8 pts (PnL 152.7k, 86/30/43), JSv4 151.7 (149.0k), ours 104.7 (119.8k, 40/43/22). Paired per
  session: JSv5 - ours +33.0k +- 3.2k (83/100 sessions), JSv4 - ours +29.2k +- 2.9k. Same picture on live100_hist and
  teammate_main, so it is the engine, not the customer model. 46 of the 54-point lead is the PnL rank.
- What JSv5 does (`r4_teammates_bots/JSv5.py`, "Dual-Basis AR(1) DP Gap Book"):
  - every derived product traded ON ITS OWN: a 1-D AR(1) dynamic programme with costs (precomputed value tables by
    cost / gap sd) picks hold / +C / -C, C = interval limit, gliding to the end limit over the last 18 updates;
  - NO zero-net-base constraint: base exposure is left open (hedge_band 1e9; JSv4 rebalances within the base limits);
    mean gross net-base exposure ~$0.93M, up to ~3,000 units of one base carried through the derived legs (the base
    POSITIONS stay within their 10-100 limits; the exposure is not a breach);
  - last closing update: every derived to +-end limit when |gap| > fee + .005 (settles at the formula), rand products
    capped by noise_cap / rand sd (JSv5 30, JSv4 1500);
  - customers: Kaplan-Meier win model per (qty bucket, price tier), quote value = gap value of the fill in its own
    DP book, a PnL-funded governor whose extra subsidy is capped in bps of price (.0018 / .0038 x price): it wins
    almost only products priced > 2,000 (857 of 1,219 wins in the 27 field; 0 below 100), at ~-4.2 to -5 per unit,
    -20 per order. Cost vs JSv6_pnl (same bot, bps cap off): 2,656 per session for +121 orders and +3.93M notional
    = 21.9 per order, 6.8 bp of notional. Ours: 718 orders at 1,141 notional per order (JSv5 32,362).
  - small: P025 momentum, tick-9 headroom for open RFQs, starter smart/dumb label tilts (WX2F/DQ2W/RT3B wrong, SF7C
    missing, findings 16), organiser pre-flight detection.
- Decomposition (instrumented wrapper, live100_v2 10 x 100, field obvious; base-exposure pnl = sum_b net_b dP_b,
  gap-holding pnl = sum x_p dS_p):

  | bot | PnL | base-exposure pnl (sd) | gap pnl | mean gross net-base $ | sum |x derived| | fees |
  |---|---|---|---|---|---|---|
  | JSv5 | 145.1k | -2.9k (19.6k) | 168.3k | 929k | 3,919 | 10.1k |
  | JSv5 bases hedged within limits | 141.0k | -1.6k (14.1k) | 168.3k | 674k | 3,919 | 15.6k |
  | JSv5 cap_use .5 | 63.9k | -2.3k | 84.4k | 473k | 1,979 | 5.3k |
  | ours v4 | 107.8k | -0.3k (1.0k) | 138.5k | 11k | 3,573 | 15.0k |
  | ours v4, zero-net constraint dropped | 140.4k | -1.5k (16.2k) | 171.8k | 722k | 3,974 | 16.1k |

  Same total derived size, but our LP must pick derived positions whose base legs cancel (gross derived base
  exposure at full caps is 1.5-32x each base's limit), so it holds many on the wrong side of the gap or at a small
  gap. Dropping that one constraint (`scratchpad v4_netfree.py`: during the session each product goes to its limit
  when |gap| > fee (1 + hurdle), bases hedged within limits; closing keeps rand-neutral only): +32.6k +- 5.7k, 10/10
  sessions; hurdle 2 / 1 no better. In the 27 field (10 sessions): 141.9k, +23.0k +- 6.4k vs dqn_lo (8/10),
  -1.2k +- 2.2k vs JSv5, = JSv4; points 137.2 (73/43/21) vs dqn_lo 95.2.
- Is the open base exposure safe? Zero mean only if gaps close on the derived side. History (r4_data.csv): base
  moves on the gap pull sum_p W_pb S_p, pooled t +0.7 / +1.0 / +1.0 / +0.1 at 1 / 3 / 10 / 30 ticks (none);
  the gap itself reverts at -0.069 per tick (phi .931). So yes, as in our generator. Cost: per-session PnL sd
  ~30k vs ~3.5k (min session still +53k for JSv5); over 100 live sessions the round mean's se is ~3k.
- JSv5 - JSv4 +3.8k +- 1.2k; the diffs are no base rebalancing (fees), rand capped at noise_cap 30, gentler smart
  tilt (not isolated one by one).
- nf caveat: with the constraint gone `solve` returns lam 0, so `self.red` (the quote shift) is the raw gap; the
  customer layer is untuned in nf, so read its order count as untuned.
- Real history check (29 disjoint 10-interval windows of r4_data.csv, field obvious, in-sample): nf - v4
  +1.93k +- 1.78k per 10 intervals (14/29). Gap-holding pnl 16.9k vs 13.9k (+3.0k, as on the generator), base
  exposure -1.4k +- 1.9k (sd ~9k per window). JSv5 on the same windows: 12.7k (base leg -1.1k +- 1.7k) vs v4 11.1k.
  The gap gain is real organiser behaviour; the base leg is consistent with 0 but negative in both bots and the
  regression above has the adverse sign (t +0.7-1.0), so a small adverse effect (~-1k per 10 intervals) can not
  be ruled out. Even then the net is positive.
- Notional efficiency: JSv5 6.8 bp of notional (vs JSv6_pnl); ours ~3.9 per order x 718 = ~2.8k for 0.82M = ~34 bp.
  After the net-free fix the remaining points gap to JSv5 is mostly notional (21 vs 43).

### 18b. Net-free variants of our top 3 (2026-11-02)
- `r4bots/make_nf.py` patches the frozen dqn_lo / dqn_lo_w1 / n2h_v2 (two text replacements in `hedge()`, asserted
  unique) into 7 standalone bots, saved in `r4bots/archive/variants/` and copied into `r4_teammates_bots/`:
  `_nf` = net_free "open" (bases keep what they hold, JSv5 style), `_nfh` = "hedge" (bases = -(derived exposure)
  within limits every tick = the 18 test bot; still ~$722k open), `dqn_lo_w1_nfj` = JSv4's rule (95% of the limit,
  rebalance only past 14 units, full hedge in the closing window). Exactness: dqn_lo_nfh with net_free "" reproduces
  dqn_lo (107,816.42) and as is the 18 nf run (140,416.72), live100_v2 s0-9 obvious. There: open 144.3k, nfj 140.9k.
- 47-bot field (`r4_teammates_bots/` as of 15:56: 17 old + 23 teammates' new + our 7), live100_v2_s100 s0-19,
  `results/r4/nf_field34.{log,jsonl}` (exact; 17 min at 10 jobs). Paired per session:
  | | vs its original | wins |
  |---|---|---|
  | dqn_lo_nf / dqn_lo_w1_nf / n2h_v2_nf | +30.3k / +30.5k / +30.7k (se ~5.1k) | 18/20 |
  | dqn_lo_nfh / dqn_lo_w1_nfh / n2h_v2_nfh | +25.4k / +25.5k / +25.6k (se ~4.4k) | 17/20 |
  | dqn_lo_w1_nfj | +26.0k +- 4.4k | 17/20 |
  open - hedged +5.0k +- 1.1k (16/20): hedging bases within limits costs ~5k/session here; nfj - nfh +0.5k +- 0.07k
  (19/20, the band saves base fees). dqn_lo_w1_nf - JSv5 +1.2k +- 1.0k (12/20): level.
- Points among 47: negiBasicd4 142.0, negiHybrid 138.8, **dqn_lo_w1_nf 138.0 (65/40/33)**, tps_k_nh 134.2;
  dqn_lo_w1 84.4. PnL leader negiRivalTerminal 156.2k (+5.7k +- 4.2k vs JSv5, 15/20; = JSv5-type book + full end
  limit into settlement on every derived, glide 6, final flip when |gap| > fee). Our nf bots ~4.5k +- 4.4k below it
  (6/20): the terminal handling is the next thing to copy. negi* bots carry ~7.6k per-session se (more open risk).
- `dqn_lo_w1_nft` (2026-11-02, untested): dqn_lo_w1_nf + negiRivalTerminal's terminal handling (`make_nf.py` TERM).
  Field results as a CSV in the teammates' summary format: `r4_teammates_bots/results/nf_field47_summary.csv`.

## 19. Teammates' tournament (r4_teammates_bots/results/tournament, 2026-11-02): what the top bots do that we don't
- Format: 2 groups of 24-25 then a 24-bot final, live100_v2_s100 x 100 sessions each (user's runs, all exact).
  Final points: tps_k_nh 102.3, negiBasicd4 101.9, negiRivalTerminal 100.0, negiStatArbTaker 93.6,
  r4m1_round4_volume 92.2 ... dqn_lo_w1_nf 84.4 (34/28/22, 10th), dqn_lo_nf 64.1. Nearly every strategy lands
  at 80-100: specialists (rank 1 in one category) collect the convex points; PnL ranks inside the top cluster
  (150-160k) are decided by a few k.
- PnL cluster = 7 copies of negi's InfoGap engine (JSv5-type per-product DP book, no base netting, noise_cap 1500,
  plus an informed-flow drift). Final, paired: negiBasicTw - dqn_lo_nf +3.9k +- 1.8k (61/100, paired sd 18k);
  - JSv6_pnl +4.7k +- 1.7k; JSv6_pnl - dqn_lo_nf -0.7k +- 0.6k (our nf book = the JSv5 book).
- Ablation of negiBasicTw (field obvious; `results/r4/negi_abl_{gen,hist}.*`):
  | variant | generator (30 x 100 int) | real history (29 x 10 int) |
  |---|---|---|
  | info drift off in the book (info_book 0) | -6.1k +- 3.0k (22/30 base wins) | -1.25k +- 0.76k (17/29) |
  | all info off (info_scale 0) | -6.1k +- 3.0k | -1.25k +- 0.76k |
  | noise_cap 30 (JSv5) | -0.8k +- 1.1k | -2.1k +- 1.4k |
  The whole edge is the BOOK leaning with labelled customer flow (quote-side info adds ~0). Mechanism: every
  smart/dumb RFQ (starter labels, filled or not) adds d = +-(qty/5.3)^.5 to a drift that decays over 6 intervals
  (DRIFT_REMAIN .30 .24 .21 .13 .08 .05), x 0.8 x sig_p (x2 in the top price tier), half own product, half spread
  through the shared bases by formula weight; the book's gap becomes S - 0.25 x drift. With open base exposure a
  customer fill's base legs sit unhedged, so the informed push hits the book; leaning with it pays. Positive on the
  real history too (t 1.6) with labels that were not fitted by us, so not just our generator's push model.
- Terminal handling (negiRivalTerminal - negiBasicTw): +0.47k +- 0.14k final, +0.72k +- 0.14k group B (in nft).
- tps_k_nh: same book as ours (paired sd 0.6k vs dqn_lo_nf); its quote values every RFQ at P(win) x (edge + book
  value + 4.0 per order + 4.5e-4 x notional) with a censored rival-edge survival per (base/derived, size): -1.7k
  +- 0.06k for 916 vs 146 orders (~2.2 per extra order). Orders/notional specialists (negiStatArbTaker,
  LossTaker, NotionTaker, r4m1_volume) pay 10-60k PnL; their ranks depend on the field (JSv11 5.8M notional in
  group B, 0.18M in the final).
- Built (2026-11-02): `dqn_lo_w1_nfti` = nft + negi's book lean (make_nf INFO, exact negi params, starter labels; quote
  side unchanged) and `dqn_lo_w1_nftip` = nfti + tps order value (wtp_a 0, wtp_b -4.0 per order, wtp_n -4.5e-4).
  Real history (29 x 10 int, obvious): nft - nf +0.25k +- 1.6k; nfti - nft +1.50k +- 0.81k (20/29), = negi's own
  +1.25k; nftip - nfti -87 +- 14 (`results/r4/nfti_hist.*`). Top-12 field test: `results/r4/top12_test.*`
  (`results/r4/field_top12/` = negiRivalTerminal, negiBasicd4, negiHybrid, tps_k_nh, negiStatArbTaker, negiLossTaker,
  r4m1_round4_volume, negiNotionTaker, JSv11, negiRivalMidVol, negiTitForTat, JSv5).
- Top-12 field test (50 x 100 int, live100_v2_s100 s0-49, 13 teams, exact; `results/r4/top12_test.*`, CSV
  `r4_teammates_bots/results/top12_test_summary.csv`), paired:
  | step | PnL | orders | notional | points (rank of 13) |
  |---|---|---|---|---|
  | nf | 151.9k | 839 | 1.46M | 74.9 (21/30/24) |
  | nft - nf | +0.07k +- 1.16k (25/50) | = | = | = |
  | nfti - nft | +4.69k +- 2.28k (29/50) | = | = | 91.4 (38/30/24), 3rd |
  | nftip - nfti | -3.35k +- 0.07k (0/50) | +845 (1681) | +2.87M (4.32M) | 95.3 (21/50/24), 3rd |
  Terminal handling: ~0 in our bot here (paired sd 8k: no rand neutrality adds noise); negi got +0.5k. The tps
  order value costs exactly its design price (~4.0 per extra order) and takes orders rank 1 (r4m1_round4_volume
  falls 1162 -> 801, tps_k_nh 917 -> 655). Still behind negiRivalTerminal: nfti -4.1k +- 0.8k (10/50).
- Quote-side variants of nftip (make_nf SIDE; all params, off by default; nftipb with them off reproduces nftip exactly):
  side_k (subsidy x side_k on fills AGAINST the book's wanted direction = hedge() target, or the leaned gap's sign
  at target), budget_frac/mmax/floor (subsidy budget = frac x fair PnL + floor; unspent budget scales the learner's
  limit up to mmax), wtp_n (notional value). Real history (29 x 10 int, obvious), vs nftip: side .25 +975 +- 78
  (28/29, orders -26%, notional -17%); side + notional 12 bp +867 +- 74 (orders -23%, notional -11%); notional
  alone -150 +- 26; budget 6% / 3x -69 +- 15 (weak field: the budget never binds). Fills against the book cost ~9
  per order. Top-12 field: `results/r4/side_top12.*`.
- Top-12 field, 50 x 100 int (`results/r4/side_top12.*`, CSV `r4_teammates_bots/results/side_top12_summary.csv`),
  paired vs nftip (153.3k / 1681 orders / 4.32M / 95.3 pts, 21/50/24):
  | variant | d PnL | orders | notional | points (rank of 13) |
  |---|---|---|---|---|
  | nftips (side .25) | +5.27k +- 0.22k (50/50) | 693 | 1.33M | 85.8 (38/24/24) |
  | nftipb (budget 6%, 3x) | -1.98k +- 0.14k (0/50) | 1918 | 6.30M | 100.9 (21/50/30) |
  | **nftipn (side .25 + notional 12 bp)** | **+3.21k +- 0.22k (49/50)** | 906 | 4.50M | **104.4 (38/43/24), 1st** |
  | nftipn without the side rule | -7.38k +- 0.15k (0/50) | 2229 | 12.40M | 97.9 (5/50/43) |
  Field leaders: negiRivalTerminal 100.0, negiHybrid 92.9-106.5 (moves with our PnL rank). Fills against the book
  cost ~5.3k per session for ~990 orders (~5.3 each). The side rule turns the notional value into notional at
  ~6.5 bp (nftipn - nftips: -2.06k for +214 orders, +3.17M) while PnL stays above nftip.
- Extreme-bidder stress test (2026-11-02, quick: 4 sessions x 100 int, s0-3, 4 jobs beside another run; exact;
  `results/r4/extreme_x{2,5,10}.*`, rivals in `results/r4/field_x*`): one bidder quoting EVERY RFQ at m x nftip's
  base limit (-(4.0/qty + 4.5e-4 x price) per unit), no gap engine (it loses ~3M, mostly penalties, so it could not be
  eligible live); x2 field also has tps_k_nh. Per session:
  | field | nftip | nftipb | nftipn | nftipnb |
  |---|---|---|---|---|
  | x2 | 0 orders | 408 orders, 0.68M, -3.9k +- 0.5k | 24, 0.65M, -0.4k | 308, 4.07M, -4.6k +- 0.6k |
  | x5 | 0 | 0 | 0 | 28, 0.74M, -2.1k |
  | x10 | 0 | 0 | 0 | 0 |
  tps_k_nh wins 0 in x2. The budget's 3x lifts us past a 2x bidder on ~8% of RFQs; nftipnb's 12 bp x 3 on the
  book's side beats a 5x bidder on a few expensive large RFQs. Engine PnL on s0-3: ours 127.7k vs tps_k_nh 145.4k
  (4 sessions, per-session sd ~19k: noise; 50-session paired was +3.0k +- 2.7k for us).
- IMC history (r4_data.csv, in-sample), field = r4_teammates_bots as of 2026-11-02 23:30 (23 bots):
  100-int windows 0/1000/1997 (`results/r4/imc_hist100.*`): JSv14_pnl 125.0 (172.2k), nftipb 118.6 (159.0k, 1107
  orders, 6.25M), nftipnb 114.7, negiStatArbTaker 103.8, ... nftip 98.9, nftipn 88.2 (165.2k). Our PnL is ~7k below
  the PnL leaders (JSv14_pnl, negi*) on real data. 29 x 10-int (`imc_hist10.*`): nftipb 115.0 first.
- nftipnb budget_mmax 3.5 vs 3.0 (live100_v2_s100 s0-9, same 23-bot field; `results/r4/pnb_m35.*`): -251 +- 158 PnL
  (2/10), +17 orders, +0.21M notional; points 110.8 vs 107.1 (swaps the notional rank with nftipb in the field).
- Submission candidate `submit/r4_final/fial/1960_round4.py` = nftipb byte-identical; kit pre-flight passes (with a
  derived rules file), 1 live_v2 session through run_r4 (real kit): +18.1k, 0 late / rejects / penalties.

## CORRECTION from the real R4 logs (2026-11-04)
The starter's customer labels were right: the informed six are AU3P, WX2F, ZE1K (smart) and CJ4N, DQ2W, RT3B (dumb), min-norm form, 200 ticks, kappa ~.0075 bp/unit/tick (|t| 21-25 in live). Sections 16-17 (ZE1K, AU3P, SF7C, CJ4N with the sign form) are wrong. The submitted bot nevertheless carried the right six labels, at quarter strength and with the bases never traded. Details: ROUND5_FINDINGS.md section 12.
