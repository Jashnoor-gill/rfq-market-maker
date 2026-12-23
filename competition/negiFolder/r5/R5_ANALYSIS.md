# Round 5 analysis (stage 1: structure vs R4, format change, customers)

Source: `r5_data.csv` (3,001 rows = 300 intervals x 10 updates, 300 products), `r5_rfqs.csv` (30,000 RFQs), `r5_settlement_rules.csv`, `PRODUCT_SPECS` in `r5_exchange.py`.
History is ONE simulated path: treat levels as illustrative, behaviours as the signal. R4 numbers are from `R4_QUANT_CONTEXT.md` / the R4 analysis log, and the R4 columns below were recomputed with the same script as R5.

## A. SUMMARY TABLE: what changed from R4 to R5 (one place; details in the numbered sections)
| area | R4 | R5 | consequence for the bot |
|---|---|---|---|
| Live format (stated) | 50 RFQs x 100 intervals x 100 sessions | **150 RFQs** x 100 intervals x **1,000 sessions** (kit history has 100 RFQs/interval) | 1.5x load vs history; mean PnL far less noisy; compute time per call matters |
| Products | 200 (30 base, 170 derived, 30 rand) | **300 (50 base, 250 derived, 50 rand)**, depth up to 12, up to 39 bases/product | bigger weight matrix; more base-netting pressure |
| Limits / fee / penalty | limit 5 on 43% of products; penalty to 199/unit | limit 5 on **44%**; prices to 184k; penalty to **578**/unit | per-product size caps matter more |
| Price process | martingale bases, Gaussian, AR(1) gap 0.93, rand midpoint in price | **same** (sec 3c) | R4 exchange engine transfers |
| Base autocorrelation | none | **small positive** (VR50 1.08, p<0.01, OOS R2 0.1%) (sec 3d) | ignore or tiny capped tilt |
| Customer labels | given (`CUSTOMER_TYPES`) | **not given; 12 new IDs; must be inferred** | estimate per customer offline (sec 3f) |
| Informed share | 3 smart, 3 dumb, 6 normal; effect +-0.25 vol, visible after ~5 intervals, hit rate 51% | about **4 smart, 4 dumb, 4 normal**; effect **+-0.4 to 0.6 vol**, builds from RFQ creation, half done at match, plateau by 2 intervals | adverse selection is first-order; quote skew per customer |
| Strength inside a type | same (R4 test) | **mostly the same inside a type; two real exceptions**: XF7A is slow (dumb, near 0 at h20, same as the others by h40) and UD5M is probably weaker (smart). TC8R/BL2Y/PG1H and YK3S/VN9G/MW1V are not distinguishable (sec 3k). The 0.88 split-half corr in sec 3f is mostly the class differences | pool the table: one row per class, UD5M reduced, XF7A slow; per-customer edge is mostly noise |
| Size dependence | none seen | **yes**: about 0.08 vol per lot (qty 2/4/10: +0.16/+0.44/+0.85 vol aligned), placebo flat (sec 3f) | skew must scale with quantity |
| Where the move lands | base-implied part | **same**, permanent (sec 3e) | informed RFQ = signal on the bases |
| Who is exposed | carried positions only | **also the match price itself** (half the move is pre-match) | quote on expected match-time price |
| Volume/order points | cost PnL | **dumb flow can earn them with positive edge** | selective volume governor |
| Demo | customer limit U(0.05,0.25) absolute | same | demo fill rates unrepresentative |

## 0. Format: R4 vs R5 (stated by the team) vs what the kit demo contains
| | R4 live | R5 live (stated) | R5 kit history / demo |
|---|---|---|---|
| Intervals / session | 100 | 100 | 300 intervals of history |
| RFQs / interval | 50 | **150** | **100** (30,000 / 300) |
| Sessions | 100 | **1,000** | n/a |
| RFQs / session | ~5,000 | **~15,000** | n/a |
| Products | 200 | **300** | 300 |
| RFQs per product per session | ~25 | ~50 | ~33 per 100 intervals |
| Customers | 12, labelled smart/dumb/normal | **12 new IDs, NO labels** | 12 new IDs |
Notes:
- The kit history has 100 RFQs/interval, not 150. Live load is 1.5x the history: fills, simultaneous-fill risk and call time all scale with it. Use `--rfqs 150` style stress when testing; time `quote()` at 150 orders x 300 products (limit 1 s, 200 actions per callback, 500 msg/s).
- 1,000 sessions instead of 100: the average PnL is far less noisy (sd of the mean shrinks about 3.2x), so ranking is decided by small edges. Per-session luck matters much less than expected value per session; the positive-PnL gate is easier to pass for a bot with a small true edge.
- Scoring tier is still "Moderate" (R5 = 1,000 points: PnL 1,000 + volume 500 + orders 500, volume/orders only for positive average PnL).

## 1. Structure vs R4 (recomputed, same script on both files)
| | R4 | R5 |
|---|---|---|
| Products / bases / derived | 200 / 30 / 170 | 300 / 50 / 250 |
| Formula rows with `rand` | 30 | 50 |
| Depth histogram (derived) | max 12, d1 = 49 | max 12, d1 = 77, long tail (d8-d10 about 15, 12, 12) |
| Bases per derived (median / max) | 5 / 26 | 6 / 39 |
| Derived with a negative weight / a constant | 91 / 126 (this parser; R4 log says 37 / 67, parser difference, not important) | 157 / 178 |
| Gap lag-1 autocorrelation, median (q10-q90) | 0.931 (0.923-0.939) | **0.933 (0.923-0.941)** |
| Gap sd, median | 0.41 | 0.64 (deeper chains) |
| Base return correlation: mean / sd vs noise sd | -0.0003 / 0.018 vs 0.018 | 0.0009 / 0.019 vs 0.018 |
| Corr of pair-correlations, two halves | -0.002 | 0.023 |
| Base lag-1 autocorr (mean) | 0.001 | 0.006 |
| Base variance ratio at lag 50 (median) | 0.99 | 1.08 (range 0.82-2.24; one or two bases above 1.5 would need a check) |
| Vol, first vs second half | 0.99 | 1.00 |
| Limit tiers (settlement limit: n products) | 5:86, 10:24, 15:15, 20:4, 25:41, 50:30 | 5:131, 10:28, 15:24, 20:11, 25:56, 50:50 |
| Fee / tick / lot | 0.01-0.05 / 0.01 / 1 | 0.01-0.05 / 0.01 / 1 |
Reading:
- Same price model, bigger: gap behaviour is unchanged (AR(1) about 0.93, half-life about one interval), bases are independent martingales. The R4 engine (formula fair value on bases + midpoint, gap recycling, base netting) transfers. Nothing in R5 history shows lead-lag, changing correlations or trend, despite the tier text.
- 44% of R5 products (131/300) are limit 5 (R4: 43%). Price max is about 184,000 (R4: about 20,000): penalties go to 578 per unit (P273). Per-product size caps and base-leg caps matter even more.
- Base capacity is scarcer per unit of customer flow: 50 bases, but 150 RFQs/interval on 250 derived products means more base netting pressure than R4 (re-run the hub-base test, see section 3).
- Deeper chains (long tail to depth 12, up to 39 bases) mean larger gap noise and larger rand propagated risk; entry cost grows with the number of legs.

## 2. Customers: the biggest change vs R4
R5 does NOT label customer types (R4 had `CUSTOMER_TYPES`: smart/dumb/normal). The roster is 12 new IDs: BL2Y, EK6B, JH4X, LR8E, MW1V, PG1H, QS3Z, TC8R, UD5M, VN9G, XF7A, YK3S. The R4 labels do not apply.

Roster facts: about 2,400-2,600 RFQs each (100 per interval, about 8 per customer per interval), all 300 products covered, quantity uniform on {2,4,10}, sides 50/50.

Test (cheap, one pass): mean forward move of the product price after the RFQ, signed in the customer's favour (smart > 0, dumb < 0), in units of the product's one-update sd; h = updates after the interval start (10 updates = 1 interval); t-stat from 10-interval block clustering.

| customer | h5 | h10 | h20 | h50 | h100 | read |
|---|---|---|---|---|---|---|
| TC8R | +0.160 (4.2) | +0.359 (5.4) | +0.635 (8.4) | +0.474 (3.6) | +0.418 (2.2) | smart, strongest |
| BL2Y | +0.144 (3.4) | +0.333 (4.5) | +0.566 (6.0) | +0.463 (3.4) | +0.572 (3.0) | smart |
| PG1H | +0.135 (3.6) | +0.232 (4.5) | +0.400 (4.7) | +0.402 (2.8) | +0.426 (1.9) | smart |
| UD5M | +0.104 (2.7) | +0.144 (2.6) | +0.284 (3.5) | +0.354 (2.9) | +0.441 (2.3) | smart (weaker) |
| QS3Z | +0.067 (1.9) | +0.086 (1.3) | +0.111 (1.1) | +0.208 (1.6) | +0.088 (0.6) | maybe mildly smart, unclear |
| YK3S | -0.198 (-4.4) | -0.291 (-4.7) | -0.503 (-5.5) | -0.515 (-3.7) | -0.776 (-3.4) | dumb, strongest |
| MW1V | -0.033 (-0.8) | -0.101 (-1.7) | -0.442 (-4.7) | -0.528 (-4.0) | -0.508 (-2.4) | dumb (slower to appear) |
| VN9G | -0.120 (-3.1) | -0.279 (-4.3) | -0.548 (-6.2) | -0.274 (-2.1) | -0.006 (0.0) | dumb at 1-5 intervals, fades by h100 |
| XF7A | -0.035 (-0.6) | -0.057 (-0.8) | -0.049 (-0.5) | -0.376 (-2.7) | -0.259 (-1.3) | dumb at long horizon only (weak) |
| EK6B, JH4X, LR8E | within +-0.18 at h50, |t| < 1.3 | | | | normal |

Joint tests at h50: heterogeneity across the 12 customers Q = 3,899, permutation p = 0.003 (customer IDs shuffled within interval, 300 draws); max |z| 26.5, p = 0.007. The pooled mean over all customers is +0.008, i.e. informed and anti-informed flow cancel.

Versus R4 (same method, but R4's own estimates came from the longer log): R4 effects were +0.2-0.35 vol at h50-100 with nothing below h10 (hit rate about 51%). R5 effects are **2-3x bigger and visible within one interval**: +0.1 to +0.36 vol at h5-h10, peaking near h20 (about +0.4 to +0.64 vol for the strongest), then flat or fading for some (VN9G). This is a faster, bigger information effect. (CORRECTED in section 3e: most of it lands BEFORE the match at h10 and is visible in the price while we quote; the part after the match is about +0.2 vol, and an immediate hedge avoids most of that.) First guess: type structure is probably the same three kinds (smart, dumb, normal), but the strengths differ per customer, so one-level-per-type (R4 conclusion) must be re-tested.

Caveats: one path; no dose-response or split-half test yet; effect on derived products is not yet split into "base-implied move" vs "gap residual" (R4: information landed in the base-implied part); the roster is "fixed across history and sessions" only if the organisers say so for R5 (R4 docstring did).

## 3. What I think changes for R5 (hypotheses, ranked)
1. **Customer toxicity is now the first-order quoting problem.** At about +0.3 vol within 1 interval for three or four customers, quoting them the R4 fair edge (0.0-0.1 vol) loses money on carried and even on quickly hedged fills (one-update exposure: about 0.1-0.15 vol of adverse move already at h5). Plan: estimate a per-customer signed edge in vol units (this file's table, shrunk), widen sharply for TC8R, BL2Y, PG1H, UD5M, tighten for YK3S, MW1V, VN9G (they pay you), neutral for the rest. Verify with split halves before trusting (stage 2).
2. **Customer volume/order points are now partly "free money":** dumb flow (about 3/12 of RFQs, plus weaker XF7A) is worth winning at a negative edge: price through mid by up to the measured drift minus a safety margin and still earn. Smart flow: decline or quote wide. In R4 the volume/orders points cost PnL; in R5 a customer-selective policy can buy volume and orders with positive expected PnL.
3. **Gap recycling remains the main exchange PnL source** (same AR(1), more products, more depth). More products + 1,000 sessions favour a systematic, low-edge, high-capacity-use engine. Per-product capacity (131 limit-5 products) and base-leg capacity (50 bases, 39-base chains) are the binding constraints; re-run section 10/12/14 style recycling sims for 300 products (needs a decision from you, see below).
4. **Compute:** 300 products x 150 RFQs/interval with a 1 s call limit and calls after every price update. Keep expanded weights as a (300 x 50) numpy matrix; precompute everything; no per-RFQ loops over products.
5. **Demo limits are not representative:** `limit_offset ~ U(0.05, 0.25)` in absolute price units (same as R4 demo); with prices up to 184k and vol up to hundreds per update, demo fill rates on expensive products tell nothing about live. The PS says the live limit is "max distance from the exchange price", possibly proportional (the 0.158*X example). Unknown.

## 3b. Stage 2: joint (distributed-lag) re-test of the customer table
Why: the per-customer markout in section 2 is "independent": each RFQ is scored alone against the next h updates. A product gets an RFQ about every 3 intervals and each customer sends about 8 RFQs per interval, so windows overlap and one customer's flow on a product is credited with another customer's move; t-stats are inflated. The joint test regresses each product's price change in an interval (in one-interval sd) on ALL 12 customers' signed RFQ counts at lags 0-4 at once (300 products x 295 intervals, errors clustered in 10-interval blocks). Script `r5_joint.py` (2 s run).

Cumulative effect over 5 intervals per signed RFQ (one-interval sd; x3.16 for one-update vols), split halves, and lag 0 (the interval of the RFQ itself, visible before our first hedge):
| customer | full (t) | half 1 | half 2 | lag 0 (t) | read |
|---|---|---|---|---|---|
| TC8R | +0.156 (4.0) | +0.200 | +0.120 | +0.116 (5.5) | smart |
| BL2Y | +0.150 (3.4) | +0.138 | +0.147 | +0.107 (4.6) | smart |
| PG1H | +0.126 (2.4) | +0.182 | +0.084 | +0.073 (4.4) | smart |
| UD5M | +0.114 (2.6) | +0.086 | +0.121 | +0.048 (2.7) | smart (weaker) |
| QS3Z | +0.075 (1.8) | +0.031 | +0.121 | +0.030 (1.4) | unclear |
| JH4X, LR8E, EK6B | +0.045, +0.001, -0.054 (|t| < 1.3) | | | ~0 | normal |
| XF7A | -0.120 (-3.5) | -0.183 | -0.065 | -0.020 (-0.8) | dumb, slower |
| MW1V | -0.170 (-3.7) | -0.190 | -0.189 | -0.034 (-1.9) | dumb |
| YK3S | -0.161 (-4.1) | -0.185 | -0.172 | -0.092 (-4.6) | dumb |
| VN9G | -0.078 (-1.8) | -0.068 | -0.091 | -0.086 (-4.0) | dumb, fast then fades |
Findings:
- The joint test CONFIRMS the independent test: same 4 smart, same dumb set (XF7A now clearly dumb), same normals. Order of strength matches.
- Split-half correlation of the 12 customer effects = 0.88 (R4 per-customer was 0.12-0.44). In R5 customer-level strengths are stable, so unlike R4 we may price per customer, not per type.
- No reverse causality: signed move BEFORE the RFQ is about 0 for every customer (|mean| <= 0.03 sd).
- Strength differs inside a type (smart 0.114-0.156, dumb 0.078-0.170), so "one level per type" (R4 section 14) is NOT assumed here.
- Lag 0 matters: TC8R/BL2Y/PG1H move price about 0.07-0.12 sd (0.2-0.4 vol) in the same interval; YK3S/VN9G -0.09. (CORRECTION: I wrote here that this is what hedging cannot avoid. Wrong: the same-interval move happens BEFORE the match and is visible in the price while we quote; see 3e.)
- Not yet done in either test: residualising the predictable gap reversion for derived RFQs (R4 did), base vs derived split, size effect, linear additive assumption (several customers on the same product in one interval are summed).

## 3c. Stage 3: is the R5 exchange data itself different from R4? (same tests on both files, customers excluded)
Scripts `r5_px.py`, `r5_vr.py`.
| test | R4 | R5 | verdict |
|---|---|---|---|
| time step / structure | 0.5 s, 3,001 rows | same | same |
| return scale | additive; sd/price 0.0032; log-sd vs log-price corr 0.84 | 0.0034; 0.85 | same |
| base drift (t of mean return, sd across bases) | 1.12 (max 2.2) | 1.00 (max 2.8, 50 bases) | none |
| base kurtosis (median / max) | 3.09 / 3.25 | 3.07 / 3.25 | Gaussian, no jumps |
| max return, share above 4 sd | 4.6 sd, 0.009% | 4.4 sd, 0.005% | none |
| vol clustering, lag-1 autocorr of abs return | 0.006 | 0.009 | none |
| vol by position in interval, by sixth of history | flat | flat (0.98-1.02) | no seasonality, no regime shift |
| variance ratio at 10 / 50 / 100 updates (median over bases) | 0.99 / 0.99 / 0.97 | **1.03 / 1.08 / 1.09** | small excess in R5 (see below) |
| gap autocorrelation by depth 1-2 / 3-5 / 6-12 | 0.932 / 0.932 / 0.930 | 0.933 / 0.931 / 0.934 | same |
| gap convergence beta (derived leg / basket leg) | -0.070 / -0.003 | -0.064 / +0.003 | same: only the derived price converges |
| gap mean / sd (p90) | 0.17 | 0.16 | midpoint in price, same as R4 |
| gap sd first vs second half | 1.01 | 0.97 | stationary |
| correlation of derived return with its base basket (median) | 0.985 | 0.985 | derived products add no vol of their own |
| gap-innovation correlation across products | 0.016 | 0.028 | small, from shared nodes |
Verdict: the price process is the same model as R4 (martingale bases, Gaussian, no jumps/regimes/seasonality; AR(1) gap about 0.93 independent of depth; `rand` midpoint already in the price). No trend, no lead-lag, no changing correlations in the released history.

The one difference: base variance ratios are slightly above 1 in R5 (median 1.03 at 10 updates, 1.08 at 50). Sampling sd of the median over 50 independent bases is about 0.01 at lag 10 and 0.03 at lag 50, so this is about 3 sigma: a mild positive autocorrelation of base returns (about +0.01 to +0.03 per step), economically tiny. Customer flow does NOT explain it: customer RFQ flow (lags 0-4, all 12 customers) explains only 0.2% of the variance of interval price moves, removing it leaves the interval-level variance ratio unchanged (1.029 -> 1.026 at 2 intervals, 1.025 -> 1.022 at 5), and the per-base excess does not correlate with informed flow volume on that base (0.12). Treat it as an unexplained small effect to watch, not a signal to trade (a +3% variance excess is smaller than any fee).
So: price dynamics are essentially R4's; the one big R5 change is customer informativeness (section 2/3b), and it is a very small share of total price variance (0.2%) that is nevertheless statistically solid and large relative to the quote edge.

## 3d. Stage 4: stress test of the base autocorrelation excess (scripts `r5_ac.py`, `r5_oos.py`)
Why: section 3c used a rough standard error. Redone with simulated nulls, split halves, shape of the autocorrelation, and an out-of-sample (OOS) fit. R4 is the control.
| test | R4 (30 bases) | R5 (50 bases) |
|---|---|---|
| median VR at 10 updates: observed vs iid-Gaussian null (sim p) | 0.988 vs 0.996 (p 0.73) | **1.029 vs 0.996 (p 0.004)** |
| median VR at 50 updates (sim p) | 0.995 vs 0.975 (p 0.28) | **1.082 vs 0.975 (p 0.001)** |
| whole-interval block permutation, VR50 (p) | 0.995 vs 0.992 (p 0.45) | **1.082 vs 1.018 (p 0.007)** |
| sum of mean autocorr lags 1-10 (se) | 0.022 (0.011) | **0.049 (0.008)** |
| first half / second half, median VR10 | 1.000 / 1.001 | **1.022 / 1.028** (both halves) |
| bases with VR50 > 1 | 47% | 64% (broad, not a few outliers) |
| shuffle update order inside each interval, VR10 | falls 0.988 -> null 1.001 | unchanged (1.029 vs 1.029) |
| beta: next-interval move on last-interval move (sd-scaled), full / half1 / half2 | 0.014 (se 0.011) / 0.024 / 0.004 | **0.034 (se 0.008)** / 0.028 / 0.039 |
| OOS R2 (fit one half, score other) / sign hit rate | about 0 / 50.0-50.4% | 0.0007-0.0014 / 50.3-51.7% |
Reading:
- The R5 excess is statistically real on this path (p 0.001-0.007 under three different nulls), appears in both halves, is broad across bases, and sits at lags 1-6 updates and between consecutive intervals (shuffling within an interval does not touch it; shuffling whole intervals does). R4 shows nothing comparable (beta 1.3 se, halves disagree).
- It is tiny: next-interval move is about +0.03 x the last interval's move. Typical last-interval move is about 3 one-update sds, so the predicted next-interval drift is about 0.1 vol with a hit rate of about 51%, OOS R2 of 0.1%. That is the same order as the fee (about 0.03 vol on bases) and far below the gap edge. Not a strategy; at most a small tilt of the fair value (about +3% of the recent interval move) when quoting bases.
- Customers do not explain it (section 3c: flow explains 0.2% of variance and removing it leaves the VR unchanged), so the cause is unknown. It could be a property of this released path or of the R5 price generator; with one path I cannot tell. Do not hard-code it with confidence; if used, cap it.
- Confidence: high that the excess exists in the released file; moderate that live sessions share it (one path, same generator "model" per the PS); low that it is worth money.

## 3e. Stage 5: remaining customer checks (script `r5_cust2.py`; independent markouts from RFQ creation, vol units, dumb sign-flipped so + = as the label predicts; smart = TC8R, BL2Y, PG1H, UD5M; dumb = YK3S, MW1V, XF7A, VN9G; normal = EK6B, JH4X, LR8E, QS3Z)
Timeline. RFQs are matched at the interval boundary (h = 10 updates after creation), fills are known one update later.
| h (updates) | smart (t) | dumb (t) | normal (t) |
|---|---|---|---|
| 1 | +0.026 (3.3) | +0.013 (1.5) | +0.001 |
| 2 | +0.052 (3.8) | +0.048 (3.7) | +0.012 |
| 3 | +0.091 (5.7) | +0.079 (4.2) | +0.008 |
| 5 | +0.136 (7.8) | +0.098 (4.3) | +0.032 |
| **10 (match)** | **+0.267 (9.1)** | **+0.183 (4.5)** | +0.018 |
| 20 | +0.472 (13.4) | +0.388 (6.8) | +0.035 |
| 50 | +0.423 (6.8) | +0.424 (5.8) | +0.024 |
- The move builds roughly linearly from creation, reaches about half by the match price (h10) and plateaus by h20 (no reversal by h50). Smart and dumb are about equal in size at the plateau (0.42 each), unlike a "dumb is smaller" asymmetry.
- Implication: about +0.27 vol (smart) / +0.18 (dumb) has already happened in the price by match time and is visible to a bot that re-quotes on every update; a further +0.2 vol arrives AFTER the match (h10 to h20). The part we cannot avoid even with an immediate hedge is only the h10->h11 step (about +0.03 vol). So: (a) quote smart/dumb RFQs against the EXPECTED match-time price (current price plus the expected remaining move to h10), not the creation-time price; (b) hedge or flatten smart-fill positions at once, since a carried smart fill pays about +0.2 vol more; (c) carrying dumb-fill positions earns about +0.2 vol more.
Where the move lands:
- Derived RFQs: price +0.458 vs base-implied (formula) +0.465 at h20 (+0.439 vs +0.453 at h50): the move is in the underlying bases, a permanent shift, not the gap. Base RFQs: +0.291 / +0.347 (smaller than derived in vol units; the same shock hits several bases).
Dependence on the product:
- Expensive products carry more (price tercile low/mid/high at h20: +0.26 / +0.42 / +0.61, in vol units), like R4 but stronger. Price, chain depth and limit tier are collinear, so I cannot separate them.
Size:
- Strong dose-response, unlike R4: aligned move at h20 by quantity 2 / 4 / 10 = +0.15 / +0.43 / +0.71 (about 0.07-0.11 vol per lot, close to linear in quantity). A qty-10 smart RFQ costs about 0.7 vol of adverse move if carried 2 intervals; a qty-2 only 0.15. The quote edge for informed customers must scale with quantity.
Per customer, h20 (vol units; halves 1-150 / 151-300; base-implied for derived RFQs):
| customer | full | half 1 / half 2 | derived base-implied |
|---|---|---|---|
| TC8R | +0.635 | +0.630 / +0.640 | +0.723 |
| BL2Y | +0.566 | +0.599 / +0.533 | +0.640 |
| PG1H | +0.400 | +0.405 / +0.395 | +0.465 |
| UD5M | +0.284 | +0.183 / +0.382 | +0.208 |
| YK3S | -0.503 | -0.506 / -0.501 | -0.491 |
| VN9G | -0.548 | -0.601 / -0.490 | -0.554 |
| MW1V | -0.442 | -0.381 / -0.505 | -0.542 |
| XF7A | -0.049 | -0.106 / +0.008 | -0.088 |
| EK6B, JH4X, LR8E, QS3Z | -0.08, +0.06, +0.05, +0.11 | unstable | ~0 |
- Eight customers are informed with stable halves (TC8R, BL2Y, PG1H, YK3S, VN9G, MW1V solid; UD5M noisier). XF7A is SLOW: nothing at h20, -0.38 at h50 (independent test), -0.26 at h100, -0.12 cumulative in the joint test, so classify it by a long-horizon markout (effect after about 3-5 intervals), not h20. QS3Z is a weak maybe-smart (+0.11 at h20, +0.075 joint), treat as normal for now.
- Confidence: high on the sign of the 7 solid customers and on the size dose-response (each of 7 customers separate, both halves; n about 6,600 per qty). Moderate on exact magnitudes (one path).

## 3f. Stage 6: how the customer classification was made, why I trust it, and the size (lot) effect
Nothing was given. The classification is inferred from the price data only. Procedure:
1. **Definition (from the R4 kit's own wording):** smart = price moves in the customer's favour after the RFQ (up after BUY), dumb = against, normal = no effect. So the test statistic is the forward price move after each RFQ, multiplied by +1 for BUY and -1 for SELL, divided by the product's one-update sd (so cheap and expensive products are comparable). Averaged per customer.
2. **Three independent views must agree:** (a) per-RFQ markout at h = 1-100 updates (section 2, 3e); (b) joint regression of each product's interval move on all 12 customers' signed flow at lags 0-4, which fixes the overlap/double-counting of (a) (section 3b); (c) halves: intervals 1-150 vs 151-300.
3. **Controls that could have produced a false positive:** reverse causality (price move BEFORE the RFQ is about 0 for all customers, so they are not just chasing moves); placebo (the 4 normal customers show no effect and no size slope); permutation (customer IDs shuffled within each interval: heterogeneity p 0.003, max-|z| p 0.007; quantities shuffled within customer-interval: p 0.003); aligned with R4's finding that the effect lands in the base-implied part, not in the gap.
4. **Rule used for labels:** smart/dumb if the sign is the same in (a), (b) and both halves and |t| > 3 in (b) or (a). Normal = no effect detected.
Why I think it is right: 8 customers pass all checks with effects of 0.3-0.65 vol (t 4-13), the effect is monotone in time (builds then plateaus), the sign never flips between halves for the 7 solid ones, and the sign pattern is balanced between smart and dumb (unlikely to be a generic artifact).
What this does NOT prove: (i) these are labels I inferred, not the organisers'; the true generator might have a continuous "informedness" per customer instead of 3 types; (ii) "normal" means no effect detected; per-customer se at h20 is about 0.1-0.2 vol, so a true effect below about 0.25 vol could hide (QS3Z at +0.11 is the borderline); (iii) UD5M and XF7A are less certain; (iv) one path, so magnitudes carry about +-30% uncertainty; (v) 12 customers x several horizons = multiple tests, but the solid 7 have t > 4 so survive any reasonable correction.

**Size (lot) effect, aligned move at 20 updates, vol units:**
| customer | q2 | q4 | q10 | slope per lot |
|---|---|---|---|---|
| TC8R (smart) | +0.21 | +0.56 | +1.11 | +0.112 |
| BL2Y (smart) | -0.04 | +0.63 | +1.11 | +0.144 |
| PG1H (smart) | +0.00 | +0.25 | +0.97 | +0.120 |
| UD5M (smart) | +0.36 | +0.37 | +0.12 | -0.029 (no size effect) |
| YK3S (dumb) | +0.08 | +0.37 | +1.03 | +0.119 |
| VN9G (dumb) | +0.21 | +0.51 | +0.94 | +0.091 |
| MW1V (dumb) | +0.33 | +0.37 | +0.62 | +0.035 |
| XF7A (dumb, slow) | -0.06 | -0.34 | +0.26 | +0.040 |
| normal, placebo | around 0 | around 0 | QS3Z +0.35, JH4X +0.30 | +0.01 to +0.06 (pooled 0.022, se 0.017) |
Pooled over the 7 informed customers: aligned move = 0.051 + 0.081 x qty (slope t = 7.6; permutation p = 0.003; same in both halves: qty 2/4/10 = +0.16/+0.47/+0.78 and +0.17/+0.41/+0.91). The effect is about proportional to lots (intercept small), strong in TC8R, BL2Y, PG1H, YK3S, VN9G (about 0.09-0.14 per lot), weak or absent in UD5M and XF7A, MW1V.
Caution: the earlier statement "close to linear" is roughly right but q4 is above the straight line for some; I would fit per-customer slope x qty, not a table. Two normal customers (QS3Z, JH4X) show +0.3 at qty 10 only; could be noise (se 0.14-0.22) or a weak informed type that only shows at size. Do not rely on size for UD5M or XF7A.
Bot implication: edge_vol(customer, qty) = sign x (a_c + b_c x qty) x vol(product), with the b_c above for the 5 solid customers; half of it applies to the match price, the rest to the carry.

## 3g. Note on a message that claimed a simulation result
A pasted message described a completed gap-recycling simulation (PnL +$38k average, files `simulate_r5_gap_recycling.py` and `r5_gap_simulation_results.csv`). Those files do not exist in this workspace and I did not run that simulation; none of those numbers come from my work. Do not use them. The simulation in section 4 is still to do.

## 3h. Stage 7: validation against the literature and the repo, and an honest status of what is done
**Repo check.** The kit's `rfq/` engine, `kit/` and `r5/` files contain NO code that generates customer informedness (grep for smart/dumb/informed/drift/impact finds only the R4 label table). The effect is baked into the history or applied by an organiser-side generator, so I cannot read the mechanism from code; the classification stays inferred. The GitHub results for this kind of competition are IMC Prosperity repos (a different game: order-book algos); I did not read them and they say nothing about this RFQ dealer setting.
**Literature (read abstracts/pages only, not full papers):**
- Hasbrouck (1991) and the time-varying extension (arXiv 2212.12687): information content = cumulative impulse response of price to signed trades, sign-only models, lags grouped (1, 2-10, 11-100). My joint regression (3b) is a simplified version of that idea (linear, no own-return lags, no buy-probability model). It is consistent in spirit, not a replication. That literature says size adds little beyond sign in equities; this data shows a strong, permutation-tested size effect (3f), so here the data overrides the equity prior, but it is worth confirming if the live generator is the same.
- Lo and MacKinlay (1989): variance-ratio test works under heteroskedastic random walks; I used a simulated iid null plus interval-shuffle permutation, which fits their Monte Carlo spirit. I did not confirm their finite-sample standard-error advice from the full paper.
- RFQ client toxicity (arXiv 2605.30643): toxicity = expected RESIDUAL markout after removing factor/carry/mean-reversion components, otherwise sophisticated but non-toxic clients are misclassified. That paper does NOT describe shrinkage/hierarchical estimation, so it does not support the "partial pooling" step by itself; and in R5 it is not needed (the within-type spread is real and halves agree at 0.88).
**Residualisation check (done now, `r5_resid.py`):** for derived RFQs I removed the predictable gap-reversion drift ((rho^h - 1) x gap at RFQ) from each markout. The aligned effects barely move (h20: TC8R +0.723 to +0.697, BL2Y +0.600 to +0.604, YK3S +0.496 to +0.480, VN9G +0.569 to +0.566, MW1V +0.504 to +0.515). Customers also do not trade on the gap (mean signed gap at RFQ within +-0.034 vol for all 12). So the classification is not an artefact of gap reversion.
**Status of the analysis**
| part | status | trust |
|---|---|---|
| Price/exchange process (structure, martingale bases, AR(1) gap, rand midpoint) | done, same tests as R4 | high |
| Base autocorrelation | done, stress tested | real in file, not tradable |
| Customer classification, timing, per-customer size slope | done (independent + joint + halves + placebo + permutation + gap-residualised) | high on 7 customers, moderate on UD5M, XF7A, QS3Z |
| Gap edge as MONEY (recycling with fees, limits, penalties, 150 RFQs) | NOT DONE; only the gap's statistical behaviour is verified | no number yet; R4 numbers are priors |
| Base-netting / hub load with 300 products | NOT DONE | unknown |
| Fill probability vs competitors, live customer limit | cannot be done from history | unknown |
| `rand` risk on held positions, final-window cut-down | NOT DONE | unknown |

## 3i. Stage 8: what else the exchange CSV alone contains (`r5_misc.py`)
Checked after the question "is everything inferable from the exchange file already inferred?". Remaining details, all small:
- `price_version` is just a row counter 1..3001 (no information). `time_s` steps 0.5 s; row 301 is the terminal row. Prices change on every row for every product (0.01% zero changes), so there are no stale or frozen quotes in the file.
- Prices in the file are NOT on the 0.01 tick grid (unrounded), so the history contains no rounding noise; live exchange prices may be rounded to the tick, which adds up to 0.005 of noise to every gap on cheap products (negligible except bases near 50).
- Cross-section: one-update sd is proportional to the product's price level (log-log slope 1.02, corr 0.85); relative vol per update ranges 0.19%-0.49% across bases (median 0.33%). Within a product vol is flat over time (section 3c). So size and edges in vol units per product, never in a global price amount.
- The gap starts at 0 at row 0 for 295 of 300 products (the other 5 are within 0.003 of their gap sd; the earlier wording 'exactly 0' was too strong; history built at the formula) and builds to its stationary size (|gap| about 0.6-0.7 of its sd) in about 20-50 updates. If live sessions start the same way, the first 2-5 intervals carry little gap edge (in R4 the same, dilutes edge over 100 intervals).
- Gap innovations are independent of the basket move (corr 0.001): the gap is the derived product's own noise, not a response to the bases. Gap sd is about half of the product's own one-update vol (median 0.48, p10 0.17, p90 0.92).
- Everything else in the file (martingale bases, Gaussian, AR(1) gap, no regimes, no cross-correlation, small positive base autocorrelation) is covered in 3c-3d. I do not see anything else extractable from the exchange file alone. What the file cannot tell: fills, competition, live customer limits, live session start, live vs history differences.

## 3j. Stage 9: corrected paired simulator (light run) -- files `stage2.py` + `r5_sim_bundle.zip`
Built by me (the earlier pasted simulator was rejected, see 3g/chat). Model: engine timing (match at row +9, fills hedged one update later, hedge-only window with end limits), modelled rival quote N(0.17, 0.08) vol through mid, rand draws at settlement, gap trader (enter at 2x cost, exit at 0.5x, size to the settlement limit, base capacity cap 60 per base), full base netting, penalties, end cut-down. Variants share the same draws per (window, seed). 3 windows x 3 seeds x 7 variants = 63 runs, 66 s.
| variant | win1 | win2 | win3 | mean | window sd | fills |
|---|---|---|---|---|---|---|
| gap trader only | 20.5k | 15.0k | 38.4k | 24.6k | 10.0k | 0 |
| customers only, edge +0.10 vol | -0.1k | 0.3k | 2.3k | 0.8k | 1.0k | 1,112 |
| joint, edge 0 | 18.0k | 21.6k | 23.7k | 21.1k | 2.4k | 300 |
| joint, edge -0.10 vol (buy volume) | 25.6k | 23.0k | 19.5k | 22.7k | 2.5k | 750 |
| joint, no recycling | 21.1k | 11.9k | 27.2k | 20.1k | 6.3k | 282 |
| joint, carry dumb fills 3 intervals | 19.6k | 19.8k | 28.9k | 22.8k | 4.3k | 531 |
| joint, decline smart customers | 22.3k | 21.4k | 23.6k | 22.5k | 0.9k | 238 |
Reading (rankings, not levels):
- The gap trader is the earner (about 15-38k per 100-interval window, fees only about 2k, penalties 0). It trades about 1,400 units per interval (heavy churn), so it depends on exchange fills at the latest price with no competing gap harvesters and no market impact.
- Customer flow alone is about breakeven at +0.10 vol (0.8k), as in R4. Winning flow in a joint book costs little: edge -0.10 vol gives 2.5x the fills of edge 0 (750 vs 300) for the same PnL. Volume/order points look affordable if the gap profit stays real.
- Recycling vs holding: not resolved (see 3j-2); the earlier claim 'recycling is mandatory' is NOT supported.
- Declining smart customers or carrying dumb fills changes the mean by about +-1.5k, inside the noise. Not resolved by 3 paths.
- Caveats: 3 paths only; seeds redraw rival quotes and rand only; hidden customer limits ignored; customer skew in-sample; no other gap harvesters (the h parameter of R4 section 14 is not modelled: at h=0.5 expect roughly half the gap profit); fills at the latest price with no stale-price risk.

### 3j-2. Long run (630 runs: 3 windows x 30 seeds x 7 variants), executed on your local setup, 165 s on 7 cores
Reproducibility: step-1 value matched exactly (14,304), the 63-run light CSV matched mine to the cent. The reported means are internally consistent (re-added by me from the per-window values).
| variant | win 0 | win 100 | win 200 | mean | window sd | seed sd | fills | notional |
|---|---|---|---|---|---|---|---|---|
| gap only | 19.6k | 13.4k | 38.3k | 23.8k | 10.6k | 2.7k | 0 | 0 |
| customers only, edge +0.10 | -0.4k | 1.2k | 0.4k | 0.4k | 0.7k | 3.2k | 1,101 | 7.2M |
| joint, edge 0 | 20.8k | 21.4k | 22.6k | 21.6k | 0.8k | 6.5k | 313 | 1.1M |
| joint, edge -0.10 | 22.3k | 19.1k | 22.5k | 21.3k | 1.6k | 5.9k | 756 | 1.7M |
| joint, no recycling | 21.4k | 12.1k | 21.3k | 18.3k | 4.3k | 3.9k | 277 | 0.7M |
| joint, carry dumb | 18.0k | 19.8k | 25.3k | 21.0k | 3.1k | 6.0k | 527 | 1.5M |
| joint, decline smart | 22.3k | 20.4k | 27.4k | 23.4k | 2.9k | 5.7k | 234 | 0.9M |
Paired differences vs joint (rule: clear only if same sign in all 3 windows and |mean| > 2 x largest per-window se):
- customers only vs joint: -21.2k, clear (gap book is the earner; customer flow alone is about breakeven).
- gap only +2.2k, edge -0.10 -0.3k, no recycling -3.3k, carry dumb -0.6k, decline smart +1.8k: ALL NOT RESOLVED.
What this changes in my earlier text:
- Confirmed: buying volume is nearly free. Edge -0.10 gives 2.4x the fills (756 vs 313) and 1.5x the notional for -0.27k (not resolved from 0).
- Confirmed: customer flow alone is about breakeven (0.4k).
- New: in the joint book customer flow competes with the gap book for position limits: joint fills 313 vs 1,101 for customers-only. The gap trader sits at the limits, so the more the gap book is filled the fewer customer RFQs can be accepted. Volume has to be bought where capacity is free (low-limit-pressure products, bases) or by recycling faster.
- Recycling vs holding: -3.3k (hold worse) but not resolved (window 0 favours holding, window 100 favours recycling by 9k). Do not call recycling mandatory; call it neutral-to-mildly-positive and cheap.
- Declining smart customers and carrying dumb fills: not resolved; leave them as small switches defaulting to the cheaper option (shield: on, carry: off).
- Seed noise is 3-6k per run but window effects (0.8-10.6k) are what matters; more seeds cannot resolve the unresolved rows because only 3 price paths exist.
- Correction to an invariant I stated: the final residual base exposure is 0.5 lot, not 0 (integer lots against quarter/half weights). Harmless.

## 3k. Stage 10: are the differences between customers INSIDE a class real or sampling noise? (script `r5_het.py`; light run, 24 s)
Question: sec 3f gave each customer its own row, but is the spread inside a class more than sampling noise? Method: for each RFQ the aligned move at h20 (vol units, dumb sign-flipped); remove the class mean within (quantity, 10-interval block) strata (removes the size and time effect common to the class); per-customer mean residual with block-clustered se; between-customer statistic sum n_c x mean_c^2; permutation p-value by shuffling customer labels inside the same strata (2,000 shuffles); split-half check of the customer deviations. Normal customers are the placebo.

| class (h20) | customers: residual vs class (z) | heterogeneity p | split-half corr (perm p) |
|---|---|---|---|
| smart | TC8R +0.17 (2.6), BL2Y +0.09 (1.1), PG1H -0.08 (-0.9), UD5M -0.18 (-2.6) | **0.055** | +0.84 (0.09) |
| smart without UD5M | TC8R +0.11, BL2Y +0.03, PG1H -0.14 | 0.20 | +0.88 (0.19) |
| TC8R vs BL2Y only | +0.04, -0.04 | 0.56 | - |
| dumb | YK3S +0.12 (1.8), VN9G +0.16 (2.0), MW1V +0.06, **XF7A -0.35 (-5.2)** | **0.001** | +0.91 (0.05) |
| dumb without XF7A | YK3S 0.00, VN9G +0.05, MW1V -0.05 | 0.76 | not stable (-0.91) |
| normal (placebo) | EK6B, JH4X, LR8E, QS3Z all within 1.4 z | 0.58 | +0.18 (0.40) |
| h=40: smart / dumb / normal | - | 0.93 / 0.70 / 0.77 | - |

Findings: (1) **XF7A is real**: raw aligned move +0.05 at h20 against +0.44 to +0.55 for the other dumb customers, and by h40 it is no different from them: it is slow, not uninformed. (2) **UD5M is probably weaker** than TC8R (both halves agree), but the smart class test is only borderline (p=0.055), so treat as likely, not proven. (3) **YK3S, VN9G, MW1V are indistinguishable** (p=0.76) and **TC8R, BL2Y, PG1H are not significantly different** (p=0.20): their per-customer rows in sec 3f are mostly noise. (4) By h40 there are no within-class differences at all: the differences that exist are in speed, not final size. (5) The placebo is clean at h20 and h40, so the test is not producing differences by itself.
Limits: 4 customers per class and se 0.06-0.08, so differences below about 0.2 vol cannot be detected; the quantity slope per customer was NOT tested (the slope column in sec 3f, e.g. MW1V 0.035, is still unverified); two halves only.
Bot implication: pool the table: one row for TC8R/BL2Y/PG1H, one for YK3S/VN9G/MW1V, UD5M at reduced weight, XF7A as a slow dumb customer (close to zero at h20, full effect near h40). Do not treat the per-customer differences inside the pooled groups as information.

## 3l. Stage 11: bots built (details in `R5_BOT_DESIGN.md`, files `r5_bots_all10.zip`)
Ten bots from one source (gap book + optional informed drift + signal book + learning + concessions + end game). Smoke-tested only (interface, no exceptions, 3-25 ms per call, synthetic books); NOT run on the kit engine, my simulator or any opponents. Known gaps against this analysis: smart-customer skew weight 0.25 is too light (plan: 0.8 for smart, 0.25 for dumb); the table is per customer and should be pooled (sec 3k); signal sizing is not weighted to limit-5 products where 96% of the signal profit sits; no allocation of limits between the gap book and customer flow; the customer's hidden limit rule live (absolute vs percentage of price) is unknown (sec A, Demo row): demo fills are unrepresentative and quotes at or above fair on expensive products would not fill under an absolute 0.05-0.25 limit.

## 4. Not yet done (small, ask before any heavy run)
- (Done in sec 3k: split-half and within-class heterogeneity.) Still open: per-customer quantity slopes (heterogeneity of the slope), shrinkage estimate per customer.
- Is the move in the base-implied part or the gap residual (use R4's method)? Does it differ for derived vs base RFQs, expensive/limit-5 vs others?
- Time profile finer than h5 (h1, h2, h3) to know exactly how much move is visible before our first hedge opportunity.
- Per-customer hit rates and size effect (qty 2/4/10).
- Base-netting load with 150 RFQs/interval over 250 derived products (hub bases).
- Gap-recycling sim (R4 section 10/12/14 equivalent) for 300 products, 150 RFQs/interval, 100 intervals.

## 5. What you could run on your local setup (only if you want; I can do most of it here)
- The R5 demo: `python r5/r5_demo.py --bot yourbot.py --rfqs 150 --seed N --start-row K`, once the bot exists. Note that the demo cannot parse `rand()` in the kit's settlement module (as in R4), so use a copy of the rules file with each `rand(lo, hi)` replaced by its midpoint.
- Anything that needs the real engine or opponents (real win rates, giveaway of other dealers in R5). That cannot be derived from the history; the R4 live results (competitor winning markup about 0.17 vol through mid) are the only prior.
