# Round 5 findings

**Final state (2026-11-07): Round 5 submitted on 2026-11-06 at about 23:58.** The file is `submit/r5/1960_round5.zip`: `JSv14` (code identical to `r5_teammates_bots/R5_Final/JSv14.py`), the user's choice, picked for its crowded-field score. It passed pre-flight, 50 clean simulator sessions and a short gate (3 prefix sessions identical to the real demo, `results/r5/gate_v14.txt`), no full-session gate. Live results not seen yet. Section 60 has the comparison; `r5_v90` was the recommended alternative.

**State at 22:30:** `submit/r5/r5_v90.py` and `submit/r5/r5_select.py` are both gated (0 cases failed, 0 late messages) and pre-flighted; recommended pick r5_v90, r5_select the safer alternative, r5_scaled the fallback (section 60). The user picks and packages.

**State at 20:40:** submission-ready bot `r5bots/r5_scaled.py` at nb 10 (gate and pre-flight passed, section 35). Tried and rejected tonight, each losing the order lead in hot or mid: notional floor (47), fixed and capped bonus (51-55), JSv13's notional rule (57). Strength error of +-20% needs nothing more (50). Customer watch not built (48-49). `r5_final.py` is the fallback. Nothing for Round 5 is in `submit/` yet; the user packages.

**State at 05:10:** submission-ready bot `r5bots/r5_scaled.py` (r5_final + live push scaling, nb 10, gate and pre-flight passed, section 35). Best score so far is the same bot at nb 15, 472 / 465 / 372 against 465 / 458 / 371 (section 38); it needs a new default file and a gate. Against real teammate bidders nb 15 changes nothing (section 41). `r5bots/r5_final.py` is the fallback. Rejected so far: nb 20, faster ramp, faster start, two ceilings, net 0. Waiting on the order-chase test (`r5bots/chase_fields.sh`) and the large-order bonus (`r5bots/ntl_fields.sh`). Nothing for Round 5 is in `submit/` yet; the user will package later.

**State on 2026-11-05:** base structure final, `r5bots/r5_final.py` (section 22): engine = precision rule with the gap resolved to bases; customer layer = v1 pool learner with rival tally, cap 10%. Without customers it makes 2.41M per session on fresh generated sessions and 2.10M on the real history (3 windows). The engine is settled. The customer layer is the open work: start from section 26, which settles which world to trust and explains the history weakness, then section 24 for the numbers. Later sections correct earlier ones: sections 20 and 24 list what is superseded.

Organiser files: `r5/` (from `r5.zip`, 2026-11-03): `r5_data.csv`, `r5_rfqs.csv`, `r5_settlement_rules.csv`,
`r5_exchange.py`, `r5_demo.py`, `r5_participant.py`. No real Round 4 logs came with it.
Analysis scripts: `r5gen/` (`r5lib.py` = r4lib on the R5 files + `specs()`), outputs in `results/r5/`. Everything below
is on the history (300 intervals, 3001 ticks, 30,000 RFQs), checked out of sample where stated.

**Live format (organisers, 2026-11-04): 100 intervals per session, 150 RFQs per interval, 1000 sessions.**
Testing engine: `rfq_r4/rfq` (the organisers' newer rfq package; parses `rand(lo, hi)`, one uniform draw per formula per
session, `settle_with(..., draws)`). It has no informed-customer generator (only the rand changes vs the old kit), so the
customer model below comes from the history alone.

## 0. Summary: what is different from Round 4

| | Round 4 | Round 5 |
|---|---|---|
| exchange code (`*_exchange.py`, `*_demo.py`) | | identical except file names and the product table; same kit mechanics, two-tier limits, rand settlement |
| products | 200 = 30 bases + 170 derived | **300 = 50 bases + 250 derived** |
| formula depth / rand | up to 12; 30 own rand, 106 carry one | up to 12; **50 own rand, 122 carry one**; widest P154 `rand(-2783, 2783)` (inherited half-width 5,291) |
| price range of derived | 26 - 19,887 (41 above 2,000) | **28 - 183,508 (79 above 2,000, 13 above 20,000)** |
| specs | tick .01, lot 1, fee .01-.05, penalty 1% of price, end limit 5-50, interval 2x | same rules (131 products at end limit 5) |
| base prices | independent walks, 20-47 bp/tick | same (19-49 bp/tick, kurtosis 3.0, cross-corr < .07) |
| gaps | AR(1) phi .931, sd 5e-4 x price | **same** (phi .933, sd 5.0e-4 x price, Gaussian, mean 0 also for rand products) |
| RFQs | 50 per interval, 12 customers; live 50/interval x 100 intervals x 100 sessions | **history 100 per interval, live 150 per interval** x 100 intervals x **1000 sessions**; 12 NEW customer ids, qty {2,4,10}, sides and products uniform |
| customer types | given in the starter (partly wrong) | **not given** |
| informed customers | weak: base-level push ~0.012 bp per unit per TICK for 200 ticks (20 intervals) | **strong and fast: the RFQ PRODUCT moves 0.0695 bp of its own price per unit per tick for exactly 20 ticks**, carried by its bases in proportion to their formula weights (minimum-norm); 6 customers of equal strength (section 3) |
| value of leaning with the customers (backtest below) | ~82k per session model-expected; bots realized 5-15k | **~1.8M per session** realized out of sample (history format, 100 RFQs/interval) |
| value of gap trading (same backtest) | ~110k | ~370k (more and more expensive products) |

The round's money is the customer push, not the gaps. In R4 the push was a 5% adjustment; in R5 it is ~5x the gap
book.

## 1. Products and specs (`r5gen/structure.py`)
- 50 `LAST_PRICE` bases (P001-P050, start 52-198), 250 derived. Depth counts 1..12: 77,36,21,17,22,15,15,15,12,12,5,3.
  173 rules reference another derived product; resolved formulas have median 6 bases (max 39).
- 50 own rand terms, 122 products carry one directly or by inheritance. P154 = 1.5 P074 + .25 P039 + P052 + 1.5 P151
  + 8.7 + rand(-2783, 2783) (sd 1,607 per unit); P264 = P142 - P154 + 217,143 inherits it; P235 rand(0, 1564).
- Specs (`PRODUCT_SPECS`): tick .01, lot 1. Fee .01 (74 products, price 28-434) to .05 (140 products, 462-183,508).
  End limits 5 (131 products, 584-183,508), 10/15/20/25, 50 (the bases); interval limit = 2 x end.
  Breach penalty = 1.00% of the start price per unit (P264: ~1,835 per unit).

## 2. Prices (`r5gen/gaps.py`)
- Bases: per-tick log-return sd 18.9-48.6 bp (median 33.4), kurtosis 3.00, |cross-corr| <= .07, no lag-1 autocorr except
  P007 (.094 per tick), which is entirely the customer push (.007 after removing it, section 3c). Interval-level
  autocorr of P007/P013 and the variance ratio of 1.06-1.09 are the push too; only P034's (.18, t ~3.1) remains.
- Derived: price = formula on the REFERENCED products' exchange prices (rand at mid) + gap; gap AR(1) phi .933
  (5-95%: .920-.943), sd 5.0e-4 x price (4.6-5.6e-4), Gaussian innovations, mean 0 (no |z| > 4, also rand products).
  Same mechanism as R2-R4; treat it as absolute in price units within a session (R4 findings 17).
- Gaps do not respond to RFQs and customers do not pick the gap's side (signed gap z at the RFQ and its 20-tick change:
  all |t| < 1.5; `results/r5/misc_checks.txt`).
- Gap value is concentrated in the expensive products: E|gap| per unit 0.06 (price < 300), 0.30 (300-2,000), 1.9
  (2,000-20,000), 14.7 (> 20,000) vs fee .01-.05. Top: P264 (sd 94), P165 (62), P192 (33), P273 (30), P154 (28).

## 3. Customers (full analysis, 2026-11-04)
Scripts: `r5gen/cust_fit.py` (R4's joint fits A/B on R5), `cust_lags.py`, `push_ticks.py`, `push_model.py`, `push_oos.py`,
`cust_deep.py` (behaviour, stability, linearity, volatility), `push_form.py` - `push_form6.py` (functional form),
`push_value.py` (out-of-sample model comparison); outputs `results/r5/<same name>.txt`.

### 3a. Behaviour: every customer draws at random (`cust_deep_1.txt`)
- 12 customers (BL2Y EK6B JH4X LR8E MW1V PG1H QS3Z TC8R UD5M VN9G XF7A YK3S), each ~8.3 RFQs per interval; totals
  equal (chi2 10.9, 11 df, p .45); per-interval counts multinomial (var ratio .89-1.09); order position within the
  interval ~50 for all (no one asks first).
- Per customer: products uniform over all 300 (chi2 p .27-.97), base share .15-.18 (50/300 = .167), BUY .49-.52,
  qty 2/4/10 one third each, qty independent of side; side not persistent (lag-1 corr -.05 to +.03); same product
  repeated within 5 intervals 13-15% (chance level); side unrelated to the product's past 1- or 10-interval return
  (|corr| <= .04, se .02). No trend chasing, no contrarians, no favourite products.
- Informed RFQs per interval: mean 50.5, sd 4.8 (binomial 5.0), no autocorrelation; their net push per base does not
  predict next interval's (no hidden persistent view) and is unrelated to past returns.
- Customers do not pick the gap's side, and gaps do not react to RFQs (section 2).
- So a customer's identity is the ONLY thing that carries information; all the information is in the push below.

### 3b. Who is informed (joint fits, R4 method)
- Fit A (base-level box, all 12 jointly, demeaned, 1/var weights, sign mapping): Wald p ~1e-28 per unit
  (`r5_cust_fit_sign_unit.txt`); R4's history gave p ~1e-2 to 1e-4. Fit B (own-product event study with the other
  customers' same-product flow as controls) agrees, for RFQs on base AND derived products (R4: derived only).
- Smart (the price moves the customer's way): **BL2Y, PG1H, TC8R**. Dumb (against them): **MW1V, VN9G, YK3S**.
  The other six (EK6B, JH4X, LR8E, QS3Z, UD5M, XF7A): nothing, jointly Wald 6.0 (6 df, p .43) on top of the push;
  an extra 5/60/200-tick box for all 12 on top of the 20-tick push: Wald p .07/.10/.12 (12 df), scattered |t| 2-2.8
  (QS3Z at 5 ticks, TC8R's 200-tick tail, the slow tails the two-box fit also saw); not modelled (`cust_deep_6.txt`).
- Distributed lags (`cust_lags.txt`): the six move the price in interval 0 (the RFQ's own) and interval 1, then stop;
  a two-box grid picks a 2-interval fast box (SSE 14,652 vs 14,767 for 1 and 14,774 for 3).
- Ticks (`push_ticks.txt`): a constant drift on ticks 0-19 after the RFQ interval's first row (0.038-0.089 per tick,
  each t 3-7), zero from tick 20 (no reversal, no tail). Box length grid: 20 ticks beats 16/18/22/24.
- Stable: per-customer kappa in each third of the history .040-.077 (t 3.2-6.0); the same six picked on the first
  half alone (|t| 4.6-6.6; everyone else |t| < 1.4).

### 3c. The push model (functional form)
The R4 form (every resolved base moves the same bp, sign of its weight) is clearly beaten. The fit says the push is
defined on the RFQ PRODUCT and carried by its bases with the minimum-norm move:

    an informed RFQ (customer c, side, qty q) on product p, from the first tick of its interval for 20 ticks:
        target per tick (price units)  T_p = kappa x s_c x side x q x P_p,   kappa = 0.0695 bp (1 bp = 1e-4)
        base b moves per tick           dP_b = T_p x a_pb / sum_b' a_pb'^2      (a = resolved formula weights)
    so p's formula moves exactly T_p per tick (sum_b a_pb dP_b = T_p), and every other product moves through its own
    weights on those bases. s_c = +1 smart, -1 dumb; side = +1 BUY. P_p = p's exchange price at the interval start.

- Evidence (weighted SSE, base tick returns, 150k obs; lower is better):

  | model | SSE | kappa t |
  |---|---|---|
  | R4 sign mapping (equal bp on every base) | 149,594 | 20.2 |
  | share / split / tree / path counts | 149,731 - 149,825 | 13-16 |
  | best weight-power shape on the sign model, abs(a)^.25 in price units | 149,478 | 22.9 |
  | product-level, equal bp on every base | 149,418 | 24.2 |
  | **product-level, minimum-norm (move proportional to a)** | **149,052** | **30.9** |
  | same with target in bp of the base-driven part only | 149,382 | 24.9 |
  | same with target in price units or sqrt(price) (m = 0, .5) | 149,508+ | 22 |

  Weight powers .75 / 1 / 1.25 / 1.5 / 2: 149,056 / 149,053 / 149,079 / 149,119 / 149,212 (1 = min-norm is the natural
  choice). Interval-start vs first-row prices: identical fit.
- Under this model everything is homogeneous (`push_form5.txt`): six customer kappas .063-.076, equal-kappa Wald 3.5
  (5 df, p .62); BUY .068 / SELL .064; smart .068 / dumb .065; base-product RFQs .084 (t 4.1) / derived .066; RFQ
  product price bands <300 .060, 300-2k .063, 2k-20k .067, >20k .068. Per unit beats sqrt(q), q^2 and per RFQ.
  Linear: kappa does not depend on the size of the summed push on a base, and a second informed RFQ on the same
  product in the same interval adds fully (sign-model check, `cust_deep_2345.txt` section 5).
- Out of sample (`push_value.txt`): fitted on each half, min-norm beats sign in both (SSE -280 and -260), kappa
  .0688 / .0695. The push-only lean (below) with kappa from the OTHER half realizes 1.81M / 1.81M per 1000 ticks with
  the min-norm forecast vs 1.52M / 1.34M with the sign forecast (+20-35%).
- Recovery check (`push_recover.py`, R4 section-16 style): synthetic base returns = Gaussian noise at each base's sd
  + a KNOWN push from the history's RFQs, 5 seeds per world.
  - True min-norm world: min-norm beats sign by +423 to +527 SSE (history: +540), and the sign model's |a|-bucket
    kappas rise .006-.030 -> .106-.128 like the history's (.020 / .039 / .068 / .073 / .128 for |a| <.3 / .3-1 / 1-3 /
    3-8 / >=8).
  - True sign world: sign wins (-186 to -243) and the bucket curve is flat (.05-.07).
  So the comparison is unbiased, and the history's pattern is what a min-norm push produces.
- The form choice also holds out of sample: the grid on the first half alone picks the same form (weight power 1,
  target in bp of the product price; SSE 74,527 vs sign 74,818), so the out-of-sample claims cover the form, not just
  kappa.
- Independent confirmation: P007's tick autocorrelation (.094, the only base "momentum") is fully explained by the
  min-norm push (.007 after removing it; .057 under the sign model). P007 carries large pushes from spreads (an RFQ on
  P264 moves P007 by 17 bp per unit of qty over the 2 intervals). Only P034's interval autocorr (.18, t ~3.1) remains:
  one borderline case out of 50, ignored.
- The push does not change volatility (residual variance / base variance .995-1.004 at every push size,
  `cust_deep_7.txt`) and does not move gaps.
- Size: the RFQ product moves 20 x 0.0695 = 1.39 bp of its price per unit of qty (a qty-10 RFQ: 13.9 bp). Its bases
  move by up to 17 bp per unit (median of each product's largest base move 2.4 bp per unit, `push_spill.txt`), and
  every product sharing those bases moves with them.
- Not knowable from the history: whether the push depends on the RFQ being filled (R3/R4: it happened regardless),
  the customers' hidden limit offsets (the demo draws U(0.05, 0.25)), and whether the live roster/kappa equal the
  history's (R3: yes; R4's starter labels: no).

### 3d. What the bot can compute at each interval start
- The interval's RFQs arrive with its first market update. Pushes started this interval and last interval are
  active; all start and stop on interval boundaries, so each base's drift is CONSTANT within an interval:
      drift_b (price units per tick) = sum over informed RFQs of intervals t and t-1 of kappa s_c side q P_p a_pb / sum a_p^2
      drift of any product j = sum_b a_jb drift_b
  An RFQ asked in interval t pushes in t and t+1, so at the start of t the bot knows the full drift of interval t
  and half of interval t+1's.
- Fill economics: filling a smart customer's RFQ and holding loses q x 1.39 bp x q x P_p over the push (qty-10 RFQ on a
  10k product: ~139); a dumb one gains the same. But exchange trades have no impact and fills can be re-hedged at
  once for the fee, so the push makes neither costly or valuable unless the fill moves the book past its limit
  (a dumb customer's fill adds beyond the lean, worth the drift until the boundary, then must be unwound).

### 3e. Does the push depend on order size? No threshold, linear per unit (`r5gen/push_size.py`, `results/r5/push_size.txt`)
Min-norm kappa fitted separately for each size (bp per unit of qty per tick), jointly on the history:
| qty | kappa per unit (t) | one RFQ moves its product over the 20 ticks |
|---|---|---|
| 2 | .0629 (5.1) | 2.5 bp |
| 4 | .0647 (10.5) | 5.2 bp |
| 10 | .0706 (28.0) | 14.1 bp |
- Equal per unit is not rejected (Wald chi2(2) = 1.07; q10 - q2 = +.0077, se .0125). Smart and dumb agree at each size
  (smart .074 / .069 / .071, dumb .070 / .061 / .069).
- Scaling flow = q^a: a = 1 is the best one-kappa form (SSE +1.1 vs free size kappas); sqrt q +72.8, q^2 +49.2, per RFQ
  (a = 0) +297.6. Threshold forms lose: "only qty 10 moves prices" +137.0, "only qty 4 and 10" +26.5.
- So small orders move prices too, in proportion: a qty-2 RFQ is exactly a fifth of a qty-10 one. Stacked RFQs add linearly
  (3c), so total flow has no threshold either. Only sizes 2, 4, 10 exist, so nothing above 10 can be tested.
- No generator change. The t values differ by size only because qty-10 RFQs carry 5x the flow per RFQ, so most of the
  bot's forecast comes from them, not because small ones do nothing.

## 4. Value of the money sources (`r5gen/backtest.py`, offline, in-sample unless stated)
Every product at +-interval limit when its expected move over the next H ticks beats c x fee (else hold), trading at the
tick's exchange price + fee, base exposure open, no customers, no settlement effects. Per 1000 ticks = one
100-interval session:

| H, c | gap only | push only | both |
|---|---|---|---|
| 5, 2 | 367k | 1,444k | 1,523k |
| 5, 4 | 349k | 1,433k | 1,513k |
| 10, 4 | 364k | 1,319k | 1,394k |

- These columns use the first (sign) push model. With the min-norm model of section 3c the push-only lean realizes
  1.81M per 1000 ticks in EACH half with kappa fitted on the other half (`push_value.txt`), vs 1.34-1.52M for the sign
  forecast. Live has 150 RFQs per interval instead of 100: IF the informed share stays at half and the net push per base grows
  ~sqrt(1.5), roughly 2.2M (an estimate, to be measured on the generator).
- Model-expected push gain under the sign model (drift x position, no price noise): 1.38M per session. The same backtest on R4 gives
  82k model-expected (gap only ~110k, consistent with our R4 engines), where R4 bots realized only 5-15k from the lean.
  The reasons there: wrong starter labels, the signal scaled down (0.8 x sqrt, half through the bases), and the gap
  book having priority over it.
  So in R5 the lean must be the primary position, at full limits on all 300 products, not an adjustment.
- Where it sits (full history): bases 66k, derived with all-positive resolved weights 93k, derived with a negative
  weight 1.22M; price < 2,000: 247k, 2,000-20,000: 474k, > 20,000: 656k. Top 10 products = 42% (P165 142k, P192 69k,
  P154 66k, P273 65k, P133 62k, P151 41k, P264 39k), top 30 = 66%. Realized tracks model-expected in every group.
- This is an idealized upper bound: in-sample prices, perfect timing at the interval's first tick, no penalties or rand,
  no customer fills using limit room. Per-session PnL sd of a full lean is large (~0.3M per 1000 ticks from the null),
  but every team trades the same price path with no market impact, so the ranking is decided by how completely each
  team captures the push, not by noise.

## 5. What this means for a bot (first take, not built)
- **Core = push lean at full limits**, gap reversion as the second term of the same expected-move score (the "both"
  column), base exposure open. Positions change mainly at interval starts (new RFQs, expiring pushes); the gap
  term trades within the interval.
- **Closing / rand**: a full lean holds P154/P264/P235-type rand products. The closing window must go rand-neutral
  (R4 `rand_neutral`) or flat on them: P154 alone at end limit 5 is ~8k settlement sd.
- **Customers**: with the six identified, a fill from a dumb customer is on the lean's side (we take the other side
  and the price moves our way); one from a smart customer is against it. This is R4's side rule with a strong basis.
  A fill on a product already at its limit breaches it until the next boundary check (1% of price per unit at the
  check), so fills on the expensive end-limit-5 products must be unwound or priced in before the boundary.
  Fills cost little to unwind, since we trade at the exchange price with no impact.
- **Push forecast**: use the min-norm model (section 3c), not the sign model: +20-35% of lean value out of sample.
- **1000 sessions**: a full lean's per-session sd (~0.5M) averages to ~16k on the round mean, and every team shares the
  same price paths, so PnL ranks are decided by systematic capture, not luck.
- **Competition**: every team sees every RFQ, and the push is visible in the public history. Expect the top PnL teams
  to find it, so the PnL rank becomes a race to capture it completely (timing, sizing, the expensive products, the
  closing).

## 6. Open / to verify
- **Timing**: the backtest trades at the interval's first row, capturing tick 0 of the push (t 4.3, ~5% of it). The
  golden-gated sim must confirm that a bot gets the interval's RFQs with the row-t0 market and that `hedge()` executes
  at that price in the same update.
- Live format known (100 intervals x 150 RFQs x 1000 sessions); the generator must use 150 RFQs per interval and the
  min-norm push. Testing engine decided: `rfq_r4/rfq` (rand support), so no derived-rules workaround is needed.
- Whether the live generator keeps the same six customers and kappa (in R3 the history matched live; R4's starter
  labels did not match its own history).
- Resolved: P007 "momentum" was the push. Open: whether the push needs the RFQ to be filled (assume not).

## 7. Generator `r5gen/gen_r5.py` (2026-11-04)
- The organisers' recipe (learned from R3 live logs, ROUND4_FINDINGS 17), each element re-checked on the R5 history:
  - every session starts at the history's row 0, gaps at 0 (R5 row 0: all gaps 0 up to rounding; the cross-section of
    gap z then ramps exactly as an AR(1) from 0: .35/.46/.56 vs .36/.49/.58 expected at ticks 1-3);
  - bases: independent Gaussian RELATIVE steps (step-size elasticity to the price level 1.04 +- .03), per-base noise sd
    = the history's tick sd with the fitted push removed (otherwise the push is counted twice: the first version had
    pushed bases such as P007 9% too volatile, caught by the check);
  - derived = formula on the referenced exchange prices (rand at mid) + an ABSOLUTE AR(1) gap (shock elasticity to the
    price level 0.01 +- .02) with the history's per-product phi and stationary sd;
  - one uniform draw per rand rule per session (`truth.json`), settlement only;
  - RFQs: customers / products / sides / qty uniform and independent (section 3a), 150 per interval for live;
  - the min-norm push of section 3c (kappa .0695 bp, 20 ticks from the RFQ interval's first tick, regardless of fills),
    the six informed customers. Options: `--push sign|none`, `--kappa`, `--informed JSON` for robustness worlds.
- `r5gen/check_r5.py <set>`: structure, RFQ mix, base vol net of the known push, kurtosis, independence, gap phi/sd, rand
  draws, and push recovery from the files alone (per-customer kappa, uninformed ~0, model comparison picks the true form).
  `data/r5gen/chk12` (12 live sessions): PASS; informed kappas .0667-.0716 (truth .0695, max 1.2 se off), uninformed
  max |t| 1.8, SSE sign - minnorm +3,100.
- `r5gen/validate_r5.py <set>`: is the history a typical draw? 24 sessions in the history's format (`data/r5gen/val300`,
  300 intervals x 100 RFQs): the history's rank among them on 16 statistics (`results/r5/validate_val300.txt`):

  | statistic | history | generated mean [5%, 95%] | rank /24 |
  |---|---|---|---|
  | kappa min-norm / its t | .0695 / 30.9 | .0697 / 32.6 [29.3, 36.1] | 11 / 7 |
  | SSE sign - minnorm | 542 | 593 [469, 766] | 9 |
  | informed kappa spread / max abs t of the other six | .012 / 1.4 | .013 / 1.7 | 11 / 7 |
  | base tick sd median, kurtosis, max cross-corr | 33.4 bp, 3.00, .070 | 33.4, 3.00, .067 | 10, 9, 16 |
  | P007 tick autocorr (push-made) | .094 | .094 [.054, .142] | 13 |
  | base tick / interval autocorr mean, variance ratio 10 | .006 / .028 / 1.061 | .006 / .024 / 1.059 | 13 / 14 / 14 |
  | gap phi median, sd/price, innovation kurtosis | .9336, 4.99e-4, 3.00 | .9329, 4.99e-4, 2.99 | 22, 12, 19 |
  | push-only lean PnL per 1000 ticks | 1.81M | 1.86M [1.63M, 2.25M] | 10 |

  Nothing is extreme. Gap phi is 0.0007 low (the in-sample phi is re-estimated with the same small-sample bias), immaterial.
- Live format (150 RFQs): the push-only lean is worth 2.27M per session (sd 0.31M) = 22.7k per interval (`chk12`),
  vs 1.86M at 100 RFQs (+22%, close to the sqrt(1.5) = +22% guess).
- When the real R4 logs arrive: re-run `r4gen/r3_orgcheck.py`-style checks (start prices, vol, roster, informed push)
  on them to confirm the recipe still holds for R4 live, and refit here if anything changed.

## 8. Live confirmation of the customers: what a safeguard costs (`r5gen/confirm_speed.py`, live format, 12 sessions)
Fits on the first K intervals only, as a bot would see them, without demeaning (bases are driftless; demeaning removes
a short window's constant drift, i.e. the signal).
- Per customer (each of the six alone, t > 3 in the expected direction): median t 1.2 at K=5, 2.0 at K=10, 3.4 at K=20;
  confirmed in 6% / 17% / 68% of cases. Uninformed customers: false |t| > 3 in ~1%.
  => waiting for per-customer confirmation costs ~20+ intervals x 22.7k = ~450k+ per session (20%+ of the lean).
- The six as a group (prior signs, one kappa): median t 2.7 at K=2, 3.8 at K=4, 6.3 at K=10; t > 3 in 50% by K=2,
  67% by K=4, 100% by K=10. Waiting for that costs ~3.4 intervals on average = ~77k per session (~3.4%).
- Rejecting a WRONG prior (no-push world, `data/r5gen/none12`): t of (kappa - prior) < -3 in 67% by K=2, 92% by K=5,
  100% by K=6. In the true world the same rule fired falsely once in 12 sessions at K=4 and K=8 (short-window
  t values have fat tails), so a rejection rule needs a stricter threshold or persistence.
- Cost of being wrong without any safeguard: a no-push world leaned on the prior loses only ~13k per session in
  expectation (its fees; the noise has zero mean). CORRECTED 2026-11-04: this line said ~38k from 12 sessions, which was
  mostly noise; through the engine on 50 no-push sessions the lean makes +27k (se 37k) with fees 13k (section 10). A world where the signs were reversed would lose about the whole lean (~2.3M).
- Conclusion: assume the prior from the first interval and MONITOR. Lean at full size from the start; switch a group or
  customer off only on strong contradiction (group test, stricter than t < -3 or held for several intervals). This
  costs ~0 when the prior is right, and when it is wrong it caps the damage at ~2-6 intervals. Confirm-first costs ~77k
  (group) to ~450k+ (per customer) per session for nothing if the prior is right.


## 9. First-tick check: can the bot trade at the price where the RFQs are shown? (2026-11-04)
The RFQs of interval i arrive with the interval's market at row t0 = 10(i-1) (price_version t0+1); the push starts on
the step t0 -> t0+1. Two things had to hold for the lean to capture all 20 ticks; both do.
- History (`r5gen/first_tick.py`, `results/r5/first_tick.txt`): no push before t0. Single-tick regressors next to the
  20-tick box: tick -3 +.0061 (t .6), -2 -.0016 (-.2), -1 +.0010 (.1) vs .0695 (t 30.9) per in-box tick; tick +20
  +.012 (1.2), +21 -.001. The row-t0 price contains none of the new RFQs' push.
- Real demo on the rfq_r4 engine (`data/r5kit` = kit + `rfq_r4/rfq` + r5 files, copies, organiser folders untouched;
  `r5bots/first_tick_check.py` with the probe `r5bots/probe_tick.py`, chk12 session 0, 12 intervals, 150 RFQs, live
  pace 0.5 s ticks, 2 example dealers; `results/r5/first_tick_demo.txt`):
  - a trade returned from the interval's first hedge() executes at the RFQ row's price_version in 12/12 intervals, at
    exactly that data row's price; the market the bot sees carries that interval's RFQs (12/12);
  - time budget: quote() + hedge() at the interval start may take ~0.45 s together (sleep 0.45 in hedge, or 0.3 in
    quote + 0.15 in hedge: still row t0); 0.6 s slips exactly one tick (12/12 at t0+1, runner SLOW warnings).
  - Runner order at a boundary (rfq_r4/rfq/runner.py): market -> on_market -> on_customer_order x every RFQ -> quote()
    -> [fills, results, portfolio] -> hedge(). Only callbacks the bot defines cost a pipe round trip, so a bot with
    on_customer_order / on_customer_result / on_fill pays ~150-300 extra IPC calls before its hedge (measured later: harmless, section 12).
- Cost of slipping (`first_tick.py data/r5gen/chk12 12`, push-only lean, live format): lag 1 tick -92k per session
  (se 13k, -4.1%), lag 2 -158k (-6.9%), lag 3 -198k (-8.7%), vs 2.28M at lag 0.
- For the bot: keep quote() + hedge() at the interval start well under ~0.45 s (target <= 0.25 s: live has ~25 teams on
  one exchange, more load than the demo's 3 dealers). Compute the push forecast first, return the lean trades from
  that first hedge(), and leave anything heavy (quote-layer tuning, LP) out of the boundary path or bounded in time.

## 10. Test setup on the rfq_r4 engine (`r5bots/`, manual in `r5bots/README.md`, 2026-11-04)
- `r5bots/sim_r5.py`: port of sim_r4 onto the organisers' rfq_r4 engine (runner, exchange and sdk are identical to R4's; rfq_r4 only
  adds rand). The engine draws rand itself, so the seed differs per session (a fixed seed would repeat the same P154 / P264 draw
  in every session). Adds boundary timing (work at an interval start over .25 s / .45 s). 1.07 sessions/s at 10 jobs.
- Golden gate (`bash r5bots/gate_r5.sh`, `results/r5/golden_gate.txt`): 13 real-demo sessions in 9 cases, 2 of them full
  100-interval sessions, all IDENTICAL to the sim with 0 late messages: rand held to settlement, interval and settlement
  penalties, POSITION_LIMIT reject, 200-action kill, 500-message close, starter, inventory holding, trading from the first call.
- Bridge (`r5bots/lean_ref.py`, `lean_bridge.py`): the offline push-only lean run through the engine, 100 live sessions: engine
  2,317,975 vs offline 2,322,810 per session (-0.21%, se 1,525), fees 13,115, no penalties, no rejects. The small gap is
  probably the closing flatten and the last 3 ticks (not broken down). The lean uses no customer fills, so rivals cannot
  take it away: section 4's lean numbers are engine PnL, if the live push matches the history.
- Lean in other worlds, through the engine: fitted 2.32M (se 31k, live200 0-99), half push 1.105M (se 46k), R4-style sign push
  1.409M (se 45k), no push +27k (se 37k). So a wrong push form or half the strength still pays; with no push it costs its fees.
- Sets: `data/r5gen/live200`, `live50_none`, `live50_sign`, `live50_half`, all check_r5 PASS.
- Not covered yet: no R5 rivals exist, so orders, notional and quote edges cannot be measured. The R4 rivals are not ported
  (R4 rules and labels baked in).

## 11. What a customer fill is worth to the lean (`r5gen/fill_value.py`, `results/r5/fill_value.txt`, 2026-11-04)
Injected fills at zero subsidy, no rivals. RFQs are matched at row m = t0 + 9 at that row's price and the first hedge lands at
m + 1. Customer fills pay no fee (`engine.fill`). Penalties are checked just before the next match, so a fill may sit over the
limit; unwinding at m + 9 leaves one spare tick. Rule tested: "on" = the fill goes the way the lean holds (|E over 5 ticks| > 4 fee,
same test as `lean()`), held over the limit to m + 9; "off" = everything else, unwound at m + 1.

| per session | orders | notional | value at zero subsidy |
|---|---|---|---|
| live200 (20 sessions), on | 5,283 | 169M | +183k (~10 bp of notional) |
| live200, off | 9,567 | 181M | -23k (~1.3 bp) |
| live200, all | 14,850 | 349M | +160k |
| history (real, 100 RFQs per interval, per 100 intervals), on | 3,285 | 117M | +114k |
| history, off | 6,682 | 130M | -22k |
| history, all | 9,967 | 246M | +93k |

Other worlds, all fills: R4-style sign push +96k, half push +79k, no push -6k.
- Notional is concentrated: > 20k products are 4.4% of orders and 57% of notional; 2k-20k 21.6% and 34%; < 2k 74% and 9%.
- 1 bp on all notional costs 35k per session; a subsidy at the R3 level (.5 + .2/qty per unit) on all RFQs costs 43k, mostly on
  the < 2k band (31k), and is only ~.03 bp on products above 20k.
- Unmeasured: real rivals' bids in R5. R3 rivals bid ~.5 per unit at prices of 50-150 (~50 bp); whether bids scale with price is
  open, and it decides what notional costs. No R4 logs yet.
- Limits of this estimate: on-side value assumes the book is already at its limit; a real bot may unwind early on new RFQs. The
  hold needs a hedge that never misses its tick, because the penalty is 1% of price per unit (~1,800 per unit on the top product).

## 12. Real R4 session logs (`r4_results/`, 2026-11-04; scripts `r5gen/r4live_*.py`, outputs `results/r5/r4live_*.txt`)
Completeness (`r4live_check.py`, `r4live_zipcheck.py`): 3 zips, 422 distinct files, no file in two zips, every CRC good, all on disk.
`rfq`, `final_pnl`, `settlement_value` for all 100 sessions; `exchange_prices` 61, `trades` 59 (the rest are not in these zips). 59 sessions
have everything. `final_pnl` sums and RFQ wins reconcile exactly with `total_pnl.csv`. Sessions 87-90 have 1-2 fewer price rows. No bot stopped, 0 timeouts.

**Points** (`r4live_points.py`): the PDF rule reproduces `cumulative_scores.csv` exactly (ratio 10.00), N = 23; R5 is also P = 1000.

| team | PnL (rank) | orders/session (rank) | notional/session (rank) | points / 10 (P + O + N) |
|---|---|---|---|---|
| 5709 | 180,837 (8) | 877 (1) | 6.74M (4) | 136.2 (48.4 + 50 + 37.8) |
| 7669 | 240,234 (1) | 12 (15) | 0.65M (9) | 128.9 (100 + 7.7 + 21.3) |
| 5624 | 226,350 (5) | 421 (6) | 0.84M (8) | 123.1 (68.2 + 30.6 + 24.2) |
| 2152 | 239,243 (2) | 15 (14) | 0.33M (13) | 112.4 |
| 7882 | 127,878 (16) | 869 (2) | 9.37M (2) | 103.6 |
| 1960 (us) | 175,751 (9) | 103 (9) | 0.57M (11) | 79.8 |

**The six R4 customers: the starter was right and we were wrong.** Joint fit on live base returns (`r4live_struct.py`): min-norm form (same as R5), 200-tick box, best of
form x duration by SSE (sign/200 is 2,454 worse). AU3P, WX2F, ZE1K +.0073 to +.0080 and CJ4N, DQ2W, RT3B -.0071 to -.0080 bp/unit/tick (|t| 21-25); the other six |t| < 1.
Those are exactly the starter's CUSTOMER_TYPES. Our written R4 fit used the sign form, rejected WX2F/DQ2W/RT3B and added SF7C (ROUND4_FINDINGS 16-17, wrong), BUT the submitted bot did carry the six correct labels (`_LABELS` in `submit/r4_final/fial/1960_round4.py`): it used them at quarter strength (info_book .25, qty^.5) on top of the gap book and never traded the bases (net_free open). That, not the labels, cost the ~60k. Total push per unit:
R4 .0075 x 200 = 1.5 bp, R5 .0695 x 20 = 1.39 bp, so the same size, ten times faster.
- R5 has the same design (3 smart + 3 dumb, equal strength, min-norm), and our six stand at t ~ 30. History structure transferred to live in R3 and R4.
- Base positions at interval ends agree in sign with that flow: 2152 100%, 5709 97%, 7669 96%, 9786 91%, 4389 90%, 5624 87%, 9309 73%, 1960 48% (chance). The top four
  end every base at +-50 with the same signs (7669 vs 2152: 99.6%).
- The 60k we lost to the top: base PnL ~0 vs ~18k, formula products 142k vs 178k, rand products 30k vs 36k.

**Where PnL came from** (`r4live_pnl.py`, 59 sessions): customer fills to settlement ~ the subsidy paid (5709 -61.2k vs -61.8k; 7882 -43k; 3089 -48k), so fills paid back nothing. Settlement
jump ~1.2k for everyone. Top four within 1.5% (240.2, 239.2, 237.2, 236.9k), then 226k (-6%), 203k (-15%), 198k. Equity rises steadily, ~2.3k per interval.

**Auction** (`r4live_auction.py`, `r4live_auction2.py`, 295,000 fills in 59 sessions): every RFQ filled and every dealer quoted; no winner was better than -.99 per unit; median -7.4 per
unit, ~15x the R3 level. Late-session price to beat (intervals 50-95, `r4live_price.py`) = **13.9 per order + 19.7 bp of notional** (log residual sd .36). Early, big budgets bidding
(intervals 5-25): 52 + 38.5 bp. Stable across sessions (q4, 300-1k: 24, 24, 23.6, 25).
- Bidders run out. Median order cost by interval block: 10 (interval 1), 25 (2-3), 40, 61, 71 (11-15), 70, 66, 51, 34 (31-40), 28, then ~20 from interval 50. 8511 wins intervals 1-25 then
  stops; 5709 intervals 4-45 then stops; 7882, 3089, 2792 go on to the end. The first two intervals and the late stretch are the cheap ones.
- Style: 7114 a flat -3 per unit; 2259 and 6522 buy notional (2259 ~28 bp, most fills > 3k); 5709, 8511 ~92 bp of what they won; 5624 cheap products.
- Winners' shares: orders 17.4%, 17.1%, 16.2%; notional 22.8%, 20.3%.
- With rivals' winning prices fixed, cheapest first: 900 orders 11k, 1500 21k, 2000 33k, 3000 64k, 4000 116k, all 5000 261k; notional 11M 18k, 20M 42k, 30M 81k, 40M 147k.
- 45.8% of customer fills left the winner over the interval limit, and penalties stayed tiny (5709: 956 over 100 sessions). Over-limit fills are allowed and unwinding them works live.

**Timing**: the interval's first exchange trade landed on the first version in 99-100% of intervals for 2152, 4389, 5624, 5709, 9309, 6621 and us (our bot defined on_customer_result; 50 RFQs,
23 dealers); 7669 94%. 9786 was a tick late 87% of the time and still came third, because a 200-tick push forgives that; R5's 20-tick push does not.
Real demo at the full R5 boundary load (`r5bots/probe_load.py`, `results/r5/first_tick/load_summary.txt`): 150 quotes, 150 on_customer_result calls, 300 trades: max 0.031 s from quote() to hedge(),
3600/3600 trades on the RFQ row, 0 SLOW, same as without the callback. The learner can run; section 9's advice not to define on_customer_result is withdrawn. Not tested: 23 dealers at R5 load.

**Generator recipe** (`r4live_misc.py`): R4 history vs live gap phi .931 vs .929-.933, relative gap sd 5.96e-4 vs 5.83-5.95e-4, base vol 31.8 vs 30.9-32.2 bp/tick. Rand: settlement minus last exchange
price has the sd of an unknown draw (P132: 446 vs 448), so the market does not reveal the draw. All RFQs filled, so fills-don't-matter still cannot be tested.

**R5 projection** (`r4live_price.py`, live200 RFQs, rivals at R4 prices x mult, per session; assumes one flat late-session price level). **This corrects section 11's reading:** a fill is worth ~10 bp
on-side, the price to beat is 14 per order + 20 bp, so at R4 prices no fill funds itself. Orders and notional are a purchase.

| reservation (per order + bp of notional + half fill value) | mult | orders | notional | subsidy | net PnL effect |
|---|---|---|---|---|---|
| 15 + 0 | 1 | 3,849 | 5.8M | 46k | -43k |
| 25 + 0 | 1 | 8,824 | 20M | 145k | -135k |
| 15 + 10 | 1 | 5,785 | 60M | 136k | -85k |
| 25 + 15 | 1 | 11,747 | 157M | 396k | -291k |
| 25 + 25 | 1 | 13,356 | 283M | 698k | -551k |
| 40 + 0 | 3 | 2,652 | 3M | 85k | -84k |
| 40 + 25 | 3 | 3,830 | 17M | 163k | -152k |
| 40 + 40 | 3 | 5,147 | 74M | 421k | -378k |

Rivals' R5 bids are unknown: their budgets may stay put or scale with the ~10x PnL. Their R4 shares scaled to R5 are ~2,600 orders and ~80M notional.

**Points frontier** (`r5gen/r4live_frontier.py`, `results/r5/r4live_frontier.txt`, 20 live200 sessions): the projection above, priced by interval with the R4 cost curve, scored out of 200 against 22 rivals scaled from R4 shares and PnL ratios. A = our unsubsidised PnL equals the best rival; B = it leads by 5%. Base PnL 2.5M.

| reservation (per order + bp of notional) | mult | orders | notional | net PnL | % | ranks P/O/N in A | points A | points B |
|---|---|---|---|---|---|---|---|---|
| none | - | 0 | 0 | 0 | 0 | 1/-/- | 100 | 100 |
| 15 + 10 | 1 | 3,382 | 34M | -51k | -2.0 | 5/1/5 | 152 | 184 |
| 15 + 20 | 1 | 5,177 | 124M | -187k | -7.5 | 6/1/1 | 161 | 168 |
| 25 + 25 | 1 | 9,034 | 182M | -378k | -15.1 | 6/1/1 | 161 | 161 |
| 25 + 25 | 2 | 2,493 | 37M | -112k | -4.5 | 5/1/5 | 152 | 184 |
| 40 + 40 | 2 | 6,988 | 125M | -519k | -20.8 | 8/1/1 | 148 | 155 |
| 40 + 40 | 3 | 2,967 | 42M | -216k | -8.7 | 6/1/5 | 145 | 152 |
| 25 + 15 | 3 | 320 | 1M | -8k | -0.3 | 2/9/13 | 124 | 133 |

Buying only in intervals 1-2 and 50+ cuts the cost ~15% for ~12% fewer orders at 15 + 20. The notional rows above R4's price range are an upper bound on cost: flat per-unit bidders barely register above 20k. Fixed reservations collapse when rivals bid more, so the bot must target a share with a live learner and a budget, not a fixed price.

## 13. If every team has the logs and the push (2026-11-05; `r5gen/precision.py`, `r4live_game.py`, `r4live_game2.py`, outputs `results/r5/precision.txt`, `r4live_game*.txt`)
The lean is not competed away (R4 top four earned it at once), so it stops separating teams. PnL rank turns on precision, orders and notional on spend.
- Precision ladder vs the reference lean (H5 c4 push only): generated 20 sessions H1 c.25 + gap +5.9% (se .6), H1 c1 + gap +5.1%, push only H1 c.25 +4.0%; real history (one path, in-sample) +11.1%, +10.8%, +7.1%. Long horizons lose: H10 c4 -3.9% and -7.4%. One tick late with H1 c1 + gap: 2,408k to 2,301k generated, 2,004k to 1,991k history.
- R4 winners bid the same whatever the customer type (late cost over fit 1.00 for smart, dumb, noise, each team within .01). Whether they bid by lean side is untested.
- Budget model: rivals keep R4 subsidy as a share of PnL, so price to beat ~4.4x (field spend 7% of a ~10x PnL). Engines: k = spread relative to R4. lead = our capture over the best rival. Forced strategies, mult 4.4, points of 200:

| spend, reservation | orders / notional | k .2, no lead | k 1, no lead | lead 3% | lead 6% |
|---|---|---|---|---|---|
| 0 | 0 | 100 | 100 | 100 | 100 |
| 0.4%, 40 + 0 | ~300 / <1M | 109 | 126 | 126 | 126 |
| 3.4%, 60 + 10 | 1,779 / 3M | 111 | 118 | 133-149 | 149 |
| 6.1%, 60 + 40 | 2,425 / 13M | 120 | 139 | 139-146 | 177 |
| 13.8%, 60 + 60 | 3,134 / 43M | 96 | 145 | 99-145 | 121-145 |
| 21.2%, 80 + 60 | | 95 | 136 | 95-136 | 100-149 |

- 6.1% is the best or near best in almost every cell; it replaces the 8% of section 12. Orders come first: rank 1 on orders costs far less than rank 1 on notional once prices rise.
- Rule: spend close to the engine lead. Each 3% of lead is worth more points than any budget choice.
- `on_customer_result` gives every RFQ winner and price, so the bot can tally each rival's orders and notional inside a session and spend only what keeps it ahead.

## 14. Both engines through the sim, and the R4 teammate bot's concepts (2026-11-05)
- Bot `r5bots/r5_bot.py` (rules baked by `r5bots/bake_r5.py`; ref with close flat reproduces `lean_ref.py` to the cent). Golden gate `r5bots/gate_bot.sh`, `results/r5/golden_bot.txt`: 4 cases, 6 real-demo sessions including one full 100-interval session with customers on, 0 failed.
- Precision vs reference, no customers, paired through the engine (`r5bots/engine_cmp.sh`, `engine_table.py`):

| set | sessions | ref | precision | d | se |
|---|---|---|---|---|---|
| live200 100-199 (not used to pick the settings) | 100 | 2,276,533 | 2,385,114 | +108,581 (+4.8%) | 7,563 |
| half push | 50 | 1,105,604 | 1,218,391 | +112,787 (+10.2%) | 12,660 |
| sign push | 50 | 1,409,012 | 1,479,423 | +70,412 (+5.0%) | 12,208 |
| no push | 50 | 26,519 | 106,940 | +80,420 | 10,962 |

  Fees 16k vs 13k. 0 penalties, 0 rejects. c 1 and H 2 are within 1-2 se of the chosen settings. The history windows are in `results/r5/sim/engine_hist.txt`.
- Rivals: `r5gen/r4replay.py` fits bids by replaying the R4 auction (held-out subsidy 264k vs 258k real; cost curve 9, 24, 41, 57, 63, 65, 64, 33, 33, 33, 31, 27 vs 10, 25, 36, 60, 71, 71, 67, 52, 32, 28, 21, 20; 8511 overstated 18% vs 10.5%). Fields in `r5bots/rivals/` (`field_r4`, `field_hot`, `field_mid`), auction only; `r5bots/score_field.py` adds engine PnL.
- From `r4_teammates_bots/dqn_lo_w1_nftipnb.py` (`r5gen/r4live_nftip.py`, `results/r5/r4live_nftip.txt`): winning bids barely follow the gap (slope on z .15; good-side share of fills ~50%), so no gap pools. Last-update position against the gap is worth ~2.6k per session in R5; trades do land on the last version live.
- Censored learner + surplus bid + probes (`r5bots/r5_bot_v2.py`) vs the v1 quantile learner, precision, cap .08, 10 sessions, paired:

| field | variant | d PnL (se) | orders | notional | cost per order |
|---|---|---|---|---|---|
| hot | v1 | 0 | 1,947 | 18.0M | 97 |
| hot | v2 | -27.5k (8.1k) | 1,653 | 12.4M | 126 |
| hot | v2 no probe | -27.7k (8.1k) | 1,678 | 12.4M | 123 |
| r4 | v1 | 0 | 3,482 | 22.1M | 46 |
| r4 | v2 | -22.7k (7.6k) | 4,413 | 23.1M | 40 |
| r4 | v2 no probe | -21.7k (7.3k) | 4,422 | 23.0M | 40 |

  So the ratchet I suspected in v1 is not costing money as expected: v2 loses PnL in both fields, and fewer orders in hot. Probes change nothing. Do not adopt v2's learner on this evidence. In the r4 field v1 is 52% ahead of the top rival on orders, so the rank steering overspends there.

## 15. Simple plan: what the conclusions reduce to (`r5gen/simple_check.py`, `results/r5/simple_check.txt`, 2026-11-05)
- Real R5 history windows through the engine (2 sessions, in-sample): reference 1,726k, precision 1,901k (+10.2%, se 51k).
- Spending returns almost nothing as the bot buys now (hot field, 32 sessions, paired vs cap 0): prec08 subsidy 185k, PnL -173k, payback 7%, for 2,000 orders and 17.9M notional. Caps 6 to 15: orders 1,705 to 2,328, notional 14.5M to 48.8M, PnL -141k to -294k. Payback is low because the money goes to cheap products, where the fill value (~12 bp of very little notional) is nothing.
- Orders and notional are separate pools. By order notional, tenths of live200 RFQs: the bottom half is 7,425 orders and 2.2% of notional, at ~15 per order whatever the qty; the top tenth is 1,485 orders and 78% of notional (272.6M), median 103,646 per order, at 20.5 bp, and on the lean side it returns 10.6 bp (net 9.8 bp at R4 prices). Off side it returns nothing.
- So buy the two ends and skip the middle: orders from the cheapest RFQs, notional from the top tenth on the lean side. Value = larger of the order value and the notional value, plus side value. One ceiling per pool replaces steering by rival totals.
- Rough arithmetic at R4 prices: 2,600 orders ~40k; 80M on-side notional ~164k gross, ~79k net. Hot field prices paid so far: ~90 per order on products below 1k, 11-22 bp above 10k. Not yet simulated; prices above R4 product range are extrapolated.

## 16. Cap grid, hot field, final (`results/r5/sim/grid_hot.score.txt`, 50 sessions, live200 100-149, all variants exact, 0 crashes, 0 penalties)
Precision beats reference at every cap and in every scoring column. Points out of 200, rivals at ref engine k 1 / .5 / .2, then at precision engine k 1 / .5 / .2:
prec06 163 154 154 / 154 146 131; prec08 169 169 169 / 153 153 132; prec10 172 172 172 / 156 156 135; prec12 179 179 163 / 163 149 120; prec15 167 167 146 / 153 140 104.
ref06 144 136 121 / 121 107 68; ref08 149 149 128 / 134 122 85; ref10 153 153 120 / 139 126 89; ref12 160 145 121 / 145 133 96; ref15 156 136 100 / 149 130 97.
Best in most columns prec12, safest in the tight columns prec10 (worst case 135 vs 120). Field r4 and mid still to come.

## 17. Spending and PnL ceilings, and the resolved gap (2026-11-05; `r5gen/max_pnl.py`, `max_pnl2.py`, `resolved_gap.py`, outputs in `results/r5/`)
- R4 spend: 5709 61.8k per session (25.7% of the best PnL), 71 per order, p99 426; largest single order 1,787 (3089); field 260k per session. r5_bot in hot: cap 10 209k, cap 12 249k, median ~92 per order, p99 318-595, largest 7,732; x10 field 278k.
- Hindsight ceiling (future known, fees paid): R4 live 4.20M, R5 generated 12.96M, R5 real history 13.24M per 1000 ticks. Not reachable; it counts price noise as profit.
- Precision rule on R4 live with the true push: 179-186k, below the real top 240k, so it is no ceiling. No H or c helped (best 180k). Gap only 95k, push only 141k.
- Cause found in part: the gap term used the one-level formula. A derived price sits on referenced prices that have their own gaps, and those revert too, so the right term is the gap against the formula resolved to bases. R4 live 179k to 214k. R5 generated 2.549M to 2.600M (+2.0%, 8 sessions), real R5 history 2.009M to 2.083M (+3.7%). Still 26k short of the top R4 teams in R4, cause unknown.
- Bot: `r5bots/r5_bot_v5.py` = r5_bot with the resolved gap in the score, one-level gap kept for the closing.

## 18. Correction to section 17, and customer layers in the hot field (2026-11-05)
- CORRECTED: section 17 said the resolved-gap rule is 26k short of the top R4 teams, cause unknown. That compared a 12-session mean with a 100-session mean. On the same 12 sessions 7669 made 217,453 and the rule 213,984 (-1.6%), without closing or customers. By group 7669 minus rule: base +1.5k, rand +0.3k, formula +1.6k. Same position sign 93.7% of ticks (`r5gen/top_vs_rule.py`). So there is no hidden engine edge: v5 is about what the best R4 teams ran. Assume top rivals reach it, and judge bots in the columns with rivals at precision level.
- Push and gap weights of 1 and H 1, c .25 are the best tested on R4 live too.
- Hot field, 50 sessions: prec12 (v1 layer) 2,179k, 2,239 orders, 37.8M, 179 points; prec10 2,214k, 2,138, 26.1M, 172; v3c10 2,163k, 1,726, 37.5M, 171; v3c12 2,111k, 1,926, 42.4M, 159; v4c12 2,151k, 2,228, 18.1M, 169. The v1 customer layer stays best.

## 19. Is any PnL left in the prices? (`r5gen/residual_scan.py`, `residual_scan2.py`, `results/r5/residual_scan.txt`, real R5 history, 2026-11-05)
Next-tick move minus (push + resolved gap reversion), scaled, regressed on what a bot can see. Bases: every t below 1. Derived: R2 .00023 on 743,750 points; t up to 7.8 on lagged formula and gap moves, but adding any of them to the score changes rule PnL by -90k to +21k with no pattern across sizes (noise, one path, in-sample). No effect by tick of interval (slope .73-1.25 around 1, no pattern). Forecast slopes by price band .91-1.05. Per-product phi .92-.94; gap means small. Push slope .94 (only the scale, not the sign). So the engine uses what the prices offer.
Left over: closing (holding the interval limit one more closing tick ~1.2k, last-update gap ~2.6k), over-limit fills (up to ~183k before their price, section 11), and the subsidy itself (7% payback in section 15), the largest leak.

## 20. Items not yet recorded elsewhere (2026-11-05)
**Stress field x10** (`r5bots/stress.sh`, `results/r5/sim/x10.score.txt`, 20 sessions: bids 10x R4, budgets 2x their R4 share of PnL). Points with rivals at ref engine k .5:

| bot | PnL | orders (rank) | notional (rank) | spend | cost per order | points |
|---|---|---|---|---|---|---|
| v1 layer, precision, cap 12 | 2,205k | 2,118 (1) | 27.0M (5) | 278k | 131 | 176 |
| v3 cap 8 | 2,268k | 1,150 (6) | 29.3M (5) | 226k | 196 | 156 |
| v3 cap 12 | 2,171k | 1,577 (3) | 34.8M (4) | 330k | 209 | 163 |

Rivals at precision engine: 139 / 148 / 128 at k .5; 107 / 126 / 95 at k .2. Top rival fit5709 lost ~1.27M in subsidy for ~2,000 orders. v3 pays more per order because one ratio covers all RFQs, where v1 learns a level per pool.

**R4 team bids.** Plain fits to winners, biased up because only the best of 23 bids is seen, per unit: 5709 .41 + 39.3/q + 38.2 bp x P; 7882 2.09 + 15.7/q + 25.5 bp; 3089 .51 + 25.4/q + 32.5 bp; 2792 .65 + 11.2/q + 14.8 bp; 8511 -.31 + 41.7/q + 37.8 bp; 5624 4.01 + 12.2/q + 23.1 bp; 2259 .25 + 9.9/q + 24.5 bp; 7114 2.21 + 1.9/q + 5.8 bp; 1960 .09 + 9.6/q + 8.5 bp; 6522 .82 + 3.9/q + 20.3 bp; 2477 .57 + 14.3/q + 18.6 bp. Active intervals (10th-90th pct of wins): 8511 2-19, 5709 8-52, 7882 21-92, 3089 26-94, 2792 44-93, 2259 25-93, 1960 44-96.

Replay fit used by the rivals (`r5gen/r4replay.py`, `r5bots/rivals/r4_fit.json`): bid per unit = (a + b/q + c bp x P) x ramp x lognormal(sd) inside the window.

| team | a | b | c bp | ramp | sd | window |
|---|---|---|---|---|---|---|
| 5709 | 0.37 | 16.8 | 10.9 | 1.0 | 0.60 | 4-67 |
| 7882 | 0.70 | 6.2 | 16.3 | 1.0 | 0.60 | 13-98 |
| 3089 | 0.72 | 9.6 | 12.6 | 1.0 | 0.47 | 12-99 |
| 2792 | 0.80 | 14.3 | 8.3 | 1.0 | 0.05 | 31-98 |
| 8511 | 0.73 | 48.7 | 9.0 | 7.3 | 0.60 | 1-25 |
| 5624 | 0.86 | 10.7 | 0.7 | 1.0 | 0.41 | 4-98 |
| 2259 | 0.11 | 7.3 | 16.6 | 1.0 | 0.33 | 1-98 |
| 7114 | 0.45 | 8.8 | 0.0 | 1.0 | 0.51 | 6-99 |
| 1960 | 0.34 | 8.0 | 4.3 | 1.0 | 0.31 | 32-99 |
| 6522 | 0.80 | 10.4 | 10.9 | 1.0 | 0.06 | 2-98 |
| 2477 | 0.12 | 6.6 | 1.0 | 1.0 | 0.43 | 15-98 |
| others | 0.93 | 10.0 | 11.2 | 1.3 | 0.05 | 1-100 |

Held-out: subsidy 264k vs 258k real; 8511 overstated (17.6% vs 10.5% of orders), late cost ~27-31 vs ~20-21. Fields: `r4` as fitted; `hot` bids x 4.4, full-session windows, budgets at the R4 share of 2.4M paced by interval, 7882 and 2259 lean-side bidders (1.5x on side, .6x off), 7669 / 2152 / 4389 copies of our layer at caps .06 / .10 orders only / .10 notional; `mid` the same at 2.2x and half budgets. Teams absent from a field are silent: engine PnL only. Weakness: fitted rivals do not shade, so they overpay and may flatter us.

**R4 log observations.** R4 team shares of orders by price band: 7882 6% below 300, 23-26% above; 2259 0% below 300, 23% above 3k; 5624 and 2792 16-17% below 300. Slow calls (`timeouts.csv`): 9786 99 in 62 sessions, 7669 33 in 8, 6522 28 in 28; 0 timeouts, no bot stopped. 9786 was a tick late 87% of the time and still came third. Penalties: 5709 956, 9786 444, 2792 72 over 100 sessions, others 0. Fees 740k-1.6M per 100 sessions. Teams on the top four engines end every base at +- 50.

**Test incidents.** The first v3 hot run was stopped by `r5bots/ram_guard.py` when free RAM fell under the limit (three batches at once on a 15 GB machine with ~3 GB free). Run batches one at a time; one worker with 15 dealers takes ~285 MB.

**Archive.** Every bot version is kept in `r5bots/archive/` with a README. Nothing is discarded.

**Superseded statements.** Section 5 rand-neutral closing: flat on rand products is enough, because draws average zero over 1000 sessions. Section 9 advice against on_customer_result: withdrawn in 12. Section 11 fills funding themselves: wrong, see 12. Section 12 starter-label cause of the 60k: corrected there. Section 13 cap 6% and orders first: replaced by the grid in 16 (cap 10-12). Section 15 two ceilings and dropping the tally: tested as v3 and worse than the v1 layer (18, 20). Section 17 unexplained 26k: wrong, see 18.

## 21. Engine checks passed (2026-11-05)
`r5bots/r5_bot_v5.py` golden gate (`results/r5/golden_v5.txt`): 4 cases, 6 real-demo sessions, one full session with customers, 0 late messages, all identical. Through the engine, no customers, paired against the precision rule (`r5bots/v5_table.py`):

| set | sessions | reference | precision | v5 | v5 - precision (se) |
|---|---|---|---|---|---|
| fresh 150-199 | 50 | 2,266,109 | 2,363,572 | 2,414,229 | +50,657 (8,653) |
| half push | 50 | 1,105,604 | 1,218,391 | 1,289,755 | +71,364 (7,010) |
| sign push | 50 | 1,409,012 | 1,479,423 | 1,529,315 | +49,892 (9,741) |
| no push | 50 | 26,519 | 106,940 | 204,747 | +97,808 (7,219) |
| real history windows | 2 | 1,725,685 | 1,901,085 | 1,945,993 | +44,907 |

0 penalties, 0 rejects, all exact. Over-limit holds, hot field, cap 10, 25 sessions, paired: on minus off +18,331 (se 3,233), 0 penalties, same orders. Holds stay. Engine decided: v5.

## 22. Final base structure (2026-11-05): `r5bots/r5_final.py`, frozen as `r5bots/archive/r5_final_v1.py`
Engine: precision rule with the resolved gap (v5). Customers: v1 pool learner, rival tally, over-limit holds, cap 10%. Closing uses the ticks left. Pre-flight passed. Gate `r5bots/gate_final.sh`, `results/r5/golden_final.txt`: 3 prefix sessions and 1 full session with fills, strict mode, 0 late messages, 0 SLOW, all identical.
Cap choice, rivals at v5 level (`r5bots/rescore_v5.py`, `results/r5/rescore_v5.txt`), points at k 1 / .5 / .2: hot 8% 153 153 132, 10% 156 156 129, 12% 163 149 120; mid 8% 153 153 126, 10% 163 156 120, 12% 171 157 119; r4 8% 145 145 133, 10% 145 145 121, 12% 139 139 107.
Fresh sessions 150-199, strict, 0 crashes, 0 penalties, 0 rejects, all exact; cap-0 PnL 2,414,289 (`r5bots/final_table.py`): hot 2,227,741, 2,124 orders, 28.1M; mid 2,203,079, 2,929, 37.2M; r4 2,259,696, 3,942, 25.9M. Slowest interval start 206 ms. Rival behaviour remains extrapolated from R4.

## 23. Final bot on the real R5 history, and a sealed test set (2026-11-05)
`r5bots/final_hist.sh`, windows at rows 0, 1000, 1990 (real prices and RFQs, 100 RFQs per interval, not the live 150; the push was fitted on this history, so in-sample), strict, 0 crashes, 0 penalties, 0 rejects, all exact.

| field | cap 0 mean (windows) | final mean | orders | top rival orders | notional | top rival notional |
|---|---|---|---|---|---|---|
| hot | 2,097,386 (1,785k, 2,107k, 2,399k) | 1,887,186 | 1,295 | 1,404 | 9.6M | 52M |
| mid | same | 1,928,268 | 1,738 | 1,715 | 16.2M | 46M |
| r4 | same | 1,958,496 | 2,944 | 1,474 | 20.0M | 74M |

Rival budgets are per session, so at 100 RFQs they are 1.5x stronger per RFQ than in the live format; hot and mid are harder here than live would be. Three windows only. Order lead: lost in hot, thin in mid. Notional is weaker than on generated data.
Sealed set: `data/r5gen/unseen100`, 100 sessions, seed 9041, check_r5 PASS, nothing tuned on it. For the final confirmation only.

## 24. Customer layer: state and next questions (2026-11-05, written for the next working session)
Nothing here changes the bot. `r5bots/r5_final.py` is unchanged and equal to `archive/r5_final_v1.py`. All numbers come from `results/r5/sim/final_*.txt` (fresh live-format sessions 150-199) and `hist_*.txt` (section 23). Subsidy = cap-0 PnL minus final PnL. Budget used = subsidy / (.10 x cap-0 PnL + 3000).

| data | field | orders us / top rival (rank) | notional us / top rival (share, rank) | subsidy | budget used | cost per order | bp of notional |
|---|---|---|---|---|---|---|---|
| generated | hot | 2,124 / 1,870 (1) | 28.1M / 54.5M (51%, 6) | 186.5k | 76% | 88 | 66 |
| generated | mid | 2,929 / 2,499 (1) | 37.2M / 52.2M (71%, 4) | 211.2k | 86% | 72 | 57 |
| generated | r4 | 3,942 / 2,266 (1) | 25.9M / 101.9M (25%, 5) | 154.6k | 63% | 39 | 60 |
| history | hot | 1,295 / 1,404 (2) | 9.6M / 51.7M (19%, 8) | 210.2k | 99% | 162 | 219 |
| history | mid | 1,738 / 1,715 (1) | 16.2M / 45.7M (36%, 8) | 169.1k | 80% | 97 | 104 |
| history | r4 | 2,944 / 1,474 (1) | 20.0M / 73.9M (27%, 5) | 138.9k | 65% | 47 | 69 |

Ranks are among the field's teams, 15 in hot and mid, 12 in r4. History is 3 windows at 100 RFQs per interval, so its rows are thin.

**Corrections to what was told to the user with section 23:** notional is 19-36% of the top rival on history and 25-71% on generated data, not "5-27%" and "26-41%". The engine's lowest history window is 1.79M, so "1.9-2.4M" was too tight at the low end. "Rival budgets are per session, so history overstates the problem" was half an argument: our budget is per session too, so all budgets chase 2/3 of the RFQs, not only the rivals'. Why the bot does worse on history is still unproven.

**What the table does show.** RFQ size is not the cause: about 25k of notional per RFQ on history and 23k on generated data, summing every dealer in the r4 field. In hot, the bot's budget binds on history and does not on generated data. Top rivals' notional barely falls from generated to history (fit3089 53.6M to 51.7M), while ours falls 66% against 33% fewer RFQs. Rivals bid a fixed formula until a paced budget stops them, and fewer RFQs per interval means that budget lasts for more of them. The bot learns levels from those higher prices.

**Points at stake, N = 23:**

| rank | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| orders or notional points | 50.0 | 45.7 | 41.7 | 37.8 | 34.1 | 30.6 | 24.2 |
| PnL points | 100.0 | 91.5 | 83.4 | 75.6 | 68.2 | 61.2 | 48.4 |

**Next, in order:**
1. Fair history test, ~2 minutes at 3 jobs and only when no other batch is running. Copy each field with every rival `budget` and `cap` x 2/3, and run `final_hist.sh` with `"cap":0.0667,"seed_budget":2000` for the bot too, so budget per RFQ matches live. If the orders lead and notional come back, the history weakness is the format. If not, real RFQ flow differs from generated flow in a way the generator misses, and that is the finding to chase.
2. Only then look at notional. The obvious candidates are budget split between orders and notional, and how `lam_n` steers, since notional rank is the weakest of the three everywhere.
3. A higher cap is not the first thing to try, despite the suggestion given with section 23. Cap 12% was already scored in section 22: in hot it gains at k 1 (163 vs 156) and loses at k .5 (149 vs 156), in mid it gains at k 1 (171 vs 163) and is level below that, and in r4 it loses throughout (139 vs 145). Three history windows cannot overturn that.

**Sealed set.** The user's other session started `r5_teammates_bots/results/all33_unseen100` at 05:27 on 2026-11-05: `alt_B6_robust.py` against the 33 teammate bots on `unseen100`, which includes a copy of `r5_final.py`. Its results were not read here. If that run is used to choose between bots, `unseen100` is no longer unseen for the choice, and the final confirmation needs a new set from `r5gen/gen_r5.py` with a new seed.

**Deadline.** The PDF lists Round 5 as 06 Nov 2026, submissions due 11:59 pm that day, dates subject to change on the discord. Nothing is packaged in `submit/` for Round 5 yet.

## 25. Test candidate: two ceilings on the final engine (2026-11-05)
`r5bots/r5_two_ceilings.py` (frozen as `archive/r5_two_ceilings_v1.py`), asked for by the user to test against `r5_final.py`, which is unchanged. It is v3 with the resolved gap, so `_E` and `hedge` are identical to r5_final; customers = two ceilings + tally, cap 10% default, n_lo 3000, n_hi 20000. Earlier v3 results were on the one-level gap engine (sections 18, 20), so they do not carry over directly. Results pending, the user is running it.

## 26. Which world to trust, and the history weakness explained (2026-11-05)
Team test `r5_teammates_bots/results/mix3worlds`: 25 bots, 30 sessions in each of three worlds. A = `r5_teamtest/R5_SYNTHETIC_GENERATOR.py` (customers pick sides from future prices, no caused move). B = `r5_teamtest/B_generator_lab` (Weibull kernel push, strength in vol units). Ours = `gen_r5.py`. Summaries say NOT EXACT, from CPU load (6 jobs, 25 bots); no bot was behind and 0 crashed.

**Fingerprint** (`r5gen/world_fingerprint.py`, the same regression on all four, our six customers, 10 sessions each, min-norm flow on base returns):

| data | sum over lags 0-19 (bp per unit) | shape |
|---|---|---|
| real history | 1.29 (thirds 1.30, 1.15, 1.39) | flat to lag 19, then ~0 |
| ours | 1.32 | flat to lag 19, then ~0 |
| B | 0.73 | hump, peak at lags 4-7, fades past 20 |
| A | 0.18 | weak, gone by lag 12 |

Gap stats match in all four (phi .93, sd ~6.3 bp). It counts only our six customers: signal A or B placed in other customers is not seen. Live vs history: the same fit on the R4 history gives .0072 bp at 200 ticks (`r5gen/r4_strength.py`) against .0075 live, so strength carried almost exactly in R4. One round, not a guarantee.

**Decision: ours decides, B is the stress test (live push about half), A and the `all90` mean do not decide.** `all90` gives A and B two thirds of the weight, the main reason r5_final shows 11th on PnL there.

| world | r5_final PnL | subsidy | engine (PnL + subsidy) | JSv07_pnl (no customers) |
|---|---|---|---|---|
| ours | 2,229k | 252k | 2,481k | 2,026k |
| B | 1,215k | 137k | 1,352k | 1,489k |
| A | 484k | 54k | 538k | 827k |

Why we fall behind in A and B: our rule puts full limits on a push that is not there, which overrides the gap term. Bots with no orders and no lean make ~600-650k in every world, so in A the wrong forecast costs money against a plain gap engine. The JS bots carry an online drift gate that scales the push by its realised move. Not tested on our engine; it would be insurance against a weak live push, and it must cost nothing when the push is real.

**Real history, top teammate bots** (`results/r5/sim/hist_js.txt`, 3 windows, 10 bots, cap 10%, in-sample for the push for every bot): r5_final 1,919k, 2,995 orders, 33.3M, PnL #1 and orders #1. Two ceilings 1,895k, 2,475, 36.1M. R5_Pranay1 1,800k, JSv07_pnl 1,751k, JSv09 1,719k, 584, 41.5M, JSv11 1,588k, 957, 65.8M, negiSwarm 1,249k, 2,645, 53.7M. Our engine with cap 0 (2,097k) beat every bot in all 3 windows: +298k vs R5_Pranay1, +346k vs JSv07_pnl, +395k vs JSv04.

**r5_final vs two ceilings** (`mix3worlds`): PnL level (final +3k, +7k, +13k in ours, B, A), so same cost. Two ceilings buys about twice the notional and 25% fewer orders: ours 27.8M, 2,465 vs 14.6M, 3,252. Solo points, the other removed from the field: ours 180.6 both, B 105.0 final vs 102.3, A 49.9 vs 61.0. Ranks move on near neighbours, so this is a tie in this field. In the 10-bot history run final is ahead on PnL and orders. Two ceilings has not been run on the hot, mid or r4 fields on the v5 engine.

**The history weakness was the format, not real flow** (`r5bots/hist_scaled.sh`, every budget x 2/3, ours and rivals', hot and mid only since r4 rivals have no budgets). Live x 2/3 is the benchmark, because 100 RFQs are 2/3 of 150:

| field | orders (live x 2/3) | top rival orders (live x 2/3) | cost per order (live) | notional (live x 2/3) | ranks orders / notional |
|---|---|---|---|---|---|
| hot | 1,375 (1,416) | 1,247 (1,247) | 89 (88) | 29.1M (18.7M) | 1 / 4 |
| mid | 1,906 (1,953) | 1,678 (1,666) | 68 (72) | 22.0M (24.8M) | 1 / 6 |

Orders, rivals and cost all land on the benchmark, so real flow behaves like generated flow for the auction, and the customer layer can be judged on generated sessions. This replaces the "unproven" in section 24. The order lead is back in both fields. Notional is noisy on 3 windows (hot well above the benchmark, mid below), as a few large RFQs swing it.

## 27. Do history estimates survive into live? R3 and R4 checked (2026-11-05)
Full write-up with methodology: `LIVE_VS_HISTORY_CHECK.md`. Scripts `r5gen/r3_hist_vs_live.py`, `r5gen/r4_hist_vs_live.py`, outputs `results/r5/r3_hist_vs_live.txt`, `r4_hist_vs_live.txt`. The same estimators on history and live in both rounds: min-norm, 200-tick box, bp per unit per tick. R3 live 500 sessions, R4 live 61.

| metric | R3 history | R3 live | R4 history | R4 live |
|---|---|---|---|---|
| informed customers | 4 | same 4 | 6 | same 6 |
| kappa, pooled group | .0925 +- .0077 | .0758 +- .0020 | .0072 +- .0006 | .0076 +- .0001 |
| pooled live / history | | .82 +- .07 | | 1.04 +- .08 |
| joint per-customer live / history | | .91 | | 1.16 |
| total push, bp | 18.5 | 15.2 | 1.45 | 1.51 |
| vol, bp per tick | A 31.75, B 39.88 | A 31.96, B 39.79 | 31.85 | 31.32 |
| gap decay | .932 | .931 | .932 | .933 |
| gap shock | .0361 | .0362 | 2.129 bp | 2.179 bp |

- Structure carried exactly: same customers and signs, same min-norm split, same RFQ mix. Vol and gap within ~2%. The 200-tick stop is exact in R4 live.
- Strength carried within noise, and the errors go both ways, so there is no evidence of a consistent bias. Working range for R5 total push: 1.39 bp +- 20%, a judgement, likely cautious since R5's t is ~30 against ~12.
- Per-customer and per-quantity readings on one path are unreliable: H3VN +40% in R3, AU3P and DQ2W near half of live in R4, R4 history q2 almost 3x live. Equal strength within the group beat the fitted values. R3 live's q2 dip does not appear in R4 live.
- RFQ density 20 to 50 in R3 did not change strength per unit.
- Rough scale: from `live50_half` (1,290k vs 2,414k) the engine makes about 2.0M at -18%.

## 28. Why orders and notional fall outside our world (2026-11-05, `r5gen/mix3_customers.py`, `results/r5/mix3_customers.txt`)
The budget is the cause, not the world. r5_final's budget is .10 x (PnL + subsidy) + 3000, so a weaker engine buys fewer orders.

| world | engine | allowed | subsidy | used | orders | notional | cost per order |
|---|---|---|---|---|---|---|---|
| ours | 2,481k | 251k | 252k | 101% | 3,252 | 14.6M | 78 |
| B | 1,352k | 138k | 137k | 99% | 2,379 | 8.1M | 58 |
| A | 538k | 57k | 54k | 95% | 1,169 | 5.1M | 46 |

- Over all 90 sessions subsidy = 1.02 x allowed - 4k, corr .994. Orders vs allowed corr .94, notional .90.
- At equal engine PnL the worlds agree: engine .6-1.0M, B 1,821 orders vs A 1,715; 1.0-1.4M, B 2,281 vs A 2,129; 1.8-2.2M, ours 2,911 vs B 2,766.
- Less budget buys the cheapest orders first, so cost per order falls with it, and orders fall more slowly than budget. Engine 2.2-3.0M gives 3,319 orders, 1.4-1.8M gives 2,617: engine -35%, orders -21%.
- Every RFQ is filled by someone: 15,000 orders in all three worlds, so RFQs we drop go to bots whose bids hold. JSv09 283 to 1,203 from ours to A, JSv11 800 to 1,706, negiHunter 27 to 532; negiSwarm stays ~3,900. Both our bots share the field here, so each takes less than it would alone.
- Lower PnL itself: less push to trade (findings 26), and the rule still holds full limits on the forecast push, overriding the gap term. A plain gap bot makes ~600-650k in every world.

**Budget sits idle early, a separate issue (faster start tested and rejected, section 32).** In our world cum subsidy is 409 by interval 10, 19.8k by 25, 119k by 50, 191k by 75, 252k by 100. Estimating allowed from a straight-line PnL path gives about 28k, 65k, 127k, 189k, 251k, so the budget only binds from about interval 50. Orders per interval are ~1 in 1-10, 17 in 11-20, 50 in 21-30, 53 in 31-50, then ~30, while cost per order goes 35-40 early to 78-89 late. Likely cause: lam_o starts at 1 (worth = 15 + 10 bp) and rises 6% per interval, so bids stay under the price to beat for the first 20 intervals or so. This is a read of the logs, not yet tested. Test without editing r5_final: variant `"o":60`, or a higher `lam_up`.

**Candidates, untested:** a faster start; a paced floor under the budget, so a weak engine does not shrink orders, inactive when the engine is strong. A floor is a real PnL cost in exactly the worlds where PnL is short.

## 29. Two ceilings on the v5 engine against r5_final (2026-11-05, `r5bots/tc_fields.sh`, `r5bots/tc_table.py`, `results/r5/tc_table.txt`)
Same 50 fresh sessions (live200 150-199) and fields, cap 0 2,414k, all exact, 0 crashes, 0 penalties. Points with rivals at our engine level, k 1 / .5 / .2, ranks PnL/orders/notional at k .5.

| field | bot | PnL (vs final, se) | orders | notional | points k 1 / .5 / .2 | ranks at .5 |
|---|---|---|---|---|---|---|
| hot | r5_final | 2,228k | 2,124 | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | tc 10% | 2,168k (-59k, 4k) | 1,738 | 38.6M | 148 / 134 / 102 | 7/3/4 |
| hot | tc 12% | 2,121k (-107k, 5k) | 1,949 | 42.6M | 145 / 132 / 96 | 8/2/4 |
| mid | r5_final | 2,203k | 2,929 | 37.2M | 163 / 156 / 115 | 5/1/4 |
| mid | tc 10% | 2,167k (-36k, 3k) | 2,275 | 53.2M | 164 / 150 / 115 | 7/2/1 |
| mid | tc 12% | 2,117k (-86k, 4k) | 2,481 | 59.4M | 157 / 144 / 108 | 8/2/1 |
| r4 | r5_final | 2,260k | 3,942 | 25.9M | 145 / 145 / 116 | 6/1/5 |
| r4 | tc 10% | 2,163k (-96k, 3k) | 4,282 | 77.3M | 150 / 138 / 108 | 9/1/2 |
| r4 | tc 12% | 2,113k (-146k, 4k) | 4,763 | 86.9M | 155 / 143 / 107 | 9/1/1 |

Two ceilings buys far more notional (+37% to +198% at 10%) but gives up 36-96k PnL, because its budget is net of fill value, so gross spend can run past the cap. In a tight PnL field that loses more points than notional gains: r5_final wins hot at every k and every field at k .5 and .2, which is where rivals are close to our engine, and every team has the logs. Tc beats it only at k 1 in r4 and ties mid. This qualifies section 26: "same cost" held in the team field, where the budget was tighter. Decision: r5_final stays the candidate; two ceilings stays archived.

## 30. Can a session tell which world it is in? (2026-11-05, `r5gen/world_detect.py`, `world_detect_hist.py`, `results/r5/world_detect*.txt`)
Live estimate of push strength from data a bot has: cumulative realised base returns against its own 20-tick forecast, as a share of kappa .0695. No bot built.

| data | mean by interval 100 | sd at i10 | i20 | i50 | under .5 at i20 |
|---|---|---|---|---|---|
| real history, 21 overlapping windows | .97 | .20 | .12 | .07 | 0% |
| ours, 30 sessions | 1.00 | .14 | .09 | .06 | 0% |
| B, 30 sessions | .51 | .19 | .15 | .10 | 47% |
| A, 30 sessions | .09 | .15 | .10 | .06 | 100% |

Lowest real window: .61 at i10, .76 at i20. Under .7: 5% at i10, 10% at i15, 0% from i20. The real windows overlap, so about 3 are independent, and they have 100 RFQs, so noise is higher than live. Ours is circular as a false-alarm baseline; the real windows are the fair one.

- Detection works for "push nearly gone": threshold ~.5 from about interval 15-20 catches all of A and none of the real windows.
- It does not separate B from a true .8 world, which R3/R4 say is plausible (+-20%). At i10 a true .8 reads under .7 about a fifth of the time. A false alarm drops most of the push lean; missing A costs ~300k against the JS bots. So the trigger must sit low.
- B is not a switch case: its push is real at half strength and leaning still pays. Its loss to JS is more likely shape.
- Unmeasured and decisive: what we switch to. `live50_none`'s 205k was the push forecast left on in a no-push world, so it does not value a push-off engine. Test: `{"cap":0}` vs `{"cap":0,"kappa":0.0}` on A_gauss30 and mix_B30, no field.

Notional, next test before any design: `r5_two_ceilings.py` with `{"net":0.0}` on hot, mid, r4 separates better allocation from more spending. Note `lam_n` in r5_final only rises while spent < .8 of allowed, and the budget binds from about interval 50, so notional is starved late by design.

## 31. The JS engine, and whether one engine can lead every world (2026-11-05, `r5gen/world_forecasts.py`, `results/r5/world_forecasts.txt`)
**JSv04 / JSv07_pnl engine, read from source:**

| | r5_final | JS |
|---|---|---|
| push size | exact: kappa x price x qty, 20 ticks | from product vol, qty^.85, x sqrt(100 / RFQs), mostly done in 2 intervals (.48, .24 left) |
| who is informed | fixed six | starts from priors on 8 customers, learns each one live |
| live check | none | scales the push by its realised move (drift gate), also per-customer learning |
| gap | one-tick expected reversion, threshold .25 fee | per-product DP table with a no-trade band, signal mixes resolved and one-level gaps (.38) |
| bases | every tick | tick 0 of each interval only |
| closing | rule on ticks left | LP |

Its push form matches generator B closely (vol units, plateau by ~2 intervals), which is why B favours it. On real history it trails our engine by 300-400k (section 26).

**Offline replay** of the full-limit rule, no customers, no closing, not through the exchange; 3 history windows, 12 sessions per world. It reproduces the engine runs: history 2,097k vs 2,097k, ours 2,424k vs 2,481k, B 1,354k vs 1,352k, A 579k vs 538k, gap-only ~600-650k vs teammates' plain gap bots. `live` = push x strength estimated from the session so far, updated each interval, prior worth 10 intervals, clipped to 0-1.2. Not tuned: first setting tried.

| data | base | gap only | live (vs base, se) | oracle strength | B's hump shape |
|---|---|---|---|---|---|
| history | 2,097k | 621k | 2,103k (+6k, 5k) | 2,097k | 1,788k |
| ours | 2,424k | 607k | 2,424k (+0k, 3k) | 2,424k | 2,276k |
| B | 1,354k | 650k | 1,372k (+18k, 14k) | 1,378k | 1,420k |
| A | 579k | 699k | 729k (+150k, 36k) | 800k | 834k |

- A soft scale costs nothing where the push is real, even at its lowest reading (.77 on history, .83 ours), because full-limit positions follow the sign of E and a real push still wins it. This removes most of the false-alarm risk in section 30, which applied to a hard switch. The hump column is a world-specific oracle (true strength given); it is not usable as is.
- Push-off does beat push-on in A (+120k, se 77k), so our own gap mode is a real fallback, and scaling beats it.
- JS's blend adds nothing under this rule (-13k to -18k against resolved gap only). Its DP was not tested.
- Against JS (their 30-session means): ours lead ~+400k; B ~-120k; A ~-130k. Scaling closes A from ~-290k and barely moves B. Being best in A and B too would need live shape estimation and customer learning, not doable before the deadline.

## 32. Faster start: rejected (2026-11-06 early, `r5bots/fast_fields.sh`, `r5bots/fast_table.py`, `results/r5/fast_table.txt`)
r5_final settings only, same 50 sessions and fields, all exact, 0 crashes, 0 penalties. `o60` = o 60 (default 15). `o60s` = o 60 + seed_budget 15000. Points at k .5, then ranks PnL/orders/notional.

| field | bot | PnL vs final (se) | subsidy | orders | notional | cost per order | points k 1 / .5 / .2 | ranks at .5 |
|---|---|---|---|---|---|---|---|---|
| r4 | final | | 190k | 3,942 | 25.9M | 48 | 145 / 145 / 116 | 6/1/5 |
| r4 | o60 | +14k (2k) | 174k | 3,454 | 25.1M | 50 | 145 / 145 / 133 | 6/1/5 |
| r4 | o60s | +14k (2k) | 177k | 3,383 | 28.8M | 52 | 145 / 145 / 133 | 6/1/5 |
| hot | final | | 207k | 2,124 | 28.1M | 97 | 156 / 156 / 135 | 4/1/6 |
| hot | o60 | -30k (4k) | 231k | 2,190 | 21.9M | 105 | 156 / 142 / 118 | 6/1/6 |
| hot | o60s | -42k (4k) | 246k | 2,264 | 28.5M | 109 | 156 / 142 / 113 | 6/1/6 |
| mid | final | | 238k | 2,929 | 37.2M | 81 | 163 / 156 / 115 | 5/1/4 |
| mid | o60 | -16k (2k) | 245k | 2,900 | 27.9M | 85 | 156 / 142 / 108 | 6/1/6 |
| mid | o60s | -27k (2k) | 259k | 2,939 | 31.2M | 88 | 160 / 145 / 111 | 6/1/5 |

Buying earlier moves orders earlier, at a price, without adding many. r4, the only field with the R4 early rush, loses 12-14% of orders: o60 pays 58-68 per order in intervals 4-25 and final takes 1,859 orders at 56 in 26-50. Hot and mid spend more for almost the same orders and lose a PnL rank, and mid drops notional ranks. The only cheap early window is intervals 1-3 in r4: +112 orders at 48 vs 43, too small to matter, and absent from hot and mid.

**Correction to section 28.** The low early cost (35-40) was selection: final only won the cheapest RFQs early. Bidding higher there costs 58-83, so idle early budget is not a cheap source of orders. Decision: keep o 15.

## 33. Teammate's R3 report and generator A (2026-11-06, `r5gen/check_r3_report.py`, `r5gen/check_r5_customers.py`, `results/r5/check_r3_report.txt`, `check_r5_customers.txt`)
`r5_teamtest/R3_SIGNED_FLOW_REPLICATION_REPORT.md` holds up. Recomputed from the raw files with its rules, every headline number matches: pooled .09255 / .07539, OLS se .00772 / .00210, ratio .815, joint .08307 / .07554, corr .905, live halves, 50-session blocks .06196-.09138, all subgroups, distributed lag .0939 / .0100 / .0754. Small differences: history HAC .0079 vs .0075 (the lag length is not stated), history halves .0986 / .0861 vs .0991 / .0880 (how the split is made). Its closing-tick rule and session-clustered errors are better than ours, see `LIVE_VS_HISTORY_CHECK.md`.

It covers R3 only and does not defend A. Applied to R5, the same joint method contradicts A's premise (`SYNTHETIC_DATA_METHODOLOGY.md` 3.3: no customer passes FDR on holdout). Same split, fit on intervals 1-200, test on 201-300, Benjamini-Hochberg 5%:

| test | fit | holdout |
|---|---|---|
| joint 20-tick push on base returns | exactly our six | exactly our six, t 6-10, kappa .063-.081; other six |t| < 1.3 |
| own-product markout, 10 ticks | | 1 of 12 |
| own-product markout, 20 ticks | | 3 of 12 |

So the "none pass" result was a low-power test: an RFQ product's own return is mostly noise, while the push is spread over its bases and lasts 20 ticks. A then caps a logistic side tilt from that test at .35 and picks sides from a 10-tick look-ahead, which is why it shows .18 bp gone by tick 12 against the real 1.29 bp flat for 20 ticks. A is valid as a no-push stress test, not as a description of R5.

## 34. Two ceilings on gross spend: rejected (2026-11-06, `r5bots/tcnet_fields.sh`, `r5bots/tcnet_table.py`, `results/r5/tcnet_table.txt`)
`r5_two_ceilings.py` with `"net":0.0`, so the budget counts gross subsidy. Same 50 sessions and fields, exact, 0 crashes, 0 penalties. Points at k 1 / .5 / .2, ranks PnL/orders/notional at k .5.

| field | bot | PnL vs final (se) | subsidy | orders | notional | points | ranks at .5 |
|---|---|---|---|---|---|---|---|
| hot | final | | 207k | 2,124 | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | tc net 0 | -26k (3k) | 244k | 1,556 | 34.9M | 144 / 136 / 105 | 5/5/5 |
| mid | final | | 238k | 2,929 | 37.2M | 163 / 156 / 115 | 5/1/4 |
| mid | tc net 0 | +7k (3k) | 245k | 2,007 | 47.1M | 144 / 137 / 103 | 6/4/4 |
| r4 | final | | 190k | 3,942 | 25.9M | 145 / 145 / 116 | 6/1/5 |
| r4 | tc net 0 | -29k (3k) | 251k | 3,578 | 62.1M | 146 / 146 / 115 | 7/1/3 |

Part of the notional was allocation: at about the same budget notional rises 24-140%. But the orders pay for it in the fields with rivals bidding above R4 levels: orders fall 27-31% in hot and mid and the lead goes, from 1st to 5th and 4th. Only r4 keeps it. r5_final's edge is its order learner, so two ceilings stays archived. r5_final leaves budget unused (85% hot, 97% mid, 77% r4), so the remaining idea is a settings test on r5_final itself: `"nb":20` or 30, more value per notional inside the same layer, keeping the learner.

## 35. Live push scaling: passed (2026-11-06, `r5bots/r5_scaled.py`, `archive/r5_scaled_v1.py`, `r5bots/scaled_worlds.sh`, `sc_table.py`, `results/r5/sc_table.txt`, `golden_scaled.txt`)
r5_final with the push multiplied by s = (sa + n0) / (sb + n0), kept in 0-1.2, updated each interval: sa and sb are running sums of forecast x realised and forecast squared on base returns, n0 4e-4. `"scale":false` equals r5_final to the cent on 4 sessions. n0 was the first setting tried, not tuned.

Engine, no customers, through the exchange engine, paired off / on:

| data | sessions | off | on | change (se) | wins |
|---|---|---|---|---|---|
| real history | 3 | 2,097k | 2,107k | +9k (7k) | 2/3 |
| ours | 30 | 2,473k | 2,470k | -3k (1k) | 11/30 |
| B | 30 | 1,349k | 1,382k | +33k (8k) | 26/30 |
| A | 30 | 539k | 685k | +146k (20k) | 29/30 |

With customers, hot field, cap 10%:

| world | PnL off / on | change (se) | orders | notional |
|---|---|---|---|---|
| ours | 2,281k / 2,280k | -1k (4k) | 2,199 / 2,188 | 30.6M / 32.0M |
| B | 1,217k / 1,246k | +29k (8k) | 1,549 / 1,582 | 14.2M / 13.1M |
| A | 482k / 614k | +133k (19k) | 766 / 948 | 9.1M / 10.1M |

Fresh sessions 150-199 against r5_final, 0 crashes, 0 penalties, exact: hot -4k (3k), 2,133 orders, 28.1M, points 156 / 156 / 135, unchanged. Mid +3k (2k), 2,913, 37.2M, 163 / 156 / 120 (k .2 +5). R4 +1k (1k), 3,917, 25.9M, 145 / 145 / 116, unchanged. Slowest call 127 ms. Gate `r5bots/gate_scaled.sh`: 3 prefix sessions and 1 full session with fills, strict, 0 late messages, all identical.

Decision: r5_scaled replaces r5_final as the candidate. No points lost in any field, and the protection in A and B is real. It closes most of A's PnL gap to JS but not the shape gap in B (section 31). Pre-flight still to run on the file that gets submitted.

## 36. Notional weight nb on r5_final (2026-11-06, `r5bots/nb_fields.sh`, `nb_table.py`, `results/r5/nb_table.txt`)
Settings only: nb = bp of notional an order is worth, default 10. Same 50 sessions and fields, exact, 0 crashes, 0 penalties. Ranks PnL/orders/notional at k .5.

| field | bot | PnL vs final (se) | orders | notional | points k 1 / .5 / .2 | ranks at .5 |
|---|---|---|---|---|---|---|
| hot | final | | 2,124 | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | nb 20 | -19k (4k) | 2,079 | 44.1M | 163 / 163 / 130 | 4/1/4 |
| hot | nb 30 | -28k (4k) | 2,033 | 44.6M | 163 / 156 / 125 | 5/1/4 |
| mid | final | | 2,929 | 37.2M | 163 / 156 / 115 | 5/1/4 |
| mid | nb 20 | -3k (3k) | 2,665 | 45.1M | 163 / 149 / 115 | 6/1/4 |
| mid | nb 30 | -10k (3k) | 2,556 | 43.2M | 159 / 145 / 111 | 6/2/4 |
| r4 | final | | 3,942 | 25.9M | 145 / 145 / 116 | 6/1/5 |
| r4 | nb 20 | +3k (1k) | 3,948 | 31.7M | 145 / 145 / 121 | 6/1/5 |
| r4 | nb 30 | +4k (2k) | 3,932 | 37.8M | 149 / 149 / 125 | 6/1/4 |

Totals over the three fields, k 1 / .5 / .2: final 464 / 457 / 366, nb 20 471 / 457 / 366, nb 30 471 / 450 / 361. nb 20 is a tie on points. It is the first notional change that keeps the order learner and the order lead: notional +21-57%, orders 0 to -9%, PnL +3k to -19k. Correction (findings 37): 2,499 was the top rival against r5_final, not against nb 20. Mid's top rival rises to 2,664 orders when nb 20 drops orders, so the lead is 1 order against a se of 36, gone in practice. Point moves here are single rank crossings against fitted rivals, so the continuous changes matter more than the totals. nb 30 is worse.

## 37. nb 20 on top of scaling: no gain (2026-11-06, `r5bots/sc20_fields.sh`, `r5bots/sc20_table.py`, `results/r5/sc20_table.txt`)

Same 50 sessions (live200 150-199), fields hot, mid, r4, timing exact, 0 crashes. A low-memory notice reported this run as stopped, but all three fields finished by 01:11.

| Field | Option | PnL vs scaled (se) | Orders | Notional | Points k 1 / .5 / .2 | Ranks k .5 |
|---|---|---|---:|---:|---|---|
| hot | scaled | | 2,133 | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | scaled nb 20 | -17k (5k) | 2,084 | 43.4M | 163 / 163 / 130 | 4/1/4 |
| mid | scaled | | 2,913 | 37.2M | 163 / 156 / 120 | 5/1/4 |
| mid | scaled nb 20 | -9k (3k) | 2,665 | 45.4M | 159 / 145 / 111 | 6/2/4 |
| r4 | scaled | | 3,917 | 25.9M | 145 / 145 / 116 | 6/1/5 |
| r4 | scaled nb 20 | +1k (1k) | 3,974 | 31.7M | 145 / 145 / 116 | 6/1/5 |

Totals k 1 / .5 / .2: final 465 / 458 / 366, final nb 20 472 / 458 / 367, scaled 465 / 458 / 371, scaled nb 20 468 / 454 / 357 (small differences from findings 36 are rounding of the summed fields).

Mid is the deciding field. With nb 20 the top rival (2152) takes what we drop: scaled keeps 2,913 vs 2,501, a 16% lead; nb 20 is 2,665 vs 2,664 without scaling and 2,665 vs 2,690 with it, against a se of 36-39. So the order lead there is a coin flip with nb 20 in both bots, and the rank gap between them is noise. nb 20 buys notional rank 4 in hot (+7 points) but risks orders #1 and a PnL rank in mid (-4 and -7). Scaled at nb 10 remains the candidate; nb 15 is untested.

## 38. nb 15 on r5_scaled (2026-11-06, `r5bots/sc15_fields.sh`, `sc15_table.py`, `results/r5/sc15_table.txt`)

Same 50 sessions, timing exact, 0 crashes. Rule set before the results: adopt only if the mid order lead stays above ~75 orders (2 se) and notional rank improves in hot. It passed: mid lead +146, hot notional rank 6 to 4.

| Field | Option | PnL vs nb 10 (se) | Orders (lead over top rival) | Notional | Points k 1 / .5 / .2 | Ranks k .5 |
|---|---|---|---|---:|---|---|
| hot | nb 10 | | 2,133 (+256) | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | nb 15 | -4k (4k) | 2,107 (+216) | 38.8M | 163 / 163 / 136 | 4/1/4 |
| hot | nb 20 | -17k (5k) | 2,084 (+137) | 43.4M | 163 / 163 / 130 | 4/1/4 |
| mid | nb 10 | | 2,913 (+413) | 37.2M | 163 / 156 / 120 | 5/1/4 |
| mid | nb 15 | -4k (3k) | 2,767 (+146) | 43.0M | 163 / 156 / 115 | 5/1/4 |
| mid | nb 20 | -9k (3k) | 2,665 (-26) | 45.4M | 159 / 145 / 111 | 6/2/4 |
| r4 | nb 10 | | 3,917 (+1,651) | 25.9M | 145 / 145 / 116 | 6/1/5 |
| r4 | nb 15 | +2k (1k) | 3,944 (+1,655) | 29.1M | 145 / 145 / 121 | 6/1/5 |

Totals k 1 / .5 / .2: nb 10 465 / 458 / 371, nb 15 472 / 465 / 372, nb 20 468 / 454 / 357. Most of hot's notional comes by nb 15 for a quarter of nb 20's PnL cost. The mid lead still falls by two thirds, so nb 15 is near the edge.

Field x10 (rival budgets up to 1.23M, 51% of the engine): nb 10 orders 1,917 vs top rival 1,982, ranks 4/2/5, k .5 155; nb 15 1,792 vs 1,986, 4/2/4, 159, PnL -8k (3k). Heavy spenders take orders #1 here at either setting, and the total barely moves.

## 39. Teammate's paired A/B 70/30 generator: not a decider (2026-11-06, `r5gen/check_paired.py`, `results/r5/check_paired.txt`, sample `data/r5gen/paired20`)

20 sessions per type at 150 RFQs. What it is: our world's push with per-customer coefficients from a joint fit on the whole history (.067-.079, others zero), plus a fitted covariance and per-product relative gaps. Type B multiplies each customer by 0.8-1.2 per session on the same shocks and RFQs. 30% of sessions are hand-made price stress in both types.

Good: push and engine match ours. Sum to lag 19 1.35 bp flat then 0 (history 1.29, ours 1.32); gap phi .930; replay push + gap 2,476k vs ours 2,424k, gap only 589k vs ours 607k and history 621k. The push is caused, so no look-ahead.

Problems:
- **Drift.** It adds the mean of 2,000 history residuals to every session: median 424 bp per 1,000 ticks against 1,055 bp of noise, the same sign each session (correlation with history's drift .93, ours .01; 68% of bases move that way per session, ours 48%). In history this is noise: median |t| .63, 1 of 50 bases above 2, correlation with the next 1,000 ticks -.05. A bot that holds or learns base drift gets paid for something that should not exist.
- **Gap structure.** Gaps are independent per product on the resolved formula. One-level / resolved sd 1.21 vs .685 in history and ours; child vs parent gap change correlation .02 vs .57. Replay barely notices (blend vs gap gives the same gap in all worlds), but it misrepresents one-level gap logic.
- **A vs B is not two worlds.** Same roles and same shocks, only +-20% strength: the +109k (se 45k) B - A on 8 sessions is the sample's mean multiplier (fingerprint 1.41 vs 1.35). No weak-push session exists in either type.
- **Stress.** The 30% are hand-made, and the push stays on in all of them (replay 1,985-2,841k); vol carried from history to live in R3 and R4.
- **Format.** Defaults to 100 RFQs and 1,001 rows; needs 150 RFQs, 3 closing rows and an adapter. It has no rivals, so it adds nothing on orders or notional beyond the field used.

Decision: same conclusion as our own set at the engine level, with one artefact in drift. Do not choose a bot on it. Reasonable only as a duplicate of ours after zeroing mu, keeping the calibrated sessions.

## 40. Why negiSwarmBot and negiTitanBot get their orders and notional (2026-11-06, `r5bots/swarm_check.sh`, `titan_check.sh`, `swarm_table.py`, `results/r5/swarm_table.txt`)

mix_ours30, same sessions as the team test, only rivals with 100+ orders there; the cut field reproduces the team test within 2% (Swarm 3,945 vs 3,919, Titan 1,653 vs 1,622, r5_final 3,224 vs 3,280). off = no order or notional value, so the paired PnL gap is the true cost. b10 = 10% budget rule on its own PnL, which is about 165k, not our ~245k, because its engine earns less. All exact, 0 crashes.

| Bot | True cost (se) | Per order | Orders | Notional | PnL off / on |
|---|---:|---:|---:|---:|---|
| Swarm | 277k (3k) | 70 | 3,945 | 9.7M | 1,769k / 1,492k |
| Swarm b10 | 148k (4k) | 62 | 2,379 | 5.0M | 1,769k / 1,621k |
| r5_final, team test, subsidy | 247k | 75 | 3,280 | 13.8M | |
| Titan | 487k (18k), 54 bp | 295 | 1,653 | 90.1M | 1,751k / 1,264k |
| Titan b10 | 142k (5k), 47 bp | 334 | 426 | 30.6M | 1,751k / 1,609k |

Swarm: mostly money and selection, not a better price. It spends 12% more than r5_final for 20% more orders. In each size band up to 10k it pays about what we pay (63, 67, 76 vs 59, 64, 78). The saving comes from skipping larger orders: 118 orders above 10k vs our 349 at 128, which is why it has 30% less notional. Interpolating its two budgets, our 247k would buy it about 3,600 orders, roughly 10% more than r5_final and a third less notional; that is a rough estimate. Its PnL gap to us is nearly all engine: off 1,769k, while its order spend is close to ours. When Swarm spent half, r5_final did not gain (3,108 vs 3,224), other bidders took those orders.

Timing: Swarm buys evenly, about 40 per interval, at 60-79. r5_final buys 18 in intervals 1-10, 408 in 11-25 at 48, 1,335 in 26-50 at 75 and pays 83 from interval 51. Swarm's intervals 1-10 cost 79, dearer than the 60 it pays afterwards at b10, so the very first intervals are not a bargain. Intervals 11-25 look under-used: open, tested next.

Titan: settings only, no new logic. Notional against these bots costs 47-54 bp, 2.5x the 17-19 bp we pay on 50k+ orders in the fitted fields, because Titan, Lagrange and JSv11 all contest large orders. Notional gains measured on fitted fields may be too good; tested next against these bidders (`r5bots/team_check.sh`).

## 41. Options against the teammates' real bidders (2026-11-06, `r5bots/team_check.sh`, `team_table.py`, `results/r5/team_table.txt`)

mix_ours30, 10 sessions, the 9 rivals that win 100+ orders plus team-test means for the rest, r5_final not in the field. All exact, 0 crashes. Changes are paired against nb 10.

| Option | PnL (se) | Orders (se) | Notional (se) | Wins above 50k | Ranks |
|---|---:|---:|---:|---:|---|
| nb 10 | | 3,240 | 14.7M | 6 | 2/2/6 |
| nb 15 | +0k (1k) | +28 (49) | +0.0M (0.4) | 5 | 2/2/6 |
| +10 bp above 50k | -0k (1k) | +24 (34) | -0.2M (0.4) | 5 | 1/2/6 |
| same, from interval 51 | +0k (1k) | +5 (11) | +0.1M (0.1) | 6 | 1/2/6 |
| nb 15, lam_up 1.10 | +2k (2k) | -315 (92) | +3.2M (1.0) | 36 | 1/2/6 |

PnL rank 1 vs 2 here is a coin flip against r5_two_ceilings on a gap under 2k; the 8-point swing in the table file is not real. Nothing above changes a real rank.

nb and the bonus do nothing against these bidders, for good or bad. Likely reason, from the code: lam_n can only rise while me_o >= top_o, and Swarm leads orders from the first intervals, so the notional value never climbs. Not measured directly.

The faster ramp did buy more early (intervals 11-25: 752 at 67, vs 398 at 47) but paid more later (26-50: 806 at 83 vs 1,304 at 74) and lost 10% of orders. Intervals 11-25 are not cheap once we bid for them: the 48 was selection again, as in findings 32. Rejected. lam_up also moves lam_n, so it is not a clean order-only ramp.

Field dependence: nb 15 gains 3-11M notional against fitted rivals (findings 38) and nothing here. Its PnL cost is within noise in both, but it cuts the mid order lead from +413 to +146, so it is a cheap option, not a sure gain.

## 42. Rivals chasing orders at 20-30% of PnL (`r5bots/chase_fields.sh`, `chase_table.py`, 2026-11-06)

r5_scaled at caps 10, 15, 20 on fitted fields with the copy rivals raised to 20-30% of PnL, 50 sessions each. Full table `results/r5/chase_table.txt`. Totals k 1 / .5 / .2 over the three fields: cap10 449 / 404 / 298, cap15 457 / 411 / 306, cap20 432 / 377 / 296.

- Holding cap 10 we drop to orders #2 (mid) or #3 (hot), PnL steady at 2.17-2.19M.
- cap15 costs 87-117k PnL, cap20 152-212k. The cap15 gain is notional, not orders: in mid notional goes 27M to 55M because 50k+ wins go 64 to 163 at about 780 each. The jump fits retaking orders #1, which unlocks `lam_n` (the `me_o >= top_o` gate, section 41), but the extra 100k of budget changes at the same time, so this run doesn't separate the two.
- cap15's +7 to +8 points assumes no PnL rival sits within 87k. Section 43 has one at 57k, so raising the cap is not the answer. Moving budget inside 10% is the better test.

## 43. 22 real bots on a new seed (`r5_teammates_bots/results/ours100_22bots`, 100 sessions, seed 8123, 2026-11-06)

The user's run. r5_scaled (nb 10, same md5 as the archive) against 21 teammate bots on `data/r5gen/ours100_s8123`. Scripts `results/r5/o22.py`, table `results/r5/o22_table.txt`. Timing said NOT EXACT because of 24 jobs (one 485 ms call), but interval start max was 6 ms and no burst passed .25 s, so the result stands.

- r5_scaled: PnL 2,229,908 rank 1, orders 3,292 rank 3, notional 11.1M rank 7, 167.8 points, also #1 on points. Next: myteam_bot6 146.4, JSv09 126.9.
- PnL lead over JSv09 +57.5k (se 13k), we win 68% of sessions.
- Gross 2,482,654, subsidy 252,746 = 10.2%, 76.8 per order, so the 10% cap binds.
- Orders: Swarm +606 ahead (se 40), moh4 +348 (se 51), Lagrange 1,680 behind. Rank 3 is fixed both ways.
- Notional: moh4 93.4M, Titan 74.6M, Lagrange 65.5M, bot6 22.6M, bot5 16.8M, JSv11 15.5M, us 11.1M. +4.4M = rank 6, +5.7M = rank 5, +11.5M = rank 4 (+10.9 points).
- moh4 spends up to 90% of PnL: PnL 926k, 95.8 points. A heavy chaser exists and it finishes far below us.
- Whales: per session 354 RFQs of 200k+ hold 168M of 348M, 764 of 100k+ hold 223M. We win 3 of 50k+ per session. Our orders below 500 notional: 710 at 61, 43k a session.
- Whale price among teammates: JSv11 differs from JSv09 only in the customer layer: -47k (se 7k) for +5.5M and +79 orders, 86 bp. myteam_bot5/6 also differ in `_hedge`, so their 23-82 bp mixes engine and customers. Measured whale wins in chase runs: about 780 each.
- Cause: from `_steer`, a rival leading orders raises `lam_o` every interval and blocks `lam_n`; the budget binds as well. Trace in `results/r5/sim/rank_off.trace` once `r5bots/rank_check.sh` finishes.

## 44. Order goal by projected finish (`r5bots/r5_rank.py`, `rank_check.sh`, `rank_table.py`, `results/r5/rank_check_table.txt`, 2026-11-06)

r5_scaled plus one rule: from interval 50 a rival that leads us now and is projected to finish ahead (rate over the last 10 intervals) is dropped from the order goal, and notional no longer waits on it. `rank_from` 0 equals r5_scaled to the cent on 2 sessions. mix_ours30 sessions 0-9 against the 11 buyers of the 22-bot run (`r5_teammates_bots/results/o22_field`), all exact, no crashes.

| | PnL d (se) | orders | notional | ranks of 12 | spent / allowed at end |
|---|---|---|---|---|---|
| off | 2,109k | 3,321 | 10.6M | 1/3/7 | 241k / 238k |
| r50 | +55k (14k) | 2,675 | 8.5M | 1/3/11 | 186k / 238k |
| r50n (room .95) | +52k (13k) | 2,648 | 9.2M | 1/3/10 | 186k / 238k |

- Trace confirms section 43: with the rule off, `lam_n` sits at .26-.58 all session while `lam_o` reaches 6-9. We bid about 3-5 bp of notional.
- Both versions fail the pre-set rule. `lam_o` fell, but `lam_n` rose too slowly (end 0.64 and 1.8, so 6-18 bp, against big-order prices of 40-85 bp), so 52k sat unspent and notional fell. Ranks 7 to 11 for -2M: 8-11M is a crowded band.
- Useful: at the 10% cap the rule released 52k with the order rank unchanged.
- Whale price paid: r50n 100k+ wins cost 1,386 for about 250k notional, 55 bp, against 85 bp on 10-50k tickets. Big tickets are the cheapest notional.

## 45. Round 4 mistakes checked against Round 5 (2026-11-06, `results/r5/r4_recheck.py`, `results/r5/r4_recheck.txt`, ROUND4_FINDINGS, R4_SESSION_LOG_FINDINGS)

What we expected in R4 against what happened: orders 1,100-1,900 per session vs 103, notional 6.3M vs .57M, top PnL cluster 150-172k vs 240k, informed flow "tiny" vs the main source of money. Spend was 1,538 per session, .9% of gross, against a budget of 6%: the price limit bound first (about 4 per order, 12 at most, against a real 14-70).

**Real R4 spend:** field 260k per session = 1.08 x top PnL. Five teams spent 23-29% of gross (5709, 7882, 3089, 2259, 8511). Top six gross within 2%.

| Spend from the top gross, R4 spacing | PnL rank |
|---|---|
| 2% | 3 |
| 5% | 5 |
| 10% | 6 |
| 15% | 6 (net 206k, next team 203k) |
| 25% | 8 (5709) |

**Consequences for R5:**
- Same mistake still open: a value too low to reach the market. R4 did it on orders, r5_scaled does it on notional (3-5 bp bid, 40-85 bp price among teammates, 20-33 bp in R4 logs). The bonus test addresses it. `lam_o` has no such problem: it reached 6-9 x 15 per order.
- Same mistake still open: reading teammates as the top of the field. Section 18 found v5 about equal to 7669, so top teams can match our engine and spend ~1%. At 10% expect PnL rank about 5-6, not 1. The 57k lead over JSv09 is not protection.
- Field weight: total budgets are mid 1.28M, hot 2.55M, x10 5.10M against 2.6M if the R4 ratio holds at 2.4M PnL. Hot is the central case, mid the mild one, x10 about double. The r4 field has no budgets.
- CORRECTION: k is not "closeness" as labelled: e = (1 - (1 - c) k) E0, so k 1 keeps R4's engine gaps and k .2 brings rivals close to ours. Cap 12% gains at k 1 and loses at k .2 (+9 / -12 / -24). Earlier text saying it wins only if rivals match our engine had this backwards. The conclusion against 12% is unchanged only if rivals close up.
- The pre-set rule "PnL ahead of JSv09" is a teammate check. Judge by points across fields at all k, hot first, plus ranks against real bidders.
- Fixed since R4: position size from the signal (full limits), bases traded, engine checked against 7669 on the same sessions, no fixed order limit, live push scaling, generator and rules from logs.
- Before submitting anything from `r5_rank.py` or `r5_big.py`: remove the `trace` file write (no file I/O), and check `total=100` against the announced format. The projection needs the session length, which CLAUDE.md warns about.

## 46. Notional floor once an order leader is out of reach (`r5bots/rank2_check.sh`, `results/r5/rank2_check_table.txt`, 2026-11-06)

r5_rank with `lam_n` held at `n_floor` when the order goal drops below the top rival, room .95. mix_ours30 0-9 against the 11 real buyers, 10% cap, all exact, no crashes. Ranks of 12.

| | PnL d (se) | subsidy | orders (d, se) | notional (d, se) | 100k+ wins | ranks |
|---|---|---|---|---|---|---|
| off | 2,109k | 242k | 3,321 | 10.6M | 2 at 606 | 1/3/7 |
| f4 | +16k (6k) | 231k | 2,494 (-827, 149) | 18.5M (+7.9M, 1.7) | 30 at 1,552 | 1/3/6 |
| f6 | +10k (4k) | 237k | 2,400 (-921, 142) | 19.8M (+9.2M, 1.5) | 33 at 1,811 | 1/3/5 |
| f8 | +2k (3k) | 245k | 2,426 (-895, 136) | 19.5M (+8.9M, 1.2) | 33 at 1,804 | 1/3/6 |

- First variant to raise notional against real bidders: about +85% for no PnL cost and no order rank lost. Against these bidders 100k+ wins cost about 55 bp.
- More than 6 buys nothing extra: the price cap and budget bind. The rank 5 vs 6 split is a 0.4M margin on myteam_bot5, within noise.
- Price paid in intervals 76-100 rose to about 320 per order because most of the budget goes to big tickets by then; `over` is true in about 70% of sessions from interval 60.
- moh4 picks up the orders we drop (3,602 to about 4,250).
- Lost orders are all after interval 50, so the count falls 28%. Safe here (Lagrange 1,950), not in a field with a close rival, hence `rank_fields.sh`.

## 47. Notional floor on the fitted fields (`r5bots/rank_fields.sh`, `rankf_table.py`, `results/r5/rankf_table.txt`, 2026-11-06)

Low-memory guard stopped the background task at 07:00, but `rank_fields.sh` kept running: r4 finished at 07:04 and x10 at 07:14, all 50 sessions. `big_check.sh` never ran (no output file). An earlier version of this section used 25 r4 sessions and said x10 had not run. Against r5_scaled on the same sessions. Points k 1 / .5 / .2, small k = rivals close to our engine.

| field | variant | PnL d (se) | orders lead | notional | points | ranks at k .5 |
|---|---|---|---|---|---|---|
| hot | off | 2,224k | +256 | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | f4 | -22k (3k) | +95 | 38.4M | 163 / 156 / 125 | 5/1/4 |
| hot | f6 | -25k (3k) | +66 | 37.6M | 163 / 149 / 125 | 6/1/4 |
| mid | off | 2,206k | +413 | 37.2M | 163 / 156 / 120 | 5/1/4 |
| mid | f4 | -8k (2k) | -506 | 54.7M | 171 / 157 / 123 | 6/2/1 |
| mid | f6 | -8k (2k) | -464 | 53.4M | 171 / 157 / 123 | 6/2/1 |
| r4 | off | 2,260k | +1,651 | 25.9M | 145 / 145 / 116 | 6/1/5 |
| r4 | f4, f6 | -4k (1k) | +1,692 | 29.9M | 145 / 145 / 116 | 6/1/5 |
| x10 | off | 2,195k | -65 | 26.8M | 163 / 155 / 128 | 4/2/5 |
| x10 | f4 | -3k (3k) | -375 | 36.7M | 167 / 159 / 132 | 4/2/4 |
| x10 | f6 | -9k (2k) | -433 | 33.5M | 167 / 159 / 132 | 4/2/4 |

Totals over hot, mid, r4: off 464 / 457 / 371, f4 479 / 458 / 364, f6 479 / 451 / 364. With x10: off 627 / 612 / 499, f4 646 / 617 / 496, f6 646 / 610 / 496.

- Fails the pre-set rule: order lead lost in mid. Mid's off run wins orders in 94% of sessions, so the projection gave up a race we were winning. This is the false give-up risk: rivals who fade after interval 50 look out of reach at interval 50.
- Hot lead falls to +66 to +95, lead > 0 in 68% of sessions against 88%. In x10 we are already 2nd on orders; the floor widens the gap, lead > 0 in 12% of sessions against 42%, at no rank cost.
- Points are mixed: gain at k 1, flat at k .5, loss at k .2. f4 is at least as good as f6 in every column. Not adoptable as it stands.
- Next: make the give-up harder to trigger (later start or a margin on the projection), then re-test against both the real bidders and mid. A later start leaves less budget for big tickets.


## 48. Can customers change role? (`r5gen/cust_watch.py`, `results/r5/cust_watch.txt`, 2026-11-06)
Question from the user: the other six show slight informedness, so measure all 12 live and adapt if one behaves differently. Joint 12-customer fit per session on the real logs, no demeaning, growing window as a bot would see it.

- R4 live, 61 full sessions, 366 noise customer-sessions: t sd .94-.98 at intervals 30, 50, 100, |t| > 3 in 1 of 366 at each (chance 1.0). This is the N(0,1) of no signal. Pooled kappas are within +-.0005 of 0 except SF7C +.0009 (se .0004), 12% of strength, one of 12, and +.0002 in the earlier pooled fit.
- R4 informed: strength 1.03 sd .44 at interval 100 with mean t 2.4, and 1/2.4 = .42 is the sd of pure estimation noise, so no real session-to-session spread. Wrong sign 2 of 366, chance gives about 3. First half vs second half of a session: correlation -.03, so no customer is stronger or weaker for a whole session.
- R3 live pooled (`r3_hist_vs_live.txt`): the 8 noise customers all |t| <= 1.2. History's SA4L -.039 (t -2.0) went to -.001 live. R4 history's largest noise value GY8M +.0015 (t .9) went to +.0003 live.
- R5 history: the other six max |t| 1.4 over 300 intervals. JH4X, the largest in a window, reads t +2.2, +.9, -.7 over the three disjoint windows, so the slight informedness changes sign and is sampling noise.
- No role has changed in any of R3 live, R4 live or between R5 history windows. Power is finite: R4 session t is ~2.4 per customer, so this rules out common or large changes, not a rare single-session one. R5 sessions have more power (findings 8: t > 3 for a full-strength customer in 68% by interval 20; R5 history windows t 5-10 at 100 RFQs).
- Worth if it ever happened: a noise customer turning fully informed adds about 1/6 of 2.3M = 380k per session; caught at about interval 30 at a strict threshold, ~270k. Six noise customers tested every interval need t > ~4.5 to keep false alarms rare. A dropped or flipped informed customer is partly handled already: r5_scaled's s falls to ~.83 or ~.67.
- Judgement: insurance against something not seen in three rounds. Do not lean on the small estimates (that is what findings 3 rejected). A passive log-only watch has no value because a bot cannot act on a log. Not built.

## 49. R5's demo-data analysis run blind on R3 demo, graded on 500 R3 live sessions (`r5gen/r3_blind.py`, `results/r5/r3_blind.txt`, 2026-11-06)
Correction to section 48: R4's customer labels came with the starter, so R4 is not a test of finding them blind. R3 is. Same code on both data sets; picks (|t| > 3 in the joint fit) and form (lowest SSE) fixed from demo only. Demo 300 intervals x 20 RFQs, live 500 sessions of 10 intervals x 50 RFQs, 103 ticks. Kappa bp per unit per tick. Sections 1-9 of the output.

Confirmed live: exactly the 4 informed picked, all signs right, no false pick; other 8 live Wald p .81. Min-norm beats sign and equal-bp halves. Per unit beats sqrt q, q^2, per RFQ. BUY = SELL, products equal. Flat drift over ticks 20-100. No extra 20 or 50-tick box. Customers random in side, product, qty, order; side unrelated to past return or gap. Vol, gap phi, shock sd, corr AB, roster, start prices. Per-RFQ push survives the RFQ rate going 20 to 50: .076, not the .054 a sqrt rescale would give.

Differences, demo then live:
| item | demo | live | z or note |
|---|---|---|---|
| pooled kappa | .0925 (.0077) | .0758 (.0020) | -18%, z -2.09, the only headline miss |
| joint mean of the 4 | .0828 | .0758 | -8%; pooled over-read, R5 has pooled .0696 = joint .0695 |
| H3VN | .0932 | .0675 | -28%, z -1.47, strongest in demo, weakest live; others within 2.5% |
| equal kappa among 4 | p .93 | p .10 | not rejected |
| first 10 ticks | .008 (.031) | .078 (.005) | z +2.21; demo looked delayed, live starts at once |
| ticks 10-19 | .030 (.031) | .074 (.005) | z +1.40 |
| lean with demo kappa | modelled 2.73 per tick | realised 2.19 | capture .80; with live kappa .98 |
| noise customers mean abs | .0187 | .0024 | 8x smaller; SA4L -.0395 to -.0014 (z +1.92), QX4M +.0286 to -.0007, MR8Y +.0224 to +.0048 |
| demo windows | MR8Y t 2.7 in one third; H3VN -.004, VG2P -.034 in others | no such thing | small windows faked role changes |
| first-half pick | 2 of 4 | n/a | R5 demo gets all 6 on a half |
| customer activity | shares .075-.092, p .02 | equal, p .70 | gen_r3's ROSTER copied the demo's unequal shares, wrong |
| lag-1 A / B | +.040 / +.024 | +.015 / +.010 | demo was push plus noise |
| gap sd / mean | .0987 / -.0131 | .0953 / -.0029 | sessions start at gap 0 |
| ex kurt B | +.15 | -.04 | small |
| q 2 vs q 4 and 10 | -.015 (.034) | -.021 (.012) | z -1.82, R5 demo same way z -.53; not established, q 2 is 3% of squared flow |
| linearity by push size | noisy | .23 / .047 / .062 / .077 | the 30+ bucket holds the weight; low buckets within 2 se |
| one customer's product mix | fine | SA4L B .343, min p .003 of 12 | tiny, about chance |

Our own R3 number was .85 per interval (band .7-1.0), .085 per tick; live .0758 is 12% lower and inside the band.

Not gradable live: the push end at tick 200 (sessions end at 103; demo .071 for bins 0-19, -.033 after); fill dependence (every live RFQ filled). R5 live can show the end, at 1000 ticks with a 20-tick push.

Roles between sessions: strength spread beyond noise chi2 484 on 499 df, p .68, which limits a real session spread to about 20%. Noise t per session sd 1.03, |t| > 3 in 14 of 4000 (chance 10.8). First vs second half +.05. Limit: a single session has no power (a true informed customer averages t .24), so one customer changing role in one session is not excluded. Aggregate limit: pooled noise kappas +- .0041 mean none is informed in more than about 17% of sessions.

For R5: power is much higher (t 12-13 per customer against 3.9-5.5, se 3% against 8%, pooled = joint). The R3 miss was 2 se of its own wide estimate, so keep +-20%. Demo-sized windows mislead, which is the risk of a live customer watch: it would have seen MR8Y turn informed in a window where nothing happened.

## 50. Strength sweep, engine only (`r5bots/strength_sweep.sh`, `sweep_table.py`, `results/r5/sweep_table.txt`, 2026-11-06)
12 sessions per world, seed 7001, no customers, all exact with 0 penalties. Oracle = scaling off, told the true strength. Lean = gap off. Gap = kappa 0.

| strength | off | on | oracle | on - off (se) | oracle - on (se) | lean | gap |
|---|---|---|---|---|---|---|---|
| 0 | 86k | 414k | 605k | +328k (66k) | +191k (32k) | -85k | 605k |
| .1 | 321k | 523k | 619k | +202k (51k) | +96k (25k) | 160k | 604k |
| .2 | 556k | 683k | 721k | +128k (37k) | +37k (22k) | 405k | 603k |
| .3 | 790k | 879k | 888k | +89k (29k) | +9k (13k) | 648k | 602k |
| .4 | 1,024k | 1,079k | 1,079k | +55k (20k) | 0k (10k) | 892k | 601k |
| .5 | 1,258k | 1,295k | 1,293k | +37k (17k) | -2k (6k) | 1,136k | 600k |
| .8 | 1,965k | 1,967k | 1,960k | +3k (8k) | -7k (4k) | 1,868k | 597k |
| 1.0 | 2,434k | 2,434k | 2,434k | 0k (3k) | 0k (3k) | 2,354k | 595k |
| 1.2 | 2,904k | 2,911k | 2,909k | +7k (4k) | -1k (3k) | 2,843k | 593k |

- +-20%: scaling is enough. Oracle is no better than on at .8 and 1.2, so nothing is left to add, and the 1.2 cap costs nothing. Even off loses only 3-7k: a wrong strength hardly matters at full limits. PnL moves about +-470k with strength, which no fix can recover.
- Crossover: lean alone passes gaps alone at strength .28. Gap alone is flat at 600k; lean is about 2.45M x strength - 85k.
- The combined bot beats gap alone from strength .1 to .2 upward: .1 523k vs 604k, .2 683k vs 603k. Below about .15 a pure gap bot would be better, by 81k at .1 and 191k at 0. R5 history 1.0, ours 1.0, B .5, A about .1 on this scale. Lowest real-history window .61 at i10 (section 30).
- A switch to pure gaps only pays in a world like A, and R3-R5 evidence says that world is not real (sections 27, 39).

## 51. Fixed big-order bonus against real bidders, full 10 sessions (`r5bots/big_check.sh`, `rank_table.py`, `results/r5/big_check_table.txt`, 2026-11-06)
The low-memory guard reported this run and the sweep as stopped; the processes survived and finished. mix_ours30 0-9, o22 field, 12 bots.

| variant | PnL d (se) | orders | notional | subsidy | ranks PnL/orders/notional |
|---|---|---|---|---|---|
| off | 2,109k | 3,321 | 10.6M | 242k | 1/3/7 |
| w40 | +15k (4k) | 1,353 | 34.8M | 241k | 1/4/4 |
| w60 | +10k (5k) | 178 | 37.7M | 236k | 1/11/4 |
| w40r | +55k (8k) | 584 | 37.0M | 201k | 1/5/4 |
| w60r | +13k (5k) | 176 | 37.3M | 234k | 1/11/4 |

- First method to move notional against real bidders: 100k+ wins 2 to 92-105 per session at 1,430-1,970 each. PnL does not fall.
- Big tickets eat the budget and small orders die. moh4 takes the freed orders, 3,602 to 4,851-5,640.
- 60 bp buys no more notional than 40 bp. The 12-bot ranks flatter orders: 23 teams would hold more above 1,353.
- Next: `r5_big2.py`, the bonus stops once large tickets have cost `big_share` of the allowed budget (`big2_check.sh`, shares .25, .40, .55).

## 52. Bonus: cost by time and size, 25-team scoring (`r5bots/big_look.py`, `results/r5/big_look.txt`, 2026-11-06)
- 25-team padding (rivals not simulated keep their team-test means): off 160.4 (2/3/8), w40 174.0 (1/5/4), w40r 170.7 (1/6/4), w60 154.4 (1/12/4). Orders and notional only: 68.2 vs 74.0.
- Large tickets cost the same at every time: w40 49 / 46 / 48 / 50 bp by quarter, and by size 52 / 48 / 48 / 46 bp for 50k+ / 100k+ / 200k+ / 500k+. So no cheap window. 500k+ alone: 17 tickets, 14.4M for 67k.
- Small orders do vary: off pays 43 / 73 / 82 / 80 by quarter, w40 37 / 55 / 69 / 79. w40 spends early on large tickets and wins only 149 small orders by interval 50 against off's 1,772, so it gives up the cheapest orders.
- Idea from this: small orders first, large tickets later (`big_start`, `r5bots/r5_bonus.py`, `big3_check.sh`). `r5_bonus.py` is r5_scaled plus only the bonus, no give-up code, no trace, so it can go to the gate directly.

## 53. Capped bonus against real bidders (`r5bots/r5_big2.py`, `big2_check.sh`, `results/r5/sim/big2_check.jsonl`, 2026-11-06)
40 bp on 50k+ tickets until they have cost a share of the allowed budget. Sessions 0-5 of mix_ours30, o22 field, 12 bots, 0 crashes, exact. Points use 23 teams on the 12-bot ranks, orders + notional only.

| variant | PnL d (se) | orders | notional | ranks orders/notional | points |
|---|---|---|---|---|---|
| off | 2,099k | 3,397 | 9.9M | 3/8 | 65.9 |
| s25 | +3k (2k) | 2,934 | 17.2M | 3/6 | 72.3 |
| s40 | +7k (3k) | 2,698 | 20.3M | 3/5 | 75.8 |
| s55 | +5k (3k) | 2,442 | 24.2M | 3/5 | 75.8 |
| w40, no ceiling | +19k (6k) | 1,179 | 36.9M | 5/5 | 68.2 |

The ceiling does what it was built for: s40 gives up 21% of orders for twice the notional, keeps orders rank 3, PnL not lower. s40 and s55 share ranks, and s40 keeps 256 more orders. moh4 picks up orders to 4,200 and passes Swarm, so we stay 3rd but further from 1st. Six sessions; hot and mid still have to decide.

## 54. Later start and a lower bonus (`r5bots/r5_bonus.py`, `big3_check.sh`, 2026-11-06)
Same six sessions and field as section 53, full budget, 0 crashes, exact.

| variant | PnL d (se) | orders | notional | ranks orders/notional | notional per lost order |
|---|---|---|---|---|---|
| t26, 40 bp from interval 26 | +4k (2k) | 2,499 | 23.1M | 3/6 | 14.7k |
| t51, 40 bp from interval 51 | +4k (4k) | 2,994 | 15.2M | 3/6 | 13.2k |
| w30, 30 bp from the start | +11k (2k) | 2,566 | 22.9M | 3/5 | 15.6k |
| s40 (section 53) | +7k (3k) | 2,698 | 20.3M | 3/5 | 14.9k |
| s25 | +3k (2k) | 2,934 | 17.2M | 3/6 | 15.8k |
| s55 | +5k (3k) | 2,442 | 24.2M | 3/5 | 15.0k |

- Later start, my idea from section 52, is rejected: it is no better than a cap and t51 is the worst rate. The early small orders it saved were offset by paying 72 for them where the cap pays 64 with big tickets in the market.
- Every variant trades about 15k notional per order lost: it is a budget frontier, and no timing or cap beats it. The choice is where to sit on it, and ranks decide that.
- w30 is the simplest: no cap needed, big tickets 40 bp not 48, best PnL. Its spend limits itself.
- t26's notional rank 6 is a rival margin, 23.1M vs bot5 23.2M, not a real gap to w30.
- s40 and w30 go to the fitted fields (`bigf_fields.sh`).

## 55. Bonus on the fitted fields: fails (`r5bots/bigf_fields.sh`, `rankf_table.py bigf`, `results/r5/bigf_table.txt`, 2026-11-06)
Parity first: r5_bonus with the bonus off equals r5_scaled to the cent on PnL, orders and notional, hot sessions 150-151. Then 50 sessions against sc. The low-memory guard reported the run stopped; the processes kept running.

| field | variant | PnL d (se) | order lead (sessions leading) | notional | points k 1 / .5 / .2 | ranks at k .5 |
|---|---|---|---|---|---|---|
| mid | sc | 2,206k | +413 (94%) | 37.2M | 163 / 156 / 120 | 5/1/4 |
| mid | s40 | -23k (3k) | -461 (16%) | 38.2M | 152 / 138 / 106 | 7/2/4 |
| mid | w30 | -7k (3k) | -2,447 (0%) | 71.7M | 132 / 118 / 86 | 7/12/1 |
| hot | sc | 2,224k | +256 (88%) | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | s40 | -37k (4k) | -410 (12%) | 29.7M | 144 / 129 / 100 | 6/5/5 |
| hot | w30 | -26k (4k) | -1,652 (0%) | 63.1M | 144 / 130 / 106 | 6/10/1 |

Both fail the pre-set rule in both fields, and lose points at every k. r5_scaled stays the bot to submit.

Why the fields disagree with the real bidders: in the mid field sc already wins 126 large tickets at 19 bp for 48.5k, 25.1M. s40 wins 157 at 35 bp for 100.6k, 28.7M: twice the money for 3.6M more. The bonus pays more for tickets we were already getting cheaply. w30 has no ceiling, wins every large ticket it can at 35 bp and has nothing left for small orders (22 wins). Real bidders price large tickets at 47-54 bp, so there the same bonus buys tickets we did not have. R4's real field priced notional at about 20 bp (section 12), closer to the fitted fields.

## 56. JSv13 read and tested (`r5_teammates_bots/JSv13.py`, `results/r5/sim/js13_*`, 2026-11-06)
Engine, no subsidy, paired against r5_scaled: demo windows 2,113k vs 2,107k; ours +4.3k (1.1k) on 2,470k, B +4.4k (1.2k), A +2.4k (0.9k). c .28 is about +1k of the demo's +6.5k; the rest is its closing, which keeps positions inside the fee deadband where ours closes them to 0, plus a final-tick LP on rand exposure. Otherwise the same engine as ours.

Full bot: fields 40 of 50 sessions, stopped by my time limit; real bidders 6 sessions.
| test | bot | PnL | orders | notional | ranks | points k 1 / .5 / .2 |
|---|---|---|---|---|---|---|
| hot | r5_scaled | 2,283k | 2,155 (lead +292) | 29.7M | 1/5 at k 1 | 176 / 167 / 152 |
| hot | JSv13 | -24k (5k) | 1,835 (lead -224) | 48.1M | 3/3 | 159 / 159 / 138 |
| mid | r5_scaled | 2,265k | 2,943 (lead +444) | 38.6M | 1/4 | 171 / 171 / 149 |
| mid | JSv13 | +2k (3k) | 2,432 (lead -359) | 48.8M | 2/3 | 171 / 171 / 149 |
| real | r5_scaled | 2,099k | 3,397 | 9.9M | 3/8 | n/a |
| real | JSv13 | +12k (3k) | 2,867 | 19.7M | 3/5 | n/a |

Its large tickets cost 22-24 bp in the fields against s40's 35 bp, because notional comes through the learner-capped worth, not a fixed bonus: same real-bidder result as s40 with PnL no lower, far more notional in the fields, without paying double. Main logic difference: lam_n rises whenever notional is behind, up to 92% of budget; ours needs an order lead and stops at 80% (the cause suspected in section 41). Customer-class beats, side share .65 and two q_win levels are small tweaks on the same layer; its cap is .10 in a field of 6+ active dealers.

Checked, no issue: the 200-item hedge cap is not needed, the runner sends the list as one action and chunks it; r5_scaled resets between sessions as JSv13 does.

## 57. JSv13's notional rule on our bot: fails (`r5bots/r5_free.py`, `free_fields.sh`, `rankf_table.py free`, `results/r5/free_table.txt`, 2026-11-06)
lam_n may rise without an order lead; budget room .8 (f80) or .92 (f92). 50 sessions against sc, 0 crashes, exact.

| field | variant | PnL d (se) | order lead (sessions leading) | notional | points k 1 / .5 / .2 | ranks at k .5 |
|---|---|---|---|---|---|---|
| hot | sc | 2,224k | +256 (88%) | 28.1M | 156 / 156 / 135 | 4/1/6 |
| hot | f80 | -33k (4k) | -106 (34%) | 42.8M | 159 / 145 / 121 | 6/2/4 |
| hot | f92 | -33k (4k) | -168 (20%) | 46.3M | 159 / 145 / 120 | 6/3/3 |
| mid | sc | 2,206k | +413 (94%) | 37.2M | 163 / 156 / 120 | 5/1/4 |
| mid | f80 | -10k (3k) | -268 (20%) | 48.7M | 163 / 149 / 115 | 6/2/3 |
| mid | f92 | -9k (2k) | -289 (22%) | 49.6M | 163 / 149 / 115 | 6/2/3 |

Fails the pre-set rule in both fields. Notional +11-18M is real and costs much less than the bonus, but points are flat or +3 at k 1 and -5 to -15 at k .5 and .2, where rivals are close to our engine. Same result as nb 20, the floor, the bonus and JSv13 itself: in the fitted fields more notional means losing the order lead. Decision: r5_scaled stays the bot to submit.


## 58. Realistic field: R5_Final bots plus a heavy order buyer (`r5bots/final21.sh`, `live_table.py`, `results/r5/final21_table.txt`, 2026-11-06)
r5_scaled against the 20 other bots of `r5_teammates_bots/R5_Final` plus `rivals/aggr30.py` (r5_scaled with cap 30%, order weight 40, q_win .9, beat 1.15, no notional weight), mix_ours30 0-19, 0 crashes, exact. Points as 23 teams on these 22-bot ranks.

| bot | PnL | orders | notional | ranks | points |
|---|---|---|---|---|---|
| JSv14 | 2,180k | 1,334 | 11.5M | 5/3/12 | 123.5 |
| myteam_bot7 | 2,219k | 582 | 15.9M | 4/10/8 | 118.3 |
| JSv14_pnl | 2,177k | 1,279 | 12.4M | 6/4/10 | 117.6 |
| R5_Hybrid_Pranay2 | 2,225k | 561 | 12.2M | 3/11/11 | 115.3 |
| JSv12 | 2,175k | 1,112 | 17.4M | 7/6/7 | 112.6 |
| JSv13_pnl | 2,352k | 219 | 4.8M | 1/16/17 | 110.7 |
| JSv13 | 2,174k | 1,222 | 13.2M | 8/5/9 | 103.8 |
| myteam_round5_moh7 | 2,029k | 596 | 55.2M | 11/9/1 | 103.2 |
| r5_scaled | 2,161k | 1,504 | 7.5M | 9/2/15 | 95.9 |
| aggr30 | 1,886k | 3,401 | 11.5M | 13/1/13 | 84.3 |

Paired PnL gaps ahead of us: JSv13_pnl +191k (6k), Overdrive +153k (21k), Pranay2 +64k (7k), bot7 +58k (5k), JSv14 +19k (5k), JSv13 +13k (3k).

Spend 248k. Small orders cost 163 each here, against 73 in the real-bidder field and 87 in hot, so the crowd doubles the price of orders and the 10% budget buys half the orders. Seven large tickets per session. The lam_n rule never fires because aggr30 leads orders. aggr30's spend is about 22% by PnL gap, not 30%.

Limits: the field is many near-copies of one engine, so PnL is bunched and one rank is a small gap; that may be how the live field looks too, but it is a teammate field.

## 59. Dynamic cheap rule and JSv14's customer layer (`r5gen/r4_dyn_cheap.py`, `results/r5/r4_dyn_cheap.txt`, `r5bots/r5_cheap.py`, `r5_sel.py`, 2026-11-06)
Dynamic: cheap = median of recent large tickets <= ratio x this session's median so far, no fixed bp. Replay on real R4 50k+ tickets (59 sessions, session price 29.6 bp, last 10 tickets, 20 or 40 tickets minimum give the same):

| ratio | tickets fired per session | notional | price | intervals 1-25 / 26-50 / 51+ |
|---|---|---|---|---|
| .6 | 30 | 2.8M | 20.9 bp | 0 / 21 / 79% |
| .7 | 60 | 5.6M | 21.0 bp | 0 / 14 / 86% |
| .8 | 89 | 8.3M | 21.5 bp | 0 / 15 / 84% |
| .9 | 107 | 10.0M | 22.1 bp | 0 / 17 / 82% |

It finds the post-budget window by itself, with no interval number, and stays out of a flat market, where the fixed 22 bp would fire all session in hot and mid. `r5_cheap.py` now uses ratio .8, ceiling = ratio x session median. It misses intervals 1-2, the cheapest of all, because it needs history first.

JSv14 is JSv13 with four changes: fitted per-customer strengths, serious-rival count, a surplus order push when ahead on notional with under 65% of budget spent, and discounts floored to the cent. Fitted strengths look like noise: R5 equal-kappa Wald p .62, and R3 shows such differences do not carry (H3VN .0932 to .0675).
Layer against ours: same worth formula, budget and learner. Better parts: (1) lam_n rule, section 57; (2) selection: q_win .65 on the lean's side and .57 off it, beats 1.042-1.065 on, .86 smart against the lean, .94 toxic, 1.052 dumb, side share .65, so spend moves from fills against the lean to fills with it. Tested as `r5_sel.py` with our lam_n rule, cap 10%.

## 60. Order selection and self-paying bids: the final candidates (`r5bots/r5_sel.py`, `r5_keep.py`, `r5_push.py`, `results/r5/sim/sel2_*`, `keep_*`, `push_*`, 2026-11-06)
Against sc, Points k 1 / .5 / .2. sel = JSv14's selection, side share .65. sel70 = sel with lean-side and dumb fills counted at 70% of budget. v90 = sel plus bids up to 90% of an order's trading value, covered part not charged.

| field | variant | sessions | PnL d (se) | orders (sessions leading) | notional | points |
|---|---|---|---|---|---|---|
| hot | sc | 50 | 2,224k | 2,133 (88%) | 28.1M | 156 / 156 / 135 |
| hot | sel | 50 | +7k (4k) | 2,129 (92%) | 31.7M | 160 / 160 / 139 |
| hot | sel70 | 50 | -42k (6k) | 2,156 (98%) | 51.0M | 167 / 153 / 124 |
| mid | sc | 50 | 2,206k | 2,913 (94%) | 37.2M | 163 / 156 / 120 |
| mid | sel | 50 | +7k (2k) | 2,779 (80%) | 37.3M | 163 / 156 / 120 |
| mid | sel70 | 50 | -42k (4k) | 3,056 (100%) | 54.0M | 168 / 155 / 119 |
| hot | sc, first 25 | 25 | 2,322k | 2,163 (92%) | 30.1M | 176 / 176 / 167 |
| hot | sel, first 25 | 25 | +8k (6k) | 2,155 | 33.7M | 176 / 176 / 176 |
| hot | v90 | 25 | -20k (7k) | 2,182 (100%) | 46.6M | 179 / 179 / 163 |
| mid | sc, first 25 | 25 | 2,302k | 2,959 (100%) | 40.1M | 171 / 171 / 156 |
| mid | sel, first 25 | 25 | +9k (4k) | 2,845 | 40.6M | 171 / 171 / 156 |
| mid | v90 | 25 | -26k (5k) | 3,068 (100%) | 52.1M | 179 / 179 / 164 |

Totals on the 25: sc 347 / 347 / 323, sel 347 / 347 / 332, sel70 359 / 351 / 315, v90 358 / 358 / 327.

- Payback: before subsidy sel70 earns +25k (se 2k) for +67k spend, 37%, against 7% in section 15's cap test. Good orders return about a third of the extra cost.
- v90d (v90 plus 70% count): -50k to -87k for 60M, rejected. c30 (dynamic cheap): -6k to -23k, no notional gain, rejected on these settings; it may have needed prices that fall inside a session, which the fitted fields do not have.
- Push above worth, 1.10 to 1.50 of the learned level on good orders: orders fall to 617-1,355, lead never held. Rejected at 1.10, the lowest tested. Large tickets eat the budget.
- 22-bot field, v90 first 3 sessions: -5k (3k) against sc, ranks 9/2/15, no gain.

Files: `submit/r5/r5_select.py`, `submit/r5/r5_v90.py`. Pre-flight passed on both, each equals its tested variant to the cent on 2 sessions.

22-bot field, v90 at 6 sessions: -3k (2k) against sc, 77 fewer orders, 0.9M less notional, same ranks 9/2/15. Gates: `results/r5/gate_v90.txt`, `gate_select.txt`, both 3 prefix sessions and 1 full session identical to the real demo.

22-bot field, all 10 sessions, against sc 2,101k, 1,519 orders, 7.5M, 9/2/15, 95.9 points: sel +3k (3k), 1,443, 6.5M, 9/2/15, 95.9. v90 0k (2k), 1,454, 6.5M, 9/2/15, 95.9. sel70 -71k (5k), 1,708, 8.8M, 10/2/15, 90.5. f80 +1k (4k), 1,390, 15.3M, 9/2/8, 112.5. c05 +125k (5k), 884, 2.8M, 3/7/17, 115.3.
Same 25 hot and mid sessions, sessions leading orders: sel 96% / 88%, v90 100% / 100%, sel70 100% / 100%. v90 minus sel70 PnL: hot +18k (5k), mid +14k (3k).

v91 = v90 plus: from interval 50, a rival at 1.5x our orders frees lam_n from the order lead. 10 sessions: hot and mid equal v90 to the cent (never fires). 22-bot field +1k (3k), 6.5M, 9/2/15, 95.9: no effect, the budget is mostly spent by 50 and lam_n needs under 80% of it. Earlier trigger in `r5bots/v91b.sh`.

Earlier trigger, interval 20, 10 sessions. e20 (2x): mid equals v90, hot +5k (4k), 43.5M. e15 (1.5x): hot leads 90%. 22-bot field, both: 0k against v90, 9.0M, ranks 9/3/15, 91.9 points against 95.9: orders fall a rank and notional gains no rank. Rejected. Final pick r5_v90.

## 61. What was submitted, and what to check when the live logs arrive (2026-11-07)
Submitted: JSv14. Tested numbers, 25 sessions in hot and mid, 20 in the 22-bot field:

| test | PnL | orders | notional | ranks PnL/orders/notional | points |
|---|---|---|---|---|---|
| hot | 2,299k | 1,818 (leads 28%) | 48.5M | 2/3/3 | 175 / 175 / 159 |
| mid | 2,303k | 2,511 (leads 28%) | 46.3M | 3/2/4 | 167 / 167 / 152 |
| 22-bot field | 2,180k | 1,334 | 11.5M | 5/3/12 | 123.5 |

Against v90: hot + mid 342 / 342 / 311 vs 358 / 358 / 327; 22-bot field 123.5 vs 95.9 (v90 on 10 sessions).

When the R5 logs arrive, grade these, because they decide how much to trust each test field in Round 6:
1. Which field did the live round look like: top PnL, spend share, order count of the leader, cost per small order (hot 87, mid 67, 22-bot 163), price of 50k+ tickets by interval (flat in teammate fields, U-shaped in R4).
2. Push strength live / history against the +-20% range. Customer roles.
3. Did anyone spend 20-30% on orders, and where did they finish?
4. Top PnL against our engine with no subsidy (2.43-2.47M generated).

