# Round 3: findings and analysis (2026-10-27)

Everything learned so far about the Round 3 data, the real Round 2 sessions, our Round 3 bot, and the synthetic
data generator. Numbers are quoted with where they came from. "In-sample" means measured on the same 300-interval
history that was used to choose the customers or parameters.

Contents
1. What Round 3 is
2. The customers: first pass
3. The customers: deep study (bootstrap, splits, runs, shift test, hit rates)
4. What the informed signal is worth (follower studies)
5. The real Round 2 sessions
6. Round 2 rivals: how they priced orders (Haiku agent report)
7. v_hybrid (our Round 2 bot) and what it gets wrong in Round 3
8. The Round 3 bot `r3bots/r3_hybrid.py`
9. Bot test results
10. The structural model of informed customers (four customers, 20-interval push)
11. What the t value means
12. The synthetic data generator `r3gen/`
13. Engine facts (new kit)
14. Open questions and risks
15. File index

---

## 1. What Round 3 is

Organiser files in `r3/` (copied into the kit as `IMC-r2/IMC/r3/` so the demo can run them):
`r3_data.csv`, `r3_rfqs.csv`, `r3_settlement_rules.csv`, `r3_exchange.py`, `r3_participant.py`, `r3_demo.py`.

- **Products:** A and B, independent random walks starting at 100 and 50, settling at their last price.
  C settles at A + B and trades near it with a gap that reverts to zero. This is Round 2 without D and E.
- **Limits:** end-of-session A 50, B 50, C 25; during the session 2x (100 / 100 / 50).
  Penalty per unit beyond a limit: A 1.0, B 0.5, C 1.5. Fees per unit: A 0.01, B 0.01, C 0.02.
- **History:** 300 intervals x 10 ticks (3001 price rows, 0.5 s apart). A drifted from 100 to about 150
  (log move +0.18); B ended near 50.
  Tick sd: A 0.38, B 0.20. Per-tick autocorrelation: A +0.037, B +0.021. Kurtosis 3.1 / 3.2.
  corr(dA, dB) = 0.005.
- **C gap** (C - A - B): mean -0.013, sd 0.099, AR(1) per tick phi 0.931, shock sd 0.036.
  Lag-10 autocorrelation about 0.5. Gap shocks are uncorrelated with A (0.02).
- **Customers are replayed, not random.** The demo replays `r3_rfqs.csv`: exactly 20 RFQs per interval, aligned
  with the price history. Each RFQ gets a hidden limit offset drawn from U(0.05, 0.25)
  (`ReplayCustomers(limit_offset=(0.05, 0.25))`).
- **The starter bot** offers a `CUSTOMER_EDGE[customer_id]` table and says: "Some customers are informed: after they
  ask, the price tends to move their way over the following intervals, whether or not anyone fills them."
- The kit's demo default is 12 intervals; real Round 2 sessions were 20 intervals.

## 2. The customers: first pass

- 12 customers on a fixed roster, 451 to 553 RFQs each
  (VG2P 553, TJ6D 535, H3VN 533, SA4L 519, FK5S 513, YD7H 509, ZP9C 499, LW2K 484, MR8Y 474, QX4M 469,
  CN1W 461, B7TR 451).
- They look alike on the surface. Products A/B/C are split evenly (1979 / 2052 / 1969), sizes 2/4/10 are about equal
  (1970 / 2025 / 2005), buys are 49.1%, and each customer's side vs its previous side on a product is about 50%.
- RFQs per customer per interval average 1.67 with variance 1.56, which is Poisson-like.
  The customer mix is slightly non-uniform (chi-square 23.1 on 11 df, 5% critical value 19.7).
- **First signed-move table** (price move of the settlement value in the customer's direction, demeaned): FK5S,
  MR8Y and H3VN lean positive at 3 to 20 intervals; CN1W and SA4L lean negative. A permutation test (shuffling
  customer labels) found nothing significant at a 5-interval horizon. The best customer was 1.24 against a 97.5%
  null of 1.27 and a max-of-12 null of 1.77.
- Across all customers, net flow correlates about -0.10 with the previous interval's return (t about -1.8):
  customers lean against the last move.

## 3. The customers: deep study

Scripts: `analysis/r3_deep.py`, `analysis/r3_shift.py`, `analysis/r3_value.py`.

**Moving-block bootstrap** (blocks of 25 intervals, 2000 draws). Mean signed move per RFQ in price units, with t in
brackets:

| customer | h=1 | h=2 | h=3 | h=5 | h=10 | h=20 |
|---|---|---|---|---|---|---|
| FK5S | -0.004 | +0.090 (1.2) | +0.175 (1.5) | +0.342 (2.3) | +0.498 (2.1) | +1.084 (3.2) |
| H3VN | +0.007 | +0.058 | +0.148 (1.7) | +0.140 (1.4) | +0.556 (3.1) | +1.468 (4.9) |
| VG2P | -0.065 | -0.067 | -0.030 | +0.006 | +0.257 (1.1) | +0.753 (2.2) |
| MR8Y | +0.014 | +0.058 | +0.139 | +0.225 (1.3) | +0.374 (1.1) | +0.606 (1.1) |
| B7TR | -0.059 | -0.113 | -0.136 | -0.120 | -0.110 | +0.687 (1.8) |
| CN1W | -0.027 | -0.104 (-1.8) | -0.126 | -0.254 (-1.8) | -0.354 (-1.4) | -0.311 |
| SA4L | -0.010 | -0.041 | -0.070 | -0.168 (-1.5) | -0.194 | -0.757 (-2.4) |

**Splits.** By product, size and side, nothing beats chance once you count the cells.
FK5S's signal sits in its size-4 and size-10 RFQs, and in A and C more than B. No customer shows a buy/sell asymmetry.

**Runs before big moves.** The first version used a random-window null and looked strong for MR8Y (z up to 6.4 at
20 intervals). That was an artifact: big moves cluster in time and A drifted, and that null ignores both.

**Circular-shift null.** Each customer's per-interval exposure series is rotated against the fixed price path by every
offset from 15 to 285. This keeps both series' autocorrelation and the horizon overlap. Results (z, count-weighted
and size-weighted):
- FK5S: h=5 +2.1, h=10 +2.0, h=20 **+2.9 / +3.7**
- H3VN: h=10 +2.3, h=20 **+3.7 / +3.4**
- VG2P: h=20 +1.9, size-weighted **+3.9** (h=20) and +3.1 (h=40)
- MR8Y: about 1, not significant
- SA4L: h=20 -1.9 / -2.3; CN1W about -1.6 at h=5-10. Neither is significant.

The smallest attainable p-value is about 0.004 (271 offsets), so with about 144 tests nothing clears a Bonferroni
correction. At that stage these were candidates, not proven. Section 10 settles it.

**Hit rate** (share of RFQs whose side matches the sign of the next-K-interval move; SE about 2.2 points):
- H3VN rises steadily: 50 at K=1, 55 at K=8, 56.7 at K=20, 56.8 at K=30.
- FK5S peaks at 55.6 at K=15.
- VG2P reaches 54.9 at K=20.
- MR8Y sits around 53-55.
- The rest are about 46-53.

**Key conclusion of this stage.** The information is about zero at 1-3 intervals and builds over 10-20 intervals.
So filling an informed customer and hedging immediately costs almost nothing, and a large `CUSTOMER_EDGE` is not the
answer. The value lies in using their requests as a signal to take a position on the exchange.

## 4. What the informed signal is worth (follower studies)

A "follower" holds A and B in the direction of the informed customers' recent net flow, on the exchange.

- **Continuous toy** (decayed flow, positions up to 100, fee 0.01; `analysis/r3_value.py`): FK5S+H3VN+VG2P earned
  +157 to +719 per 20-interval session depending on scale. A control trio (LW2K, YD7H, TJ6D) earned +30 on A and
  -40 to -100 on B.
- **"Follow everyone" looked even better** (+418 and +218 out-of-sample). The cause was larger positions, not A's
  drift: removing the drift changed little. At equal size (mean |position| 30) the fair comparison is
  (`analysis/r3_follow_each.py`, random-sign null):
  FK5S +280 (z 2.5), H3VN +272 (z 2.5), VG2P +246 (z 2.1), ZP9C +194 (z 2.0), ALL +198 (z 2.0), B7TR +113 (z 1.0),
  CN1W -165 (z -1.5), SA4L -176 (z -1.4). The null sd is about 110 per session (as a 15-session mean).
- **Session-realistic sweep** (`analysis/r3_follow_sessions.py`): the signal resets every 20 intervals, `k` is fixed,
  positions are capped, and the last 2 intervals are capped at 50; fee 0.01; drift removed.
  - In-sample (FK5S/H3VN/VG2P): half-life 10, cap 70 gives +52 (k 0.25), +104 (k 0.5), +208 (k 1), +365 (k 2),
    +475 (k 4), with t about 3.3-3.7. The best cells are +700 (k 4, cap 100, half-life 20-40, t about 3.6).
    A larger k always does better: the position sits at its cap most of the time.
  - Out-of-sample (choose customers on one half, trade the other): customers chosen on the 1st half (LW2K, H3VN,
    FK5S), traded on intervals 160-300: +220 to +336 (t 1.2-1.4). Customers chosen on the 2nd half (MR8Y, VG2P,
    H3VN), traded on intervals 0-140: +200 to +270 (t 1.9-2.7).
  - Control trio LW2K/YD7H/TJ6D: +120 to +160 (t about 1.6).
- Per-session sd is in the hundreds, but eligibility is the round-average PnL, so the variance is survivable.

## 5. The real Round 2 sessions

Data: `IMC-r2/IMC/r2/sessions-20261027T153524Z-1-001/sessions/` (100 sessions, 23 teams, 20 intervals,
50 RFQs per interval). Script: `analysis/r2_sessions.py`. We are team 1960. The bot submitted was
`etc/bots (2)/bots/v_hybrid.py` (not `submit/IIT_1960_round2/*.py`).

**Leaderboard** (round averages, scoring reproduced from the PDF; first column is points):
7669 118.6 (PnL 45.4, sd 594, 120 orders) | 5709 104.7 (65.2) | 9309 103.6 (64.9) | **1960 100.5 (64.4, 4.2 orders)** |
7882 98.3 | 5624 96.5 (137 orders) | 4389 89.7 | 6522 88.0 | 8511 86.3 | 2152 86.3 | 9786 85.5 | 3089 85.4 | 7114 81.2 |
6739 80.5 | 2259 73.5 | 8914 67.5 | 2792 63.9 | 9984 57.0 | 4860 40.4 | 2477 11.6 | 7532 9.8 | 3962 4.7 |
6621 0 (PnL -14.5: ineligible despite 245 orders per session).

We were **4th by points and 3rd by PnL**, but took only about 17 of the 100 order/notional points.

**Customer market:**
- **Every RFQ was filled** (100,000 of 100,000), with 22 dealers quoting.
- **Every winning fill was a subsidy.** The winning quote was always better than the exchange price for the customer:
  median dealer edge per unit A -0.057, B -0.049, C -0.079, D -0.061, E -0.092.
- **By size** the winning edge per unit was -0.101 (size 2), -0.061 (size 4) and -0.032 (size 10). That is roughly a
  constant 0.2-0.3 per order, so size-10 orders are the cheapest way to win notional.
- **Share of orders won:** 6621 24.5%, 5624 13.7%, 7669 12.0%, 2152 9.1%, ..., us 0.4% (419 orders, median edge -0.063).
- **How 7669 got 1st on points:** it won 30% of size-10 orders at a median edge of only -0.031. It held up to
  160 A / 124 C / 110 E between checkpoints, and its PnL ranged from -1635 to +1353 per session. It had the best PnL
  in 48 of 100 sessions.
- **Price move after a fill** (1, 5, 10, 30 price updates) was about 0 for every product: Round 2 customers were
  uninformed.

**Our gap model holds up.** Real gaps: C-2A, D-2B and E-C-D all have sd 0.099, phi 0.933-0.935 per tick and shock
sd 0.036 (our model: 0.945, 0.11). Relative tick vol was A 0.31%, B 0.39%. Mean session log move was A +0.010 ± 0.005
and B -0.010 ± 0.006, so essentially no drift.

**Limits:** no team paid a penalty. Positions above 2x at interval ends were not breaches: the engine checks limits
before matching (section 13). No final position exceeded an end limit.

## 6. Round 2 rivals: how they priced orders

From the Haiku agent: `analysis/r2_competitors.md` and `.py`, plus `team_summary.csv`, `fitted_models.csv`,
`edge_distribution.csv` and `outbid_analysis.csv`. I spot-checked it against my own replay and it is consistent.

- **Most top teams subsidise a fixed amount per order.** The model edge = a + b/qty fits well:
  5624 b = -0.179 (R² 0.71), 2259 -0.187 (0.76), 8914 -0.202 (0.51), 7114 -0.180 (0.68), 7882 -0.149 (0.62),
  9786 -0.139 (0.58), 6621 -0.138 (0.51).
- **Median winning edge by product and size** (2 / 4 / 10):
  A -0.097 / -0.057 / -0.031; B -0.088 / -0.049 / -0.023; C -0.114 / -0.077 / -0.043;
  D -0.097 / -0.058 / -0.027; E -0.126 / -0.088 / -0.051.
  C and E were the most expensive to win, which matters because Round 3's C trades at about 150-170.
- **Outbid table** (our edge = -s/qty - 0.005):
  - A at s = 0.20: 78% / 41% / 22% (sizes 2/4/10); at s = 0.25: 99 / 88 / 46.
  - B at s = 0.20: 90 / 75 / 60.
  - C at s = 0.20: 31 / 12 / 15; at s = 0.30: 99 / 57 / 32.
- **My pooled replay** (Round 2 competitors, scaled to 400 Round 3 RFQs per session):
  - 0.10 per order (max 0.06 per unit): 3%, 13 orders, cost 2.
  - 0.20 (max 0.10): 41%, 162 orders, cost 36.
  - 0.30 (max 0.12): 72%, 285 orders, cost 86.
  - 0.40 (max 0.15): 88%, 350 orders, cost 135.
- **Archetypes:**
  - fixed-subsidy quoters (5624, 2259, 8914, 7114): 50-250 orders, +18 to +34 PnL;
  - size-10 specialists (7669, 7882): +45-48;
  - gap arbitrageurs (9786, 6522): 42-59 orders, +46-50;
  - mixed (6621, 2152).
- Some fixed-subsidy teams tighten through the session (slope -0.0016 to -0.0020 per interval; r about -0.32),
  consistent with a budget or learning.

## 7. v_hybrid (our Round 2 bot) and what it gets wrong in Round 3

v_hybrid ("V38 Sovereign-Omega") is built around five products: a coupled 5-leg Bellman DP, C-2A / D-2B / E books,
a package band plan, a public-RFQ win model, and expected-fill quoting. It cannot run Round 3 as is.

- **Subsidy far too small:** `max_subsidy` is 0.0105 per unit against market-winning subsidies of 0.03-0.10.
  That is why it won only 4 orders per session (mostly size 10, 1% of them), and it cost us the order/notional
  points that decided 1st place.
- **Its toxicity guard can't see informed customers.** `tox_guard` (`v_hybrid.py:960-994`) pools the 1-tick markout
  of our own fills across all customers. Round 3's informed customers show nothing at 1 tick, and nothing at all
  unless tracked per `customer_id` over 10-20 intervals.
- **It never trades on the signal.**

## 8. The Round 3 bot `r3bots/r3_hybrid.py`

Built from v_hybrid.
- **Kept:** `solve_spread_dp` (two-tier spread DP, used for the C - A - B package), `_WinModel`, the
  `score = P(win | edge) * (bonus + qty * margin)` quote loop with expected-fill updates, batch delta caps, limit
  helpers, and never-raise wrappers with a cure-only fallback.
- **Dropped:** the coupled 5-leg DP, the D/E books and plans, and the pooled toxicity guard.

Components:
1. **Informed follower.**
   - Current default `kernel="box"`: FK5S, H3VN, VG2P and B7TR. Each RFQ's push (side x qty x price, with C split
     half/half) stays live for exactly 20 intervals. Expected drift = kappa (0.85 bp) x sum of live pushes. The bot
     holds net delta at full size in the drift's direction (`follow_cap` 75 during the session, `end_follow_cap` 40
     in the last interval) once |drift| / price exceeds `full_at` (2e-4 per interval).
   - `kernel="exp"` keeps the first version: decayed signed quantity, half-life 20, k = 2.
   - `anti` takes weights for customers that lean the other way (empty by default).
2. **Package:** C - A - B is traded with the DP (phi 0.932, shock 0.036). Its hedge legs share the A/B limits with
   the follower. Since run 2, only package sizes whose legs fit beside the follower target are considered.
3. **Customer pricing:**
   - Each RFQ is valued at the change in plan value it causes (fill price vs fair, plus the exchange trades and gap
     position it saves or adds), so fills the plan wants anyway are cheap to win.
   - The subsidy floor is per order: `sub_per_order` 0.30, max `max_sub_unit` 0.12 per unit.
   - Bonus = 0.30 per order + 0.0003 x notional.
   - Budget = 30 + 30% of positive PnL so far per session, never switched off by a drawdown.
   - `probe` = 10% of RFQs are quoted at the plain best-EV price, so the win model learns when higher edges also win.
4. **Win model** keyed on (product, side, size), with prior limits (0.05, 0.25).
5. **Limits:** interval limits during the session, end limits in the last interval (`n_intervals` = 20) and the closing
   window; position-reducing trades are sent first.

Pre-flight (`r3_demo.py --check-only`) passes, and the syntax is valid for Python 3.11. Its three warnings are the
deliberate subsidies (quotes inside the exchange price).

Runner: `r3bots/run_r3.py` runs the real kit demo in parallel (one port per job, `--interval 2`, 20 intervals) on
history windows (`--starts 0-2600`) or on synthetic sessions (`--gen <folder>`). Variants are paired (same seed, same
windows). It reuses saved results unless `--rerun` is given.

## 9. Bot test results (real kit demo, vs the 2 example dealers)

Caveat: the example dealers barely compete (we win about 394-400 of 400 RFQs either way), so the demo **cannot**
measure the value of the subsidy or the order/notional ranks.

**Run 1** (history, 14 windows, in-sample; `results/r3/run1`, first bot version):
base +558 | no follower +38 (Δ -520 ± 96) | no subsidy +637 (Δ +79 ± 7, 14/14) | no package +593 (Δ +35 ± 26).
Diagnosis:
- With the subsidy on, every order was quoted at about zero edge (+0.001 per unit). Without it, the bot quoted
  +0.046 and still won 85%. The win model could not learn that higher edges win, because we never lost.
- The package's hedge legs were being clipped by the A/B limits, which silently cut the follower's exposure.
- Fixed with probes and the package-feasibility rule.

**Run 2** (history, in-sample; `results/r3/run2*`):
- base +629 | no follower +48 (Δ -581 ± 112) | no follower, no package +20 (package worth about +29) |
  no subsidy +698 (Δ +68 ± 6).
- **Out of sample:** customers chosen on the 1st half, run on 2nd-half windows: +291 ± 149 (5/6 better).
  Chosen on the 2nd half, run on 1st-half windows: +175 ± 82 (6/7 better).
- No penalties, rejects or late messages.

**Synthetic sessions** (20 sessions each, bot with the exp kernel and 3 customers; `results/r3/gen_*`):

| data | base | no follower | follower adds | + B7TR |
|---|---|---|---|---|
| κ = 0.85 | +546 | +21 | +525 ± 76 (20/20) | +139 ± 62 (12/20) |
| κ = 0.60 | +430 | +23 | +407 ± 67 (19/20) | |
| κ = 0 | +148 | +27 | +122 ± 51, but better in only 7/20 (luck) | |

(These use synthetic sessions 0-19, which are lucky for the follower; see the luck correction under Step 1.
The κ = 0 row is luck: over all 60 sessions the follower's offline PnL at κ = 0 averages +12.)
At κ = 0 the follower is pure noise with a per-session sd of about 230. If the live game has no informed effect,
the round average would be about +26 ± 23 over 100 sessions: about a 13% chance of falling to zero or below.

**Step 1** (follower upgraded to the measured shape: 20-interval kernel, four customers, push weighted by
price; `results/r3/s1_*.log`; paired, 20 sessions per synthetic set):

| data | new (box, cap 75) | old (exp3) | Δ new − old | box with cap 100 |
|---|---|---|---|---|
| κ 0.85 | +861 | +546 | +316 ± 77 (18/20) | +1118 (+257 ± 38 vs cap 75, 18/20) |
| κ 0.60 | +688 | +430 | +258 ± 73 (16/20) | |
| κ 0.85, push 1 interval late | +805 | +503 | +301 ± 78 (18/20) | |
| real history (14 windows, in-sample) | +870 | +629 | +241 ± 75 (11/14) | |
| κ 0 | +268 | +148 | +120 ± 64 (vs no follower +241 ± 92, 16/20) | |

**Luck correction (important).** The κ = 0 result looked like a leak. It isn't:
- An offline simulation of the same follower on the same sessions, with no engine, matches the demo exactly
  (per-session correlation 0.99).
- Sessions 0-19 of `k000` happen to be lucky for the follower: +247 on average, against +12 over all 60 sessions.
- All synthetic sets were generated with the same seed, so they share that noise. **Absolute PnL levels on synthetic
  sessions 0-19 are inflated by roughly +200.**
- Comparisons between variants on the same sessions, and between κ values on the same sessions, are unaffected, since
  the shared noise cancels.
- Luck-free estimate for the new follower at κ 0.85: box(k085) − box(k000) ≈ +593 from the signal, on top of about
  +40 from the rest of the bot.
- Next: use the offline simulator (it matches the demo) on many sessions and fresh seeds for follower tuning, and keep
  the demo for end-to-end checks.

**Probability that the informed set is right** (`r3gen/informed_prob.py`):
- **Two-group posterior on the real joint fit** (each customer is either informed with a common kappa, or not;
  fitted share 0.34, kappa 0.78 bp): H3VN >0.9999, VG2P >0.9999, FK5S 0.9998, B7TR 0.995 (0.973 under a skeptical
  1-in-12 prior), QX4M 0.10, ZP9C 0.009, MR8Y 0.002, the rest about 0.
  P(exactly these four) = 0.89; the remainder is mostly QX4M as a possible fifth.
- **300 synthetic histories with known truth:** the joint fit picks exactly the right four 94.7% of the time; a noise
  customer reaches B7TR's |t| of 3.48 only 0.7% of the time.
- **Caveats:** this assumes the model shape (an equal-strength push or nothing), so weak information for
  QX4M / ZP9C / MR8Y can't be ruled out. It also assumes the same customers are informed in live sessions; the docs say
  the roster is the same in every session.

## 10. The structural model of informed customers

Scripts: `r3gen/fit_r3.py`, `r3gen/fit_r3_kernel.py`, `r3gen/fit_r3_struct.py`.

**Model:** the price move of A (or B) in an interval = sum over customers of kappa_c x (the customer's signed RFQ
exposure over the last L intervals) + noise. A C request counts toward both A and B.

- **Kernel length.** The likelihood profile peaks sharply at **L = 20**:
  - size-weighted: L1 3.9, L5 5.4, L10 14.3, L15 30.9, **L20 58.9**, L30 42.7, L40 26.1, L60 22.2;
  - fine scan: L19 47.9, **L20 58.9**, L21 56.1, L22 58.9, L23 56.9.
  - The push starts in the RFQ's own interval: lag 0 scores 58.9, lag 1 56.8, lag 2 57.0, lag 3 52.5.
- **Kernel shape** (four informed, per-base strength): box20 86.4, box22 83.6, box18 70.9, box25 71.7, box15 55.2.
  The best decaying kernel (half-life 20) scores 62.1; linear decay over 30 scores 66.0. **A flat 20-interval push.**
- **Size:** impact proportional to qty^a: a=0 64.4, a=0.5 81.0, **a=1 86.4**, a=1.5 82.9. Linear in quantity.
- **Scale:** price units with a common strength fit far worse than per-base scaling (18.5 vs 58.9).
  Own-product impact divided by price is equal for A and B (0.95e-4 each).
  A C RFQ split half/half to A and B fits better than splitting by price share (88.9 vs 83.2).
  So: **push = side x qty x kappa x price per interval, and a C RFQ gives half to each of A and B.**
- **Who is informed (joint 12-customer fit, the right test):**

  | customer | kappa (bp) | se | t |
  |---|---|---|---|
  | H3VN | 0.901 | 0.171 | **5.28** |
  | VG2P | 0.740 | 0.155 | **4.77** |
  | FK5S | 0.795 | 0.185 | **4.29** |
  | B7TR | 0.706 | 0.203 | **3.48** |
  | QX4M | 0.301 | 0.212 | 1.42 |
  | ZP9C | 0.239 | 0.170 | 1.41 |
  | MR8Y | 0.202 | 0.161 | 1.25 |
  | CN1W | 0.086 | 0.134 | 0.64 |
  | TJ6D | 0.050 | 0.172 | 0.29 |
  | LW2K | -0.079 | 0.166 | -0.48 |
  | YD7H | -0.219 | 0.147 | -1.49 |
  | SA4L | -0.356 | 0.192 | -1.85 |

  The same four are the top four in the 2nd half and among the top in the 1st (ZP9C reaches 2.1 in the 1st half).
- **B7TR is a new finding.** Its effect only shows over long horizons, so fixed-horizon tests mixed its weak short
  horizons with its strong long one.
- **Why one-at-a-time tests misled:** each customer's 20-interval push sums correlate with the others' by chance
  (up to 0.52), so testing one customer alone borrows the others' signal. ZP9C looked like t = 5.0 alone and is 1.4
  jointly; SA4L looked like -3.8 alone and is -1.85 jointly.
- **Equal strength:** letting the four have free strengths doesn't fit significantly better
  (LR 4.6 on A and -0.3 on B, 5% critical value 7.8).
- **Strength per base** (four, equal weight, price units per unit per interval): A 0.00965 ± 0.0012 (t 7.8),
  B 0.00578 ± 0.0007 (t 8.0). Informed drift explains about 18-20% of interval return variance.
- **Estimator bias found and fixed.** Regressing demeaned returns on a non-demeaned flow regressor shrank kappa by
  about 10%: synthetic data with a true 0.80 and zero noise came back as 0.74. Demeaning both fixed it
  (0.800 exactly). With the fixed estimator the real history gives kappa 0.92 (four customers, equal strength) and
  0.81 (all 12 fitted jointly).
- **Selection check:** choosing the top four on one half and estimating on the other gave 0.70 ± 0.11 and
  0.81 ± 0.12 (with the older estimator).

## 11. What the t value means

t = (estimated effect) / (its standard error): how many standard errors the estimate is from zero.
- For a customer with no information, t scatters around 0 with sd about 1. |t| > 2 happens about 5% of the time by
  luck, > 3 about 0.3%, > 4 well under 0.1%.
- With 12 customers, one reaching about 2-2.5 by luck is normal.
- Here, each customer's "push" regressor is the sum over the last 20 intervals of side x qty x price. All 12 are fitted
  jointly against A and B interval moves; t = kappa_c / se(kappa_c).
- **Checked on simulated histories where the truth is known:**
  - The four true informed customers came out on top in essentially all of them (3 or 4 of the top four).
  - The largest |t| among the eight noise customers was usually 1 to 2.9. The real history's 1.89 is typical.
- So the real t values look exactly like a world with four informed customers and eight noise ones.

## 12. The synthetic data generator `r3gen/`

Files: `gen_r3.py` (generator), `validate_r3.py` (calibration), `README.md`.

**Model:**

| piece | choice | evidence |
|---|---|---|
| A, B noise | independent, multiplicative, 0.316% / 0.395% of price per tick, no drift, start 100 / 50 | tick sd rises with price: A 0.311 at 97, 0.362 at 113, 0.406 at 127, 0.432 at 142 (constant 0.32%); B 0.40%; R2 sessions: same % vol, no drift |
| C | A + B + gap; gap AR(1) phi 0.931, shock sd 0.0361, mean 0 | fitted; independent of A and of RFQs |
| RFQs | 20 per interval; customer by history share; product, size {2, 4, 10} and side uniform and independent | Poisson-like counts; informed customers buy 49.4% of the time |
| informed | FK5S, H3VN, VG2P, B7TR, equal strength | section 10 |
| push | side x qty x kappa x price per interval, for 20 intervals from the ask interval, applied whether or not anyone fills it; a C RFQ gives half of kappa x qty x price_C to each of A and B; stored as a relative rate so prices stay positive | section 10 |
| kappa | **0.85 bp** of price per unit per interval (band 0.7-1.0) | calibrated by simulation (below) |

**Calibrating kappa.** I ran the same estimators on 200 synthetic 300-interval histories per candidate kappa and
asked where the real history falls. The percentile of the real history:

| statistic | κ=0.8 | κ=0.85 | κ=0.9 | κ=1.0 |
|---|---|---|---|---|
| κ, pooled fit of the four | 94 | 86 | 64 | 18 |
| κ, joint fit of all 12 | 52 | 37 | 20 | 2.5 |
| mean t of the four | 52 | 38 | 21 | 6 |
| likelihood-ratio strength | 75 | 68 | 50 | 24 |
| drift R² A / B | 82 / 64 | 74 / 58 | 62 / 41 | 40 / 28 |
| follower PnL | 76 | 65 | 63 | 51 |
| signed move per informed RFQ, h = 5 / 10 / 20 | 13 / 35 / 81 | 8 / 28 / 72 | 8 / 24 / 71 | 4 / 19 / 62 |
| best kernel length | always 20 | always 20 | always 20 | always 20 |
| top four correctly identified | median 4 | 4 | 4 | 4 |
| gap phi / sd | 54 / 57 | 54 / 57 | 54 / 57 | 54 / 57 |

At κ = 0.85 the real history sits between the 8th and 86th percentile on every statistic, mostly 37-74.
That is the "not too much, not too little" check.

The 5-interval move is the one edge statistic (8th percentile): the real history moves less early and more late than
the model. With the push starting one interval late, it rises to the 22nd percentile, but the strength estimates move
to the 92nd. Both are plausible, so `delay` is a knob and `k085_d1` is a test set.

**Not modelled** (no evidence in the history): anti-informed customers, any impact on the C gap, volatility regimes.
Generated sessions start with no inherited push (a window cut from the history has some).

**Sets in `data/r3gen/`** (60 sessions x 20 intervals + 2 closing intervals, seed 101, kit format):
`k085` (base), `k060` (weaker), `k000` (no informed effect: the eligibility check), `k085_d1` (push one interval late).
Each folder has a `truth.json`. They replay through the real kit with no late messages and no penalties.

## 13. Engine facts (new kit `IMC-r2/IMC/rfq/engine.py`)

- **Penalties are checked before each interval's matching** ("positions held through the interval are checked before
  this interval's matching"). Customer fills at the boundary can exceed the limits until the next check, so the bot
  has a whole interval to trade back.
- **Exchange trades are rejected if they worsen a breach of the during-session (2x) limits, including in the closing
  window.** The end limit is only checked at settlement. Position-reducing trades are always allowed.
- **Customer eligibility is one-sided:** a quote better for the customer than the exchange price is always inside
  the hidden limit (limit = reference ± offset), so subsidised quotes are always eligible. Fills to customers are free
  of fees.
- Callbacks: `quote()` on new intervals and price updates; `hedge()` on price updates and once after each match's
  fills; 1 s timeout. `on_customer_result` carries `price` (the winning price), `winner`, `status` and `traded`.
- Allowed imports: Python standard library, numpy and `rfq.sdk`; submissions run on Python 3.11.
- Our `env/` is built on the older kit (no `customer_id`, no replayed RFQs, its own reading of the limit tiers), so it
  needs updating for Round 3.

## 14. Open questions and risks

- **Does the live game have the same informed effect?** The starter docs say so. If it is absent, the follower is
  zero-mean noise with a per-session sd of about 230. The round average would then rely on about +26 per session from
  the package and customers, leaving roughly a 13% chance of falling to zero or below (ineligible).
- **The strength (κ) band is 0.7-1.0, and the push may start one interval late.** Both are covered by test sets.
- **Subsidy and order ranks are untested in the demo.** That needs rivals modelled on the Round 2 archetypes
  (section 6), which belongs in the rebuilt `env/`. Round 2 suggests about 0.20-0.25 per order wins a large share;
  Round 3 rivals may pay more if the informed edge makes them richer.
- **C costs more to win** (Round 2: C and E needed more subsidy), and C trades at about 150-170.
- **Customers leaning the opposite way (task 2):** CN1W -1.2, SA4L -1.85 and YD7H -1.5 (joint t) are not significant.
  The bot has an `anti` hook. Test them with the same joint-t and simulated-history method before using them.
- **Session length:** the bot assumes 20 intervals for the end-of-session cut (`n_intervals`). If live sessions are
  longer it cuts early (safe but costly); if shorter, the closing window still cuts.
- Every history result is in-sample except the split-half tests. The synthetic results use fresh noise but the same
  fitted model.

## 14a. Live format: 10 intervals x 50 RFQs x 500 sessions (organisers, 2026-10-28)

Organisers: 10 intervals per session, 500 sessions, 50 RFQs per interval, the same customer ids in testing, and the
same customers informed / random / uninformed in every session. Everything below is on the REAL history only
(`r3/r3_data.csv`, `r3/r3_rfqs.csv`); no synthetic data, since the generator is built from our own fits.
Scripts: `analysis/r3_10int.py`, `r3_10int_age.py`, `r3_10int_anti.py`; output in `results/r3_10int*.txt`.

**The 20-interval push is real, not an artefact of session blocks.** Log-likelihood vs box20 (4 informed, pooled):
box10 -50, box15 -31, box25 -17; "push until the end of a 10/20/30-interval block" (best phase) -54 / -35 / -21;
box20 starting 1 / 2 / 3 intervals late -2.8 / -4.5 / -11.4. So a push lasts 20 intervals from the ask. In a
10-interval session it never expires before the end: the bot's live push = everything asked so far this session.

**When a push is felt (age since the ask, joint fit, bins of 5 intervals), kappa in bp:**

| age | 0-4 | 5-9 | 10-14 | 15-19 | 20-24 | 25-29 |
|---|---|---|---|---|---|---|
| 4 informed pooled | 0.75 (t 5.6) | 0.85 (6.3) | 1.04 (7.6) | 1.15 (8.3) | 0.10 (0.7) | 0.14 (1.0) |
| B7TR | 0.89 | 0.68 | 1.30 | 0.81 | 0.27 | 0.32 |
| FK5S | 0.91 | 0.72 | 0.76 | 1.48 | -0.13 | 0.58 |
| H3VN | 0.62 | 0.87 | 1.41 | 1.22 | 0.58 | -0.08 |
| VG2P | 0.79 | 1.20 | 0.83 | 0.86 | -0.20 | -0.01 |

It starts in the ask interval, is somewhat weaker early (0.75-0.85) than late (1.0-1.15), and stops at 20. Only ages
0-9 matter in a 10-interval session, and all four customers are clearly active there (B7TR included).

**Roles.** A three-group mixture (+kappa, 0, -kappa2) on the joint fit is no better than two groups (LR 0.09 on 2 df,
crit 5.99). The data show no separate "uninformed = wrong-way" class, but the organisers' wording allows one.
Split-half (pick on one half, test on the other): the top four by joint t are EXACTLY FK5S/H3VN/VG2P/B7TR on both
halves.

**What a bot sees inside one 10-interval window of the history** (RFQs from the same window only):
- Joint fit: FK5S t 2.6, H3VN 1.9, VG2P 1.3, B7TR -0.4; mean-of-4 kappa 0.33 over all 10 phases.
- This is about 3 se below the age fit (0.75-0.85 at ages 0-9), and the gap is NOT explained (untested guess: chance
  correlation with the unseen inherited pushes). The decision doesn't hinge on it: the caps bind, and the follower
  PnL below is the direct measurement to plan on.
- Hit rates inside the window (4 pooled): h1 48.8%, h3 51.6%, h5 51.7%, to window end 51.2% (se ~1.1). Per order this
  is close to a coin flip; the value comes from summing many orders and holding.

**Follower on real prices in 10-interval sessions** (only same-session RFQs; `r3_hybrid` box rule; every window at
all 10 phases; null = RFQ timing circularly shifted 25-275 intervals):

| follow | mean/session | sd/session | shift-null mean ± sd | real above nulls |
|---|---|---|---|---|
| 4 informed, cap 75 / end 40 (bot now) | +153 | 415 | -16 ± 50 | 100% |
| 4 informed, cap 100 / end 50 | +200 | 526 | -19 ± 63 | 100% |
| same, full_at 1e-4 | +196 | 530 | -18 ± 63 | 100% |
| same, if pushes from before the session were known (unreachable ceiling) | +688 | 359 | -29 ± 103 | 100% |
| FK5S / H3VN / VG2P / B7TR alone | +170 / +92 / +92 / -23 | ~500 | | 100 / 96 / 92 / 50% |
| 3 without B7TR | +232 | 504 | -19 ± 69 | 100% |
| CN1W+SA4L+YD7H (follow them) | -180 | 436 | -2 ± 59 | 0% |
| other 8 (placebo) | -35 | 435 | -5 ± 82 | 35% |

- **Fresh sessions.** If each live session starts fresh (unknown: the history is one continuous path), there is no
  inherited drift. That drift is independent of the bot's in-session position, so it only added variance, not
  expected PnL. Expect about +200/session (at 20 RFQs/interval) with a LOWER sd. The +688 row earns on drift that a
  fresh session doesn't have: it is a ceiling, not a target.
- **B7TR.** It looks weak in-window on the history but strong in the age fit. Keep it; dropping it (+232 vs +200) is
  within noise.
- **Caps.** Cap 100 / end 50 beats 75 / 40 by +47 on the same sessions (in-sample, no paired se). Both are exactly
  at the limits (100 = 2x during-session A/B limit, 50 = end limit). The offline follower ignores customer fills and
  package legs, and at 50 RFQs/interval fills will push past them (penalties, rejected hedges). Test cap 85-90 /
  end 40-45 in the kit demo instead.
- **full_at.** Changing it barely matters, because the cap binds.

**Fading CN1W / SA4L / YD7H (task 2).**
- Selected on the whole history, following them loses -180 per session, below every shifted null. Selection bias
  inflates that.
- Split-half: the three most negative customers picked on one half lose -209 (se 109) and -57 (se 95) when followed
  on the other half. That is the only out-of-sample evidence (z about -1.8): suggestive, not established. The
  named three (-283 / -83) were chosen on the whole history, so those rows are not out-of-sample.
- If used at all, use a small weight through the `anti` hook, so it doesn't eat A/B limit room the informed follower
  needs.

**50 RFQs per interval** cannot be identified from a 20-RFQ history. Informed sides are random, so per-interval drift
sd scales with kappa x sqrt(number of informed RFQs).
- kappa unchanged per RFQ (.85): drift sd is 1.58x the history's, and the caps bind sooner.
- kappa .85 x sqrt(.4) = .54: matches the history's drift and momentum.
- kappa x .4 = .34: drift is 0.63x the history's (a weaker world, not an equal one).
The bot's box sum adapts to any of these; only `kappa_bp` scales the target, and the cap usually binds.

**Eligibility over 500 sessions.** The follower's per-session sd is ~530, so a 500-session average has sd ~24. With
the history's in-session edge (+200) P(average <= 0) is ~0. With no live effect the follower is pure noise minus fees,
but the organisers confirm the informed ids stay fixed, so that case is now unlikely.

**Bot changes this implies (not yet made):**
- `r3_hybrid` has `n_intervals=20`, so for 10-interval sessions the end cap only starts in the closing window. Set
  `n_intervals=10`.
- Test cap 85-90 / end 40-45 in the kit demo (not 100 / 50).
- With 50 RFQs the quote loop does 2.5x the work per call: check timing with `--rfqs`-sized data in the kit demo.

## 14b. How the organisers generate test data; review of the teammates' generator (2026-10-28)

Full write-up: `R3_DATAGEN_REVIEW.md`. In short:
- **R2 live generator.** Fresh GBM paths per session from 100 / 50, Gaussian, no drift or momentum, gaps AR(1) phi
  ~.933 from 0, uniform independent RFQs at a fixed count, no customer effect on prices.
- **R3's momentum is the informed push.** Removing the fitted push takes VR100 from 3.0 / 2.6 to 0.8 / 1.2; a placebo
  with non-informed customers doesn't; v6's own model keeps 1.6-2.6.
- **Generator v6** (hidden drift plus peeking customers, informed set redrawn per suite) doesn't fit the data.
- **Our `gen_r3`** is close, with four format fixes: 104 rows, `rfqs=50` with kappa .85 / .54 / .34, uniform ids,
  fresh seeds. DONE: final generator `r3gen/gen_r3.py --live`, checker `r3gen/check_live.py`; five 500-session
  sets `data/r3gen/live_k085 / k054 / k034 / k000 / k085_d1` all pass (review section 8).

## 14c. Teammate's `R3_CUSTOMERS.md` checked (2026-10-29)

`analysis/r3_check_customers_md.py`, output `results/r3_check_customers_md.txt`. Real history only; joint structural fit
(both sides demeaned), halves = intervals 1-150 / 151-300.
- Agree: FK5S/H3VN informed, flat ~20-interval box, C on both legs, LW2K nothing, MR8Y unclear.
- Their wrong-way group (SA4L, CN1W, YD7H, TJ6D, QX4M) pooled jointly: -0.03 bp (t -0.5), halves +0.09 / -0.08. A
  marginal-markout artifact; "five negative twice = 1 in 1000" assumes independence, but all are scored on one price path.
- VG2P+B7TR 0.80 bp (t 6.3) vs FK5S+H3VN 0.94 (t 8.4): about equal, not a third. ZP9C+MR8Y 0.14 (t 1.6).
- Per-unit kappa by size (4 informed): q2 0.73, q4 0.92, q10 0.94, so linear in quantity, not a step.
- Out-of-sample slope of our 1-parameter forecast (fit kappa on one half, test the other): A 1.02 / 0.87, B 0.74 /
  1.29, mean ~1, not their 0.39. Their form (3 groups x 3 sizes, 9 coefficients) refit the same way: A 0.71 / 0.46,
  B 0.29 / 0.89, mean 0.59, so the shortfall comes from the many-coefficient forecast. Only kappa is out of sample
  here (the four names were picked on the full history), but split-half selection picks the same four (section 14a).
- EWMA(6) trend beyond the push, out of sample: A t 0.0 / 0.0, B 2.6 / -1.2. On the full history the trend t 4.9 / 4.4
  drops to -1.4 / 1.3 once the push is removed: no stable separate drift.
- Untested in their doc: their PnL (+596 to +752, replay +1,424) uses RFQs from before the session, so it compares to
  our +688 ceiling, not to the +153-200 from same-session RFQs. It predates the live format (10 x 50 RFQs, fresh
  sessions): per-RFQ coefficients from the 20-RFQ history overscale if kappa per RFQ is lower live.
- **His world as a generator** (`gen_r3.py --model teammate [--gain g] [--drift-sd s]`): his section 9 table (bp per
  RFQ per interval by size, each leg of a C RFQ at full value, from the interval after the ask for 19 intervals) plus a
  hidden AR(1) drift (half-life 6), stationary at the session start. Drift sized by `r3gen/calib_teammate.py`: the
  momentum left after removing HIS push on the real history (EWMA(6) trend t A 2.5, B 3.0) needs drift sd ~4e-3 per
  interval in his world (A 2.7, B 2.0), while our push-only k085 world reproduces it with no drift (A 2.0, B 2.7).
  Set `data/r3gen/live_tm` (500 live sessions, drift 4e-3, gain 1) passes `check_live.py` (sign check for his table).
- `r3_max_value` in his world, strong field, sessions 250-449: PnL +394 +- 52 (vs +672 in ours), 110 orders, 0
  penalties. The points (108) say nothing about model risk: every strong-field rival follows our four names too.
- Caveats: his drift starts stationary in every session (the case most favourable to a trend bot); drift 4e-3 was
  calibrated at gain 1 only.

## 14d. League against the teammates' bots, and the hybrid (2026-10-29)

Fields: `dir+r2:D:/IMC-HP01-Main/Round3_final` (13 bots incl. our 3) and the realistic one, `dir+r2:data/r3_teammates_only`
(the 10 teammate files + R2 composite, one of ours at a time). Worlds: k085 (ours), tm (teammate's), 29 real-history
windows (in-sample for the teammates, who tuned on them), k000 (no signal). Held-out sessions 250-449 unless noted.
- **Our follower is bang-bang**: `full_at` 4e-4 = 0 change, so it trades the sign of the push at full cap; cap 100 costs
  -207 (k085) / -99 (tm). Trend term (w .01/.03), per-size weights (2-lots x0.5): ~0. Don't tune these.
- **r3m3 ablation** (field r2). CORRECTED 2026-10-29: the first `hid_off` switch only removed the hidden-drift filter
  from quoting; r3m3's book optimiser reads `self.mu` directly. With the switch fixed (`tm_r3m3.py`): the filter is
  worth +203 +- 74 on real history (607 -> 404, which equals our max_value's +395) and -31 +- 12 in live_eb (no hidden
  drift there: noise and double fees). Its customer table is worth +367 / +219 (k085 / tm) and +109 on history. The
  history's extra trend is most likely the pushes of RFQs asked before each window (unseen by any bot); on the full
  history the trend vanishes once all pushes are removed (section 14c). Why max_value is weak on real history: no trend
  filter, not sizing (full_at x2..x8: -23..-81; cap 100: -118 there too).
- **Profit-funded subsidy for the fixed quoter** (`r3_hybrid_dev.py fix_budget`): +65 / +80 / +94 (k000) vs
  `fixed_hi`, but in a contested league it keeps only ~17 orders (14-team table 133 vs fixed_hi 155). Spend gate on
  top: +11. Orders cost our fixed rule ~0.35 PnL each, r3m3's own subsidy ~0.65, Negi's governor layer ~0.9.
- **14-team table caveat**: three copies of our engine sit at PnL ranks 1-3 within ~30, so it mostly measures our bots
  against each other; only one of ours plays live.
- **One-of-ours league** (points of 200; tm / k085 / hist): fixed_hi 107 / 200 / 99; max_value 103 / 183 / 56;
  fb_gs 103 / 183 / 90; r3m3 + subsidy_max .10 136 / 136 / 123.
- **Hybrid `r3bots/r3_combo_m3.py`** (`make_combo.py`: r3m3 engine renamed `_BaseDealer` + our fixed-subsidy layer, paid
  only from lay_base + lay_share x positive PnL, never quotes where the engine declined): share .3/.6 gives 136 / 136 /
  123 (1st, 1st, 2nd; PnL 4th, orders and notional 2nd behind Negi; p5 about -400 to -500 vs ours -760 to -1000).
  JSv2_2nd as the engine (`r3_combo_js.py`) is weaker (field r2 PnL 553 / 386). Pre-flight passes, max call < 60 ms.
- Subsidy shape (tuning sessions 0-199, teammates-only league): n1 = share .6, fix -0.04 - 0.20/qty: 144 / 144 (wins
  orders rank); n2 = share 1.0, -0.05 - 0.20/qty: 141 / 153 (wins orders and notional, loses a PnL rank in tm).
- r3m3 `kappa` (risk curvature) .25 -> .10: +5 / +18 / +29 (all within ~1 se), -14 at k000.
- **Submitted (`submit/r3_final`, README there)**: `r3_combo_pick.py` = n2k (share 1.0, -0.05 - 0.20/qty, kappa .10) and
  `r3_combo_alt.py` = n3 (share .8, -0.045 - 0.20/qty). Held-out 250-449 + hist (`results/r3/confirm2`): pick 152.9 /
  152.9 / 182.6 (hist PnL rank 1 by 3 points: luck), alt 144.2 / 152.9 / 123.1; k000 -120 / -99. 152.9 = PnL rank 4 +
  orders and notional rank 1, the ceiling while r3m1-3 out-earn a subsidising copy of r3m3.
- **Fading YD7H / SA4L** (`analysis/r3_fade_check.py`, real history, live sizing, output `results/r3_fade_check.txt`):
  alone the fade earns +99 (YD7H) / +146 (SA4L) / +149 (both, shift-null p .05) per session, but on top of following the
  4 informed it adds +7 +- 24 at weight -0.1, then 0, -9, -15 at -0.25 / -0.5 / -1, with halves flipping sign. The fade
  borrows the informed flow it correlates with (joint fit: pooled -0.03, t -0.5). Not added to the bot.
- **Per-customer generator world `live_eb`** (`gen_r3.py --weights eb`, weights `EB` in gen_r3): out-of-sample R^2 of
  interval returns (fit one half, test the other, `analysis/r3_cust_weights.py`): equal 4 17.2, equal 4 + common rest
  17.1 (rest fits to -0.006), shrunk per-customer 16.7, raw 12-customer table 15.0 (overfits). Shrunk = joint fit
  pulled toward group means (informed 4 -> 0.813 each; QX4M .09, MR8Y .08, ZP9C .08, CN1W .05, TJ6D .02, LW2K -.04,
  YD7H -.11, SA4L -.13). Realism (`r3gen/validate_weights.py`, 200 synthetic 300-interval histories per world, output
  `results/r3gen_validate_weights.txt`): in the equal-4 world the real SA4L sits at the 0th percentile and QX4M at the
  96th; in the shrunk world every customer and every sorted-t rank is inside 5-95%. The raw table scores ~50% on every
  customer only because it is built from those estimates. `check_live` on live_eb: every customer within 1.3 se.
- **Why max_value fails on the real-history windows: the window cut, not hidden drift** (`r3gen/make_windows.py`,
  `results/r3/win/`). r3_data.csv is ONE continuous path (100/50 only at row 1), so 28 of the 29 test windows start
  with pushes from earlier, unseen RFQs. Same synthetic eb customers, 20 RFQs per interval: windows cut from 10
  continuous 300-interval histories -> r3m3 +519, trend filter off +341 (-178 +- 31), max_value +430; fresh sessions
  from 100/50 -> r3m3 +278, filter off +306 (+28 +- 13), max_value +332. That reproduces the real-data pattern with no
  hidden drift. R2 live sessions were all fresh (start 100/50, gap 0, no momentum, `results/r2_live_gen.txt`), so for
  live R3 the fresh-session worlds are the right test: there the old engine (max_value / fixed_hi) leads the r3m3
  engine by ~30-55 PnL and the trend filter is a cost.
- **Eligibility at k000**: every bot is ineligible (mean PnL < 0), ours and the teammates' (the Hybrid Alpha/Beta bots
  score there only because they barely trade). fixed_hi -141, fb -48, fb + spend gate -30 (P(avg <= 0) .92), stricter
  gate -17 (.79); r3m3 -60, hybrid -78. What is left is follower noise + fees; only size gates fix it and they cost
  -60 to -270 in the signal worlds.

## 15. File index

| path | what |
|---|---|
| `analysis/r2_sessions.py` | Round 2 leaderboard, scoring, customer edges, markouts, team positions |
| `analysis/r2_competitors.py`, `.md`, `*.csv` | rival pricing archetypes and outbid table (Haiku agent) |
| `analysis/r3_deep.py` | block bootstrap, splits, runs before big moves, split-half stability |
| `analysis/r3_shift.py` | circular-shift null per customer and horizon |
| `analysis/r3_value.py` | hit rates by horizon, toy follower |
| `analysis/r3_oos.py`, `r3_follow_each.py`, `r3_follow_sessions.py` | follower: out-of-sample, equal size, session-realistic sweep |
| `r3gen/fit_r3.py`, `fit_r3_kernel.py`, `fit_r3_struct.py` | structural fits (noise, gap, RFQ process, kernel, joint t) |
| `r3gen/gen_r3.py`, `validate_r3.py`, `README.md` | generator, simulation calibration, model notes |
| `r3gen/informed_prob.py` | probability that each customer is informed (posterior + synthetic check) |
| `data/r3gen/k085`, `k060`, `k000`, `k085_d1` | synthetic session sets |
| `r3bots/r3_hybrid.py` | the Round 3 bot |
| `r3bots/run_r3.py` | parallel runner on the real kit demo (history windows or `--gen` sets) |
| `results/r3/run1`, `run2*`, `gen_*`, `s1_*` | test outputs (per-session `results.json`, `trades.csv`, `stdout.txt`) and `.log` summaries |
| `results/r3gen_validate_d0.txt`, `_d1.txt` | calibration tables at κ = 0.85, delay 0 and 1 |
| `IMC-r2/IMC/r3/` | copy of the organiser's `r3/` placed in the new kit so its demo runs |
| `analysis/r3_10int.py`, `r3_10int_age.py`, `r3_10int_anti.py` | live-format (10-interval) analysis on real data; output `results/r3_10int*.txt` |
| `R3_DATAGEN_REVIEW.md`; `analysis/r2_live_gen.py`, `r2_datasets_vs_live.py`, `r3_momentum_source.py`, `v6_momentum_check.py` | organiser data-generation fingerprints, teammates' v6 review, momentum source; outputs `results/r2_live_gen.txt` etc. |
