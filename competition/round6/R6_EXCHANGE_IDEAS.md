# R6 exchange-trade ideas: what is worth adding to the ablation plan

Scope: derivations from the walk-the-book formula `P*e^(±i/k)` and the lognormal draws, plus a few ideas of my own.
Nothing here is a new standalone run. Each item plugs into a run that already exists in `R6_ABLATION_PLAN.md`.
Convention: all costs are first order in 1/k (k >= 2,480 and n <= 10, so the error is under 0.01 bp). A tick is 0.5 s and an interval is 5 s. Half-lives run about 5-29 s, so 1 to 6 intervals.

## 0. Summary

| # | Idea | Source | Plugs into | Needs step 0? | Verdict |
|---|---|---|---|---|---|
| A1 | Size exchange trades by marginal cost n/k, not average cost | Gemini | run 5 overlay | no | adopt, no arm |
| A2 | Slice unwinds across intervals; cost ratio (1+rho)/2 for two slices | Gemini | run 2 glide, any hedge | no | adopt, no arm |
| A3 | Use h_eff of about 0.9 m (not 0.85 m, not m) for remaining impact | Gemini, corrected | arm 4d | no | adopt, no arm |
| M1 | Exact round-trip cost with decay: (1+n(1-rho))/k + fees | mine | hurdle for run 5 | no | adopt, no arm |
| M2 | Formula-gap fade: sell into a screen pushed up by someone else's impact, hold to settlement | mine | **new arm 5b** | no, but needs rivals that trade | test it |
| M3 | Sign-aware forced hedges: do the forced unwind on the side where the gap favours us | mine | run 2 glide | no | tiny, fold into M2 |

Rejected from the Gemini note: the event-fired detector (we do not throttle caps in event windows, so there is nothing to restore), and the "multiply half-life by 0.85" rule (see A3).

## 1. Facts used (checked)

| Fact | Value | How checked |
|---|---|---|
| Buy n lots, total cost over screen | P*n(n+1)/(2k) + fee*P*n | geometric sum, first order |
| Marginal cost of lot n | n/k (+ fee) | difference of the above; about 2x the average (n+1)/(2k) |
| Screen jump after n lots | +n/k, then decays by rho = 2^(-dt/h) | kit note.md |
| Splitting at the same moment saves nothing | confirmed | organiser Q&A and kit note |
| Settlement | independents at fair (impact-free); formulas at W.P_base (linear) | kit |
| Lognormal draw Y = m*e^(sigma z - sigma^2/2) | E[Y^r] = m^r e^(r(r-1) sigma^2/2) | re-derived |
| Per-trade half-life | sigma 0.4, mean m, median 0.923 m, E[1/h] = 1.1735/m | re-derived |
| Formula screen vs W.P_base in the R6 history | gap sd **2.08 bps**, p99 **5.5 bps**, AR(1) 0.933 per tick, mean 0 | read-only run on `r6_data.csv` |
| Does the gap lag base moves? | corr of d_gap with base-implied return at lags 0/1/2 = -0.001/+0.001/-0.001 | same |
| Does the gap predict the next screen return? | corr -0.004 | same |
| Base 1-tick return sd | 34.2 bps | same |

The history tape has no dealer trades, so the gap there is pure structural noise. That is what makes it a clean detector of impact in live (see M2).

## 2. Gemini ideas worth keeping

### A1. Size by marginal cost, not average cost
Average cost of n lots is (n+1)/(2k). Marginal cost of the nth lot is n/k. An overlay that compares the expected edge with the average cost over-trades.
Stop adding lots when `edge_bps = fee_bps + n/k*1e4` (hold to settlement) or the round-trip version in M1.
The note's example numbers (k=5,000, +12 bps) are invented. Its hurdle assumes a full round trip at 2x one-way cost, which is only right when the impact has fully decayed (rho = 0). See M1.

### A2. Time slicing
Derivation. Two equal slices of n/2, with leftover fraction rho between them: slice 1 costs n^2/(8k), slice 2 costs rho*n^2/(4k) + n^2/(8k). Total n^2(1+rho)/(4k), against n^2/(2k) for one shot. Ratio **(1+rho)/2**.
Fraction of one-shot cost for s equal slices, one slice per interval (computed):

| rho per interval | s=2 | s=3 | s=4 | s=6 |
|---|---|---|---|---|
| 0.50 (h = 5 s) | 0.75 | 0.61 | 0.52 | 0.39 |
| 0.71 (h = 10 s) | 0.85 | 0.76 | 0.68 | 0.57 |
| 0.85 (h = 20 s) | 0.93 | 0.87 | 0.83 | 0.75 |

Within one interval nothing is gained: rho per 0.5 s tick is about 0.97 even at h = 11 s. Slice across intervals.
Waiting is free for us (martingale, mean-PnL scoring) as long as the limit checks are respected.
Use in run 2: the closing glide and every forced unwind goes out as equal slices, one per interval, not as one shot. This is a design rule, not an arm.
Size of the prize: small, because botBase hedges rarely. It is free to add.

### A3. Remaining impact after time t
The note says "multiply the half-life by 0.85", from E[1/h] = 1.1735/m. That is the wrong quantity. What matters is E[2^(-t/h)], and Jensen's inequality makes it larger than 2^(-t*E[1/h]). Simulation (2M draws):

| m, t | true remaining | with m | with 0.85 m (mean rate) |
|---|---|---|---|
| m=10 s, t=5 s | 0.675 | 0.707 | 0.666 |
| m=10 s, t=10 s | 0.466 | 0.500 | 0.443 |
| m=10 s, t=20 s | 0.235 | 0.250 | 0.197 |
| m=20 s, t=20 s | 0.466 | 0.500 | 0.443 |

The best single half-life is about 0.9 m (0.88 m at t = 0.5 m, 0.91 m at t = m, 0.96 m at t = 2 m), close to the median 0.923 m. Use `h_eff = 0.9*m` when stripping our own impact in arm 4d. The effect is under 1 bp on a 5-30 bp impact, so do not test it.

## 3. My ideas

### M1. Exact round-trip cost with decay (corrects the hurdle in A1)
Buy n lots, wait dt, sell n lots. Cost per lot over fair, with rho = 2^(-dt/h_eff):

    buy walk            (n+1)/(2k)
    sell walk           (n+1)/(2k)
    screen still high   -rho*n/k   (we sell into our own leftover push)
    round trip          (1 + n(1-rho))/k + 2*fee

Checks: rho = 0 gives (n+1)/k, which is 2x one-way. rho = 1 gives 1/k. The immediate round trip is almost free apart from fees, because the book is symmetric.
Per-lot round-trip cost in bps, k = 8,000, fee 2 bps each way (computed):

| n | rho=0 | rho=0.5 | rho=1 |
|---|---|---|---|
| 2 | 7.75 | 6.50 | 5.25 |
| 4 | 10.25 | 7.75 | 5.25 |
| 10 | 17.75 | 11.50 | 5.25 |

So a hurdle of "2 x average one-way cost" overstates the cost for a trade that is closed quickly, and understates nothing. Use the real number.
Optimal size, expected edge E_net in fractional units (edge minus 4 bps of fees):
- round trip: `N* = (k*E_net - 1) / (2*(1-rho))` (rho = 0 reproduces the Gemini formula)
- hold to settlement (no exit): marginal cost n/k + fee, so `N* = k*(E - fee)` where E and fee are in fractional units.

Hold-to-settlement is cheaper because settlement is at fair, impact-free. The price of holding is limit capacity, which the shadow price in run 4b already charges.
Implementation: replace the overlay hurdle `0.84*|f|*1e4 > 2*c1 + buffer` by the version above. The edge `f` still comes from run 3, so the overlay stays inert if run 3 finds small forecasts.

### M2. Formula-gap fade (new arm 5b)
Idea: someone else's exchange trade pushes a screen by n/k. The screen later decays back to fair, and **our position settles at fair**. So selling into a screen that is pushed up, and holding, earns the displacement minus fee and walk. It does not matter how fast the displacement decays.

Detector. For a formula product j with bases b:

    V_j = sum_b W_jb * S_b          (formula value from the base screens)
    g_j = (S_j / V_j - 1) * 1e4     (gap, bps)

History says g is structural noise only: sd 2.08 bps, p99 5.5 bps, no lag against base moves, no predictive power. Live, any larger gap is mostly impact in product j (the bases' own impact enters through the weights, with random sign).
Edge when selling m lots into a positive gap (buying into a negative one is the mirror image):

    E_bps = g - fee(2) - (m+1)/(2k)*1e4 - safety
    fire if g > 6 bps (about 3 sd) and E_bps > 3 bps; m = 1-2 lots; hold to settlement or let RFQ flow offset

Worked example from the kit's own numbers: a rival buys 10 lots on a product with k = 8,585, so the screen is +11.6 bps. We sell 2 lots: E = 11.6 - 2 - 1.7 = 7.9 bps per lot, before the safety margin. One more rival trade stacked on top makes it bigger.
Our own impact must be subtracted from g before the test (`n/k*2^(-t/h_eff)` per own fill), or the arm fades itself. Use a cooldown of 4 intervals per product, as in the overlay.
Base products: use arm B of 4d (`resid_b = S_b / implied value from the formula products loading on b - 1`). Its noise is 2 bps divided by the fan-in, so it is cleaner for bases with many formula products.

Why it might not work, and what the test shows:
1. If rivals do not trade on the exchange in live, g never leaves the noise band, the arm fires about never, and it costs nothing. It is safe to leave in.
2. The 2 bps structural noise is a documented persistent gap, not impact. The 6 bps threshold is the only guard, so calibrate it on the F1 run: measure fires per session and the realised settlement PnL per fire.
3. F1 contains sniper and vulture, which trade. F2 adds berserker and vacuum. If 5b earns in F1 but not in F2, that tells you which rival type it depends on.

How to run: add 5b as one extra arm of run 5 (same fields, same seeds). Log every fade fill with product, side, lots, gap at fire, fill price, and the settlement value. Metric: mean of `side*(settle - fill)` per lot, with the usual paired delta on total PnL.
Decision rule: keep if paired delta > 2 SE, breaches = 0, and the realised edge per lot is positive and at least 3 bps. Otherwise drop.

### M3. Sign-aware forced hedges
Same signal, used on the hedge side. When we must unwind a position (interval limit, closing excess), the cost of that trade is walk + fee either way. If the gap says the screen is displaced in our favour (we sell and g_j > 0, or buy and g_j < 0), the trade also earns the displacement. Waiting costs nothing, so within the allowed window prefer the intervals where the gap is favourable, and do not defer past the limit check.
Gain per unwound unit: up to g on top of the cost saving from A2. Small, because forced unwinds are rare. Implement inside run 2's glide; do not give it its own arm.

## 4. Considered and dropped
- Group-aware routing of hedges to the cheapest product in a group: only two products (A233, A276) have a group limit that binds before their own limit. Nothing to gain.
- Lag between a base jump and the formula screens: tested on the history, no lag (see section 1).
- Mean reversion of the formula gap as a forecast on its own: corr -0.004, nothing.
- Detecting that an event has fired in order to restore capacity: only useful if the bot shrinks caps in event windows. Ours does not. The remaining use, not stripping a real jump as impact, is already in 4d.

## 5. Changes to the plan if you accept this
1. Run 2 glide: equal slices, one per interval (A2), forced unwinds sign-aware (M3).
2. Run 5 overlay: hurdle and size from M1 and A1, not from average cost.
3. Run 5: add arm 5b, the formula-gap fade (M2). Same fields F1 and F2, same seeds. Extra cost: one arm, about 5 min for 20 sessions per bot.
4. Arm 4d: `h_eff = 0.9*m` when removing own impact (A3).

Open and not checkable offline: whether rivals trade enough on the exchange for M2 to find anything, and the exact live size of the structural gap (the history says 2 bps; the kit says 1-2 bps).
