"""JSV103 (Round 7) - jsv102 + fixes from the teammate 23-bot live-kit test (s45-59) + gap filter.
See make_jsv103.py and R7_JSV103_NOTES.md. Switches: lim_edge, vol_bonus_bps/vb_neg/vb_pos, mu_floor_bps, gap_on.

JSV102 (Round 7) - JSV101 + two changes from the R6-live / tmG analysis (see R7_JSV102_NOTES.md):

  G. msg_cap=240 (ON, safety): message-rate guard. Each hedge()/quote() call that returns actions is one message;
     the exchange disconnects above 500 messages per 1 s window. In crowded arenas every rival trade re-enters
     hedge(), and the overlay could self-excite past the limit (jsv14 crashed so vs 23 bots). Tumbling 1 s windows,
     at most msg_cap messages each; the closing unwind is exempt.
  D. inv_decay (OFF unless validated): work long-held inventory toward zero in small clips when the overlay signal
     does not support it (R6 live: our worst sessions were inventory drifting to settlement).

JSV101 (Round 7) - consolidated bot: jsv13 + the only Phase-4 change validated by controlled simulation.

  * on_ack is registered only when stale_resubmit=True. jsv13 always defined on_ack (a no-op with the default
    stale_resubmit=False); the runner calls every defined callback and in latency mode each call costs reaction
    time, so ~25% of all callbacks were pure delay. Removing it: rejects 3000 -> 1200 per 50 intervals, completed
    exchange trades 3350 -> 5600, PnL +2.7k mean over 8 sessions (6/8 wins; 5/5 out-of-sample), plus wins under
    adversarial ordering (--me-last) and in the plain (non-deterministic) latency simulator.

Everything tested and NOT included (evidence in R7_PHASE4_NOTES.md): cheapest-relative routing, factor-aware
inventory skew, half-life-aware fade, fresh-impact fade, level fade, smaller lot caps (ovl_nmax 10).

JSv12 (Round 7) - built on jsv11 (jsv10's engine + five off-by-default literature knobs, unchanged here;
see jsv11.md / R7_PHASE2_NOTES.md section 12). Adds a sixth isolated, off-by-default knob, stale_resubmit
(see R7_PHASE2_NOTES.md section 14/17 and jsv12.md for the full rationale, the real-SDK mechanics it's
based on, and its honest field-test status). All defaults unchanged from jsv11 -- jsv12 at every knob's
default is intended to be byte-behavior-identical to jsv11/jsv10.

JSv11 (Round 7) - five isolated, off-by-default knobs from R7_LITERATURE_SURVEY_v3.md's post-jsv10 shortlist,
built on top of jsv10 (adopted default: session 3 +122% PnL/+19.2% orders/+12.8% notional vs jsv09; session 5
+6.3% PnL but -3.7% orders/-2.9% notional, within this project's noise band -- non-regression, not a second
confirmed win). Every knob below defaults to a no-op (identical behavior to jsv10) until separately ablated;
see R7_PHASE2_NOTES.md section 12 for what's been synthetically checked vs field-validated vs still open.

1. `kalman_adapt=False` (FairEstimator): the principled retry of jsv07's rejected `regime_adapt`. Section 3b of
   R7_PHASE2_NOTES.md diagnosed the exact bug: `regime_adapt` normalized realized base-screen moves against
   `sig_e`, a measurement-noise *constant*, instead of an actual price-volatility estimate, so it got pinned at
   "stressed" (vol_scale=1.65x) and never recovered during a following calm period -- conflating two quantities
   that happen to share units. Nadkarni, Kulkarni & Viswanath (2024, arXiv:2406.13794) frame this as exactly two
   *separate* noise sources in a local-level model: price-process noise sigma (real moves) vs. measurement noise
   eta (screen-specific noise), estimated via EM. Implemented here as a per-tick method-of-moments approximation
   of that EM separation (tractable at 1-call-per-tick cost, vs. the paper's full forward-backward smoother):
   track the pooled cross-sectional RMS log-move of the robust fair-value fit F (not the raw base screen Sb --
   using the already-cleaned fit instead of the raw noisy observation is itself part of what avoids
   regime_adapt's conflation) between ticks, `D_t`; apply the classical local-level identities
   `Var(D) = sigma_proc^2 + 2*sigma_meas^2`, `Cov(D_t, D_{t-1}) = -sigma_meas^2` via two EMAs (fast, lam=0.98) to
   separate sigma_meas^2 (subtracted out, so it can't contaminate the volatility read) from sigma_proc^2 (the
   real signal); `vol_scale = sqrt(sigma_proc^2_now / sigma_proc^2_longrun)` where the long-run baseline is a
   second, much slower EMA (lam=0.999) of the same quantity -- so vol_scale reverts to 1.0 in steady state and
   *can* recover after a shock, unlike the old mechanism's fixed-constant normalization. Clipped to [0.5, 2.5].
   Mutually exclusive with `regime_adapt` (if both True, kalman_adapt wins; they occupy the same vol_scale slot).
   Synthetic calm/shock/calm sanity-checked before any real-sim spend -- see R7_PHASE2_NOTES.md section 12.

2. `hitratio_adapt=False` (Dealer.quote): generalizes the discrete `vb_safe_mult`/`vb_informed_mult` role split
   into the continuous "quality-adjusted hit-ratio targeting" control law (Niang 2026, arXiv:2605.30643; second
   independent confirmation in Barzykin & Ciceri 2026, arXiv:2604.20406): per-customer quality weight
   `w = exp(-hr_gamma * chi_res)` where `chi_res = |2*c_x[customer] - 1|` is a continuous informedness score (0 =
   pure noise, 1 = fully informed/wrong-way) -- literally the continuous version of the `bucket//9` role split
   already used elsewhere, reusing the existing `c_x` posterior rather than adding a new one. A single dual
   variable `hr_xi` (init 1.0) is adjusted once per interval by simple proportional control toward a target hit
   ratio (`hr_target`, default 0.5): `xi += hr_lr * (hr_target - realized_hit_ratio_this_interval)`, clipped to
   `[hr_lo, hr_hi]`. Effective volume bonus = `vb * hr_xi * w`. When False (default), the existing
   vb_safe_mult/vb_informed_mult ramp logic is used unchanged -- this is an alternative path, not a replacement,
   until validated against it head to head.

3. `expert_mix=False` (Dealer.quote): an **honestly partial** adaptation of Hedge/exponential-weights mixing
   (Abernethy & Kale 2013, NeurIPS) over a small set of candidate `(vb_informed_mult, vb_safe_mult)` "expert"
   configs, aimed at this project's single most-repeated failure mode (a flat multiplier proving session-
   dependent and unsafe -- documented three separate times: jsv08's flat 7.0, jsv08's ceiling=14.0 reopening the
   same risk, jsv09/jsv10's informed-mult session-dependence). Important caveat, stated plainly rather than
   oversold: true Hedge needs the reward of *every* expert each round (full information); a single live session
   only reveals the realized reward of whichever expert is actually active, so this is a partial-information
   (EXP3-style bandit) adaptation, not the literal algorithm -- cited for the regret-bound motivation, not
   claimed as a direct implementation. Mechanics: `expert_n` candidate configs, multiplicative-weight update
   `weights[active] *= exp(expert_eta * clip(interval_pnl_delta / expert_reward_scale, -1, 1))` once per interval
   (renormalized), then the next interval's active expert is **sampled** from the current weight distribution
   (a fixed-seed RNG, for reproducible ablation) every interval, not hard-committed after an explore phase --
   continued soft exploration is the whole point, since locking onto one expert for the rest of a session is
   exactly the "flat value" risk this is meant to avoid. Implemented and synthetically smoke-tested (runs without
   crashing, weights move sensibly) but **not field-validated this session** -- flagged as the riskiest and
   least-proven of the five, consistent with the survey's own risk ranking.

4. `pcurve_mle_stab=False` (Dealer._refresh_curves): fixes the cold-start problem already named in jsv08's own
   docstring ("forget=0.9995 decays very slowly, so a cautious prior... persists... unless something pushes the
   argmax there often enough for pcurve to learn the true win rate") -- the same low-sample-count instability
   Ke & Lin (2017) built an MLE-stabilized VPIN variant to fix. Implemented as a sample-count-dependent prior
   weight: `eff_prior_w = prior_w * (1 + mle_stab_k / (1 + total_bucket_trials / mle_stab_n0))`, i.e. extra
   shrinkage exactly when a bucket has few trials, tapering smoothly back to the unmodified `prior_w` (and thus
   byte-identical pcurve behavior to jsv10) as trials accumulate. No-op at default.

5. `vb_size_mult=(1.0, 1.0, 1.0)` (Dealer.quote): acts on the customer x size interaction Phase 1's regression
   flagged as weak-but-present and explicitly declined to act on at the time ("not strong evidence... but a weak
   size coefficient is not proof of zero effect" -- R7_FINAL_RESEARCH_REPORT.md). Guéant (2017) and the
   Bergault & Guéant trade-size-distribution extension motivate quoting differently by size, not just by role.
   Keyed on the existing size band `lb = (bucket % 9) // 3` (already computed in `_ingest`, same bucket encoding
   vb_safe_mult/vb_informed_mult already key on `role = bucket // 9` for) -- a size-indexed multiplier applied
   the same multiplicative way, composing cleanly with every other knob above. (1.0, 1.0, 1.0) is a byte-identical
   no-op.

History (JSv08-10, unedited below):
JSv08 (Round 7) - built from a real diagnostic, not a guess. A 2-bot, 80-interval head-to-head
(jsv07 vs r7_lean_volume, same gen01 session 3 data as the full-field run) broken out by customer role showed:
informed 1337 trades (jsv07) vs 0 (rival declines informed entirely -- we already own this role); wrongway 475
vs 1794 trades / $645k vs $4.42M notional; noise 1561 vs 2715 trades / $2.67M vs $6.89M notional. We quote on
MORE RFQs overall than the rival (7848 vs 6754) but WIN far fewer of them (43% vs 67%) -- the deficit is
concentrated entirely in the two non-informed roles, exactly where the rival runs its rival-undercutting
floor (see jsv07.py's R7_PHASE2_NOTES.md section 6 analysis of r7_lean_volume.py).

jsv08 adds `vb_safe_mult` (new Dealer kwarg, default 1.0 = no behavior change from jsv07): the mirror image of
`vb_informed_mult`, scaling the volume bonus (self.vb) UP specifically for non-informed roles (bucket // 9 !=
0, i.e. wrong-way and noise) in the same per-order surplus calc. The existing architecture already supports
quoting well through fair (mu grid runs -30bp to +70bp) and already picks the argmax of a *learned*
win-probability curve (self.pcurve, bucket-specific) times edge -- it is not missing the mechanism, it is
plausibly under-exploring the aggressive end of that curve for safe-role flow: a classic bandit cold-start
problem (forget=0.9995 decays very slowly, so a cautious prior at very negative mu bins persists for a long
time unless something pushes the argmax there often enough for pcurve to learn the true win rate at that
price).

**Made self-adaptive after a real field result exposed a flat multiplier as unsafe.** A flat `vb_safe_mult`
(e.g. 7.0) was a clean net points win on one session (100-interval prefix, full 10-rival field: 184.0 -> 200.0
points, sweeping all three pools) but a net points LOSS on another (184.0 -> 169.4): that session's baseline
PnL lead over the field was already thin, and pushing volume hard enough to 2x orders/notional ate enough
margin to hand the entire PnL pool to a rival, costing more points than the orders/notional sweep gained. See
R7_PHASE2_NOTES.md section 7 for both full result tables. Per explicit user direction, maximizing actual
competition points takes priority over hitting literal 2x multiples when the two conflict. Fix: `vb_safe_mult`
is now a ceiling, not a flat value -- the effective multiplier ramps linearly from 1.0 (no push) at
`vb_safe_floor_pnl` (default 0.0) up to the full `vb_safe_mult` value at `vb_safe_ramp_pnl` (default 15000.0),
driven by `portfolio["pnl"]` *as already banked this session* -- the same observable, PnL-gated-gate pattern
already proven safe by the existing `vb_neg`/`vb_pos` mechanism, just applied continuously and to this new
knob: spend margin once it's actually been earned this session, not on a flat assumption that it will be.

JSv06 (Round 7) - Phase 2: audited JSv05 against a much larger, previously-unseen rival field (14 bots,
including several teammates' independent Round 7 engines pulled from the team's shared repo, not just the
original 7-bot r7field). Adds one isolated, ablatable change on top of JSv05's engine: vb_informed_mult.

vb_informed_mult (new Dealer kwarg, default 1.0 = no behavior change from JSv05): several teammates' bots
(e.g. r7_hybrid_beast, built on the same APEX-PRIME lineage as this engine) explicitly suppress the volume
bonus for informed-role customer flow (bucket // 9 == 0, i.e. the customer's side has a learned >=52% chance
of agreeing with the eventual fair move) while keeping or growing it for wrong-way/noise flow. JSv05's volume
bonus (self.vb, PnL-gated via vb_neg/vb_pos) is applied as one flat scalar to every order regardless of
customer role -- it makes no distinction between chasing volume from a customer who is usually wrong (safe)
and chasing volume from a customer who is usually right (adverse selection: the bonus directly subsidizes
trades we should be least eager to do more of). vb_informed_mult < 1.0 scales the bonus down specifically for
informed-role orders in the per-order surplus calc (quote()); it is 0 effect at 1.0 (identical to JSv05) so it
is safe to ship while its benefit is still being validated. See jsv06.md for the ablation once run.

History (JSv05, unedited below):
JSv05 (Round 7) - builds on JSv04 below with one further, independently-tested change to the fair-value
estimator's own robust fit.

JSv04 (history below) fixed a bug where FairEstimator gave up on its robust fit and trusted raw, impact-pushed
screens whenever too many formula screens disagreed with their formulas at once (fair_guard: 0.35 -> 1.0, never
give up). That removed the binary escape hatch. JSv05 asks the follow-up question the fix itself raises: the robust
fit's Huber reweighting (the IRLS loop in FairEstimator.estimate) still scores every formula screen's residual
against one FIXED global noise scale, sig_f=2.1e-4, chosen once and never revisited. The same mechanism that made
the old guard misfire under heavy rival impact -- a fixed noise assumption that doesn't track the market's actual
current dispersion -- is still present inside the fit itself, just no longer escaped from. Standard robust-statistics
practice (Huber's "Proposal 2"; Huber & Ronchetti, Robust Statistics, 2nd ed., 2009; Rousseeuw & Croux 1993 on
robust scale estimators) is to estimate the residual scale concurrently with the fit via a robust statistic -- the
normalized median absolute deviation (MADN = 1.4826 * median(|residual|)) -- rather than assume a fixed external
scale, specifically because a fixed scale becomes miscalibrated exactly when the true noise regime shifts (calm vs.
heavy-impact periods).

adaptive_sig_f=True (new Dealer kwarg, default True in JSv05) makes FairEstimator compute sig_f_eff = MADN of the
first-pass unweighted residuals on every estimate() call, floored and capped at [0.5x, 4x] the nominal sig_f to
prevent runaway tightening (which would downweight everything and starve the fit) or runaway loosening (which would
give impact-pushed screens full weight again -- reintroducing the original failure mode through a different door).
See jsv05.md for the ablation results (fresh holdout sessions not used while tuning JSv04).

History (JSv04 below, unedited):
JSv04 (Round 7) - jsv01's engine, re-validated at the real 400-interval session length, with the bug that found
fixed: FairEstimator.guard (default 0.35 in jsv01) made the robust fair-value fit give up and trust raw, impact-pushed
screens whenever >35% of formula screens disagreed with their formulas at once -- exactly the regime heavy rival
exchange activity produces. jsv01's 80-interval tuning never ran long enough to hit that regime hard enough to see it.
Fix: fair_guard=1.0 (never give up). Confirmed on 400-interval sim_r7 --latency tournaments (field: moh7, RIVAL_apex,
RIVAL_apex_fade, r6_flow2, myteam jump_predator/bandit_thompson/riccati_quantum):
  normal ordering:  jsv01 behaviour +173.5k -> jsv04 +200.4k avg/session (+26.8k, 2/2 sessions)
  rivals-first (--me-last): jsv01 behaviour -22.1k (last place) -> jsv04 +9.2k avg/session (+31.3k, 2/2 sessions;
  repeated on a second session pair: -31.3k -> +9.2k, consistent direction and magnitude across reruns)
Also carries an event pre-flatten toggle (ev_flatten, off by default): trims existing inventory in event-exposed
products to the already-existing event-shrunk cap, not just blocking new quotes there. Tested on event-realistic
sessions: +5.0k avg but only 1/2 sessions improved (se > mean) -- not statistically distinguished from noise, left
off pending more evidence.

Previous engine notes:
JSv15 (Round 7, products K001-K300). moh7's strategy (our Round 6 submission) on the fixed JSv14 engine.

Defaults = moh7's settings exactly: vol_bonus_bps 2.0, min_margin_bps 0, inv_bps 1.5 (quadratic), overlay follows the
customer drift at full strength (ovl_shrink 1.0, ovl_nmax 20, ovl_cap_frac 0.8, ovl_cool_ticks 10, ovl_max_trades 60),
no fading (ovl_fade 0), event cap off, fast path off (on_market removed, so no latency cost).
On Round 6 this engine with these settings matched moh7 (+30.7k vs +32.0k on session 21; sim varies ~+-3k).

Ported to Round 7 from the organisers' R7 files (each method reproduces the Round 6 constants exactly on R6 data):
  - RULES and GROUPS_FALLBACK from r7_settlement_rules.csv and r7_exchange.py; product regex [A-Z]\d{3}.
  - Customers fitted on r7_rfqs.csv x r7_data.csv. The fit is strongest at a 4-interval horizon (sum z^2 222 vs 128
    at 5; Round 6 peaked at 5), so WIN_TICKS = 40. Informed VE4H .561, XC0Y .541, YW1W .536; wrong-way GW3U .435,
    VS9Y .446, GN9K .457; the other 6 are noise. Priors 0.548 / 0.446 match these means.
  - SIG_E_BPS (base-screen noise vs the formula fit) recomputed; base volatility prior 32.6 bp per tick (R6 33.8).
Engine extras kept switchable (off by default): ovl_fade, inv_lin, ev_cap_frac, fast_ovl.

Engine history (Round 6 notes):
JSv14 (Round 6). JSv13 + the changes below (all switchable). Read the JSv13 notes further down for the base.
Defaults set from paired arena tests (sim_r6 --latency, field = top 9 bots of summary.csv, 100 intervals):
  - inv_lin=True (GLFT linear inventory skew): round 4 +8.0k vs quadratic, 4/4 sessions (se 0.9k); round 3 +1.4k.
    Penalises small inventories more, so the book carries less directional risk.
  - ev_cap_frac=0.5 (event-window capacity cut): round 5 +5.0k vs without, 2/2 sessions.
  - min_margin_bps=0.0: +130-160 more customer orders per 100 intervals at about the same PnL (round 4 -0.4k, 2/4;
    round 5 +0.5k).
  - fast_ovl=False: the on_market fast path did not gain in these tests (round 4: hedge() path +0.7k, 3/4). Set
    fast_ovl=True to use it.
  - _fast_round_quote: exact copy of rfq.sdk.round_quote without Decimal on the common path (0 mismatches on 1M inputs).
BUG FIX (14 Nov): with fast_ovl=False the bot now removes its on_market method. The runner calls every defined
  callback, and each call delays the bot's exchange reaction (first come, first served), so the empty on_market lost
  the price races. Session 21: jsv14 -22.0k -> +11.2k after the fix; moh7's settings on this code -17.1k -> +30.7k
  (real moh7 +32.0k). The test results above were measured WITH the bug and need re-checking.
RISK NOTE (measured with the bug): sessions 15-20 lost for every variant (-1.6k to -38k per 100 intervals) while sessions 0-14 won. The loss is
  inventory, not customer pricing (edge per fill was the same in good and bad sessions). Our seat in the simulator also has
  a ~+16k advantage, so absolute numbers are optimistic.

JSv13 (Round 6). Built on JSv12 = RIVAL_apex_fade + tuned overlay/volume settings.
JSv12 changes vs apex_fade (paired arena tests, sim_r6 --latency, field = top 9 bots of summary.csv):
  - ovl_nmax 10 -> 20, ovl_cap_frac 0.5 -> 0.7   bigger fade trades against rivals' impact      +16.0k/session, 4/4
  - vol_bonus_bps 0.4 -> 1.5                      more customer orders/notional (half the score)  +5.1k, 5/5, +35% orders
  - fade_cap 20 -> 30 bp                          fade larger pushes                              +3.6k, 4/4
  Held-out check (seeds 6-7): JSv12 +21.1k / +28.0k vs apex_fade +8.8k / +13.7k, PnL rank 1 of 10 both times.
JSv13 research additions (switchable, defaults set from round-3 tests):
  - inv_lin: Gueant-Lehalle-Fernandez-Tapia linear inventory skew (vs quadratic)
  - ovl_exit: Obizhaeva-Wang / Almgren-Chriss sizing n* = k(edge - fee) for overlay positions held to settlement
    (settlement is impact-free, so the exit-cost share can be lowered)
Round-3 results (seeds 11-13, 100 intervals, vs top-9 field), mean PnL: JSv12 +34.4k | ovl_exit=0 +29.0k (lost 3/3,
  REJECTED) | ovl_cool 10 +34.0k | inv_lin +35.1k | ovl30 +36.7k (fewer orders, 2-4x penalties, lost on seed 6).
  Points were identical for all but ovl_exit=0: none beat JSv12 consistently, so JSv12's settings are kept
  (inv_lin stays off).
FAST PATH (fast_ovl=True): the fade overlay is sent from on_market, as ONE batched trades message with limit prices
  (avg walk price + fast_tol_bps), sized against the worst case (every open/unresolved quote filled). The exchange is
  first come, first served, and on_market runs before quote(), the fills and up to 300 on_customer_result round trips,
  so it beats bots trading from hedge() (team R6 findings: on_market lean +9.0k vs hedge() lean +1.1k, 8/8 sessions).
  Real websocket demo, 15 intervals: rank 1/3, 0 rejected, 0 late, max call 26 ms. hedge() skips the overlay at a price
  version already handled.
Speed: hard time budgets in quote() (0.55 s) and in the overlay (0.25 s) under the 1 s kill; measured max call in the
  arena was 51 ms, so they only bind on a much slower machine. Orders are processed best-value first, so a cut drops the
  least valuable quotes.

APEX + FADE (r6bots/RIVAL_apex_fade.py, 13 Nov): RIVAL_apex.py with ovl_fade (default 1): the overlay trades against
everyone's impact on the screen (f - fade x imp, imp clipped to fade_cap bp), like v5's G = E - I, skipped for fade_quiet intervals after our own overlay trade there; ovl_fade=0 = apex.

APEX (single best rival for Round 6, team-neutral name).

Built to beat the mainBot family on the two things that decide R6: who prices the customer flow better, and who
reads the same information more exactly.  Everything below is a design choice, not a tuned number.

1. Exact conditional drift (path aware).  A customer side agrees with the sign of the fair move over the 5-interval
   window with probability x.  Given the move already realised since the RFQ's interval start (R) and the Gaussian
   remainder (sd s), the expected remaining move is  P+*E+ + (1-P+)*E-  with closed forms (no fixed taper).  It is
   projected to the 50 independents with volatility-weighted covariances (not unit weights) and summed over every
   live RFQ.  Announced events add variance to the remainder, which captures the pre-event signal leak.
2. Online customer model.  Hit-rate posterior per customer (history prior, 300 pseudo-RFQs); roles can flip live.
3. Counterfactual win curve.  Every RFQ result (also RFQs we never quoted) carries the winning price, so ALL
   markup bins of its bucket are updated, not only the one we quoted.  Learns the field's quotes ~10x faster
   than a curve fed only by our own quotes.  Quote = argmax (markup - reserve + volume bonus) * P(win),
   reserve = -expected drift + inventory shadow + margin.
4. Capacity: worst-case guard over all quotes of the interval (product and group, interval-limit based), glide
   to session limits in the last tau intervals, sliced sign-aware unwinds, breach guard.
5. Exchange overlay: per product, lots sized by the marginal-cost rule  n* = k((|f|-prem-buf)/(1+e)-fee)/1e4
   (walk the book + fee, exit share e), cooled down, inside a fraction of capacity.
Only stdlib, numpy and rfq.sdk. Every callback is wrapped and never raises.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")   # one BLAS thread per bot: many bots share one machine
import math
import re
import time as _t
from collections import deque
from fractions import Fraction

import numpy as np

try:
    from rfq.sdk import round_lot, round_quote
except Exception:  # pragma: no cover - only used when the sdk is absent (local tests)
    def round_lot(qty, lot=1.0):
        lot = float(lot) if lot else 1.0
        return math.floor(float(qty) / lot + 1e-9) * lot

    def round_quote(price, tick, side):
        tick = float(tick) if tick else 0.01
        n = float(price) / tick
        n = math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)
        return round(n * tick, 10)
try:
    from rfq.sdk import round_info, intervals_left
except Exception:  # pragma: no cover
    def round_info(market):
        return dict(market.get("round") or {})
    def intervals_left(market):
        total = round_info(market).get("NUM_INTERVALS")
        return None if total is None else max(0, total - market.get("interval_id", 1))

try:
    from rfq.sdk import risk_groups
except Exception:  # pragma: no cover
    risk_groups = None
try:
    from rfq.sdk import breach_count
except Exception:  # pragma: no cover
    breach_count = None

_TKC = {}
def _fast_round_quote(price, tick, side):
    """Exactly rfq.sdk.round_quote (verified on 1M random inputs, 0 mismatches) without Decimal on the common path."""
    t = _TKC.get(tick)
    if t is None:
        s = str(tick)
        d = len(s.split(".")[1].rstrip("0")) if ("." in s and "e" not in s.lower()) else None
        t = (float(tick), d)
        _TKC[tick] = t
    tf, d = t
    p = float(price)
    x = p / tf
    if d is None or not math.isfinite(x) or abs(x - round(x)) < 1e-6:
        return round_quote(p, tick, side)
    return round((math.ceil(x) if side == "BUY" else math.floor(x)) * tf, d)

# RULES-BEGIN
SIG_E_BPS = [
    1.65, 2.89, 1.09, 1.68, 1.41, 1.15, 0.81, 1.81, 1.98, 1.50,
    1.10, 1.38, 1.65, 0.96, 1.90, 2.24, 1.02, 1.06, 1.54, 3.44,
    1.35, 1.03, 1.14, 1.18, 3.11, 1.44, 1.59, 1.14, 1.74, 1.04,
    1.69, 1.37, 0.91, 1.32, 2.89, 1.30, 1.25, 1.28, 0.96, 2.95,
    1.93, 4.18, 1.46, 1.17, 1.05, 1.26, 0.95, 1.15, 0.90, 1.55
]

class FairEstimator:
    """Robust cross-sectional estimate of the 50 base fairs from the 250 formula screens."""

    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=6,
                 adaptive_sig_f=True, adapt_lo=0.5, adapt_hi=4.0, regime_adapt=False,
                 kalman_adapt=False, kalman_lam_var=0.90, kalman_lam_base=0.999, kalman_floor=1e-10,
                 kalman_lo=0.5, kalman_hi=2.5):
        self.W = W
        self.fm = ~is_base
        self.Wf = W[self.fm]
        self.sig_e = np.asarray(sig_e_bps, float) * 1e-4
        self.tau_sd, self.guard, self.sig_f, self.c, self.iters = float(tau_sd), float(guard), sig_f, c, int(iters)
        self.adaptive_sig_f = bool(adaptive_sig_f)
        self.adapt_lo, self.adapt_hi = float(adapt_lo), float(adapt_hi)
        self.last_frac = 0.0
        self.last_sig_f_eff = sig_f
        # JSv07: optional 3-state Bayesian regime filter on base-screen realized moves, rescaling sig_e
        # (the base-vs-formula impact-detection threshold) by detected volatility regime -- addresses
        # "overreaction to noise" (sig_e too tight in a calm regime misreads quiet drift as impact) and
        # "underreaction to genuine impact" (sig_e too loose in a stressed regime, same mechanism as
        # adaptive_sig_f but for the OTHER noise parameter: sig_e gates impact detection, sig_f gates the
        # robust fit's own residual reweighting -- the two are independent inputs, not duplicates).
        # Same 3-state structure as a real, working rival bot (R7_MM8_HiddenMarkov) found during Phase 2
        # research, adapted to our own base-screen snapshot instead of its factor-level one.
        self.regime_adapt = bool(regime_adapt)
        self._reg_prob = np.array([0.15, 0.70, 0.15])
        self._reg_vol = np.array([0.65, 1.0, 1.65])
        self._reg_trans = np.array([[0.94, 0.055, 0.005], [0.025, 0.95, 0.025], [0.005, 0.055, 0.94]])
        self._reg_anchor = None
        self.vol_scale = 1.0
        # JSv11 item 1: EM-adaptive two-noise regime detector (Nadkarni, Kulkarni & Viswanath 2024,
        # arXiv:2406.13794), the principled retry of regime_adapt -- see module docstring for the exact
        # method-of-moments approximation and why it avoids regime_adapt's conflation of measurement noise
        # with price-process noise.
        self.kalman_adapt = bool(kalman_adapt)
        self.kalman_lam_var, self.kalman_lam_base = float(kalman_lam_var), float(kalman_lam_base)
        self.kalman_floor = float(kalman_floor)
        self.kalman_lo, self.kalman_hi = float(kalman_lo), float(kalman_hi)
        self._k_prev_d = None
        self._k_ema_var = None
        self._k_ema_cov = None
        self._k_base_proc2 = None
        self._k_fair_anchor = None

    def _wls(self, Sf, w):
        sw = np.sqrt(w)
        A = (self.Wf / Sf[:, None]) * sw[:, None]
        ATA = A.T @ A
        np.fill_diagonal(ATA, ATA.diagonal() + 1e-8)
        return np.linalg.solve(ATA, A.T @ sw)

    def _regime_update(self, Sb):
        if self._reg_anchor is not None:
            y = np.log(np.maximum(Sb, 1e-9) / np.maximum(self._reg_anchor, 1e-9)) / np.maximum(self.sig_e, 1e-9)
            energy = float(np.minimum(y * y, 16.0).sum())
            n = len(y)
            s = self._reg_vol
            ll = 0.32 * (-n * np.log(s) - energy / (2.0 * s * s))     # tempered: avoids overconfidence
            pr = self._reg_prob @ self._reg_trans                      # from correlated recovery errors
            pr = pr * np.exp(ll - ll.max())
            self._reg_prob = pr / max(pr.sum(), 1e-12)
            self.vol_scale = math.sqrt(float(self._reg_prob @ (s * s)))
        self._reg_anchor = Sb.copy()

    def _kalman_update(self, F):
        """JSv11 item 1: method-of-moments approximation of Nadkarni/Kulkarni/Viswanath's EM two-noise filter.
        Separates real price-process variance from base-screen measurement-noise variance in the pooled,
        cross-sectional RMS log-move of the robust fair-value fit F (not the raw noisy base screen -- using
        the already-cleaned fit is what avoids regime_adapt's bug of normalizing against a noise constant)."""
        if self._k_fair_anchor is not None:
            d = np.log(np.maximum(F, 1e-9) / np.maximum(self._k_fair_anchor, 1e-9))
            Dt = float(np.sqrt(np.mean(d * d)))
            if self._k_prev_d is not None:
                v, c = Dt * Dt, Dt * self._k_prev_d
                lv = self.kalman_lam_var
                self._k_ema_var = v if self._k_ema_var is None else lv * self._k_ema_var + (1 - lv) * v
                self._k_ema_cov = c if self._k_ema_cov is None else lv * self._k_ema_cov + (1 - lv) * c
                sigma_meas2 = max(-self._k_ema_cov, self.kalman_floor)
                sigma_proc2 = max(self._k_ema_var - 2.0 * sigma_meas2, self.kalman_floor)
                lb = self.kalman_lam_base
                self._k_base_proc2 = sigma_proc2 if self._k_base_proc2 is None else (
                    lb * self._k_base_proc2 + (1 - lb) * sigma_proc2)
                ratio = max(sigma_proc2, self.kalman_floor) / max(self._k_base_proc2, self.kalman_floor)
                self.vol_scale = float(np.clip(math.sqrt(ratio), self.kalman_lo, self.kalman_hi))
            self._k_prev_d = Dt
        self._k_fair_anchor = F.copy()

    def estimate(self, px, bcol):
        """px: all 300 screens. Returns (fair[300], impact[300]); impact = ln(screen/fair), + means screen too high."""
        Sb, Sf = px[bcol], px[self.fm]
        if self.regime_adapt and not self.kalman_adapt:
            self._regime_update(Sb)
        F = self._wls(Sf, np.ones(len(Sf)))
        sig_f_eff = self.sig_f
        if self.adaptive_sig_f:
            # Huber's "Proposal 2" / MADN: estimate the residual scale from the data each call instead of
            # trusting one fixed global sig_f for every regime -- see module docstring for rationale.
            e0 = np.abs((Sf - self.Wf @ F) / Sf)
            madn = 1.4826 * float(np.median(e0))
            sig_f_eff = float(np.clip(madn, self.adapt_lo * self.sig_f, self.adapt_hi * self.sig_f))
        self.last_sig_f_eff = sig_f_eff
        for _ in range(self.iters):
            a = np.abs((Sf - self.Wf @ F) / Sf) / sig_f_eff
            F = self._wls(Sf, np.where(a <= self.c, 1.0, self.c / np.maximum(a, 1e-12)))
        F = np.maximum(F, 1e-6)
        if self.kalman_adapt:
            self._kalman_update(F)
        r = np.log(np.maximum(Sb, 1e-6) / F)
        Ih = np.sign(r) * np.maximum(np.abs(r) - self.tau_sd * self.sig_e * self.vol_scale, 0.0)
        F3 = Sb * np.exp(-Ih)
        denom = np.maximum(self.Wf @ F, 1e-6)
        self.last_frac = float((np.abs(np.log(np.maximum(Sf, 1e-6) / denom)) > 3 * sig_f_eff).mean())
        if self.last_frac > self.guard:
            F3 = Sb.copy()
        fair = np.maximum(self.W @ F3, 1e-6)
        return fair, np.log(np.maximum(px, 1e-6) / fair)

def lots_for_edge(edge_bps, k, fee_bps=2.0, rho=None, nmax=10, avg=False):
    """Most lots n whose marginal lot still earns > 0."""
    if avg:
        n = 2.0 * k * (edge_bps - fee_bps) / 1e4 - 1.0
    elif rho is None:
        n = k * (edge_bps - fee_bps) / 1e4
    else:
        n = (k * (edge_bps - 2 * fee_bps) / 1e4 - 1.0) / (2.0 * max(1.0 - rho, 1e-3))
    return int(max(0, min(nmax, math.floor(n))))

RULES = {
    "K001": "LAST_PRICE",
    "K002": "LAST_PRICE",
    "K003": "LAST_PRICE",
    "K004": "LAST_PRICE",
    "K005": "LAST_PRICE",
    "K006": "LAST_PRICE",
    "K007": "LAST_PRICE",
    "K008": "LAST_PRICE",
    "K009": "LAST_PRICE",
    "K010": "LAST_PRICE",
    "K011": "LAST_PRICE",
    "K012": "LAST_PRICE",
    "K013": "LAST_PRICE",
    "K014": "LAST_PRICE",
    "K015": "LAST_PRICE",
    "K016": "LAST_PRICE",
    "K017": "LAST_PRICE",
    "K018": "LAST_PRICE",
    "K019": "LAST_PRICE",
    "K020": "LAST_PRICE",
    "K021": "LAST_PRICE",
    "K022": "LAST_PRICE",
    "K023": "LAST_PRICE",
    "K024": "LAST_PRICE",
    "K025": "LAST_PRICE",
    "K026": "LAST_PRICE",
    "K027": "LAST_PRICE",
    "K028": "LAST_PRICE",
    "K029": "LAST_PRICE",
    "K030": "LAST_PRICE",
    "K031": "LAST_PRICE",
    "K032": "LAST_PRICE",
    "K033": "LAST_PRICE",
    "K034": "LAST_PRICE",
    "K035": "LAST_PRICE",
    "K036": "LAST_PRICE",
    "K037": "LAST_PRICE",
    "K038": "LAST_PRICE",
    "K039": "LAST_PRICE",
    "K040": "LAST_PRICE",
    "K041": "LAST_PRICE",
    "K042": "LAST_PRICE",
    "K043": "LAST_PRICE",
    "K044": "LAST_PRICE",
    "K045": "LAST_PRICE",
    "K046": "LAST_PRICE",
    "K047": "LAST_PRICE",
    "K048": "LAST_PRICE",
    "K049": "LAST_PRICE",
    "K050": "LAST_PRICE",
    "K051": "2*K033",
    "K052": "2*K014",
    "K053": "0.25*K027 + 0.5*K001 + 2*K051 + 0.25*K028",
    "K054": "K049 + 2*K030",
    "K055": "2*K012 + K024 + 0.25*K045 + 0.25*K051",
    "K056": "2*K052 + 0.25*K027 + 2*K036 + 1.5*K032",
    "K057": "0.5*K028 + 0.5*K041 + 0.25*K051",
    "K058": "2*K050 + 1.5*K048 + 2*K024 + 0.25*K002 + 1.5*K054",
    "K059": "2*K021",
    "K060": "K033 + 1.5*K049",
    "K061": "0.5*K007",
    "K062": "2*K011 + 0.25*K048 + K056 + 1.5*K034 + 1.5*K029",
    "K063": "2*K031 + 1.5*K037 + 1.5*K045",
    "K064": "K037 + K005 + 0.5*K054 + 0.25*K043",
    "K065": "2*K063",
    "K066": "1.5*K049 + 0.5*K040 + 2*K020 + 1.5*K035 + K032",
    "K067": "0.25*K057 + 2*K014 + 0.25*K027 + 2*K011 + 2*K018",
    "K068": "0.5*K017 + 2*K028 + K061",
    "K069": "0.25*K057 + 1.5*K037",
    "K070": "K031 + 0.5*K032 + 0.5*K043 + 1.5*K020 + 1.5*K069",
    "K071": "1.5*K018 + K027 + 0.25*K047 + 1.5*K049 + 0.25*K002",
    "K072": "0.25*K006 + 0.5*K025 + 2*K039 + K062 + 1.5*K005",
    "K073": "1.5*K012",
    "K074": "1.5*K028 + 1.5*K039",
    "K075": "3*K049",
    "K076": "2*K030 + 1.5*K023 + K016 + 0.25*K050 + 0.25*K008",
    "K077": "1.5*K023",
    "K078": "0.5*K028 + 0.5*K017 + 0.25*K001 + K016",
    "K079": "0.5*K035 + 0.5*K033 + 0.25*K031 + 2*K029",
    "K080": "2*K003 + 0.25*K034 + 0.25*K020 + 2*K014 + 0.25*K012",
    "K081": "2*K052 + 1.5*K044 + 0.25*K012 + 0.25*K026 + 1.5*K040",
    "K082": "K043 + 0.25*K024",
    "K083": "0.5*K081 + 0.5*K073",
    "K084": "0.25*K027 + 0.5*K011",
    "K085": "2*K040 + 0.5*K027 + 0.25*K051 + 0.5*K066 + 2*K033",
    "K086": "0.25*K047 + 0.5*K013 + K050 + K042 + 2*K038",
    "K087": "1.5*K038 + 0.5*K023 + 0.5*K076 + 0.5*K007 + K020",
    "K088": "2*K010 + 0.25*K031 + 0.25*K019",
    "K089": "0.25*K042 + 0.25*K051",
    "K090": "1.5*K026",
    "K091": "0.25*K088 + 0.5*K083",
    "K092": "0.5*K013",
    "K093": "K041 + 2*K057",
    "K094": "1.5*K078 + 2*K039 + 1.5*K062 + 0.5*K028",
    "K095": "0.5*K033 + 0.25*K006 + K007 + K005",
    "K096": "2*K047 + 0.5*K005 + 2*K024 + 2*K037 + K043",
    "K097": "0.25*K008 + 2*K036 + 0.5*K012 + 0.25*K024",
    "K098": "K021 + 0.25*K031 + K020",
    "K099": "0.25*K043 + K007 + K050 + 0.5*K026 + 0.5*K039",
    "K100": "3*K018",
    "K101": "0.5*K029 + K027 + K019",
    "K102": "1.5*K041 + 0.5*K087 + 2*K048 + 0.5*K012 + 2*K039",
    "K103": "2*K050 + K010 + 2*K001 + K078 + 2*K026",
    "K104": "2*K096 + 1.5*K012 + 0.25*K054 + 0.5*K018",
    "K105": "2*K069",
    "K106": "1.5*K044",
    "K107": "0.25*K013 + 2*K005",
    "K108": "0.25*K019 + 0.25*K061",
    "K109": "1.5*K002 + 1.5*K026 + 2*K090 + 2*K012 + 0.25*K062",
    "K110": "0.5*K032 + 0.5*K050 + 1.5*K048",
    "K111": "1.5*K004",
    "K112": "K083 + 2*K021 + 1.5*K024",
    "K113": "0.25*K015 + 2*K006 + 0.25*K037 + 0.5*K104 + K036",
    "K114": "0.5*K038 + 2*K002 + 0.5*K027",
    "K115": "0.25*K012 + 2*K017 + 0.25*K032",
    "K116": "0.25*K051 + 0.25*K025",
    "K117": "0.5*K015 + K025 + K006",
    "K118": "3*K022",
    "K119": "0.25*K103 + K037",
    "K120": "0.5*K018 + 0.25*K113 + 0.5*K010 + 1.5*K012 + K088",
    "K121": "0.25*K032 + 1.5*K039 + 2*K001",
    "K122": "1.5*K008",
    "K123": "0.25*K023 + 1.5*K019 + 2*K022",
    "K124": "1.5*K041 + 2*K053 + 0.5*K033 + K018",
    "K125": "3*K003",
    "K126": "0.5*K110 + 2*K047",
    "K127": "3*K045",
    "K128": "1.5*K011 + 2*K049 + 0.25*K045 + 1.5*K047",
    "K129": "1.5*K001 + 0.25*K006 + 0.25*K017 + 0.5*K038",
    "K130": "1.5*K023 + 2*K019",
    "K131": "K037 + 1.5*K032 + 2*K017",
    "K132": "K011 + 2*K015",
    "K133": "K047 + 1.5*K016",
    "K134": "1.5*K032 + 0.25*K020 + 2*K074 + 0.25*K042 + 0.5*K004",
    "K135": "1.5*K025 + 0.25*K005 + 0.5*K094",
    "K136": "0.5*K094",
    "K137": "0.25*K052 + K046",
    "K138": "1.5*K025 + K015 + 0.5*K102 + 0.5*K129",
    "K139": "1.5*K048 + 1.5*K019 + 1.5*K002 + 1.5*K055 + K122",
    "K140": "2*K119 + 2*K030 + 1.5*K011 + 0.25*K103 + K080",
    "K141": "1.5*K010 + 1.5*K111 + 0.5*K108 + 1.5*K033",
    "K142": "1.5*K007 + K046 + 0.25*K047 + 0.5*K013",
    "K143": "2*K034",
    "K144": "1.5*K050 + 1.5*K027 + 0.5*K002 + K010 + 1.5*K036",
    "K145": "3*K039",
    "K146": "K079 + 2*K046 + 1.5*K033 + K065",
    "K147": "3*K030",
    "K148": "1.5*K005",
    "K149": "3*K011",
    "K150": "0.5*K040 + 1.5*K005",
    "K151": "2*K007 + K002",
    "K152": "0.5*K033 + K124 + 2*K015",
    "K153": "K019 + 2*K004 + 0.25*K039 + 0.25*K021",
    "K154": "0.25*K014 + 0.25*K024",
    "K155": "0.5*K035 + 0.5*K118 + 0.25*K029 + 1.5*K039 + 0.25*K016",
    "K156": "3*K093",
    "K157": "2*K047",
    "K158": "0.5*K147",
    "K159": "1.5*K021 + 0.5*K005 + 0.5*K023 + 0.5*K111",
    "K160": "2*K009 + 2*K029 + K043 + 2*K027",
    "K161": "2*K004 + K027 + 0.5*K011 + 0.5*K035",
    "K162": "0.25*K017 + 1.5*K042 + 0.5*K013 + 0.25*K005 + 0.5*K009",
    "K163": "1.5*K061 + 1.5*K021",
    "K164": "K101 + 0.25*K027 + 0.25*K002 + K018 + 0.5*K025",
    "K165": "1.5*K013 + 0.5*K019",
    "K166": "0.5*K064 + K018",
    "K167": "0.5*K012 + 0.5*K037 + 2*K003 + K038 + 1.5*K009",
    "K168": "2*K120 + 0.5*K024 + 0.5*K109",
    "K169": "3*K050",
    "K170": "0.25*K026 + 1.5*K030 + K027 + K041",
    "K171": "K025 + K030 + 0.25*K047",
    "K172": "2*K037",
    "K173": "2*K156 + 0.5*K020 + 1.5*K041 + 0.25*K142 + 0.25*K002",
    "K174": "K035 + 0.5*K032 + 1.5*K001 + 2*K118 + 2*K027",
    "K175": "2*K017 + 2*K022 + 0.25*K163",
    "K176": "3*K049",
    "K177": "0.25*K030 + 0.25*K003 + 1.5*K046 + 0.25*K047",
    "K178": "1.5*K048",
    "K179": "0.25*K022 + 0.5*K044 + 0.25*K001",
    "K180": "3*K031",
    "K181": "0.5*K017 + K030",
    "K182": "1.5*K023 + 2*K037",
    "K183": "1.5*K001 + 0.5*K032 + 0.5*K049",
    "K184": "1.5*K129 + 0.5*K026 + 0.25*K003 + 0.25*K045",
    "K185": "2*K045",
    "K186": "1.5*K007 + K014",
    "K187": "1.5*K024",
    "K188": "K156 + 1.5*K039 + 1.5*K051 + 0.5*K023",
    "K189": "2*K021 + 1.5*K151",
    "K190": "2*K048 + 0.5*K070 + 0.25*K156 + 0.5*K012",
    "K191": "1.5*K077 + 0.5*K020 + 0.25*K102",
    "K192": "K085 + 2*K043",
    "K193": "2*K110 + 2*K040 + 0.25*K035 + 0.5*K001",
    "K194": "3*K044",
    "K195": "0.25*K016 + 1.5*K018",
    "K196": "0.25*K015 + 0.5*K066 + 2*K043 + 0.25*K042 + 1.5*K003",
    "K197": "2*K005 + 0.5*K015 + 0.25*K021 + 1.5*K017",
    "K198": "2*K076 + 0.25*K012 + 0.25*K015 + 0.25*K037 + 0.5*K048",
    "K199": "0.25*K036 + 0.25*K045",
    "K200": "0.5*K072",
    "K201": "0.5*K046",
    "K202": "1.5*K049 + 0.25*K004 + 0.25*K035 + 0.5*K136",
    "K203": "2*K050 + 2*K011 + 0.5*K035 + 0.25*K051",
    "K204": "2*K009 + 0.25*K102 + 1.5*K020 + 0.25*K043 + 1.5*K039",
    "K205": "0.25*K005 + 2*K007 + 0.5*K118 + 2*K013 + 0.25*K046",
    "K206": "2*K049 + K202 + 2*K015",
    "K207": "0.25*K028 + K045 + K174 + 0.25*K027 + 0.5*K020",
    "K208": "2*K161",
    "K209": "1.5*K019 + 1.5*K006 + 1.5*K190",
    "K210": "0.5*K003",
    "K211": "K145 + K037 + 0.25*K022",
    "K212": "K017 + K019 + K038 + 0.25*K010",
    "K213": "1.5*K047 + 0.25*K028 + 0.5*K022 + 1.5*K039",
    "K214": "0.5*K020 + 0.25*K013 + 0.5*K129 + 2*K014 + K048",
    "K215": "1.5*K032",
    "K216": "1.5*K012 + 1.5*K003",
    "K217": "1.5*K063",
    "K218": "K007 + 2*K009",
    "K219": "K044 + K101",
    "K220": "0.25*K049 + 2*K047",
    "K221": "0.5*K052",
    "K222": "K040 + 0.5*K036 + 0.25*K016 + 1.5*K007",
    "K223": "3*K046",
    "K224": "2*K221 + K022 + K025 + 0.5*K039 + K013",
    "K225": "2*K017 + 0.25*K042 + K033 + 0.25*K024",
    "K226": "0.5*K021 + 0.25*K026",
    "K227": "2*K011 + 0.5*K035",
    "K228": "2*K021 + 2*K175",
    "K229": "K033 + 0.5*K018 + 0.5*K030 + 0.25*K046 + 2*K138",
    "K230": "2*K038 + 0.5*K071",
    "K231": "K014 + 0.5*K044 + 1.5*K028 + 1.5*K055",
    "K232": "0.5*K005 + 0.5*K019 + 2*K227 + 2*K012 + 1.5*K027",
    "K233": "0.5*K012 + 0.25*K037 + 1.5*K017 + 0.5*K095 + K129",
    "K234": "K015 + 0.5*K030",
    "K235": "1.5*K007 + 0.5*K200 + 0.25*K049 + K162 + 1.5*K024",
    "K236": "2*K014 + 0.25*K008 + 0.25*K047",
    "K237": "1.5*K114 + 2*K035 + K045",
    "K238": "2*K007",
    "K239": "0.5*K026 + 2*K031 + 0.25*K008 + 2*K045 + 2*K037",
    "K240": "2*K175 + 1.5*K084 + 2*K094",
    "K241": "0.5*K001 + K008 + 0.5*K016 + 2*K044",
    "K242": "0.25*K034 + K119 + 2*K038",
    "K243": "2*K206 + 1.5*K044",
    "K244": "0.5*K038 + 1.5*K039",
    "K245": "1.5*K041",
    "K246": "0.5*K029 + 1.5*K045 + 1.5*K007 + 2*K005 + K071",
    "K247": "1.5*K040 + 2*K003",
    "K248": "K036 + 2*K009 + 0.25*K084",
    "K249": "0.5*K034 + 1.5*K030 + 2*K040 + 2*K133",
    "K250": "2*K048",
    "K251": "3*K029",
    "K252": "1.5*K036 + 1.5*K024 + 0.5*K039",
    "K253": "1.5*K136",
    "K254": "3*K038",
    "K255": "1.5*K049",
    "K256": "0.5*K033",
    "K257": "1.5*K039 + 0.25*K011 + 0.25*K012",
    "K258": "0.5*K008 + K032 + 1.5*K042",
    "K259": "2*K006 + 0.25*K005 + 0.25*K099 + K105 + 0.25*K023",
    "K260": "0.25*K109 + 1.5*K039",
    "K261": "0.25*K023 + 0.25*K005 + 0.5*K013 + 0.25*K046 + 2*K079",
    "K262": "1.5*K050 + 1.5*K016 + K030 + K004 + 0.5*K005",
    "K263": "0.5*K047",
    "K264": "3*K017",
    "K265": "0.5*K001",
    "K266": "0.5*K072 + 0.5*K151 + K219",
    "K267": "0.25*K030 + 0.5*K013 + 0.5*K229 + 1.5*K035 + 1.5*K191",
    "K268": "K046 + K266 + 0.5*K228",
    "K269": "0.5*K175",
    "K270": "1.5*K020 + 1.5*K032",
    "K271": "K076 + K013 + 1.5*K040 + K021 + K042",
    "K272": "0.25*K025 + 0.25*K005 + 0.25*K019 + K004",
    "K273": "1.5*K006",
    "K274": "1.5*K036 + 0.5*K032",
    "K275": "0.5*K049 + 0.5*K023 + 0.5*K027 + K042",
    "K276": "2*K006",
    "K277": "2*K024 + 0.25*K041 + 1.5*K003 + 2*K005",
    "K278": "2*K010",
    "K279": "0.25*K033 + 0.25*K032 + 0.25*K010 + 0.25*K023",
    "K280": "2*K028 + 2*K014",
    "K281": "2*K022",
    "K282": "K006 + 1.5*K108 + 2*K014",
    "K283": "2*K022 + 2*K146 + 2*K040",
    "K284": "K034 + 1.5*K173 + 0.5*K030 + 1.5*K027",
    "K285": "K039 + 0.5*K281 + 1.5*K007 + 2*K085",
    "K286": "2*K015 + 2*K034",
    "K287": "0.5*K049 + 2*K048 + 0.25*K038",
    "K288": "0.25*K001 + 0.25*K002 + 2*K022 + 0.25*K047",
    "K289": "0.5*K035 + 0.5*K036 + 1.5*K014",
    "K290": "2*K017 + 0.5*K207 + 1.5*K009",
    "K291": "0.5*K033 + 0.5*K022 + K006",
    "K292": "2*K034",
    "K293": "0.5*K012 + 2*K015 + 2*K044 + 0.25*K009",
    "K294": "3*K027",
    "K295": "K007 + 0.25*K032 + 0.5*K020",
    "K296": "1.5*K289 + 0.5*K037 + 2*K019 + 0.25*K030",
    "K297": "2*K151",
    "K298": "0.25*K015 + 0.5*K268 + 1.5*K033 + 1.5*K002 + 0.5*K001",
    "K299": "K012 + 2*K017 + 0.5*K039",
    "K300": "2*K043",
}
# RULES-END

# Fallback copy of the risk groups (used only if rfq.sdk.risk_groups is unavailable): (weights, session limit, interval limit, max_risk)
GROUPS_FALLBACK = [
    ({'K103': 2.25, 'K184': 2.25, 'K121': 2.0}, 50, 100, 150),
    ({'K237': 3.0, 'K114': 2.0, 'K297': 2.0}, 50, 100, 150),
    ({'K125': 3.0, 'K080': 2.0, 'K140': 2.0}, 50, 100, 150),
    ({'K208': 4.0, 'K141': 2.25, 'K153': 2.0}, 50, 100, 150),
    ({'K107': 2.0, 'K197': 2.0, 'K246': 2.0}, 50, 100, 150),
    ({'K113': 2.0, 'K259': 2.0, 'K276': 2.0}, 50, 100, 150),
    ({'K297': 4.0, 'K189': 3.0, 'K151': 2.0}, 50, 100, 150),
    ({'K122': 1.5, 'K139': 1.5, 'K241': 1.0}, 50, 100, 150),
    ({'K160': 2.0, 'K204': 2.0, 'K218': 2.0}, 50, 100, 150),
    ({'K168': 5.0, 'K120': 2.5, 'K088': 2.0}, 50, 100, 150),
    ({'K240': 6.75, 'K232': 4.0, 'K094': 3.0}, 50, 100, 150),
    ({'K168': 4.38, 'K139': 3.0, 'K231': 3.0}, 50, 100, 150),
    ({'K205': 2.0, 'K165': 1.5, 'K224': 1.0}, 50, 100, 150),
    ({'K240': 12.0, 'K094': 6.0, 'K253': 4.5}, 50, 100, 150),
    ({'K243': 4.0, 'K132': 2.0, 'K152': 2.0}, 50, 100, 150),
    ({'K240': 3.0, 'K249': 3.0, 'K198': 2.0}, 50, 100, 150),
    ({'K240': 5.5, 'K228': 4.0, 'K264': 3.0}, 50, 100, 150),
    ({'K100': 3.0, 'K067': 2.0, 'K071': 1.5}, 50, 100, 150),
    ({'K130': 2.0, 'K296': 2.0, 'K123': 1.5}, 50, 100, 150),
    ({'K066': 2.0, 'K285': 2.0, 'K204': 1.62}, 50, 100, 150),
    ({'K228': 2.75, 'K059': 2.0, 'K112': 2.0}, 50, 100, 150),
    ({'K174': 6.0, 'K207': 6.0, 'K228': 4.0}, 50, 100, 150),
    ({'K267': 3.92, 'K198': 3.0, 'K191': 2.41}, 50, 100, 150),
    ({'K104': 4.0, 'K058': 2.0, 'K096': 2.0}, 50, 100, 150),
    ({'K229': 3.0, 'K135': 1.5, 'K138': 1.5}, 50, 100, 150),
    ({'K109': 4.5, 'K168': 2.25, 'K103': 2.0}, 50, 100, 150),
    ({'K294': 3.0, 'K207': 2.25, 'K160': 2.0}, 50, 100, 150),
    ({'K284': 9.0, 'K173': 6.0, 'K134': 3.0}, 50, 100, 150),
    ({'K240': 4.5, 'K261': 4.0, 'K283': 4.0}, 50, 100, 150),
    ({'K198': 4.0, 'K058': 3.0, 'K147': 3.0}, 50, 100, 150),
    ({'K283': 8.5, 'K146': 4.25, 'K065': 4.0}, 50, 100, 150),
    ({'K240': 4.5, 'K094': 2.25, 'K253': 1.69}, 50, 100, 150),
    ({'K152': 9.0, 'K284': 9.0, 'K124': 8.5}, 50, 100, 150),
    ({'K240': 4.5, 'K094': 2.25, 'K143': 2.0}, 50, 100, 150),
    ({'K237': 2.0, 'K066': 1.5, 'K267': 1.5}, 50, 100, 150),
    ({'K240': 6.0, 'K094': 3.0, 'K253': 2.25}, 50, 100, 150),
    ({'K283': 6.0, 'K104': 4.0, 'K065': 3.0}, 50, 100, 150),
    ({'K254': 3.0, 'K086': 2.0, 'K230': 2.0}, 50, 100, 150),
    ({'K240': 4.0, 'K134': 3.0, 'K145': 3.0}, 50, 100, 150),
    ({'K285': 4.5, 'K085': 2.25, 'K192': 2.25}, 50, 100, 150),
    ({'K284': 20.25, 'K173': 13.5, 'K156': 6.0}, 50, 100, 150),
    ({'K162': 1.5, 'K235': 1.5, 'K258': 1.5}, 50, 100, 150),
    ({'K104': 2.0, 'K192': 2.0, 'K196': 2.0}, 50, 100, 150),
    ({'K194': 3.0, 'K241': 2.0, 'K293': 2.0}, 50, 100, 150),
    ({'K283': 6.0, 'K065': 3.0, 'K127': 3.0}, 50, 100, 150),
    ({'K283': 4.0, 'K223': 3.0, 'K146': 2.0}, 50, 100, 150),
    ({'K104': 4.0, 'K096': 2.0, 'K113': 2.0}, 50, 100, 150),
    ({'K193': 3.0, 'K209': 3.0, 'K102': 2.0}, 50, 100, 150),
    ({'K243': 7.0, 'K206': 3.5, 'K075': 3.0}, 50, 100, 150),
    ({'K169': 3.0, 'K058': 2.0, 'K103': 2.0}, 50, 100, 150),
]

INFORMED = ("VE4H", "XC0Y", "YW1W")
WRONG_WAY = ("GW3U", "VS9Y", "GN9K")
GROUP_OF = {c: 0 for c in INFORMED}
GROUP_OF.update({c: 1 for c in WRONG_WAY})  # everything else: 2 (noise)

_TERM = re.compile(r"([+-]?)\s*(?:(\d+\.?\d*)\*)?([A-Z]\d{3})")


def _parse(text):
    s = text.strip().replace(" ", "")
    if s == "LAST_PRICE":
        return None
    out = {}
    for sign, coef, pid in _TERM.findall(s):
        out[pid] = out.get(pid, 0.0) + (-1.0 if sign == "-" else 1.0) * float(coef or 1.0)
    return out


def _resolve(rules):
    memo = {}

    def go(p):
        if p in memo:
            return memo[p]
        r = rules[p]
        if r is None:
            memo[p] = {p: 1.0}
            return memo[p]
        res = {}
        for q, a in r.items():
            for b, v in go(q).items():
                res[b] = res.get(b, 0.0) + a * v
        memo[p] = res
        return res

    for p in rules:
        go(p)
    return memo


def _build_arb_groups():
    """Phase 3 Tier 1 (R7_PHASE3_NOTES.md): exact-ratio relationships between settlement-tradable products,
    derived once from RULES at import time using exact Fraction arithmetic (not the float _resolve above,
    since exactness is the whole point -- a 1e-9 float residue must never be mistaken for a real mispricing).
    Returns a list of {"members": [(product_id, Fraction coef), ...], "is_dup": bool}: every group of >=2
    products whose settlement values are exact scalar multiples of one another (same independent-combination
    direction). "is_dup" marks a group containing a literal 1:1 pair (Strategy A, exact duplicates); every
    group (dup or not) is also a Strategy B ratio-arb candidate. Covers both the 38 single-leg families
    (one independent) and the additionally-discovered multi-independent groups (2+ independents shared
    exactly, e.g. K063/K065/K217) -- the single-leg case is not structurally different, just sparser."""
    def parse_frac(text):
        s = text.strip().replace(" ", "")
        if s == "LAST_PRICE":
            return None
        out = {}
        for sign, coef, pid in _TERM.findall(s):
            c = Fraction(coef) if coef else Fraction(1)
            out[pid] = out.get(pid, Fraction(0)) + (-c if sign == "-" else c)
        return out

    rules_f = {p: parse_frac(RULES[p]) for p in RULES}
    memo = {}

    def go(p):
        if p in memo:
            return memo[p]
        r = rules_f[p]
        if r is None:
            memo[p] = {p: Fraction(1)}
            return memo[p]
        res = {}
        for q, a in r.items():
            for b, v in go(q).items():
                res[b] = res.get(b, Fraction(0)) + a * v
        memo[p] = {k: v for k, v in res.items() if v != 0}
        return memo[p]

    resolved = {p: go(p) for p in RULES}

    def signature(v):
        items = sorted(v.items())
        first = items[0][1]
        return tuple((k, c / first) for k, c in items)

    sig_groups = {}
    for p, v in resolved.items():
        if v:
            sig_groups.setdefault(signature(v), []).append(p)

    groups = []
    for sig, members in sig_groups.items():
        if len(members) < 2:
            continue
        # Each member's own scale relative to the group's canonical direction: resolved[m] == scale_m * sig
        # (sig is normalized so its own first coefficient is 1; recover scale_m from that shared key). Two
        # members with equal scale_m resolve to the exact same vector -- a literal duplicate (Strategy A).
        k0 = sig[0][0]
        pairs = [(m, resolved[m][k0]) for m in members]
        dup_members = [(m, c) for m, c in pairs if sum(1 for _, c2 in pairs if c2 == c) >= 2]
        groups.append({"members": pairs, "is_dup": bool(dup_members), "dup_members": dup_members})
    return groups


ARB_GROUPS = _build_arb_groups()


# ====================================================================== APEX
TPI_DEFAULT = 10          # ticks per interval
WIN_TICKS = 40            # signal window: 4 intervals (R7 customers fit best at 4, R6 at 5)
_SQ2PI = math.sqrt(2.0 * math.pi)
NOISE_IDS = ("UA9J", "FO6W", "OY0D", "TC6O", "UK4Z", "LG9T")


def _erf(x):
    x = np.asarray(x, float)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def _Phi(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, float) / math.sqrt(2.0)))


def _pava_dec(y, w):
    """Weighted isotonic fit, non-increasing."""
    v, wt, ln = [], [], []
    for yi, wi in zip(y, w):
        v.append(float(yi)); wt.append(float(wi)); ln.append(1)
        while len(v) > 1 and v[-2] < v[-1]:
            w2 = wt[-2] + wt[-1]
            v[-2] = (v[-2] * wt[-2] + v[-1] * wt[-1]) / max(w2, 1e-12)
            wt[-2] = w2; ln[-2] += ln[-1]
            v.pop(); wt.pop(); ln.pop()
    out = np.empty(len(y))
    i = 0
    for val, l in zip(v, ln):
        out[i:i + l] = val
        i += l
    return out


class Dealer:
    def __init__(
        self,
        soft_frac=0.95, cap_mult=1.9, tau=10, stop_breaches=8,
        prior_x_inf=0.548, prior_x_wrong=0.446, prior_n=300.0, shrink=0.9,
        vol_bonus_bps=3.0, min_margin_bps=0.0, inv_bps=1.5,
        bin_lo=-30.0, bin_hi=70.0, bin_step=2.0, forget=0.9995, prior_w=3.0,
        use_events=True, event_infl=1.0,
        ovl_on=True, ovl_exit=0.5, ovl_buffer=3.0, ovl_nmax=20, ovl_cap_frac=0.8,
        ovl_cool_ticks=10, ovl_stop_iv=8, ovl_shrink=1.2, ovl_max_trades=60,
        ovl_fade=0.0, fade_cap=30.0, fade_quiet=3,
        inv_lin=False, quote_budget_s=0.55, ovl_budget_s=0.25,
        ovl_limit_bps=2.0, pen_hi=5.0, pen_cap_frac=0.6, vb_neg=None, vb_pos=None, vb_pos_pnl=2000.0, ev_widen_bps=0.0,
        fast_ovl=False, fast_tol_bps=3.0, ev_cap_frac=0.5, ev_expo=0.25, ev_flatten=False,
        fair_guard=1.0, adaptive_sig_f=True, vb_informed_mult=1.0, regime_adapt=False, vb_safe_mult=7.0,
        vb_safe_floor_pnl=0.0, vb_safe_ramp_pnl=15000.0,
        vb_informed_ramp=True, vb_informed_lo=0.0, vb_informed_floor_pnl=0.0, vb_informed_ramp_pnl=10000.0,
        kalman_adapt=False, kalman_lam_var=0.90, kalman_lam_base=0.999, kalman_lo=0.5, kalman_hi=2.5,
        hitratio_adapt=False, hr_target=0.5, hr_gamma=1.5, hr_lr=0.3, hr_lo=0.3, hr_hi=3.0,
        expert_mix=False, expert_configs=((0.0, 1.0), (0.5, 7.0), (1.0, 14.0)), expert_eta=0.5,
        expert_reward_scale=2000.0, expert_seed=12345,
        pcurve_mle_stab=False, mle_stab_k=2.0, mle_stab_n0=30.0,
        vb_size_mult=(1.0, 1.0, 1.0),
        stale_resubmit=False, stale_resubmit_max=3,
        arb_dup=False, arb_ratio=False, arb_min_edge_bps=5.0, arb_base_qty=5.0, arb_cool_iv=3,
        arb_max_per_iv=3,
        lim_edge=True, lim_keep_bps=4.0, lim_max_bps=25.0, mu_floor_bps=-6.0,
        gap_on=False, gap_block_bps=30.0, gap_min_bps=8.0, gap_credit=1.0, gap_credit_cap=25.0,
        msg_cap=240, inv_decay=False, inv_clip=2, inv_every=20, inv_cost_bps=4.0, inv_max=8,
        kap_on=True, kap_prior=10.0, kap_z=1.0, kap_min=0.3, kap_max=1.3, ovl_min=1,
        pw_floor=0.0, pw_slack=2.0, red_mult=0.5, tanh_sat=False,
        iq_on=False, iq_cash=1.0, iq_cap=40.0, iq_mult=1.0, iq_ramp=15000.0, iq_inf=False,
        **kwargs
    ):
        self.soft_frac, self.cap_mult, self.tau = float(soft_frac), float(cap_mult), int(tau)
        self.stop_breaches = int(stop_breaches)
        self.prior_x_inf, self.prior_x_wrong = float(prior_x_inf), float(prior_x_wrong)
        self.prior_n, self.shrink = float(prior_n), float(shrink)
        self.vb, self.min_margin, self.inv_bps = float(vol_bonus_bps), float(min_margin_bps), float(inv_bps)
        self.mu = np.arange(float(bin_lo), float(bin_hi) + 1e-9, float(bin_step))
        self.nb = len(self.mu)
        self.forget, self.prior_w = float(forget), float(prior_w)
        self.use_events, self.event_infl = bool(use_events), float(event_infl)
        self.ovl_on, self.ovl_exit, self.ovl_buffer = bool(ovl_on), float(ovl_exit), float(ovl_buffer)
        self.ovl_nmax, self.ovl_cap_frac = float(ovl_nmax), float(ovl_cap_frac)
        self.ovl_cool, self.ovl_stop_iv = int(ovl_cool_ticks), int(ovl_stop_iv)
        self.ovl_shrink, self.ovl_max_trades = float(ovl_shrink), int(ovl_max_trades)
        self.ovl_fade, self.fade_cap, self.fade_quiet = float(ovl_fade), float(fade_cap), int(fade_quiet)
        self.inv_lin = bool(inv_lin)           # GLFT-style linear inventory skew instead of quadratic
        self.pen_hi, self.pen_cap_frac = float(pen_hi), float(pen_cap_frac)    # penalty-aware capacity
        self.ovl_limit_bps = None if ovl_limit_bps is None else float(ovl_limit_bps)  # never pay a rival's push
        self.vb_neg = None if vb_neg is None else float(vb_neg)            # PnL-gated volume bonus
        self.vb_pos = None if vb_pos is None else float(vb_pos)
        self.vb_pos_pnl = float(vb_pos_pnl)
        self.vb_informed_mult = float(vb_informed_mult)  # suppress volume bonus on informed-role flow (adverse selection)
        self.vb_safe_mult = float(vb_safe_mult)          # boost volume bonus on wrong-way/noise flow (bandit cold-start fix, see module docstring)
        self.vb_safe_floor_pnl = float(vb_safe_floor_pnl)   # below this session PnL, the boost is fully off (mult==1.0)
        self.vb_safe_ramp_pnl = float(vb_safe_ramp_pnl)     # at/above this session PnL, the boost is fully on (mult==vb_safe_mult)
        self.vb_informed_ramp = bool(vb_informed_ramp)      # ramp vb_informed_mult itself by session PnL instead of a flat value
        self.vb_informed_lo = float(vb_informed_lo)         # informed-role multiplier below vb_informed_floor_pnl
        self.vb_informed_floor_pnl = float(vb_informed_floor_pnl)
        self.vb_informed_ramp_pnl = float(vb_informed_ramp_pnl)
        self.ev_widen_bps = float(ev_widen_bps)                             # event pre-widening
        self.quote_budget_s, self.ovl_budget_s = float(quote_budget_s), float(ovl_budget_s)  # hard time budgets (1 s kill)
        self.fast_ovl, self.fast_tol_bps = bool(fast_ovl), float(fast_tol_bps)
        self.ev_cap_frac, self.ev_expo = float(ev_cap_frac), float(ev_expo)   # risk: shrink capacity inside event windows
        self.ev_flatten = bool(ev_flatten)     # risk: trim existing inventory to the event-shrunk cap too (not just new quotes).
                                                # off by default: tested on gen02 (+5.0k avg, 1/2 sessions, se > mean -> not significant)
        self.fair_guard = float(fair_guard)    # FairEstimator's give-up threshold (fraction of screens disagreeing);
                                                # 1.0 = never give up on the robust impact correction, even under heavy rival impact
        self.adaptive_sig_f = bool(adaptive_sig_f)  # self-calibrate the IRLS noise scale (MADN) instead of a fixed
                                                     # sig_f for every regime -- see module docstring for rationale
        self.regime_adapt = bool(regime_adapt)      # off by default: pending ablation, see jsv07 module docstring
        self.kalman_adapt = bool(kalman_adapt)              # JSv11 item 1: see module docstring + FairEstimator
        self.kalman_lam_var, self.kalman_lam_base = float(kalman_lam_var), float(kalman_lam_base)
        self.kalman_lo, self.kalman_hi = float(kalman_lo), float(kalman_hi)
        self.hitratio_adapt = bool(hitratio_adapt)          # JSv11 item 2: see module docstring
        self.hr_target, self.hr_gamma, self.hr_lr = float(hr_target), float(hr_gamma), float(hr_lr)
        self.hr_lo, self.hr_hi = float(hr_lo), float(hr_hi)
        self.hr_xi = 1.0
        self._hr_last_iid = None
        self._hr_prev_won, self._hr_prev_quoted = 0, 0
        self.expert_mix = bool(expert_mix)                   # JSv11 item 3: see module docstring (partial-info Hedge)
        self.expert_configs = [tuple(c) for c in expert_configs]
        self.expert_n = len(self.expert_configs)
        self.expert_eta, self.expert_reward_scale = float(expert_eta), float(expert_reward_scale)
        self.expert_weights = np.ones(self.expert_n) / max(1, self.expert_n)
        self.expert_active = 0
        self.expert_rng = np.random.RandomState(int(expert_seed))
        self._expert_last_iid = None
        self._expert_last_pnl = None
        self.pcurve_mle_stab = bool(pcurve_mle_stab)         # JSv11 item 4: see module docstring
        self.mle_stab_k, self.mle_stab_n0 = float(mle_stab_k), float(mle_stab_n0)
        self.vb_size_mult = np.asarray(vb_size_mult, float)  # JSv11 item 5: keyed on size band lb = (bucket%9)//3
        self.stale_resubmit = bool(stale_resubmit)     # JSv12 item 6: see module docstring (on_ack STALE_PRICE retry)
        self.stale_resubmit_max = int(stale_resubmit_max)   # cap consecutive resubmits of one trade batch
        self._pending_trades = None       # last unconfirmed trades batch (raw tuples); tracked only if stale_resubmit
        self._pending_resubmits = 0
        self.arb_dup = bool(arb_dup)              # JSv13 Strategy A: exact-duplicate pairs (R7_PHASE3_NOTES.md)
        self.arb_ratio = bool(arb_ratio)           # JSv13 Strategy B: all exact-ratio groups (incl. Strategy A's)
        self.arb_min_edge_bps = float(arb_min_edge_bps)   # required screen-price gap before trading (net-of-cost buffer)
        self.arb_base_qty = float(arb_base_qty)    # per-trade size target, capped further by remaining capacity
        # Budgets are in INTERVALS (clock time), never in hedge() calls: every exchange trade -- ours included --
        # mints a new impact price_version and re-triggers hedge(), so a per-call cooldown counts our own impact.
        self.arb_cool_iv = int(arb_cool_iv)        # per-group cooldown, in intervals
        self.arb_max_per_iv = int(arb_max_per_iv)  # total arb pairs per interval across all groups
        self._arb_cool = {}                        # group index -> interval id of its last arb trade
        self._arb_iv, self._arb_iv_n = None, 0     # interval id being counted, pairs traded in it
        self.ev_masks = []
        self.ovl_fast_pv = None                # price version whose overlay already ran from on_market
        if not self.fast_ovl:
            # no on_market callback at all: the runner calls every defined callback, and each call delays this
            # dealer's reaction (first come, first served on the exchange)
            self.on_market = None
        self.last_ovl_iv = {}                  # product -> interval of our last overlay trade (fade skips our own impact)
        self.msg_cap, self._mw0, self._mwn = int(msg_cap), -1e18, 0
        self.lim_edge, self.lim_keep, self.lim_max = bool(lim_edge), float(lim_keep_bps), float(lim_max_bps)
        self.mu_floor = None if mu_floor_bps is None else float(mu_floor_bps)
        self.gap_on, self.gap_block, self.gap_min = bool(gap_on), float(gap_block_bps), float(gap_min_bps)
        self.gap_credit, self.gap_credit_cap = float(gap_credit), float(gap_credit_cap)
        self.inv_decay, self.inv_clip, self.inv_every = bool(inv_decay), int(inv_clip), int(inv_every)
        self.inv_cost_bps, self.inv_max, self.last_dec = float(inv_cost_bps), int(inv_max), {}
        self.kap_on, self.kap_prior, self.kap_z = bool(kap_on), float(kap_prior), float(kap_z)
        self.kap_min, self.kap_max, self.ovl_min = float(kap_min), float(kap_max), float(ovl_min)
        self._kg_val, self._kg_n = 1.0, -1
        self.pw_floor, self.pw_slack, self.red_mult, self.tanh_sat = float(pw_floor), float(pw_slack), float(red_mult), bool(tanh_sat)
        self.iq_on, self.iq_cash, self.iq_cap, self.iq_mult = bool(iq_on), float(iq_cash), float(iq_cap), float(iq_mult)
        self.iq_ramp, self.iq_inf = float(iq_ramp), bool(iq_inf)
        if not self.stale_resubmit:
            # JSV101: no on_ack callback unless it does something (each defined callback costs reaction time)
            self.on_ack = None

        self.ready = False
        self.iid = None
        self.tpi = TPI_DEFAULT
        self._tk_key = None
        self._dr_key = None
        self._dr = None
        self.tick_g = 0
        self.last_hedge_pv = None
        self.closing_done = False
        # win curves: 27 buckets (role, lot band, liquidity tier)
        self.wins = np.zeros((27, self.nb))
        self.trials = np.zeros((27, self.nb))
        p0 = 1.0 / (1.0 + np.exp((self.mu - 6.0) / 4.0))
        self.p0 = p0
        self.pcurve = np.tile(p0, (27, 1))
        self.dirty = set(range(27))
        # customers
        self.cx = {}
        self.c_m0, self.c_n0, self.c_hit, self.c_tr, self.c_x = [], [], [], [], []
        self.orec = {}
        self.unres, self.cur_open = {}, {}
        # live RFQ arrays (all customers, for the hit-rate learner and the drift)
        self.r_A = np.zeros((0, 50)); self.r_j = np.zeros(0, int); self.r_sc = np.zeros(0)
        self.r_c = np.zeros(0, int); self.r_pv0 = np.zeros(0, int); self.r_iv0 = np.zeros(0, int)
        self.r_lf0 = np.zeros(0)
        self.iv_pv0 = {}
        self.fair0 = None
        self.s2sum = np.zeros(50); self.s2n = 0; self.prev_lb = None
        self.last_ovl = {}
        self.last_unw = {}
        self.stats = {"rfq": 0, "quoted": 0, "won": 0, "lost": 0, "expired": 0, "guard_declined": 0, "errors": 0,
                      "ovl_trades": 0, "ovl_lots": 0, "unw_trades": 0, "max_quote_ms": 0.0, "max_hedge_ms": 0.0,
                      "skipped_nosurplus": 0, "hits_done": 0, "stale_price_rejects": 0, "stale_price_resubmits": 0, "msg_guard": 0, "dec_trades": 0, "dec_lots": 0, "gap_block": 0, "gap_boost": 0, "lim_widened": 0, "mu_floored": 0}

    # ------------------------------------------------------------------ setup
    def _setup(self, market):
        names = sorted(market["prices"])
        self.names = names
        self.ix = {p: i for i, p in enumerate(names)}
        n = len(names)
        rules = {p: _parse(RULES[p]) for p in names}
        res = _resolve(rules)
        bases = [p for p in names if rules[p] is None]
        bi = {b: j for j, b in enumerate(bases)}
        self.bcol = np.array([self.ix[b] for b in bases], int)
        self.nbase = len(bases)
        self.W = np.zeros((n, len(bases)))
        for p in names:
            for b, a in res[p].items():
                self.W[self.ix[p], bi[b]] = a
        self.is_base = np.array([rules[p] is None for p in names], bool)
        self.base_of = {self.ix[b]: j for b, j in bi.items()}
        P = market["products"]
        g = lambda p, key, d: float(P[p].get(key, d) or d)
        self.hard_long = np.array([float(P[p]["max_long"]) for p in names])
        self.hard_short = np.array([float(P[p]["max_short"]) for p in names])
        self.int_long = np.array([float(P[p].get("interval_max_long", P[p]["max_long"])) for p in names])
        self.int_short = np.array([float(P[p].get("interval_max_short", P[p]["max_short"])) for p in names])
        self.lot = np.array([g(p, "lot_size", 1) for p in names])
        self.tick = np.array([g(p, "tick_size", 0.01) for p in names])
        self.tradable = np.array([bool(P[p].get("tradable_against_exchange", True)) for p in names])
        self.liq = np.array([g(p, "liquidity", 10000.0) for p in names])
        self.kt = np.where(self.liq <= 3500.0, 0, np.where(self.liq <= 8000.0, 1, 2))
        self.fee_bps = np.array([1e4 * g(p, "fee_rate", 0.0002) for p in names])
        self.pen = np.array([g(p, "breach_penalty_per_unit", 1.0) for p in names])
        groups = None
        if risk_groups is not None:
            try:
                groups = [(dict(x["weights"]), float(x.get("limit", 50)), float(x.get("interval_limit", 100)),
                           float(x.get("max_risk", 150))) for x in risk_groups(market)]
            except Exception:
                groups = None
        if not groups:
            groups = [(dict(w), float(a), float(b), float(c)) for w, a, b, c in GROUPS_FALLBACK]
        ng = len(groups)
        self.G = np.zeros((ng, n))
        for k, (w, _, _, _) in enumerate(groups):
            for p, v in w.items():
                if p in self.ix:
                    self.G[k, self.ix[p]] = float(v)
        self.Gp, self.Gn = np.clip(self.G, 0, None), np.clip(self.G, None, 0)
        self.g_hard = np.array([float(x[1]) for x in groups])
        self.g_int_limit = np.array([float(x[2]) for x in groups])
        self.prod_groups = [[(k, float(self.G[k, i])) for k in range(ng) if self.G[k, i] != 0.0] for i in range(n)]
        self.est = FairEstimator(self.W, self.is_base, SIG_E_BPS, guard=self.fair_guard,
                                  adaptive_sig_f=self.adaptive_sig_f, regime_adapt=self.regime_adapt,
                                  kalman_adapt=self.kalman_adapt, kalman_lam_var=self.kalman_lam_var,
                                  kalman_lam_base=self.kalman_lam_base, kalman_lo=self.kalman_lo,
                                  kalman_hi=self.kalman_hi)
        self.fm_idx = np.nonzero(~self.is_base)[0]
        isec = float(market.get("interval_seconds", 5.0) or 5.0)
        self.tpi = max(1, int(round(isec / 0.5)))
        # announced events -> (base idx, first, last, E x^2 as a fraction^2)
        self.ev = []
        if self.use_events:
            evs = None
            try:
                evs = market.get("events")
                if evs is None:
                    from rfq.sdk import price_events as _pe
                    evs = _pe(market)
            except Exception:
                evs = None
            for e in (evs or []):
                try:
                    b = self.base_of.get(self.ix.get(e["product_id"]))
                    if b is None:
                        continue
                    m = float(e["mean_abs_pct"]) / 100.0
                    self.ev.append((b, int(e["first_interval"]), int(e["last_interval"]), self.event_infl * 1.2840254 * m * m))
                    try:
                        px0 = np.array([float(market["prices"][p]) for p in self.names])
                        expo = np.abs(self.W[:, b]) * px0[self.bcol[b]] / np.maximum(px0, 1e-9)
                        self.ev_masks.append((int(e["first_interval"]), int(e["last_interval"]), expo >= self.ev_expo))
                    except Exception:
                        pass
                except Exception:
                    continue
        self._update_caps(market)
        self.ready = True

    def _update_caps(self, market):
        r = intervals_left(market)
        if r is None:
            r = max(0, 400 - (self.iid or 1))
        _ck = (r, self.iid)
        if _ck == getattr(self, '_caps_key', None):
            self.r_left = r
            return
        self._caps_key = _ck
        gf = 1.0 + (self.cap_mult - 1.0) * (float(r) / max(1.0, float(self.tau))) if r <= self.tau else self.cap_mult
        self.cap_long = self.soft_frac * np.minimum(self.int_long, self.hard_long * gf)
        self.cap_short = self.soft_frac * np.minimum(self.int_short, self.hard_short * gf)
        self.g_cap = self.soft_frac * np.minimum(self.g_int_limit, self.g_hard * gf)
        if self.pen_cap_frac < 1.0:
            hp = self.pen > self.pen_hi
            self.cap_long = np.where(hp, self.cap_long * self.pen_cap_frac, self.cap_long)
            self.cap_short = np.where(hp, self.cap_short * self.pen_cap_frac, self.cap_short)
        if self.ev_cap_frac < 1.0 and self.ev_masks:
            iv = self.iid or 0
            for F, L, mk in self.ev_masks:
                if F - 1 <= iv <= L:      # jump direction is a coin flip: hold less of it (variance cut, ~0 EV cost)
                    self.cap_long = np.where(mk, self.cap_long * self.ev_cap_frac, self.cap_long)
                    self.cap_short = np.where(mk, self.cap_short * self.ev_cap_frac, self.cap_short)
        self.r_left = r

    def _halted(self, portfolio):
        if breach_count is None:
            return False
        try:
            return int(breach_count(portfolio)) >= self.stop_breaches
        except Exception:
            return False

    def _vec_pos(self, portfolio):
        pos = np.zeros(len(self.names))
        for p, v in portfolio.get("positions", {}).items():
            i = self.ix.get(p)
            if i is not None:
                pos[i] = float(v)
        return pos

    # ------------------------------------------------------------------ per-tick state
    def _tick(self, market):
        if not self.ready:
            self._setup(market)
        iid = market.get("interval_id")
        pv = int(market.get("price_version", 0) or 0)
        key = (iid, pv)
        if self._tk_key == key:
            return
        px = np.array([market["prices"][p] for p in self.names], float)
        try:
            fair, imp = self.est.estimate(px, self.bcol)
        except Exception:
            self.stats["errors"] += 1
            fair = np.where(self.is_base, px, self.W @ px[self.bcol])
            imp = np.zeros_like(px)
        self.px, self.fair, self.imp, self.pv = px, fair, imp, pv
        lb = np.log(np.maximum(fair[self.bcol], 1e-9))
        if self.prev_lb is not None:
            self.s2sum += (lb - self.prev_lb) ** 2
            self.s2n += 1
        self.prev_lb = lb
        if iid != self.iid:
            for oid, (i, s) in self.cur_open.items():
                self.unres[oid] = (i, s, self.iid)
            self.cur_open = {}
            keep = (iid or 0) - 3
            self.unres = {k: v for k, v in self.unres.items() if (v[2] or 0) >= keep}
            self.orec = {k: v for k, v in self.orec.items() if v["iid"] >= keep}
            self.iid = iid
            self.iv_pv0[iid] = pv
            self.fair0 = fair.copy()
            self.wins *= self.forget
            self.trials *= self.forget
            if len(self.iv_pv0) > 12:
                for k in sorted(self.iv_pv0)[:-8]:
                    self.iv_pv0.pop(k, None)
        self._tk_key = key

    def _sig2_win(self):
        s0 = 32.6e-4
        n0 = 300.0
        s2 = (n0 * s0 * s0 + self.s2sum) / (n0 + self.s2n)
        return s2 * WIN_TICKS

    # ------------------------------------------------------------------ customers
    def _cust_idx(self, c):
        k = self.cx.get(c)
        if k is None:
            if c in INFORMED:
                m0, n0 = self.prior_x_inf, self.prior_n
            elif c in WRONG_WAY:
                m0, n0 = self.prior_x_wrong, self.prior_n
            elif c in NOISE_IDS:
                m0, n0 = 0.5, self.prior_n
            else:
                m0, n0 = 0.5, 40.0
            k = len(self.c_m0)
            self.cx[c] = k
            self.c_m0.append(m0); self.c_n0.append(n0); self.c_hit.append(0.0); self.c_tr.append(0.0)
            self.c_x.append(m0)
        return k

    def _role(self, k):
        x = self.c_x[k]
        return 0 if x >= 0.52 else (1 if x <= 0.48 else 2)

    def _ingest(self, orders):
        newA, newj, newsc, newc, newpv, newiv, newlf = [], [], [], [], [], [], []
        Pb = self.fair0[self.bcol]
        pv0 = self.iv_pv0.get(self.iid, self.pv)
        for o in orders:
            oid = o["order_id"]
            if oid in self.orec:
                continue
            i = self.ix.get(o["product_id"])
            if i is None:
                continue
            sc = 1.0 if o["side"] == "BUY" else -1.0
            ck = self._cust_idx(o["customer_id"])
            q = float(o["quantity"])
            lb = 0 if q <= 2 else (1 if q <= 4 else 2)
            bucket = (self._role(ck) * 3 + lb) * 3 + int(self.kt[i])
            self.orec[oid] = {"i": i, "sc": sc, "q": q, "ref": float(self.fair[i]), "mu": None, "iid": self.iid or 0,
                              "bucket": bucket, "ck": ck}
            self.stats["rfq"] += 1
            a = np.zeros(50)
            if self.is_base[i]:
                a[self.base_of[i]] = 1.0
            else:
                a = self.W[i] * Pb / max(1e-9, float(self.fair0[i]))
            newA.append(a); newj.append(i); newsc.append(sc); newc.append(ck)
            newpv.append(pv0); newiv.append(self.iid or 0); newlf.append(math.log(max(1e-9, float(self.fair0[i]))))
        if newA:
            self.r_A = np.vstack([self.r_A, np.array(newA)])
            self.r_j = np.concatenate([self.r_j, np.array(newj, int)])
            self.r_sc = np.concatenate([self.r_sc, np.array(newsc)])
            self.r_c = np.concatenate([self.r_c, np.array(newc, int)])
            self.r_pv0 = np.concatenate([self.r_pv0, np.array(newpv, int)])
            self.r_iv0 = np.concatenate([self.r_iv0, np.array(newiv, int)])
            self.r_lf0 = np.concatenate([self.r_lf0, np.array(newlf)])
            self._dr_key = None

    def _finish_old(self):
        """RFQs whose 5-interval window is over: score the hit, update the customer posteriors, drop them."""
        if len(self.r_j) == 0:
            return
        age = self.pv - self.r_pv0
        done = age >= WIN_TICKS
        if not done.any():
            return
        lnf = np.log(np.maximum(self.fair, 1e-9))
        M = lnf[self.r_j[done]] - self.r_lf0[done]
        sc = self.r_sc[done]
        cs = self.r_c[done]
        for m, s, c in zip(M, sc, cs):
            if m != 0.0:
                self.c_tr[c] += 1.0
                if (m > 0) == (s > 0):
                    self.c_hit[c] += 1.0
        self.stats["hits_done"] += int(done.sum())
        for k in range(len(self.c_m0)):
            self.c_x[k] = (self.c_n0[k] * self.c_m0[k] + self.c_hit[k]) / (self.c_n0[k] + self.c_tr[k])
        keep = ~done
        self.r_A, self.r_j, self.r_sc, self.r_c = self.r_A[keep], self.r_j[keep], self.r_sc[keep], self.r_c[keep]
        self.r_pv0, self.r_iv0, self.r_lf0 = self.r_pv0[keep], self.r_iv0[keep], self.r_lf0[keep]
        self._dr_key = None

    def _kg(self):
        """Session customer-strength gate. kappa_hat = pooled least squares of (hits - n/2) on (prior mean - 1/2) over all customers,
        shrunk to 1 by kap_prior pseudo-RFQs per customer; the drift is scaled by its lower confidence bound (0 below kap_min)."""
        if not self.kap_on:
            return 1.0
        n = len(self.c_m0)
        tot = sum(self.c_tr)
        if self._kg_n == tot and n == getattr(self, '_kg_k', -1):
            return self._kg_val
        num = den = d2 = 0.0
        for k in range(n):
            d = self.c_m0[k] - 0.5
            d2 += d * d
            num += (self.c_hit[k] - 0.5 * self.c_tr[k]) * d
            den += self.c_tr[k] * d * d
        d2 = max(d2, 0.0156)
        w0 = self.kap_prior * d2
        kh = (num + w0) / (den + w0)
        se = 0.5 / math.sqrt(max(den + w0, 1e-9))
        kg = kh - self.kap_z * se
        v = 0.0 if kg < self.kap_min else min(kh, kg, self.kap_max)
        self._kg_val, self._kg_n, self._kg_k = v, tot, n
        return v

    def _drift(self):
        """Base drift vector D (expected log move of each independent over the remaining windows) and product drift."""
        if self._dr_key == self._tk_key and self._dr is not None:
            return self._dr
        self._finish_old()
        D = np.zeros(self.nbase)
        n = len(self.r_j)
        if n:
            X = 0.5 + self._kg() * (np.array(self.c_x)[self.r_c] - 0.5)
            use = np.abs(2.0 * X - 1.0) > 0.02
            if use.any():
                A = self.r_A[use]; j = self.r_j[use]; sc = self.r_sc[use]; x = X[use]
                iv0 = self.r_iv0[use]
                f = np.clip((self.pv - self.r_pv0[use]) / float(WIN_TICKS), 0.0, 0.999)
                V = self._sig2_win()[None, :] * (1.0 - f)[:, None]
                cur = float(self.iid or 0)
                for (b, F, L, e2) in self.ev:
                    hi = np.minimum(float(L), iv0 + 4.0)
                    lo = max(float(F), cur + 1.0)
                    cnt = np.clip(hi - lo + 1.0, 0.0, None) / float(max(1, L - F + 1))
                    V[:, b] += cnt * e2
                AV = A * V
                var = np.maximum((A * AV).sum(axis=1), 1e-12)
                s = np.sqrt(var)
                lnf = np.log(np.maximum(self.fair, 1e-9))
                z = (lnf[j] - self.r_lf0[use]) / s
                z = np.clip(z, -8.0, 8.0)
                Ph = np.clip(_Phi(z), 1e-12, 1.0 - 1e-12)
                ph = np.exp(-0.5 * z * z) / _SQ2PI
                xs = np.where(sc > 0, x, 1.0 - x)
                Pp = xs * Ph / (xs * Ph + (1.0 - xs) * (1.0 - Ph))
                E = Pp * (s * ph / Ph) + (1.0 - Pp) * (-s * ph / (1.0 - Ph))
                D = ((E / var)[:, None] * AV).sum(axis=0) * self.shrink
                if self.tanh_sat:
                    smax_ = np.sqrt((2.0 / np.pi) * self._sig2_win())
                    D = smax_ * np.tanh(D / smax_)
        Pb = self.fair[self.bcol]
        A_all = self.W * Pb[None, :] / np.maximum(self.fair[:, None], 1e-9)
        A_all[self.bcol, :] = np.eye(self.nbase)
        pd = A_all @ D
        self._dr = (D, pd)
        self._dr_key = self._tk_key
        return self._dr

    # ------------------------------------------------------------------ win curves
    def _refresh_curves(self):
        for b in list(self.dirty):
            pw = self.prior_w
            if self.pcurve_mle_stab:
                # JSv11 item 4: Ke & Lin (2017)-style low-sample stabilization -- extra shrinkage exactly
                # when a bucket has few trials, tapering back to the unmodified prior_w as trials accumulate
                # (identical to jsv10 once a bucket is well-sampled).
                tot = float(self.trials[b].sum())
                pw = self.prior_w * (1.0 + self.mle_stab_k / (1.0 + tot / self.mle_stab_n0))
            a0 = pw * self.p0
            p = (self.wins[b] + a0) / (self.trials[b] + pw)
            self.pcurve[b] = np.clip(_pava_dec(p, self.trials[b] + pw), 0.0, 0.995)
        self.dirty.clear()

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            self.unres.pop(oid, None)
            rec = self.orec.get(oid)
            if rec is None:
                return
            traded = bool(result.get("traded"))
            w = None
            for key in ("price", "winning_price", "winner_price", "clearing_price", "fill_price"):
                if result.get(key) is not None:
                    w = float(result[key])
                    break
            b, sc, ref = rec["bucket"], rec["sc"], rec["ref"]
            mu = self.mu
            if traded:
                self.stats["won"] += 1
                mw = rec["mu"] if rec["mu"] is not None else (sc * (w / ref - 1.0) * 1e4 if w else None)
                if mw is not None:
                    m = mu <= mw + 1e-9
                    self.wins[b][m] += 1.0
                    self.trials[b][m] += 1.0
            elif w is not None and result.get("winner") is not None and ref > 0:
                self.stats["lost"] += 1
                mw = sc * (w / ref - 1.0) * 1e4
                win = mu < mw - 0.25
                self.wins[b][win] += 1.0
                self.trials[b] += 1.0
            else:
                self.stats["expired"] += 1
                if rec["mu"] is not None:
                    self.trials[b][mu >= rec["mu"] - 1e-9] += 1.0
            self.dirty.add(b)
        except Exception:
            self.stats["errors"] += 1

    # ------------------------------------------------------------------ quoting
    def _msg_ok(self):
        """JSV102 G: True if one more message fits in the current 1 s window (and counts it)."""
        if self.msg_cap <= 0:
            return True
        now = _t.monotonic()
        if now - self._mw0 >= 1.0:
            self._mw0, self._mwn = now, 0
        if self._mwn >= self.msg_cap:
            self.stats["msg_guard"] += 1
            return False
        self._mwn += 1
        return True

    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            t0 = _t.perf_counter()
            self._tick(market)
            if self._halted(portfolio):
                self.cur_open = {}
                return out
            self._update_caps(market)
            self._ingest(orders)
            self._refresh_curves()
            D, pd = self._drift()
            fair = self.fair
            pos = self._vec_pos(portfolio)
            pend_up, pend_dn = np.zeros_like(pos), np.zeros_like(pos)
            for _, (i, s, _) in self.unres.items():
                if s > 0:
                    pend_up[i] += s
                else:
                    pend_dn[i] += s
            up, dn = pos + pend_up, pos + pend_dn
            ghi = self.Gp @ up + self.Gn @ dn
            glo = self.Gp @ dn + self.Gn @ up

            oo = []
            for o in orders:
                rec = self.orec.get(o["order_id"])
                if rec is None:
                    continue
                rec["ref"] = float(fair[rec["i"]])
                oo.append((o["order_id"], rec))
            if not oo:
                return out
            ii = np.array([r["i"] for _, r in oo], int)
            sc = np.array([r["sc"] for _, r in oo])
            q = np.array([r["q"] for _, r in oo])
            bk = np.array([r["bucket"] for _, r in oo], int)
            s_pos = -q * sc                                    # our position change if filled
            g_bps = -sc * pd[ii] * 1e4                         # expected markout of that change, bps
            cap = np.where(s_pos > 0, self.cap_long[ii], self.cap_short[ii])
            u = np.minimum(np.abs(pos[ii]) / np.maximum(cap, 1e-9), 1.5)
            incr = (np.sign(pos[ii]) * s_pos) >= 0
            uu = u if self.inv_lin else u * u
            c_inv = np.where(incr, self.inv_bps * uu, -self.red_mult * self.inv_bps * uu)
            reserve = -g_bps + c_inv + self.min_margin
            if self.iq_on:
                refs_ = np.fromiter((r['ref'] for _, r in oo), float, len(oo))
                iqb = np.minimum(1e4 * self.iq_cash / (refs_ * q) * self.iq_mult, self.iq_cap)
                try:
                    pg_ = min(1.0, max(0.0, float(portfolio.get('pnl', 0.0) or 0.0) / self.iq_ramp))
                except Exception:
                    pg_ = 0.0
                reserve = reserve - np.where((bk // 9 == 0) & (not self.iq_inf), 0.0, iqb) * pg_
            if self.ev_widen_bps > 0.0 and self.ev_masks:
                ivn = self.iid or 0
                for F, L, mk in self.ev_masks:
                    if F - 1 <= ivn <= L:
                        reserve = reserve + self.ev_widen_bps * mk[ii]
            vb = self.vb
            pnl_now = None
            need_pnl = (self.vb_neg is not None or self.vb_pos is not None or self.vb_safe_mult != 1.0 or
                        self.vb_informed_ramp or self.hitratio_adapt or self.expert_mix)
            if need_pnl:
                try:
                    pnl_now = float(portfolio.get("pnl", 0.0) or 0.0)
                except Exception:
                    pnl_now = 0.0
                if self.vb_neg is not None and pnl_now < 0.0:
                    vb = self.vb_neg
                elif self.vb_pos is not None and pnl_now > self.vb_pos_pnl:
                    vb = self.vb_pos
            Pm = self.pcurve[bk]
            base = self.mu[None, :] - reserve[:, None]
            role = bk // 9
            lb_arr = (bk % 9) // 3
            size_mult = self.vb_size_mult[lb_arr]   # JSv11 item 5: no-op array (1,1,1) by default
            if self.expert_mix:
                # JSv11 item 3: partial-information (bandit-style) adaptation of Hedge mixing -- see module
                # docstring for why this isn't literal full-information Hedge. Update once per interval boundary
                # using the realized PnL delta since the last boundary as the active expert's reward, then
                # re-sample the active expert from the (renormalized) weight distribution every interval --
                # continued soft exploration, not a hard commit, so it can't freeze onto one flat config either.
                if self.iid != self._expert_last_iid:
                    if self._expert_last_pnl is not None:
                        reward = pnl_now - self._expert_last_pnl
                        nr = float(np.clip(reward / self.expert_reward_scale, -1.0, 1.0))
                        self.expert_weights[self.expert_active] *= math.exp(self.expert_eta * nr)
                        self.expert_weights /= max(float(self.expert_weights.sum()), 1e-12)
                    self._expert_last_pnl = pnl_now
                    self._expert_last_iid = self.iid
                    self.expert_active = int(self.expert_rng.choice(self.expert_n, p=self.expert_weights))
                inf_mult_eff, safe_mult_eff = self.expert_configs[self.expert_active]
                vb_row = np.where(role == 0, vb * inf_mult_eff, vb * safe_mult_eff) * size_mult
                sur = (base + vb_row[:, None]) * Pm
            elif self.hitratio_adapt:
                # JSv11 item 2: quality-adjusted hit-ratio targeting (Niang 2026) -- continuous version of the
                # role split via the existing c_x informedness posterior, plus a single dual variable hr_xi
                # adjusted once per interval boundary by proportional control toward hr_target. The realized
                # hit ratio here mixes this interval's new quotes with wins resolved this interval (which were
                # quoted up to WIN_TICKS earlier) -- a cheap proxy from existing instrumentation, not a precise
                # same-cohort hit rate; noted honestly in R7_PHASE2_NOTES.md.
                if self.iid != self._hr_last_iid:
                    won_now, quoted_now = self.stats["won"], self.stats["quoted"]
                    if self._hr_last_iid is not None:
                        dw, dq = won_now - self._hr_prev_won, quoted_now - self._hr_prev_quoted
                        if dq > 0:
                            hr = dw / dq
                            self.hr_xi = float(np.clip(self.hr_xi + self.hr_lr * (self.hr_target - hr),
                                                        self.hr_lo, self.hr_hi))
                    self._hr_prev_won, self._hr_prev_quoted = won_now, quoted_now
                    self._hr_last_iid = self.iid
                cks = np.array([r["ck"] for _, r in oo], int)
                xarr = np.array(self.c_x)[cks] if len(self.c_x) else np.full(len(cks), 0.5)
                chi_res = np.abs(2.0 * xarr - 1.0)
                w_i = np.exp(-self.hr_gamma * chi_res)
                vb_row = vb * self.hr_xi * w_i * size_mult
                sur = (base + vb_row[:, None]) * Pm
            elif self.vb_informed_mult != 1.0 or self.vb_safe_mult != 1.0:
                if self.vb_safe_mult != 1.0:
                    # ramp the non-informed bonus multiplier from 1.0 (no push) up to vb_safe_mult (full push)
                    # as a function of PnL already banked THIS session -- only spend margin we've actually
                    # earned, rather than a flat push regardless of how thin our lead over rivals might be.
                    span = max(self.vb_safe_ramp_pnl - self.vb_safe_floor_pnl, 1e-9)
                    frac = min(1.0, max(0.0, (pnl_now - self.vb_safe_floor_pnl) / span))
                    safe_mult_eff = 1.0 + (self.vb_safe_mult - 1.0) * frac
                else:
                    safe_mult_eff = 1.0
                if self.vb_informed_ramp:
                    # a flat vb_informed_mult was found session-dependent and unsafe (0.7 best on one real
                    # session, 1.0 a clear points loss there; 1.0 the best on another, monotonically). Same
                    # fix as vb_safe_mult: ramp from a conservative floor toward the ceiling as PnL already
                    # banked this session grows, instead of assuming either regime up front.
                    ispan = max(self.vb_informed_ramp_pnl - self.vb_informed_floor_pnl, 1e-9)
                    ifrac = min(1.0, max(0.0, (pnl_now - self.vb_informed_floor_pnl) / ispan))
                    inf_mult_eff = self.vb_informed_lo + (self.vb_informed_mult - self.vb_informed_lo) * ifrac
                else:
                    inf_mult_eff = self.vb_informed_mult
                vb_row = np.where(role == 0, vb * inf_mult_eff, vb * safe_mult_eff) * size_mult
                sur = (base + vb_row[:, None]) * Pm
            else:
                sur = (base + vb * size_mult[:, None]) * Pm
            if self.mu_floor is not None:
                _fl = self.mu[None, :] < self.mu_floor
                self.stats["mu_floored"] += int((np.argmax(sur, axis=1) < int(_fl[0].sum())).sum())
                sur = np.where(_fl, -1e18, sur)
            if self.pw_floor > 0.0:
                gain_ = sur / np.maximum(Pm, 1e-9)
                nonin_ = (bk // 9) != 0
                sur_use = np.where((Pm >= self.pw_floor) | (~nonin_)[:, None], sur, -1e18)
                bi = np.argmax(sur_use, axis=1)
                ar_ = np.arange(len(bi))
                val = sur[ar_, bi]
                sub_ = nonin_ & (val <= 0.0) & (gain_[ar_, bi] >= -self.pw_slack)
                val = np.where(sub_, 1e-6, val)
                mu_star = self.mu[bi]
            else:
                bi = np.argmax(sur, axis=1)
                mu_star = self.mu[bi]
                val = sur[np.arange(len(bi)), bi]
            cands = []
            val_l, q_l, mu_l, sp_l = val.tolist(), q.tolist(), mu_star.tolist(), s_pos.tolist()
            for k, (oid, rec) in enumerate(oo):
                vk = val_l[k]
                if vk <= 0.0:
                    self.stats["skipped_nosurplus"] += 1
                    continue
                cands.append((vk * q_l[k] * rec["ref"], oid, rec, mu_l[k], sp_l[k]))
            cands.sort(key=lambda c: -c[0])
            _np = len(pos)
            acc_up, acc_dn = [0.0] * _np, [0.0] * _np
            ghi_w, glo_w = ghi.tolist(), glo.tolist()
            up_l, dn_l, cl_l, cs_l, gcap_l = up.tolist(), dn.tolist(), self.cap_long.tolist(), self.cap_short.tolist(), self.g_cap.tolist()
            self.cur_open = {}
            for _, oid, rec, mu, s in cands:
                if _t.perf_counter() - t0 > self.quote_budget_s:   # speed guard: best-value quotes already placed
                    self.stats["time_cut"] = self.stats.get("time_cut", 0) + 1
                    break
                i = rec["i"]
                ok = True
                if s > 0:
                    if up_l[i] + acc_up[i] + s > cl_l[i]:
                        ok = False
                elif dn_l[i] + acc_dn[i] + s < -cs_l[i]:
                    ok = False
                gd = []
                if ok:
                    for kk, w in self.prod_groups[i]:
                        d_hi = w * s if (w > 0) == (s > 0) else 0.0
                        d_lo = w * s if (w > 0) != (s > 0) else 0.0
                        if (d_hi > 0 and ghi_w[kk] + d_hi > gcap_l[kk]) or (d_lo < 0 and glo_w[kk] + d_lo < -gcap_l[kk]):
                            ok = False
                            break
                        gd.append((kk, d_hi, d_lo))
                if not ok:
                    self.stats["guard_declined"] += 1
                    continue
                if s > 0:
                    acc_up[i] += s
                else:
                    acc_dn[i] += s
                for kk, d_hi, d_lo in gd:
                    ghi_w[kk] += d_hi
                    glo_w[kk] += d_lo
                sgn = rec["sc"]
                price = rec["ref"] * (1.0 + sgn * mu / 1e4)
                price = _fast_round_quote(price, self.tick[i], "BUY" if sgn > 0 else "SELL")
                if price > 0:
                    out[oid] = float(price)
                    rec["mu"] = sgn * (price / rec["ref"] - 1.0) * 1e4
                    self.cur_open[oid] = (i, s)
                    self.stats["quoted"] += 1
            self.stats["max_quote_ms"] = max(self.stats["max_quote_ms"], (_t.perf_counter() - t0) * 1000.0)
            if self.cur_open and not self._msg_ok():
                self.cur_open = {}
                return {o["order_id"]: None for o in orders}
        except Exception:
            self.stats["errors"] += 1
            return {o["order_id"]: None for o in orders}
        return out

    # ------------------------------------------------------------------ exchange: unwinds + overlay
    def _tick_in_iv(self, market):
        return max(0, self.pv - self.iv_pv0.get(self.iid, self.pv))

    def hedge(self, market, portfolio):
        try:
            t0 = _t.perf_counter()
            self._tick(market)
            if self.last_hedge_pv == self.pv:
                return []
            self.last_hedge_pv = self.pv
            if self._halted(portfolio):
                return []
            self._update_caps(market)
            self.tick_g += 1
            pos = self._vec_pos(portfolio)
            closing = bool(market.get("closing"))
            trades = []
            if closing:
                if self.closing_done:
                    return []
                self.closing_done = True
                trades = self._unwind(pos, 1.0, hard=True)
                trades = trades[:200]
                if self.stale_resubmit and trades:
                    self._pending_trades, self._pending_resubmits = trades, 0
                return trades
            # emergency: beyond an interval limit
            for i in range(len(self.names)):
                if not self.tradable[i]:
                    continue
                p = pos[i]
                tgt = None
                if p > self.int_long[i]:
                    tgt = self.cap_long[i]
                elif p < -self.int_short[i]:
                    tgt = -self.cap_short[i]
                if tgt is not None:
                    qty = round_lot(abs(p - tgt), self.lot[i])
                    if qty > 0:
                        trades.append((self.names[i], "SELL" if p > tgt else "BUY", float(qty)))
                        pos[i] = tgt
            # event pre-flatten: trim existing inventory to the event-shrunk cap too, not just block new quotes.
            # The jump direction is a coin flip, so shedding it ahead of an announced window is ~0 EV cost.
            if self.ev_flatten and self.ev_masks:
                ivn = self.iid or 0
                active = None
                for F, L, mk in self.ev_masks:
                    if F - 1 <= ivn <= L:
                        active = mk if active is None else (active | mk)
                if active is not None:
                    for i in np.nonzero(active)[0]:
                        if not self.tradable[i]:
                            continue
                        p = pos[i]
                        tgt = None
                        if p > self.cap_long[i]:
                            tgt = self.cap_long[i]
                        elif p < -self.cap_short[i]:
                            tgt = -self.cap_short[i]
                        if tgt is not None:
                            qty = round_lot(abs(p - tgt), self.lot[i])
                            if qty > 0:
                                trades.append((self.names[i], "SELL" if p > tgt else "BUY", float(qty)))
                                pos[i] = tgt
            r = self.r_left
            if r is not None and r <= self.tau:
                tk = self._tick_in_iv(market)
                frac = 1.0 / max(1.0, float(r))
                fav_any = tk >= 8 or tk == 1
                if fav_any:
                    trades += self._unwind(pos, frac, hard=False)
            if self.ovl_on and r is not None and r > self.ovl_stop_iv and self.ovl_fast_pv != self.pv:
                trades += self._overlay(pos, limit_tol_bps=self.ovl_limit_bps)
            if self.arb_dup or self.arb_ratio:
                trades += self._struct_arb(pos)
            self.stats["max_hedge_ms"] = max(self.stats["max_hedge_ms"], (_t.perf_counter() - t0) * 1000.0)
            trades = trades[:200]
            if trades and not self._msg_ok():
                return []
            if self.stale_resubmit and trades:
                self._pending_trades, self._pending_resubmits = trades, 0
            return trades
        except Exception:
            self.stats["errors"] += 1
            return []

    def _struct_arb(self, pos):
        """JSv13 Strategy A/B (R7_PHASE3_NOTES.md): exact-duplicate / exact-ratio structural arbitrage.
        Every group in ARB_GROUPS is a set of products whose SETTLEMENT values are exact scalar multiples
        of one another by construction (verified via Fraction-exact linear algebra on RULES, not assumed).
        Their LIVE SCREEN prices can still diverge (independent impact/liquidity per product), which is the
        tradeable mispricing: for the cheapest- and richest-implied member of a group this tick (by
        px[member]/coef, the common "settlement-equivalent" scale), buy the cheap one and sell the rich one
        in a ratio that keeps the PAIR's settlement-equivalent notional exactly flat (zero net exposure to
        the group's own common factor -- the position's PnL is realized by convergence, not by taking a
        directional bet on the underlying). Deliberately conservative: one pair per group per tick, capped
        by remaining per-product capacity on both legs, a per-group cooldown so a persistent gap doesn't
        refire every tick, and no attempt to time an early exit before settlement -- unwinding/entry size is
        the only lever here, matching this project's standing discipline of shipping the simplest version
        first and letting a real backtest reveal whether refinement is actually needed.

        **Budgets are in clock time (intervals), not hedge() calls.** Two earlier versions crashed the real
        simulator (`action rate exceeded (501 messages in a 1 s window)`): every exchange trade -- ours
        included -- mints a new impact price_version (engine.py new_version(clock_move=False)) and
        broadcasts prices, re-triggering quote()+hedge(); a cooldown counted in hedge() calls therefore
        expires after a handful of our OWN impact versions and the arb re-fires on its own impact, a loop
        that fits inside one simulated second. `arb_max_per_iv` pairs per interval in total and
        `arb_cool_iv` intervals per group bound it regardless of how often hedge() is re-entered."""
        iv = self.iid or 0
        if self._arb_iv != iv:
            self._arb_iv, self._arb_iv_n = iv, 0
        budget = self.arb_max_per_iv - self._arb_iv_n
        if budget <= 0:
            return []
        candidates = []
        for gi, g in enumerate(ARB_GROUPS):
            if g["is_dup"] and not (self.arb_dup or self.arb_ratio):
                continue
            if not g["is_dup"] and not self.arb_ratio:
                continue
            if iv - self._arb_cool.get(gi, -10 ** 9) < self.arb_cool_iv:
                continue
            # Strategy A alone trades only the exact-duplicate members (e.g. K075/K176), never the rest of
            # the family (K049/K255); Strategy B trades every member at its exact ratio.
            pool = g["members"] if self.arb_ratio else g["dup_members"]
            members = [(pid, coef) for pid, coef in pool
                       if pid in self.ix and self.tradable[self.ix[pid]]]
            if len(members) < 2:
                continue
            idx = np.array([self.ix[pid] for pid, _ in members])
            coefs = np.array([float(c) for _, c in members])
            norm = self.px[idx] / coefs           # implied common-factor value per member, this tick's screen
            lo, hi = int(np.argmin(norm)), int(np.argmax(norm))
            if lo == hi or norm[lo] <= 0:
                continue
            gap_bps = (norm[hi] - norm[lo]) / norm[lo] * 1e4
            if gap_bps < self.arb_min_edge_bps:
                continue
            candidates.append((gap_bps, gi, idx[lo], idx[hi], coefs[lo] / coefs[hi]))

        trades = []
        candidates.sort(key=lambda c: -c[0])     # largest mispricing first
        for gap_bps, gi, i_lo, i_hi, ratio in candidates[:budget]:
            room_lo = self.cap_long[i_lo] - pos[i_lo]            # buying the cheap-implied leg
            room_hi = self.cap_short[i_hi] + pos[i_hi]           # selling the rich-implied leg
            if room_lo <= 0 or room_hi <= 0:
                continue
            scale = min(1.0, room_lo / self.arb_base_qty, room_hi / (self.arb_base_qty * ratio))
            if scale <= 0:
                continue
            qty_lo = round_lot(self.arb_base_qty * scale, self.lot[i_lo])
            qty_hi = round_lot(self.arb_base_qty * scale * ratio, self.lot[i_hi])
            if qty_lo <= 0 or qty_hi <= 0:
                continue
            trades.append((self.names[i_lo], "BUY", float(qty_lo)))
            trades.append((self.names[i_hi], "SELL", float(qty_hi)))
            pos[i_lo] += qty_lo
            pos[i_hi] -= qty_hi
            self._arb_cool[gi] = iv
            self._arb_iv_n += 1
        return trades

    def _unwind(self, pos, frac, hard):
        """Bring products and groups back inside the SESSION limits (all at once at the close, sliced before)."""
        trades = []
        pos = pos.copy()
        for i in range(len(self.names)):
            if not self.tradable[i]:
                continue
            p = pos[i]
            tgt = None
            if p > self.hard_long[i]:
                tgt = self.hard_long[i]
            elif p < -self.hard_short[i]:
                tgt = -self.hard_short[i]
            if tgt is None:
                continue
            ex = abs(p - tgt)
            qty = round_lot(ex if hard else math.ceil(ex * frac), self.lot[i])
            if qty > 0:
                side = "SELL" if p > tgt else "BUY"
                trades.append((self.names[i], side, float(qty)))
                pos[i] += -qty if side == "SELL" else qty
        gpos = self.G @ pos
        for k in range(len(self.g_hard)):
            lim = self.g_hard[k]
            if abs(gpos[k]) <= lim:
                continue
            ex = (abs(gpos[k]) - lim) * (1.0 if hard else frac)
            sign = 1.0 if gpos[k] > 0 else -1.0
            mem = [(abs(self.G[k, i]), i) for i in range(len(self.names))
                   if self.G[k, i] * sign > 0 and self.tradable[i] and pos[i] * sign > 0]
            mem.sort(reverse=True)
            for w, i in mem:
                qty = round_lot(min(math.ceil(ex / w), abs(pos[i])), self.lot[i])
                if qty > 0:
                    trades.append((self.names[i], "SELL" if sign > 0 else "BUY", float(qty)))
                    pos[i] -= sign * qty
                    ex -= qty * w
                    if ex <= 0:
                        break
        self.stats["unw_trades"] += len(trades)
        return trades

    def on_market(self, market, portfolio, exchange=None):
        """FAST PATH: the exchange is first come, first served, and on_market runs before quote(), the fills and up to
        300 on_customer_result round trips, so fading rivals' impact from here beats bots that trade from hedge().
        Sized against the worst case (every open/unresolved quote filled) with a limit price that never pays a push."""
        if not self.fast_ovl or not self.ovl_on:
            return None
        try:
            if market.get("closing"):
                return None
            self._tick(market)
            if self.ovl_fast_pv == self.pv or self._halted(portfolio):
                return None
            r = self.r_left
            if r is None or r <= self.ovl_stop_iv:
                return None
            self._update_caps(market)
            pos = self._vec_pos(portfolio)
            up, dn = pos.copy(), pos.copy()
            for _, (i, s, _) in self.unres.items():
                if s > 0:
                    up[i] += s
                else:
                    dn[i] += s
            for _, (i, s) in self.cur_open.items():
                if s > 0:
                    up[i] += s
                else:
                    dn[i] += s
            self.ovl_fast_pv = self.pv
            trades = self._overlay(pos, wc=(up, dn), limit_tol_bps=self.fast_tol_bps)
            if not trades:
                return None
            trades = trades[:200]
            if self.stale_resubmit:
                self._pending_trades, self._pending_resubmits = trades, 0
            return [self._mk_trades_action(trades)]      # one batched message (never one per product)
        except Exception:
            self.stats["errors"] += 1
            return None

    @staticmethod
    def _mk_trades_action(trades):
        """Raw (product_id, side, quantity[, limit_price]) tuples -> one wire-ready {"type":"trades",...} action."""
        items = []
        for t in trades:
            it = {"product_id": str(t[0]), "side": t[1], "quantity": float(t[2])}
            if len(t) > 3 and t[3] is not None:
                it["limit_price"] = float(t[3])
            items.append(it)
        return {"type": "trades", "trades": items}

    def on_ack(self, ack):
        """JSv12 item 6: see module docstring. STALE_PRICE is a whole-action reject (engine.py check_price_version,
        called once per trade/trades action before any executions run) -- it never shows up inside ack["executions"]
        the way a per-item BAD_LOT/POSITION_LIMIT error would; it's ack["status"]=="rejected" with
        ack["code"]=="STALE_PRICE" at the top level. The runner re-stamps price_version from its own current market
        cache at send time (sim_r7.py Runner.send_action), so resubmitting is just re-returning the same trade
        content -- no snapshot round trip needed for this path."""
        if not self.stale_resubmit:
            return []
        try:
            if ack.get("status") == "rejected" and ack.get("code") == "STALE_PRICE":
                self.stats["stale_price_rejects"] += 1
                pending = self._pending_trades
                if pending and self._pending_resubmits < self.stale_resubmit_max:
                    self._pending_resubmits += 1
                    self.stats["stale_price_resubmits"] += 1
                    return [self._mk_trades_action(pending)]
                self._pending_trades, self._pending_resubmits = None, 0
            else:
                # accepted, or a different reject code (e.g. BAD_LOT/POSITION_LIMIT): this action is resolved,
                # whether or not it filled -- either way there is nothing to resubmit for it.
                self._pending_trades, self._pending_resubmits = None, 0
        except Exception:
            self.stats["errors"] += 1
        return []

    def _overlay(self, pos, wc=None, limit_tol_bps=None):
        D, pd = self._drift()
        f_bps = pd * 1e4 * self.ovl_shrink
        if self.ovl_fade:
            # FADE (v5's G = E - I): everyone's impact on the screen decays, so trade against it even with no customer
            # drift; it replaces the adverse-only premium below
            fade = self.ovl_fade * np.clip(self.imp * 1e4, -self.fade_cap, self.fade_cap)
            iv = self.iid or 0
            for jj, v in self.last_ovl_iv.items():      # our own push is still on the screen there: do not fade it
                if iv - v < self.fade_quiet:
                    fade[jj] = 0.0
            f_bps = f_bps - fade
        thr = self.ovl_buffer + 2.0
        order = np.argsort(-np.abs(f_bps))
        g_pos = self.G @ pos
        fr = self.ovl_cap_frac
        trades = []
        if wc is not None:
            up, dn = wc[0].copy(), wc[1].copy()
            g_hi = self.Gp @ up + self.Gn @ dn
            g_lo = self.Gp @ dn + self.Gn @ up
        t_ovl = _t.perf_counter()
        for j in order.tolist():
            if _t.perf_counter() - t_ovl > self.ovl_budget_s:     # speed guard
                break
            fj = float(f_bps[j])
            if abs(fj) < thr:
                break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            side = 1.0 if fj > 0 else -1.0
            prem = 0.0 if self.ovl_fade else min(max(side * float(self.imp[j]) * 1e4, -3.0), 20.0)
            if self.gap_on and not self.is_base[j]:
                gj = side * float(self.imp[j]) * 1e4          # > 0: trading INTO the gap
                if gj >= self.gap_block:
                    self.stats["gap_block"] += 1
                    continue
                if gj <= -self.gap_min:
                    prem -= min(self.gap_credit_cap, self.gap_credit * (-gj))
                    self.stats["gap_boost"] += 1
            k = max(100.0, float(self.liq[j]))
            net = abs(fj) - self.ovl_buffer - prem
            n = math.floor(k * (net / (1.0 + self.ovl_exit) - float(self.fee_bps[j])) / 1e4)
            n = min(n, self.ovl_nmax)
            if side > 0:
                n = min(n, math.floor(fr * self.cap_long[j] - (up[j] if wc is not None else pos[j])))
            else:
                n = min(n, math.floor(fr * self.cap_short[j] + (dn[j] if wc is not None else pos[j])))
            if n < self.ovl_min:
                continue
            ok = True
            for kk, w in self.prod_groups[j]:
                d = w * side * n
                if wc is not None:
                    if (d > 0 and g_hi[kk] + d > fr * self.g_cap[kk]) or (d < 0 and g_lo[kk] + d < -fr * self.g_cap[kk]):
                        ok = False
                        break
                    continue
                g1 = g_pos[kk] + d
                if abs(g1) > fr * self.g_cap[kk] and abs(g1) > abs(g_pos[kk]):
                    ok = False
                    break
            if not ok:
                continue
            qty = round_lot(float(n), self.lot[j])
            if qty <= 0:
                continue
            if limit_tol_bps is not None:
                avg = float(self.px[j]) * math.exp(side * (qty / float(self.lot[j]) + 1.0) / (2.0 * k))
                lim = avg * (1.0 + side * limit_tol_bps / 1e4)
                if self.lim_edge:
                    lim_e = float(self.fair[j]) * (1.0 + side * (abs(fj) - self.lim_keep) / 1e4)
                    lim_c = avg * (1.0 + side * self.lim_max / 1e4)
                    new = max(lim, min(lim_e, lim_c)) if side > 0 else min(lim, max(lim_e, lim_c))
                    if new != lim:
                        self.stats["lim_widened"] += 1
                    lim = new
                trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty), float(round(lim, 6))))
            else:
                trades.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty)))
            pos[j] += side * qty
            if wc is not None:
                if side > 0:
                    up[j] += qty
                else:
                    dn[j] -= qty
                for kk, w in self.prod_groups[j]:
                    if w * side > 0:
                        g_hi[kk] += w * side * qty
                    else:
                        g_lo[kk] += w * side * qty
            for kk, w in self.prod_groups[j]:
                g_pos[kk] += w * side * qty
            self.last_ovl[int(j)] = self.tick_g
            self.last_ovl_iv[int(j)] = self.iid or 0
            self.stats["ovl_trades"] += 1
            self.stats["ovl_lots"] += int(qty)
            if len(trades) >= self.ovl_max_trades:
                break
        if self.inv_decay:
            trades += self._inv_decay(pos, f_bps, thr, {t[0] for t in trades})
        return trades

    def _inv_decay(self, pos, f_bps, thr, busy):
        """JSV102 D: small clips toward zero on positions the overlay signal does not support."""
        out = []
        cand = np.argsort(-np.abs(pos * self.fair))
        for j in cand:
            if len(out) >= self.inv_max:
                break
            j = int(j)
            p = float(pos[j])
            if abs(p) < self.lot[j] or not self.tradable[j] or self.names[j] in busy:
                continue
            side = -1.0 if p > 0 else 1.0                     # trade toward zero
            if float(f_bps[j]) * (-side) >= thr:               # signal still supports holding: keep it
                continue
            if self.tick_g - self.last_dec.get(j, -10 ** 9) < self.inv_every:
                continue
            k = max(100.0, float(self.liq[j]))
            qty = round_lot(min(float(self.inv_clip), abs(p)), self.lot[j])
            if qty <= 0:
                continue
            cost = (qty / float(self.lot[j]) + 1.0) / (2.0 * k) * 1e4 + float(self.fee_bps[j])
            if cost > self.inv_cost_bps:
                continue
            avg = float(self.px[j]) * math.exp(side * (qty / float(self.lot[j]) + 1.0) / (2.0 * k))
            lim = avg * (1.0 + side * self.ovl_limit_bps / 1e4)
            out.append((self.names[j], "BUY" if side > 0 else "SELL", float(qty), float(round(lim, 6))))
            pos[j] += side * qty
            self.last_dec[j] = self.tick_g
            self.stats["dec_trades"] += 1
            self.stats["dec_lots"] += int(qty)
        return out


_GD = {'ovl_min': 8, 'ovl_nmax': 40, 'inv_bps': 4.0, 'tanh_sat': True, 'vol_bonus_bps': 4.5, 'vb_safe_ramp_pnl': 5000.0}
_GB = Dealer


class Dealer(_GB):
    def __init__(self, **kw):
        super().__init__(**{**_GD, **kw})
