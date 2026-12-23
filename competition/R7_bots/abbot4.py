"""JSv08 (Round 7) - built from a real diagnostic, not a guess. A 2-bot, 80-interval head-to-head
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
import math
import re
import time as _t
from collections import deque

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

# Reconciled MM7 fair values, embedded for standalone organizer submissions.
MM7_FAIR_SIGMA = [0.011778315701661261, 0.012893447122760719, 0.005860347538643628, 0.01070464761657009, 0.014192619517758371, 0.00995335746579214, 0.008606402168104791, 0.01381479618909617, 0.008665032987859754, 0.008634591256876005, 0.009983280990280676, 0.009685618156005861, 0.010494236428558502, 0.011457677994645055, 0.010045718092407206, 0.011434951416549884, 0.006087066359540854, 0.009060315285147724, 0.006119700574147899, 0.01041538972606157, 0.0062892887653027635, 0.00760975776375303, 0.010725774774819445, 0.010643531977810653, 0.014528817565554988, 0.009999381630627014, 0.006556545106921152, 0.013206767349195781, 0.01383023912360693, 0.014642227816763758, 0.01199796637588543, 0.012980342781381412, 0.008518680396807036, 0.009283983515715978, 0.009009937937160246, 0.010216434207880468, 0.006121698389020145, 0.013990718435568126, 0.006575536556954143, 0.014967367656897127, 0.006776293339399753, 0.014569246374582633, 0.0073869861755709995, 0.011996304572514669, 0.013996306978585948, 0.011922375061860412, 0.012299629506904412, 0.008477448378050069, 0.014419697318587475, 0.0099165227129763]
MM7_FAIR_SETTINGS = {
    "basis_gain": 0.025,
    "basis_clip_bp": 4.0,
    "noise_floor_bp": 0.65,
    "base_precision": 2.0,
    "residual_cutoff_bp": 3.0,
    "impact_cap": 0.05,
}


class ReconciledMM7:
    """Estimate the settlement factors after removing observable exchange displacements."""

    def __init__(self, weights, tick, half_lives):
        self.weights = weights
        self.tick = tick
        self.sigma = np.array(MM7_FAIR_SIGMA)
        self.screen = None
        self.decay = np.exp2(-0.5 / np.maximum(half_lives, 0.1))
        self.broadcast = np.zeros(len(tick))
        self.basis = np.zeros(len(tick))
        self.base_count = weights.shape[1]
        self.base_rows = slice(self.base_count)
        self.formula_rows = slice(self.base_count, None)

    def estimate(self, screen, new_interval):
        if self.screen is None:
            self.screen = screen
            self.fair = self.weights @ screen[self.base_rows]
        base = self.fair[self.base_rows]
        relative = abs(screen[self.base_rows] - self.screen[self.base_rows]) / np.maximum(base, 1e-12)
        physical = new_interval or np.count_nonzero(relative > self.sigma * .045) >= 12
        self.fair = self.update(screen, self.screen, physical, self.fair)
        self.screen = screen
        return self.fair

    def update(self, screen, previous, physical, fair):
        cfg = MM7_FAIR_SETTINGS
        if not physical:
            self.broadcast += np.log(screen / previous)
            np.clip(self.broadcast, -cfg["impact_cap"], cfg["impact_cap"], out=self.broadcast)
            return fair

        self.broadcast *= self.decay
        clean = screen * np.exp(-self.broadcast - self.basis)
        anchor = clean[self.base_rows]
        projection = self.weights @ anchor
        uncertainty = np.maximum(self.tick / projection, cfg["noise_floor_bp"] / 10000)
        # A basket-wide displacement can otherwise be fitted as hundreds of
        # independent votes for the same spurious common factor.
        common = np.median(np.log(clean[self.formula_rows] / projection[self.formula_rows]))
        clean[self.formula_rows] *= np.exp(-common)
        design = self.weights / projection[:, None] / uncertainty[:, None]
        target = (clean / projection - 1) / uncertainty
        precision = np.ones(len(screen))
        precision[self.base_rows] = cfg["base_precision"]
        delta = np.zeros(self.base_count)
        # Get a second starting point from formulas alone, with a weak
        # direct anchor for factors with limited formula coverage.
        tentative = precision.copy()
        tentative[self.base_rows] = 0.04
        delta = self.fit(design, target, tentative, (6.0, 2.5), delta)
        delta = self.fit(design, target, tentative, (4.0, 2.5, 2.0, 1.5), delta, True)
        # A supported cluster of near-settlement marks can reject a large,
        # isolated direct-screen displacement rather than averaging it in.
        delta = self.fit(design, target, precision, (2.5, 1.75, 1.5), delta, True)
        base = np.maximum(anchor + delta, self.tick[self.base_rows])
        settlement = self.weights @ base
        discrepancy = np.log(screen / settlement) - self.broadcast - self.basis
        discrepancy[self.formula_rows] -= common
        cutoff = np.maximum(cfg["residual_cutoff_bp"] / 10000, 3 * uncertainty)
        # Reconcile material observed impact toward the current robust fit.
        # Clean screens and wholly unobserved pushes cannot seed this ledger.
        correction = np.sign(discrepancy) * np.maximum(abs(discrepancy) - 0.00012, 0)
        eligible = abs(self.broadcast) > 0.00030
        self.broadcast += np.where(eligible, np.clip(0.45 * correction, -.0008, .0008), 0.0)
        np.clip(self.broadcast, -cfg["impact_cap"], cfg["impact_cap"], out=self.broadcast)
        basis_clip = cfg["basis_clip_bp"] / 10000
        relative = discrepancy[self.formula_rows]
        self.basis[self.formula_rows] += cfg["basis_gain"] * np.where(
            abs(relative) <= cutoff[self.formula_rows], np.clip(relative, -basis_clip, basis_clip), 0)
        return settlement * np.exp(self.basis)

    @staticmethod
    def fit(design, target, precision, passes, delta, redescend=False):
        for cutoff in passes:
            residual = target - design @ delta
            standardized = abs(residual) / cutoff
            weight = (precision / (1 + standardized**2) if redescend
                      else precision / np.maximum(1, standardized))
            normal = design.T @ (weight[:, None] * design)
            delta = np.linalg.solve(normal, design.T @ (weight * target))
        return delta


class FairEstimator:
    """Robust cross-sectional estimate of the 50 base fairs from the 250 formula screens."""

    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=6,
                 adaptive_sig_f=True, adapt_lo=0.5, adapt_hi=4.0, regime_adapt=False):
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

    def estimate(self, px, bcol):
        """px: all 300 screens. Returns (fair[300], impact[300]); impact = ln(screen/fair), + means screen too high."""
        Sb, Sf = px[bcol], px[self.fm]
        if self.regime_adapt:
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
        vol_bonus_bps=2.0, min_margin_bps=0.0, inv_bps=1.5,
        bin_lo=-30.0, bin_hi=70.0, bin_step=2.0, forget=0.9995, prior_w=3.0,
        use_events=True, event_infl=1.0,
        ovl_on=True, ovl_exit=0.5, ovl_buffer=3.0, ovl_nmax=20, ovl_cap_frac=0.8,
        ovl_cool_ticks=10, ovl_stop_iv=8, ovl_shrink=1.2, ovl_max_trades=60,
        ovl_fade=0.0, fade_cap=30.0, fade_quiet=3,
        inv_lin=False, quote_budget_s=0.55, ovl_budget_s=0.25,
        ovl_limit_bps=2.0, pen_hi=5.0, pen_cap_frac=0.6, vb_neg=0.4, vb_pos=3.0, vb_pos_pnl=2000.0, ev_widen_bps=0.0,
        fast_ovl=False, fast_tol_bps=3.0, ev_cap_frac=0.5, ev_expo=0.25, ev_flatten=False,
        fair_guard=1.0, adaptive_sig_f=True, vb_informed_mult=0.0, regime_adapt=False, vb_safe_mult=7.0,
        vb_safe_floor_pnl=0.0, vb_safe_ramp_pnl=15000.0,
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
        self.ev_masks = []
        self.ovl_fast_pv = None                # price version whose overlay already ran from on_market
        if not self.fast_ovl:
            # no on_market callback at all: the runner calls every defined callback, and each call delays this
            # dealer's reaction (first come, first served on the exchange)
            self.on_market = None
        self.last_ovl_iv = {}                  # product -> interval of our last overlay trade (fade skips our own impact)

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
                      "skipped_nosurplus": 0, "hits_done": 0}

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
        self.prod_groups = [[(k, self.G[k, i]) for k in range(ng) if self.G[k, i] != 0.0] for i in range(n)]
        half = np.array([6.0 if P[p].get("impact_half_life") is None else P[p]["impact_half_life"]
                         for p in names], dtype=float)
        self.est = ReconciledMM7(self.W, self.tick, half)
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
            fair = self.est.estimate(px, iid != self.iid)
            imp = np.log(np.maximum(px, 1e-6) / fair)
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
                              "bucket": bucket}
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

    def _drift(self):
        """Base drift vector D (expected log move of each independent over the remaining windows) and product drift."""
        if self._dr_key == self._tk_key and self._dr is not None:
            return self._dr
        self._finish_old()
        D = np.zeros(self.nbase)
        n = len(self.r_j)
        if n:
            X = np.array(self.c_x)[self.r_c]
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
            a0 = self.prior_w * self.p0
            p = (self.wins[b] + a0) / (self.trials[b] + self.prior_w)
            self.pcurve[b] = np.clip(_pava_dec(p, self.trials[b] + self.prior_w), 0.0, 0.995)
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
            c_inv = np.where(incr, self.inv_bps * uu, -0.5 * self.inv_bps * uu)
            reserve = -g_bps + c_inv + self.min_margin
            if self.ev_widen_bps > 0.0 and self.ev_masks:
                ivn = self.iid or 0
                for F, L, mk in self.ev_masks:
                    if F - 1 <= ivn <= L:
                        reserve = reserve + self.ev_widen_bps * mk[ii]
            vb = self.vb
            pnl_now = None
            if self.vb_neg is not None or self.vb_pos is not None or self.vb_safe_mult != 1.0:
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
            if self.vb_informed_mult != 1.0 or self.vb_safe_mult != 1.0:
                role = bk // 9
                if self.vb_safe_mult != 1.0:
                    # ramp the non-informed bonus multiplier from 1.0 (no push) up to vb_safe_mult (full push)
                    # as a function of PnL already banked THIS session -- only spend margin we've actually
                    # earned, rather than a flat push regardless of how thin our lead over rivals might be.
                    span = max(self.vb_safe_ramp_pnl - self.vb_safe_floor_pnl, 1e-9)
                    frac = min(1.0, max(0.0, (pnl_now - self.vb_safe_floor_pnl) / span))
                    safe_mult_eff = 1.0 + (self.vb_safe_mult - 1.0) * frac
                else:
                    safe_mult_eff = 1.0
                vb_row = np.where(role == 0, vb * self.vb_informed_mult, vb * safe_mult_eff)
                sur = (base + vb_row[:, None]) * Pm
            else:
                sur = (base + vb) * Pm
            bi = np.argmax(sur, axis=1)
            mu_star = self.mu[bi]
            val = sur[np.arange(len(bi)), bi]
            self._trace_decisions = {oid: dict(reason="economic_pass", fair=rec["ref"],
                floor=rec["ref"] * (1 + sc[k] * reserve[k] / 1e4),
                inventory=float(pos[ii[k]])) for k, (oid, rec) in enumerate(oo)}
            cands = []
            for k, (oid, rec) in enumerate(oo):
                if val[k] <= 0.0:
                    self.stats["skipped_nosurplus"] += 1
                    continue
                self._trace_decisions[oid]["reason"] = "capacity"
                cands.append((float(val[k] * q[k] * rec["ref"]), oid, rec, float(mu_star[k]), float(s_pos[k])))
            cands.sort(key=lambda c: -c[0])
            acc_up, acc_dn = np.zeros_like(pos), np.zeros_like(pos)
            ghi_w, glo_w = ghi.copy(), glo.copy()
            self.cur_open = {}
            for _, oid, rec, mu, s in cands:
                if _t.perf_counter() - t0 > self.quote_budget_s:   # speed guard: best-value quotes already placed
                    self.stats["time_cut"] = self.stats.get("time_cut", 0) + 1
                    break
                i = rec["i"]
                ok = True
                if s > 0:
                    if up[i] + acc_up[i] + s > self.cap_long[i]:
                        ok = False
                elif dn[i] + acc_dn[i] + s < -self.cap_short[i]:
                    ok = False
                gd = []
                if ok:
                    for kk, w in self.prod_groups[i]:
                        d_hi = w * s if (w > 0) == (s > 0) else 0.0
                        d_lo = w * s if (w > 0) != (s > 0) else 0.0
                        if (d_hi > 0 and ghi_w[kk] + d_hi > self.g_cap[kk]) or (d_lo < 0 and glo_w[kk] + d_lo < -self.g_cap[kk]):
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
                return trades[:200]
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
            self.stats["max_hedge_ms"] = max(self.stats["max_hedge_ms"], (_t.perf_counter() - t0) * 1000.0)
            return trades[:200]
        except Exception:
            self.stats["errors"] += 1
            return []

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
            items = []
            for t in trades[:200]:
                it = {"product_id": str(t[0]), "side": t[1], "quantity": float(t[2])}
                if len(t) > 3 and t[3] is not None:
                    it["limit_price"] = float(t[3])
                items.append(it)
            return [{"type": "trades", "trades": items}]      # one batched message (never one per product)
        except Exception:
            self.stats["errors"] += 1
            return None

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
        for j in order:
            if _t.perf_counter() - t_ovl > self.ovl_budget_s:     # speed guard
                break
            fj = float(f_bps[j])
            if abs(fj) < thr:
                break
            if not self.tradable[j] or self.tick_g - self.last_ovl.get(int(j), -10 ** 9) < self.ovl_cool:
                continue
            side = 1.0 if fj > 0 else -1.0
            prem = 0.0 if self.ovl_fade else float(np.clip(side * self.imp[j] * 1e4, -3.0, 20.0))
            k = max(100.0, float(self.liq[j]))
            net = abs(fj) - self.ovl_buffer - prem
            n = math.floor(k * (net / (1.0 + self.ovl_exit) - float(self.fee_bps[j])) / 1e4)
            n = min(n, self.ovl_nmax)
            if side > 0:
                n = min(n, math.floor(fr * self.cap_long[j] - (up[j] if wc is not None else pos[j])))
            else:
                n = min(n, math.floor(fr * self.cap_short[j] + (dn[j] if wc is not None else pos[j])))
            if n < 1:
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
        return trades


# Local R7 APEX/FADE candidate. Original jsv08 engine above is preserved verbatim
# as text except newline normalization. Source provenance is recorded in the protocol.
from rfq.sdk import impact_fill_price as _exact_fill

_JSVDealer = Dealer


class _FillEnvelope:
    """Every subset of live RFQs and pending exchange fills must fit the limits."""
    def __init__(self, dealer, portfolio, include_quotes=True):
        self.d = dealer
        self.lo = dealer._vec_pos(portfolio)
        self.hi = self.lo.copy()
        reservations = list(dealer.unres.values())
        if include_quotes:
            reservations += list(dealer.cur_open.values())
        reservations += dealer.pending_legs
        for item in reservations:
            i, change = item[:2]
            self.lo[i] += min(0., change)
            self.hi[i] += max(0., change)

    def allowed(self, i, change, commit=False):
        d = self.d
        old_lo, old_hi = self.lo[i], self.hi[i]
        lo, hi = old_lo + min(0., change), old_hi + max(0., change)
        if hi > max(old_hi, d.cap_long[i]) + 1e-8:
            return False
        if lo < min(old_lo, -d.cap_short[i]) - 1e-8:
            return False
        for g, w in d.prod_groups[i]:
            weights = d.G[g]
            if d.gross_groups[g]:
                old = float(abs(weights) @ np.maximum(abs(self.lo), abs(self.hi)))
                new = old + abs(w) * (max(abs(lo), abs(hi)) - max(abs(old_lo), abs(old_hi)))
            else:
                a = float(np.minimum(weights * self.lo, weights * self.hi).sum())
                b = float(np.maximum(weights * self.lo, weights * self.hi).sum())
                old = max(abs(a), abs(b))
                a += min(w * lo, w * hi) - min(w * old_lo, w * old_hi)
                b += max(w * lo, w * hi) - max(w * old_lo, w * old_hi)
                new = max(abs(a), abs(b))
            if new > max(old, d.g_cap[g]) + 1e-8:
                return False
        if commit:
            self.lo[i], self.hi[i] = lo, hi
        return True


class Dealer(_JSVDealer):
    """APEX quote optimizer + jsv fair recovery/learning + exact-cost FADE."""
    def __init__(self, fade_weight=.8, alpha_weight=.8, volume_bonus=1.5,
                 customer_prior=40., **kwargs):
        defaults = dict(ovl_fade=fade_weight, ovl_shrink=alpha_weight,
            vol_bonus_bps=volume_bonus, vb_neg=min(.4, volume_bonus),
            vb_pos=volume_bonus, vb_safe_mult=1., cap_mult=1.4,
            soft_frac=.9, ovl_nmax=20, ovl_max_trades=8,
            ovl_cool_ticks=6, ovl_buffer=2., ovl_exit=.5,
            prior_n=customer_prior, prior_x_inf=.5, prior_x_wrong=.5,
            ev_flatten=True, fair_guard=1., adaptive_sig_f=True)
        defaults.update(kwargs)
        super().__init__(**defaults)
        self.pending_legs = []
        self.own_log_impact = None
        self.last_clock_time = None
        self.clock_iid = None
        self.interval_started = None
        self.physical_tick = 0
        self._portfolio = None
        self.seen_results = set()
        self.errors = 0

    def _setup(self, market):
        super()._setup(market)
        specs = market['products']
        self.fee_rate_exact = np.array([float(specs[p].get('fee_rate', 0.)) for p in self.names])
        self.fee_unit_exact = np.array([float(specs[p].get('fee_per_unit', 0.)) for p in self.names])
        self.mult_exact = np.array([float(specs[p].get('multiplier', 1.)) for p in self.names])
        self.half_life = np.array([max(.01, float(specs[p].get('impact_half_life', 10.))) for p in self.names])
        groups = market.get('groups') or []
        # SDK preserves group order; confirm matrices before applying gross semantics.
        self.gross_groups = np.array([g.get('measure') == 'gross' for g in groups], bool)
        if len(self.gross_groups) != len(self.G):
            self.gross_groups = np.zeros(len(self.G), bool)
        self.own_log_impact = np.zeros(len(self.names))

    def _tick(self, market):
        now = _t.monotonic()
        iid = int(market.get('interval_id') or 0)
        if self.clock_iid != iid:
            self.clock_iid = iid
            self.interval_started = now
        seconds = float(market.get('interval_seconds') or 5.)
        phase = min(9, max(0, int((now - self.interval_started + 1e-6) / (seconds / 10.))))
        physical = max(0, (iid - 1) * 10 + phase)
        if self.own_log_impact is not None and self.last_clock_time is not None:
            elapsed = max(0., now - self.last_clock_time)
            self.own_log_impact *= np.exp(-math.log(2.) * elapsed / self.half_life)
        self.last_clock_time = now
        super()._tick(market)
        self.physical_tick = physical
        self.pv = physical
        self.tick_g = physical
        self.iv_pv0[iid] = max(0, (iid - 1) * 10)

    def _tick_in_iv(self, market):
        return self.physical_tick % 10

    def quote(self, orders, market, portfolio):
        self._portfolio = portfolio
        if self.pending_legs and not getattr(self, "_r7_quote_pending", False):
            self._trace_decisions = {o["order_id"]: {"reason": "hedge_pending"} for o in orders}
            return {o['order_id']: None for o in orders}
        out = super().quote(orders, market, portfolio)
        if not self.ready:
            return out
        ledger = _FillEnvelope(self, portfolio, include_quotes=False)
        # Preserve APEX's modeled-surplus ordering when filtering the final batch.
        for oid, (i, change) in list(self.cur_open.items()):
            if not ledger.allowed(i, change, True):
                out[oid] = None
                self.cur_open.pop(oid, None)
        for oid, price in out.items():
            if price is not None and oid in self._trace_decisions:
                self._trace_decisions[oid].update(reason="quote", price=price)
        return out

    def hedge(self, market, portfolio):
        self._portfolio = portfolio
        if self.pending_legs:
            return []
        if market.get('closing'):
            now = _t.monotonic()
            if getattr(self, '_closing_attempt_time', None) == now:
                return []
            self._closing_attempt_time = now
            # The base strategy latches closing before seeing its acknowledgement.
            # Retry from confirmed inventory once per physical clock tick.
            self.closing_done = False
            self.last_hedge_pv = -1
        trades = super().hedge(market, portfolio)
        # Closing repairs also reserve their actual submitted quantities.
        self.pending_legs = [(self.ix[t[0]], float(t[2]) * (1 if t[1] == 'BUY' else -1)) for t in trades]
        return trades

    def _overlay(self, pos, wc=None, limit_tol_bps=None):
        if self._portfolio is None or self.pending_legs:
            return []
        ledger = _FillEnvelope(self, self._portfolio)
        _, pd = self._drift()
        # Fade the rival residual after subtracting our own decaying execution impact.
        own_bps = self.own_log_impact * 1e4
        rival_bps = np.clip(self.imp * 1e4 - own_bps, -self.fade_cap, self.fade_cap)
        signal_bps = pd * 1e4 * self.ovl_shrink - self.ovl_fade * rival_bps
        trades = []
        for j in np.argsort(-abs(signal_bps)):
            if len(trades) >= self.ovl_max_trades:
                break
            if not self.tradable[j] or self.physical_tick - self.last_ovl.get(int(j), -100000) < self.ovl_cool:
                continue
            edge = float(signal_bps[j])
            if abs(edge) <= self.ovl_buffer:
                continue
            side = 'BUY' if edge > 0 else 'SELL'
            sign = 1 if edge > 0 else -1
            best = None
            # Exact SDK book/fee estimates replace the ancestor's approximate sizing.
            for lots in range(1, int(self.ovl_nmax) + 1):
                qty = lots * self.lot[j]
                change = sign * qty
                if not ledger.allowed(j, change):
                    continue
                fill = _exact_fill(float(self.px[j]), side, qty, self.liq[j], self.lot[j])
                book = max(0., sign * (fill - self.px[j]))
                fee = fill * self.fee_rate_exact[j] + self.fee_unit_exact[j] / self.mult_exact[j]
                reserve = self.px[j] * (self.ovl_buffer + (limit_tol_bps or 0.)) / 1e4
                inventory = self.inv_bps * self.px[j] / 1e4 * max(0., sign * pos[j]) / max(self.cap_long[j] if sign > 0 else self.cap_short[j], 1.)
                net = abs(edge) * self.px[j] / 1e4 - (1. + self.ovl_exit) * (book + fee) - reserve - inventory
                value = net * qty * self.mult_exact[j]
                if net > 0 and (best is None or value > best[0]):
                    best = (value, qty, fill)
            if best is None:
                continue
            _, qty, fill = best
            ledger.allowed(j, sign * qty, True)
            limit = fill * (1. + sign * (limit_tol_bps or 0.) / 1e4)
            trades.append((self.names[j], side, float(qty), float(limit)))
            self.last_ovl[int(j)] = self.physical_tick
            self.stats['ovl_trades'] += 1
            self.stats['ovl_lots'] += int(qty / self.lot[j])
        return trades

    def on_fill(self, fill, portfolio, exchange):
        if not self.ready or fill.get('source') != 'exchange':
            return
        j = self.ix[fill['product_id']]
        sign = 1 if fill['side'] == 'BUY' else -1
        self.own_log_impact[j] += sign * float(fill['quantity']) / self.lot[j] / self.liq[j]

    def on_ack(self, ack):
        # The SDK assigns action IDs after hedge returns; only one batch is in flight.
        # Quote acks have no execution fields. POSITION_LIMIT and STALE_PRICE
        # are exchange-only codes in the official Engine; HALTED is ambiguous.
        identifier = ack.get('action_id')
        seen = getattr(self, '_exchange_acks', None)
        if seen is None:
            seen = self._exchange_acks = set()
        if ack.get('duplicate') or (identifier is not None and identifier in seen):
            return
        terminal = ('executions' in ack or 'execution' in ack or
                    ack.get('code') in ('STALE_PRICE', 'POSITION_LIMIT'))
        if terminal:
            if identifier is not None:
                seen.add(identifier)
            # Fills/portfolio updates precede this callback, including partial batches.
            # All accepted and rejected legs of this batch are now resolved.
            self.pending_legs = []

    def on_customer_result(self, result):
        oid = result.get('order_id')
        if oid in self.seen_results:
            return
        self.seen_results.add(oid)
        self.cur_open.pop(oid, None)
        super().on_customer_result(result)


# Frozen grid-selected parameters for abifin5.
_AbifinBaseDealer = Dealer
class Dealer(_AbifinBaseDealer):
    def __init__(self, **kwargs):
        params = {'fade_weight': 1.0, 'alpha_weight': 0.6, 'volume_bonus': 2.0}
        params.update(kwargs)
        super().__init__(**params)


_R7_BOT = 5
_R7_SETTINGS = {'availability': True, 'hold_pending': True}
_R7_CALIBRATION = {'coefficients': [[0.0, 0.0, 0.02211102262945731], [-0.021493997543927043, -0.010746998771963551, 0.030746721075358103], [0.02283932187911069, -0.0950940416389862, 0.04035718348793189], [0.125543834296135, -0.12244018915196803, 0.05040244986387065], [-0.060237768607200204, 0.07669522992818815, 0.03334461099347044], [-0.0485006565166329, 0.07835367132167767, 0.018796236446203495], [-0.02586333171181083, 0.01933900166662211, 0.04303407575315595], [-0.01399077722371254, 0.0027171792614652307, 0.00581453730827033], [-0.02246225212040379, -0.0394700686804789, 0.0062636541798299855], [-0.00016251442332751787, -0.00028102906570973667, -0.0007173521895539848]], 'rmse_bps': [76.0550636828029, 71.41029216970583, 66.10260816630549, 60.43745293533847, 54.8667350943471, 50.14579279747486, 42.790724056993305, 34.2017630468028, 25.02611796208677, 1.6003158696206818], 'product_rmse_bps': {'K001': [[134.66418766066013, 134.66418766066013], [118.28314652622132, 118.61164465884524], [104.10060749813425, 104.60733674386016], [108.04734007853557, 108.9719943754695], [85.60507936131651, 85.93997226516294], [67.1612689982772, 67.13526963323149], [54.930703013626896, 55.007593661183236], [48.581424713234185, 48.508805744798835], [37.15074305503117, 36.73258620205027], [1.3522642554998048, 1.3512663347994893]], 'K002': [[138.37632305288577, 138.37632305288577], [111.04031190649735, 111.62425164212476], [99.64024427691422, 100.34693387088375], [89.23978565199401, 89.64597206822323], [73.22843013022316, 73.32195066487212], [63.99151379655817, 63.803359215609326], [48.89995037805749, 48.95177123078959], [42.178126628826774, 42.09133073870196], [38.74744594045899, 38.51344461624636], [1.1972929332554318, 1.1973501871093015]], 'K003': [[52.603271131856445, 52.603271131856445], [37.88681052686518, 38.2273331790841], [40.16879679773434, 40.19481782746329], [33.86870344625065, 33.59303215803678], [32.62605087126415, 32.549546214827416], [34.73482693655118, 34.80490448921288], [28.48265133928812, 28.538315086824706], [20.033074304226755, 19.982016929373717], [19.025026080458233, 18.660263359347493], [0.5881740846365853, 0.5870086894302988]], 'K004': [[113.1845010290374, 113.1845010290374], [98.73003447214205, 98.9313601593802], [102.33758287363085, 102.31089662791607], [84.70570746960598, 83.85023141456409], [81.9336419134003, 81.61071514007851], [70.21387017192284, 70.25882904748008], [67.76063405307815, 67.53883564971409], [45.05385071603709, 45.26196739617077], [38.21520409820958, 38.097640065158274], [0.7384139515751769, 0.7341574726177151]], 'K005': [[155.5750905157907, 155.5750905157907], [121.37968930381813, 122.06544150592654], [122.83614423178767, 123.21203632344482], [114.94461803404981, 115.06288304237312], [120.13501527568076, 119.84217085274543], [109.72828973731602, 110.02742801148933], [81.84393905591264, 82.07308575104571], [62.19318870969485, 62.28274235088165], [44.13526941229913, 44.30558615544331], [0.695320032227236, 0.694188490489631]], 'K006': [[70.38275039669108, 70.38275039669108], [77.72550478909646, 77.46084773386033], [60.73538646395877, 60.772242398929045], [63.82456198631964, 64.52590555134933], [64.88784803500135, 64.84623599682307], [55.27744490907454, 55.51180570911182], [52.925940061151344, 52.863944687113346], [44.613740900829846, 44.603706828932474], [37.023059804650586, 36.90670864669181], [0.939139831444084, 0.9400517859812749]], 'K007': [[88.77818857801834, 88.77818857801834], [79.79376994159604, 79.94391839990284], [73.09497345174665, 73.26184268955907], [67.35930294609338, 67.48995442316851], [59.49013827721114, 59.40909322957189], [49.11866684357607, 49.22453620390928], [43.41830508692043, 43.41571829887475], [41.70780334168336, 41.6069450474498], [28.15445400884475, 28.037681473352634], [0.6562163361055497, 0.6551408656689522]], 'K008': [[126.52400443326523, 126.52400443326523], [114.76198891777625, 114.92425047735365], [121.95797288617987, 121.68999013550012], [112.52234846110751, 111.9136190468148], [107.32562695662563, 107.35304533414771], [93.03938073249171, 93.21540205208103], [89.69592525489448, 89.5346029295362], [56.84119919439037, 57.0106311422813], [38.199846449472275, 38.37776694762793], [0.7463217434166848, 0.7461731635802205]], 'K009': [[102.4901451785178, 102.4901451785178], [94.66721971498185, 94.7950319516423], [93.12085381935539, 93.19060316872545], [86.66961448070991, 86.43466533160763], [82.51150607784852, 82.32879804635093], [78.13007621962743, 78.10740430114045], [65.34939207604286, 65.49288755322831], [48.68423945313567, 48.789228120184546], [30.452166812296316, 30.97484139763315], [0.38827223509799935, 0.3898637374358141]], 'K010': [[77.4028720076675, 77.4028720076675], [60.73707452573056, 61.034059050347935], [52.149488013799264, 52.52553766486014], [54.72125317868149, 55.43564259939495], [50.89506269509119, 50.9302727165599], [49.5071919412183, 49.52266367240797], [37.856102876432935, 37.89943084811274], [37.09548570626717, 37.00523904450025], [21.367569090673243, 21.66616791073069], [0.4430288369517561, 0.44278078069557036]], 'K011': [[107.81438894168367, 107.81438894168367], [111.91220275371029, 111.61589185894132], [103.51660596550242, 103.3784112654783], [94.60015119982873, 94.74611131646637], [89.01688905127332, 88.89187153015457], [71.35484047046444, 71.59301467276931], [57.137943469540275, 57.207809190312226], [40.87188741820699, 40.97549842317022], [25.73568087741017, 25.924571400709993], [0.6996148057898793, 0.7009701023865161]], 'K012': [[90.97290144355908, 90.97290144355908], [89.69045613420776, 89.63089568514698], [80.25867508284766, 80.38782945295061], [66.95572202754387, 66.61564686006464], [70.04643837986805, 69.80306905019579], [76.37933800251517, 76.18865678114166], [66.53696135396127, 66.65913188126684], [51.212361625189466, 51.32893625931722], [34.370618480186934, 34.794158621342], [0.8455523006944143, 0.8424917830126024]], 'K013': [[105.03177423900027, 105.03177423900027], [92.84453368724829, 93.02763193638813], [91.50080754085918, 91.65535745865428], [81.87701080081077, 81.52863836178048], [70.78174417278395, 70.73157735882116], [60.25439901834436, 60.38216200918852], [52.76291225953955, 52.84273710116439], [45.13358691158461, 44.92448042671141], [34.84129152057437, 34.750480880508974], [0.7787136987923414, 0.7789281643436125]], 'K014': [[61.9935216781555, 61.9935216781555], [59.104693062193526, 58.95296042745213], [58.77770921900025, 58.29673228219442], [50.78378606355122, 51.242773126633246], [53.37632102067525, 53.29725683814375], [57.41895169801711, 57.44860566679355], [56.13927233597262, 55.977341542235735], [56.10056219366999, 55.98092845064245], [32.84960445071772, 33.269226166550744], [0.8209297870007517, 0.8224623300132661]], 'K015': [[97.52620182725857, 97.52620182725857], [89.62120543130492, 89.7356079022532], [85.70222249091977, 85.73735624430746], [83.80569943507948, 84.18730171176936], [68.91955032702487, 69.19533779752597], [70.58157735328173, 70.4116956145445], [57.19572383593034, 57.28197831781196], [43.40682191871265, 43.48512406253579], [30.177241739857347, 30.216025211584462], [1.1596799490325596, 1.1602648110828198]], 'K016': [[116.27318504012908, 116.27318504012908], [109.12289481405459, 109.20382895260252], [97.93304617510844, 98.17763019060938], [93.06533305223871, 93.59214906260112], [81.14201926771302, 81.33226844130502], [73.095112797408, 73.00815220670998], [65.77034613361084, 65.74930334884615], [41.762005423046155, 41.952499576584906], [38.43308137475515, 38.30902116526061], [1.0680968853854902, 1.0676331030120187]], 'K017': [[52.65952192275334, 52.65952192275334], [41.77942017267419, 41.97688563148578], [38.49861235790886, 38.601010469959604], [37.31750066301695, 37.62009738451953], [33.97144410480465, 33.98460669599178], [34.52472726541698, 34.435740873057526], [22.022193565276755, 22.106416831798622], [28.80820235872103, 28.664066133422278], [17.134547672247976, 17.32258989334184], [0.6330572748518801, 0.6334238385354471]], 'K018': [[104.177088466996, 104.177088466996], [89.76868966068398, 90.0631140249639], [77.56705006659352, 78.01336081330169], [74.6901994359493, 75.47934392419917], [59.5312812842427, 59.71367825271119], [47.52220144112883, 47.335850448762535], [35.16722624336891, 35.17347954661282], [29.64299206715938, 29.49462707745812], [30.21923483038512, 29.870616437341745], [0.43143828711418253, 0.43088246886838244]], 'K019': [[51.51700972024772, 51.51700972024772], [49.124912003224786, 49.10125525136821], [40.01930103353571, 40.15237992592658], [39.27551816737996, 39.70228948277293], [32.56688482651763, 32.598238602328024], [29.26400379252647, 29.14724614672257], [26.2671131930429, 26.221808474704652], [29.928116735093568, 29.849916668937492], [17.432373519163953, 17.646480571608155], [0.4415561802819265, 0.44090563349730466]], 'K020': [[106.0270332023892, 106.0270332023892], [102.74033949976689, 102.74886323799568], [93.39842544125426, 93.51611221563651], [76.68467170425616, 76.30160837453043], [69.86691954454193, 69.59164742660808], [71.04692369264298, 71.01962018279299], [62.59785840751997, 62.624964858237654], [44.426130377353246, 44.53558162962241], [32.26494319144613, 32.59903774153073], [0.5321177266404832, 0.5316622909473524]], 'K021': [[62.17118794300103, 62.17118794300103], [64.76688241929388, 64.63576674613682], [58.23075054550915, 58.18554771253325], [54.19391037450255, 54.23491467372757], [58.44593759056574, 58.236921331656724], [44.81119047677263, 45.01842953143459], [37.03835277130093, 37.04386834688093], [27.74807434602533, 27.795376973327013], [20.793033790412924, 20.771665657006036], [0.3647234242051016, 0.3677224291064637]], 'K022': [[69.67977490249103, 69.67977490249103], [66.22706136829582, 66.26952333730877], [67.42947081821818, 67.3929918427987], [58.3375645872188, 58.07690538392851], [55.27010553684142, 55.06536605099482], [54.535660666653705, 54.4951577266251], [40.72135257319578, 40.88389322255205], [34.216967722624624, 34.14638601241207], [23.921831475427787, 23.896857404726624], [0.815878334090979, 0.8155491410981778]], 'K023': [[107.73841279633471, 107.73841279633471], [93.88688444056588, 94.17641023500579], [76.98623378805596, 77.31434274080662], [82.04285982663221, 83.02609341224738], [78.23436864389117, 78.27429479137776], [69.90918690048473, 70.02929017207792], [63.37238582480696, 63.38508977967689], [49.9492423892767, 50.019790717506034], [29.54183361718125, 29.889944674354645], [0.6016905919087998, 0.5964985230457747]], 'K024': [[96.30963283973695, 96.30963283973695], [90.01585628713572, 90.07511570457434], [86.21958935720852, 86.1749067511052], [60.37364465616466, 59.287733375930536], [58.708230151813204, 58.13345237740364], [57.40961359055485, 57.280154003471964], [58.962918758511975, 58.85773017229047], [54.76581030048492, 54.68736664928218], [32.0281232593593, 32.266977372275115], [0.321552054775619, 0.3212515187267366]], 'K025': [[88.84558205640344, 88.84558205640344], [87.42842190809172, 86.97918835260745], [86.06863406865588, 85.21126391976466], [73.15506561628644, 72.31199424460202], [79.59090281476709, 79.60795884198518], [77.4018283872946, 77.58591074600726], [67.86347288856133, 67.86166243991022], [51.773793667394834, 51.80957083830558], [34.74520541542973, 34.59479248919482], [0.9789437224164655, 0.9786788595922837]], 'K026': [[88.48897271804123, 88.48897271804123], [83.96035298582979, 83.9172900765146], [83.96799730215538, 83.66093878042969], [81.21411113273973, 81.04958595298201], [75.87340122364145, 76.03527932824616], [56.01565209952434, 56.20068354185834], [50.9250329560809, 50.75951361221622], [47.62630583883522, 47.5574202303826], [34.32759477631723, 34.29065252571726], [0.633025774630484, 0.6353126841378376]], 'K027': [[66.79401995960725, 66.79401995960725], [70.22473789243449, 70.05606656773385], [66.47934982025909, 66.3368274628394], [66.95036475681076, 67.074916150275], [66.13563390653357, 66.1786603116926], [60.075843852163935, 60.19428183011932], [52.451588770447714, 52.51819750393464], [45.34709300531459, 45.38206433924882], [22.67674823418937, 23.410897391035224], [1.630810052505101, 1.6332467822367462]], 'K028': [[75.19761574770875, 75.19761574770875], [76.08648910566244, 75.80051402132459], [74.27066168431516, 73.85261695327608], [69.09475112771322, 69.51198356288285], [60.723827390527575, 60.736064805510544], [47.23675252969429, 47.369071375485085], [55.29510951328854, 55.06341008640095], [53.13015718953937, 53.00048383248819], [47.29341636498846, 46.91290165373669], [0.6609076915350119, 0.6595915844332361]], 'K029': [[143.19332971058498, 143.19332971058498], [152.06958096684062, 151.69821629582532], [150.10545944692907, 149.5432877572927], [129.34242927871745, 127.73905169590701], [105.46661035900127, 105.48229456241197], [88.66763572412108, 88.3872212381297], [80.05082828189727, 79.86055289755606], [50.23856126809289, 50.43793317017961], [31.07247458523477, 31.267196874192354], [1.5361364784852956, 1.535248570416172]], 'K030': [[134.35382281739072, 134.35382281739072], [127.43710044476047, 127.3992640608057], [112.02964740745873, 112.2355175543541], [97.57124886486517, 97.47913092033069], [92.71089655495582, 92.26424484226828], [89.47143753291365, 89.28635782921762], [72.08656268801302, 72.22329094376612], [58.546241716046325, 58.553726675048935], [39.921071304652195, 39.96680798371206], [0.6340853327938221, 0.6340698606242724]], 'K031': [[124.23540601211442, 124.23540601211442], [115.94537252799044, 116.06740934814736], [113.72636567278977, 113.81446919982618], [100.78330461302201, 100.79836947550282], [87.65031348052612, 87.8267176599409], [86.51950032570613, 86.48211762962016], [69.32137363838798, 69.46246025431942], [50.575744766445276, 50.7097418986861], [39.1629618871614, 39.08198115193144], [1.1858848211226098, 1.1895703504801836]], 'K032': [[146.22196487895462, 146.22196487895462], [136.22935252587578, 136.38659067318463], [124.67504470306488, 124.90612774306102], [118.56545132028346, 118.69441188720258], [101.20983685279188, 101.4847826113184], [89.42964226483319, 89.30514758043898], [75.81206530748425, 75.90906374472956], [48.42623107692694, 48.63423225588515], [31.464921373557285, 31.401651237839143], [0.5738076415243352, 0.577823935735435]], 'K033': [[88.88951746970837, 88.88951746970837], [83.9507604109092, 83.99632791369568], [64.26429821928633, 64.61168015299957], [55.173638757471586, 55.39282456350475], [44.18903020724986, 44.06458786884787], [49.6916199243669, 49.596824540970985], [42.38273520881376, 42.43443208060222], [27.972774889401588, 28.065183951155877], [22.314920860988444, 22.061570719466083], [0.41265704180391705, 0.41044076154278913]], 'K034': [[108.34810810884719, 108.34810810884719], [95.91415984340743, 96.15064041407426], [81.6768032277831, 82.12783753073161], [79.31856416892069, 79.95840190520701], [66.88326552548124, 66.99665101769152], [62.5769849017289, 62.39508606140447], [53.861986208544, 53.82204311979451], [37.00400193709981, 37.09785650915884], [25.957422345074235, 26.046035705636378], [0.6319863767694399, 0.6337528950619846]], 'K035': [[91.3400960024488, 91.3400960024488], [78.60573674977617, 78.75040862581142], [75.15713881172744, 75.33032763639787], [66.68905557824732, 66.56880011683525], [58.12228484415471, 58.135199693983644], [52.26255969602629, 52.15586022248572], [39.12344883777502, 39.19290495239986], [28.57689353603403, 28.62895350794486], [23.786444388483034, 23.527377730548455], [0.9156479148359346, 0.9153443459958979]], 'K036': [[84.93674865262224, 84.93674865262224], [91.94794997997943, 91.64960677186372], [81.54956217428423, 81.47429432797237], [71.76957419088305, 71.6822848854734], [70.00512366346668, 69.79002796358627], [75.93921657668139, 75.85596753745747], [73.43902701424017, 73.44308659704757], [49.98828152011557, 50.08135250590804], [25.79611186379639, 25.95026052983038], [0.6535906891813075, 0.6527341415354794]], 'K037': [[70.70626171020514, 70.70626171020514], [63.78767300042508, 63.910037825383284], [59.604115887200614, 59.70310033662837], [50.68232775626221, 50.630373190966345], [40.87889107713087, 40.92836674977648], [37.92810452308138, 37.79051787594549], [30.522172511933626, 30.542963504179934], [23.192511112448802, 23.195763508758308], [22.623986312812544, 22.428557071607276], [1.1871835436091855, 1.1874090764641996]], 'K038': [[138.86057132490583, 138.86057132490583], [133.30171609441064, 133.32742710212494], [124.9478816257568, 124.94123379770473], [106.5402445555537, 106.34387797913547], [92.99604864763923, 93.01835779041112], [65.49659698277297, 65.39104862880137], [66.56140891706934, 66.21689844484098], [45.9933371594808, 46.027314816113325], [35.33885493401652, 35.19331251198449], [0.9737423934970312, 0.9787584117223985]], 'K039': [[64.87197712241822, 64.87197712241822], [68.89579216682036, 68.7268182530592], [57.92832968197285, 58.01140084372239], [53.38501939729979, 53.46680207679017], [46.7203423180297, 46.74077632749179], [41.68253900251914, 41.613624908772856], [35.86475339282302, 35.881671198325826], [37.427131625195486, 37.324212800717056], [28.4400418741188, 28.482926792575718], [0.771590349490024, 0.7678891510321819]], 'K040': [[167.21331028179526, 167.21331028179526], [154.22557289598345, 154.34248448758598], [130.1862267908984, 130.46472040125985], [102.27341498821943, 102.40234016236056], [91.79272412906347, 91.8526774861513], [78.68631954486676, 78.69881540517254], [76.60453407494425, 76.36642574211164], [46.24423345777059, 46.332960795049146], [39.39931413242277, 38.183891637626935], [0.7202142848530966, 0.7208409721512209]], 'K041': [[65.87313512367702, 65.87313512367702], [59.3004133531108, 59.42650410625057], [52.57202244458886, 52.77881321025738], [50.347736459230845, 50.57980010487765], [37.345349196523564, 37.46793513323558], [40.22264567100772, 39.99767059635062], [35.338886270980524, 35.3233390150989], [28.675832885502533, 28.674290706595166], [22.819635154807024, 22.791707315955517], [0.8965715046615513, 0.8953039308581098]], 'K042': [[156.93167703339924, 156.93167703339924], [144.5062323382143, 144.564658737674], [140.811809205199, 140.8496144045249], [118.6416873491312, 117.70610562751183], [103.97233073257172, 104.11924889637926], [75.93421515764899, 75.86799464230508], [51.11167048641341, 51.11332087699285], [47.503883415808346, 47.3573026452799], [45.99532286575917, 45.29433579761566], [2.0963215395909103, 2.094465603285526]], 'K043': [[94.80218165222495, 94.80218165222495], [88.85163845711101, 88.92368923956032], [79.89245792653342, 80.08226173363423], [71.23785940404616, 71.2064061834224], [62.73041684140397, 62.852451699757815], [54.07393347408754, 54.01660893981343], [46.30956563065915, 46.32113315049238], [38.48309869114953, 38.522077002952855], [22.62037967853265, 22.81608800853999], [1.0919784283785663, 1.0901762489388478]], 'K044': [[117.65127487725947, 117.65127487725947], [118.81986341271637, 118.67659131365137], [114.85866438347931, 114.5453153933418], [104.43424330392071, 104.04296841701924], [79.43773606362646, 79.7115361642743], [56.5702308922403, 56.617968311750204], [55.69214960493764, 55.44015027136817], [45.89949583190771, 45.82213253920574], [34.095817925045345, 33.972376790584335], [0.7618112638698329, 0.7644583259630421]], 'K045': [[55.699335419284566, 55.699335419284566], [70.64483946135888, 69.93656093925856], [69.69920795505051, 68.91691404505693], [70.00801757464318, 70.14671354112114], [81.51640890009777, 81.49032678917146], [83.39752456684826, 83.69508027144167], [80.48111105186939, 80.46193550661559], [61.949651817194194, 61.93188522591276], [47.940519496952234, 47.336293930325915], [0.3096493842770405, 0.3067900105683196]], 'K046': [[100.28596183974886, 100.28596183974886], [98.78596417672144, 98.69888729036316], [73.57990545815497, 73.95616882416923], [76.60267682407896, 77.97862831702813], [63.712889042254794, 64.01251652153532], [62.332817993393334, 62.54016005063251], [61.04044884516939, 61.02181143663566], [44.0331032542531, 44.130792908860556], [42.332603316419366, 42.00094464076689], [0.6086512036015526, 0.6104803673833212]], 'K047': [[127.10488379436049, 127.10488379436049], [130.98798348520157, 130.72375000209496], [120.6072457361317, 120.45037697605363], [112.48710409429678, 112.31517675262604], [102.49594211547749, 102.58854053072125], [97.08166085460047, 97.04889821302581], [83.58493982188631, 83.68283782878052], [63.56740437390591, 63.685724684433985], [43.96603659826127, 44.27757487353072], [0.9521788114069082, 0.9482163077264684]], 'K048': [[63.410734049497194, 63.410734049497194], [65.97363824065864, 65.85092272057135], [70.12287205623161, 69.8113445581391], [57.39645269521281, 56.72508199440665], [41.23275511483876, 41.3709544171972], [37.30637000768393, 36.98541118242742], [29.458627227533825, 29.372462907786677], [29.51734896796516, 29.37792995220736], [19.31485403045834, 19.08576446091176], [1.030044916020026, 1.0283832621108882]], 'K049': [[126.59887409863944, 126.59887409863944], [116.81243172578085, 116.66092019422685], [113.54006960405462, 113.11473009831356], [118.95255635592623, 119.42358360707941], [105.58881382860837, 106.02196774913503], [109.00274753220644, 108.88594255238607], [62.997526120780805, 63.610835291368666], [59.16248101396222, 59.03818511942293], [51.870174906286756, 51.6739952820915], [0.7172719453013513, 0.7184436816214066]], 'K050': [[103.15427487632007, 103.15427487632007], [91.16197397511654, 91.37697197006833], [85.12854793502093, 85.41616815232643], [72.3295269017934, 72.18472730822785], [76.94485020467063, 76.55705557745647], [51.69947389108906, 51.98705747998489], [47.763363748700435, 47.68700261165455], [44.53966712517113, 44.50497375806947], [33.510794453845605, 33.50377504252538], [1.545020238397644, 1.545976247692676]], 'K051': [[88.61757372773971, 88.61757372773971], [83.6688047766684, 83.71437238999209], [64.03558834768957, 64.38068866214465], [54.93672407873788, 55.15391986411406], [44.187278909944965, 44.05897095844568], [49.65393317542312, 49.56569307549538], [42.423940393696604, 42.474907039390835], [28.05120430367451, 28.14334578020137], [22.506750751530003, 22.250132701696106], [1.0396133260982812, 1.0396177280372143]], 'K052': [[61.55818851626708, 61.55818851626708], [58.267477320385275, 58.12369561291447], [58.045444990416094, 57.56442066462993], [50.45069293094508, 50.948110839699275], [53.13120381896505, 53.05865170428941], [56.77979720747103, 56.81893020049415], [55.757035153512476, 55.588184101328174], [55.91844063371766, 55.79603567795484], [32.50650490956373, 32.92746785728356], [1.6993880056722366, 1.6977334565598334]], 'K053': [[73.3288065602119, 73.3288065602119], [68.51433628853995, 68.56925896720244], [51.96153961721876, 52.255796156874325], [44.78356976164754, 45.001383596368136], [37.316204521278266, 37.21590563992579], [41.646453979168776, 41.58358657493233], [34.54317371679671, 34.59924249039479], [23.18843997192275, 23.24915297058589], [20.18573372525928, 19.95623607209999], [1.4126106069466187, 1.4147262729588732]], 'K054': [[117.53661368801878, 117.53661368801878], [106.9018296251742, 107.02873981416671], [95.36853133641199, 95.66983494232507], [78.52924040719644, 78.23193446552611], [68.39964127581437, 68.01198824113816], [68.60275398417008, 68.3013173044606], [56.81137068700512, 56.8673464915185], [46.09711157580743, 46.094525592646434], [32.485203584872096, 32.4471288803497], [1.401573529184435, 1.4023685261264225]], 'K055': [[61.854375938109804, 61.854375938109804], [57.200119081883805, 57.26693412953856], [49.12213013958302, 49.31343878246758], [34.363740916290254, 33.76076352972323], [34.56499794746066, 34.313656854830484], [37.950954767353444, 37.78456045355622], [37.11056393588367, 37.11750352983671], [32.28018811744502, 32.26564286570814], [22.215819505689794, 22.387495002116687], [1.8345239699894014, 1.8334152543768019]], 'K056': [[65.04974198418873, 65.04974198418873], [60.4752925232466, 60.523731776801206], [52.310814108367964, 52.515347016352024], [38.693858161106455, 38.17382464870824], [36.29549300109583, 35.984162345398765], [37.83530278634994, 37.60641842931489], [37.335357796912646, 37.32019635875765], [24.487099526919458, 24.54269239409129], [14.18637021961911, 14.171284685267532], [1.8941494551232876, 1.8922109184843987]], 'K057': [[50.27127326889473, 50.27127326889473], [46.867683121312616, 46.82343223844285], [42.26776386781354, 42.18401588809976], [38.04337763509744, 38.28476301840814], [34.82607586540671, 34.79741218068867], [25.887997347624605, 25.92958262529809], [27.68032312407325, 27.541504184366396], [25.366589547334396, 25.28162434498061], [26.261198255276632, 25.899408252256073], [1.6602232495793812, 1.6606475880301188]], 'K058': [[60.6730161840777, 60.6730161840777], [52.24049090166085, 52.359048296253896], [54.30074793561579, 54.24059107269216], [48.32937098414727, 48.09399863532203], [41.800411453691325, 41.865031924075346], [36.84644319431324, 36.83429764558655], [28.761668999833752, 28.809439833696143], [23.945398536028566, 23.93123628836734], [19.751068474472618, 19.680561760693067], [1.7944115001746748, 1.7942784321411382]], 'K059': [[63.05273356636847, 63.05273356636847], [65.85967122811176, 65.7241947803045], [59.41508600580407, 59.36518201911355], [55.49037619318187, 55.528714085726875], [59.78014585525238, 59.574507039946944], [46.251188215145156, 46.459025623958055], [37.67316820885519, 37.69544228152118], [27.519688438979497, 27.57991129361406], [21.144744804003516, 21.120489725523093], [3.0902796083116204, 3.091209234801919]], 'K060': [[83.87983230379962, 83.87983230379962], [78.55498563915316, 78.48425041326843], [71.94840993912794, 71.74610326780406], [73.42463053877118, 73.62456678995872], [60.320155206800095, 60.670942843520244], [57.08705649599533, 57.062291723421176], [32.290046733929934, 32.54259639539427], [31.677561569557362, 31.567325198316794], [26.854742932208406, 26.639480931321984], [2.051495621751183, 2.05237722590553]], 'K061': [[88.45010368396815, 88.45010368396815], [79.40150620463922, 79.5530765042331], [72.62740994763037, 72.7968450635843], [67.05230078026798, 67.1978313808942], [58.93638038192975, 58.86258326943414], [48.589856173921376, 48.693208368781846], [43.00095235463321, 42.99589077728693], [41.45599853236276, 41.35239470155153], [28.266311432781606, 28.125807757910327], [1.348746455862638, 1.3478090206590227]], 'K062': [[40.48569250819705, 40.48569250819705], [40.01070795099092, 39.96485641437418], [32.26588898350351, 32.38422745197903], [22.962713276591398, 22.86840208623189], [24.933174267472314, 24.65980047842749], [29.563622239674427, 29.438837906211084], [27.05182213959715, 27.08401594038222], [21.009913493044117, 21.030469948779533], [12.816622662469122, 12.746726809314643], [1.2654802825351725, 1.2652093957411081]], 'K063': [[46.00300679741048, 46.00300679741048], [49.084109226454046, 48.843330866402326], [48.332819621565356, 48.06605900832171], [45.06361858085974, 45.03951890620689], [41.59499188900526, 41.72277429651809], [47.228250729931204, 47.25430774089816], [35.80352463945656, 35.918229195547], [30.65087443136377, 30.599852783187945], [26.002782286015446, 25.446255351903403], [1.6512314484514994, 1.648751059969523]], 'K064': [[72.9807260628788, 72.9807260628788], [65.25595753387564, 65.41034560900688], [56.22655992645817, 56.525899346017546], [53.728567392112815, 54.14574155730262], [45.21963683484088, 45.20168336765079], [45.357324599441505, 45.250326439978956], [38.213273189827426, 38.23912203894358], [27.7611001048277, 27.77902820612395], [16.813666867806948, 16.871856792034574], [2.124510815530032, 2.125162860277558]], 'K065': [[45.5370780795294, 45.5370780795294], [49.19222032901624, 48.937551523355296], [48.33170829871079, 48.05494064547803], [44.69881392162873, 44.646508309177285], [41.08331779356247, 41.2096116345351], [46.87917270686181, 46.89986919726656], [35.59766817448861, 35.70894711042756], [29.905811723792795, 29.860063643944198], [26.109009121493745, 25.518472655871822], [2.001204319650252, 1.9987894508090842]], 'K066': [[55.11353224434506, 55.11353224434506], [47.64763044567523, 47.76635496631497], [46.24489553824275, 46.25768359924509], [40.15956788011082, 39.94801312800138], [29.29502475577012, 29.40826952603542], [37.18447425718358, 36.97542286564504], [30.51666123384852, 30.615765154962453], [20.359594622371155, 20.4452753393521], [15.100000296328613, 15.254906419440369], [1.4708243190679529, 1.4706945124320754]], 'K067': [[57.22644476294126, 57.22644476294126], [52.43783940688469, 52.468337243638516], [49.03245887728456, 49.115948283745894], [44.29013559312072, 44.45337840137678], [38.33471305580965, 38.31781455488062], [35.585829661508136, 35.52610396544816], [28.891049501526997, 28.919691178864277], [21.901673513400283, 21.926501361068567], [17.728904141209046, 17.61887915788361], [1.2363441699804392, 1.2343431508060456]], 'K068': [[55.40940003635922, 55.40940003635922], [58.92037517664138, 58.654625409432], [55.88813861174676, 55.62260787386167], [52.67759798210888, 53.06168301351147], [46.86312358613039, 46.843342590251886], [36.44356511724186, 36.5416375338665], [41.92991954485969, 41.78227407761107], [41.79854837264346, 41.687506984731385], [35.28907076098244, 35.09865005268917], [1.4777208375787694, 1.4802653671092658]], 'K069': [[52.72346713211907, 52.72346713211907], [47.421529515144975, 47.50601751306927], [44.7418614743112, 44.805115114912184], [36.32416896044898, 36.17034877740436], [28.067793051598045, 28.11189872322546], [24.937377063258367, 24.801937543049355], [20.308799965273245, 20.306472350289948], [18.90202290143085, 18.8301909309673], [17.92525368145976, 17.714391036520805], [2.1448056936134843, 2.1440034304607423]], 'K070': [[43.627643628096074, 43.627643628096074], [41.952742176651334, 41.96419476026886], [43.17738897213496, 43.11130517643505], [37.3983763847375, 37.14022624321663], [34.170169963023554, 34.20943241012301], [36.74128985549567, 36.74672635281035], [31.111928705954703, 31.170294464944366], [21.958423412366002, 22.03976457450119], [15.43670480488629, 15.588811731508835], [1.6574682590889562, 1.6580664791514546]], 'K071': [[49.26466872620427, 49.26466872620427], [45.16235915537673, 45.185432697145984], [47.01188175209061, 46.912684560826186], [41.72061799383091, 41.491094328144584], [35.24063614872431, 35.3400638412879], [32.30073065419424, 32.198753330031955], [23.40721408804164, 23.45224673570394], [14.92945088950549, 14.959431246483483], [14.755009913552447, 14.552160955729745], [1.6542680135957415, 1.6541882749780614]], 'K072': [[34.70797454469166, 34.70797454469166], [31.814361279803, 31.838978304714015], [27.091992356416082, 27.2106404692736], [21.96915374873162, 21.99310514274051], [25.94591679959636, 25.724665463374624], [28.319521956051272, 28.3140957956676], [22.09326730784476, 22.18574060176761], [16.938610798401694, 16.938293229248124], [11.694988957391065, 11.684875296545513], [0.8903301352382056, 0.8909342222527146]], 'K073': [[91.0858289662438, 91.0858289662438], [90.02279765222204, 89.957630954537], [80.49318983630101, 80.61962053321469], [67.40471414930431, 67.07834947076235], [70.4213695980815, 70.18333687413644], [76.90360060340474, 76.71282367543473], [66.95420401315228, 67.07954942420477], [51.56577024740272, 51.68381093446891], [34.62718165451158, 35.06188211001465], [1.0471656788425108, 1.0481412278705746]], 'K074': [[54.420473038285294, 54.420473038285294], [56.08363231763637, 55.876237585096355], [54.17719077356929, 53.91905767157575], [52.02243902359476, 52.46152107930598], [44.56212273613124, 44.70832820621589], [35.23266171307507, 35.31864944855848], [40.43974150854173, 40.30501912529208], [39.889921654043526, 39.78301917321623], [34.47023123334026, 34.23257455788419], [1.5507349046489405, 1.5500337999941618]], 'K075': [[126.62931110571942, 126.62931110571942], [116.8471827420087, 116.69555112142196], [113.61483633376048, 113.18854086114199], [119.13118239527412, 119.60702205481046], [105.85012208028611, 106.28380977449119], [109.18212426510522, 109.06889934313068], [63.05494034507772, 63.67174826720402], [59.19748068790701, 59.073371216918176], [51.92518740828774, 51.73021069096968], [0.5960589617136233, 0.5993469511280819]], 'K076': [[70.9393605508542, 70.9393605508542], [60.03985246616751, 60.265113524061036], [54.27999259405481, 54.53494911446003], [54.304247110286425, 54.76508604837627], [49.36732411623645, 49.27291342037308], [51.240813046698605, 51.18238509223218], [45.22281435060092, 45.267996183474374], [33.20895502286434, 33.29448543210168], [19.55265134519884, 19.677781243453385], [2.0088665609029746, 2.0086117671777046]], 'K077': [[107.93308624018587, 107.93308624018587], [94.0463321156986, 94.33707808122504], [77.19121247837217, 77.51985628586722], [82.18619433774924, 83.16516984658128], [78.15865271197333, 78.20233071068377], [70.09609688012908, 70.20765830591327], [63.491209477979524, 63.50591467433042], [50.48978059322011, 50.55476767010205], [30.44550538209494, 30.778202501139955], [1.2481426210268847, 1.251489658886719]], 'K078': [[59.60493600301701, 59.60493600301701], [54.69977126605256, 54.70482631814106], [52.277453421616485, 52.28218576581154], [48.08613721614107, 48.23037722620764], [35.635738135714625, 35.918748970279], [29.690423730404305, 29.59715843715803], [30.27824184071422, 30.154553966869123], [24.872881558609567, 24.860776307081174], [23.20976276512574, 23.03752817885915], [1.5735306163283829, 1.574504298597194]], 'K079': [[66.31800033127908, 66.31800033127908], [67.82965560591136, 67.68442198169926], [62.69963082402444, 62.47618734605038], [52.39415552982914, 51.651972899752884], [45.8229251826754, 45.69975990074748], [41.53435870230824, 41.463148360811864], [34.919079394606555, 34.86795181944849], [23.066382262060813, 23.119373379763047], [16.204459896967293, 16.258600046502064], [1.089563022355114, 1.089841988575767]], 'K080': [[42.87581943553206, 42.87581943553206], [35.42500960233399, 35.55719442749529], [33.7078782336251, 33.72486073232522], [29.49393356863395, 29.509136390442286], [26.745116081684547, 26.71997859734527], [29.292274474089734, 29.24201154314889], [22.313650801491278, 22.331943643206227], [18.544161329780273, 18.512187700617954], [15.492109140726678, 15.38651614239662], [2.122368211499091, 2.1215172813925545]], 'K081': [[41.2308519818588, 41.2308519818588], [47.0247476309054, 46.747749612786684], [48.014591506705365, 47.561431603167684], [46.08753370476853, 46.412041598088955], [38.13335995648523, 38.36159072823221], [39.964938381157474, 39.95181026833975], [35.06612158841436, 35.02740078758642], [35.667261180940194, 35.60734388610295], [20.975961897638236, 21.29194158302726], [1.2741079551630827, 1.2775966893915973]], 'K082': [[60.5163614770765, 60.5163614770765], [64.65175031776646, 64.49753292841865], [60.12161035350672, 60.0451171743125], [51.588563019317256, 51.40481923463458], [45.08298755747779, 45.09106633048609], [39.77654937073408, 39.68771883177366], [35.492432755149714, 35.47880498464825], [34.938598041518745, 34.904035629425515], [14.921594687957095, 15.201958049184539], [1.275651202053961, 1.2762082849731533]], 'K083': [[40.1242285948167, 40.1242285948167], [42.43715813734154, 42.2629499469795], [41.85204286252989, 41.53547983073344], [42.81824676041551, 43.16798742993504], [35.25311729833902, 35.464529077242574], [39.147475762269174, 39.06699024639404], [29.984020445211428, 30.054977203319595], [29.194619604746755, 29.152515381299455], [17.323350160664837, 17.570597327434484], [1.351178546940061, 1.3516496766326138]], 'K084': [[72.16134946530397, 72.16134946530397], [79.91149777392208, 79.58382965937787], [74.38560361309554, 74.1485746737778], [69.4494964113349, 69.55184074255398], [66.61665327021137, 66.55529073754789], [54.502078358283384, 54.67063725784981], [45.68540133837158, 45.7342797715672], [30.42464154553007, 30.532932053096882], [21.2189285051176, 21.416550858617523], [1.6511193491537668, 1.6528650230247095]], 'K085': [[41.552621634310626, 41.552621634310626], [38.728396339072525, 38.71329652932465], [27.45558783038041, 27.525525713078945], [25.29828418030851, 25.564186343116546], [25.058828608673284, 25.023965769215756], [27.27404152115355, 27.344900835473766], [19.72991759740043, 19.81064372500676], [14.807612187419446, 14.78093778136476], [12.550898044807159, 12.506887277354819], [3.2501257317853374, 3.249865620296107]], 'K086': [[62.131269593607435, 62.131269593607435], [59.87657337533018, 59.86275670270326], [62.39145712819193, 62.23089624151124], [58.73725324686897, 58.78696309311412], [52.4556059060673, 52.600042862305266], [38.71257767926021, 38.74928084664246], [34.346305933387896, 34.250153241413706], [21.387373183886876, 21.42977183764662], [17.912888753786476, 17.61417097717275], [1.2486853765641166, 1.2489894078837696]], 'K087': [[56.301012067486504, 56.301012067486504], [49.56315949411068, 49.684150761147166], [44.42986157516194, 44.53225570528524], [43.29273345861194, 43.55534509355735], [34.78852987726652, 34.830085559103715], [35.421964432970114, 35.28486261330668], [32.2554776433612, 32.2724345863071], [23.689590999337568, 23.7431895813816], [15.107131371204634, 15.248946086128345], [1.4536999965616222, 1.453366430302167]], 'K088': [[62.80438668730851, 62.80438668730851], [48.65830317736429, 48.907677839204155], [43.20287217744065, 43.46345822993474], [43.71224824287014, 44.216877474145036], [42.683230082668146, 42.66665860495915], [41.3326505399922, 41.40645813931977], [32.67142511365803, 32.709524352653204], [28.464796351621853, 28.426629617517474], [17.171341854832033, 17.385207084463534], [1.5960647426960994, 1.5960060907604774]], 'K089': [[80.03356912189155, 80.03356912189155], [76.47321395779987, 76.5161769321128], [60.403481767952364, 60.689124940535095], [51.70388746987334, 51.79198068599767], [43.74217238812292, 43.62507751061448], [40.55974833603754, 40.49416594095867], [36.07079698986239, 36.08120029698739], [23.42253450654082, 23.48010056007258], [21.143780752999064, 20.74576381299592], [2.1124908568060494, 2.112504268604028]], 'K090': [[87.8213139835288, 87.8213139835288], [83.33945015320923, 83.29381155434474], [83.48823237961385, 83.17396169718684], [80.68020259457136, 80.50639966500022], [75.3451169946762, 75.50838416087777], [55.48724010642584, 55.67429844260777], [50.31874839025442, 50.15292292111672], [47.367134690267456, 47.29306829279676], [34.234577857416404, 34.18054747518302], [1.1873242453792097, 1.1865014783826417]], 'K091': [[34.34741254992742, 34.34741254992742], [34.29685622931358, 34.214635945344604], [33.36951273383114, 33.15596069818528], [33.86466742751894, 34.12150839177601], [30.161594491354084, 30.22743167168792], [31.185248845124928, 31.17800310166447], [23.755915204455732, 23.819848127121894], [21.835184455233723, 21.809923522730664], [13.284359350732347, 13.435001309016993], [1.3076009271018307, 1.3074260582690427]], 'K092': [[105.24878415104769, 105.24878415104769], [93.0183754693245, 93.20291495554166], [91.69085660984157, 91.84636678902972], [81.88535911559829, 81.52423815268394], [70.96565056217102, 70.9070041531972], [60.03488721356798, 60.16843039133871], [52.58860816810206, 52.66533908710468], [45.23012607016578, 45.017699131430234], [34.7674596802002, 34.68177288301029], [1.5170709156333975, 1.516580320239745]], 'K093': [[45.35418333615576, 45.35418333615576], [42.756897715806474, 42.70669719088551], [39.463474888424216, 39.373633914378665], [34.51546099832896, 34.61546763864147], [30.989116591200634, 30.9674259902834], [24.20972073400403, 24.192719572993926], [24.331070556253135, 24.228917762981403], [23.355919715895475, 23.263837513758528], [23.78011842689255, 23.474663012569263], [1.261827575823746, 1.2638762988524972]], 'K094': [[30.879133274555087, 30.879133274555087], [31.655988218508334, 31.590781703882328], [25.266604494164284, 25.333878594378696], [20.557015580613694, 20.597769176587967], [21.002027641094603, 20.88294566451861], [24.75319423136892, 24.68670458993116], [21.698834060929407, 21.74978792641317], [18.23868355387869, 18.2346308137413], [9.976363152113999, 9.999060904670998], [1.975793319842878, 1.9759125465841263]], 'K095': [[57.796902971476364, 57.796902971476364], [45.29663538034286, 45.54401195740523], [43.079329397532554, 43.29356870339613], [42.38259268807498, 42.78288843946895], [39.9709872856889, 39.957736806165435], [40.01217404098269, 40.06539335069231], [35.040078396428584, 35.062069348658625], [26.098276863136007, 26.147713531871936], [18.141784732525355, 18.11883343925087], [1.6869993489330524, 1.6848593050094902]], 'K096': [[45.81676212290991, 45.81676212290991], [44.09260395585701, 44.09538822214318], [42.35614090959722, 42.356465505889034], [34.19062812954815, 34.00402201584299], [32.64056702023937, 32.446205254788204], [28.816894872912634, 28.816598778736363], [30.554159747325926, 30.44587302583948], [26.889003554495055, 26.889935487468094], [16.66784050722317, 16.859264130300957], [2.0298562221559058, 2.0316493906263466]], 'K097': [[62.562385794826085, 62.562385794826085], [68.78416003030215, 68.53848961262158], [61.92537327121602, 61.82243354132913], [53.70640484738957, 53.57661257696312], [52.82268617741823, 52.664364588426146], [55.712124477761606, 55.655364085431515], [52.15878964949359, 52.183069069884525], [38.128251771912815, 38.17524856625449], [19.152697449448358, 19.21222802479706], [1.0681473131133987, 1.0694742279748868]], 'K098': [[58.684857427759525, 58.684857427759525], [58.16274421478408, 58.150072765620564], [51.72812677161018, 51.83075089960526], [48.89482559548498, 49.10586329570603], [45.93553563138117, 45.84106072157147], [37.82613293709736, 37.81053623683418], [34.00873295849156, 33.966710561797946], [24.963159883706243, 25.027842569907403], [15.931897462530646, 16.05800818450963], [3.632869132235202, 3.6312370019262]], 'K099': [[51.69233466302637, 51.69233466302637], [44.424419239863944, 44.5489838700803], [38.647991402977595, 38.845292896083116], [34.03733009258287, 34.17959216409681], [34.854894088452205, 34.70184113419343], [23.92018991871405, 24.032216267058118], [19.25267416093683, 19.26948063641979], [23.358057197710963, 23.24883948380587], [16.916207262097657, 16.802793674456904], [1.506257290369196, 1.5038248546775042]], 'K100': [[104.06744248085454, 104.06744248085454], [89.5454368170212, 89.84310278308958], [77.38757456205067, 77.83552463326953], [74.48173092518886, 75.27111973141407], [59.42976429330482, 59.60876500492929], [47.041320399624254, 46.8605894606812], [34.79189423934297, 34.792231843243336], [29.137566529913975, 28.98741875663476], [30.545225153842015, 30.166342326023713], [1.8283853128750138, 1.8286398815415468]], 'K101': [[30.618309862730047, 30.618309862730047], [30.806434162536114, 30.734347727298132], [29.790618359570132, 29.705723289622558], [30.847736482301535, 31.035488165522715], [33.065785666499146, 33.07619768306206], [28.978958934649526, 29.13137610046353], [28.698703119124144, 28.685548329053578], [26.13771376803228, 26.135257588404645], [12.815377959605192, 13.18269806362424], [1.3093661149684452, 1.3099042042529496]], 'K102': [[31.37113812511762, 31.37113812511762], [29.221953859296086, 29.248455559351488], [26.912473586637486, 26.96485720535249], [26.505642078464852, 26.747630929809823], [21.490211413508803, 21.513213273728006], [22.11488007538595, 22.00824762124014], [20.43831971287768, 20.45348695386912], [16.50367562449287, 16.509947762388787], [10.729328599505966, 10.850549277198047], [1.1404979511265494, 1.1407002134874433]], 'K103': [[43.64420663936498, 43.64420663936498], [38.427338692760934, 38.48757470679291], [35.70986766265392, 35.764354570491975], [31.051659578613314, 30.926524864833127], [28.27963442445695, 28.215986332811262], [21.250901679026562, 21.344231944908493], [18.65354297010995, 18.643989594085188], [19.167236712746416, 19.112345526331502], [15.2635914296188, 15.189954773116288], [1.1673700642800817, 1.1690749358919759]], 'K104': [[40.38641147184787, 40.38641147184787], [36.451836907186774, 36.522890683952305], [35.488442948098786, 35.52860778562078], [27.715130443555026, 27.524910236183125], [25.254355759547433, 25.102989944376432], [23.354706553504453, 23.303908854689524], [24.122781507174142, 24.048555543600866], [21.959008246653955, 21.951690455995706], [14.244377462297784, 14.39561864852078], [1.5750013726372833, 1.5748292621364857]], 'K105': [[53.63654376119379, 53.63654376119379], [48.455143758999675, 48.53712245456148], [45.69804201559729, 45.76247639455453], [36.82082686728601, 36.6294037327683], [28.95071486803984, 28.97078454558308], [25.427094130152863, 25.294567079553087], [20.511360579134422, 20.511861375283832], [18.48176261749063, 18.415827870276555], [18.233017435782326, 18.005010449667044], [1.9116803329002157, 1.9116230294399077]], 'K106': [[117.83134554599634, 117.83134554599634], [118.85843989545994, 118.71897695500581], [114.83056621331963, 114.52228932260321], [104.30450295843563, 103.91103314464243], [79.33597379939509, 79.60433628014275], [56.37244030585383, 56.41952325432322], [55.2502700870778, 54.999653116297694], [45.37194394053283, 45.293312793647665], [33.869923878452965, 33.727863172078685], [1.1355742267240974, 1.1345005425606334]], 'K107': [[139.35954419657182, 139.35954419657182], [107.52407707319146, 108.16569054927258], [108.93608689261798, 109.2817415025558], [101.3811421526982, 101.47088718881669], [107.25053175333639, 106.95366764841238], [98.33927397302904, 98.62422024130775], [73.32388020470286, 73.52584176408128], [55.446706484260126, 55.526393569857134], [38.514905204051715, 38.681150887983655], [2.2723408004544656, 2.2666572252230224]], 'K108': [[45.12522506401689, 45.12522506401689], [43.10384078283999, 43.09087462752292], [39.21156586187561, 39.27584615677736], [38.06143897482718, 38.24778189367406], [36.13947445507411, 36.096430005512524], [28.438138513213513, 28.51940073246394], [22.64668978535049, 22.683750845694895], [27.40917359819399, 27.31888979247802], [14.400322397311974, 14.595562289870214], [1.4278307395110263, 1.426479897960612]], 'K109': [[34.30883716911222, 34.30883716911222], [33.99939402543578, 33.915951131002984], [35.03267730892289, 34.8290382351585], [36.68668193367795, 36.770287903686885], [33.68422957541661, 33.82650352412051], [25.522270085827227, 25.605450602845156], [21.817868689441227, 21.773015062041292], [23.251627713378376, 23.16556112475083], [18.062094819249992, 17.958135513732994], [1.1853176161589156, 1.1857351027304235]], 'K110': [[59.36749150978098, 59.36749150978098], [54.74036416332529, 54.79266573860755], [54.13498618486782, 54.06702087109439], [49.547011339386685, 49.48958390643077], [43.25428576552559, 43.325539962893636], [32.79404029426285, 32.74669636623589], [29.38010069450697, 29.33383405021299], [20.332426397997143, 20.348550569099626], [17.276660803354424, 16.770605207572682], [1.2347882752562134, 1.2342519204531015]], 'K111': [[112.87986364005208, 112.87986364005208], [98.47032850019372, 98.66982228358322], [101.96023229434778, 101.93452282093224], [84.4856385335236, 83.64635086562832], [82.0898158175011, 81.76284948694739], [69.89379585040773, 69.95455821643745], [67.85949352116275, 67.62996150806909], [45.483973987710804, 45.68697447756025], [38.55885502860219, 38.443262185286066], [1.7714709409467715, 1.771555231728349]], 'K112': [[40.368082049640805, 40.368082049640805], [41.12385796232971, 41.062433921240746], [38.49659807612199, 38.43405919368862], [32.85616864406697, 32.735196772286265], [31.430512075072297, 31.332163553246424], [29.822522311292275, 29.76967186375142], [25.206239287354347, 25.237635833625163], [21.444768936095414, 21.446540151163987], [13.090501636609233, 13.270064088048311], [1.366814742721043, 1.3649237785593107]], 'K113': [[31.038464481787184, 31.038464481787184], [28.92502164782224, 28.950020836654957], [30.24985230948319, 30.199843923787363], [21.762666171780513, 21.350435497945888], [20.91514124965683, 20.740807697193024], [21.23990217655136, 21.184795879485648], [19.1159737850086, 19.107935889181025], [19.410344176322493, 19.387777301459515], [12.18950526585636, 12.276036245056243], [2.002955071704986, 2.0028883966822675]], 'K114': [[89.17210003892373, 89.17210003892373], [71.81286097416728, 72.18158851870977], [62.094157686490746, 62.58901986688742], [56.5461560483486, 56.879772459477415], [44.862535537431455, 44.99900928864225], [39.40709304843267, 39.290805912946915], [34.2171555834328, 34.160742270742574], [25.28396054532057, 25.268895148469092], [22.448867829761372, 22.218336604217516], [1.4158686969550696, 1.4151301402812042]], 'K115': [[45.43487841733092, 45.43487841733092], [36.48578686319892, 36.64239318221301], [35.140548758787155, 35.175126680114644], [34.051795159580884, 34.243246173668446], [30.148298601441038, 30.221854240276375], [25.557023869906686, 25.512215674810093], [20.633909997049116, 20.617627051447943], [24.89126284211817, 24.792624277101627], [15.23054386314969, 15.331892100511231], [2.0675064087219366, 2.0682339288194673]], 'K116': [[73.18703722064475, 73.18703722064475], [72.66546922214906, 72.5984427560827], [57.15728732294929, 57.30629221348684], [44.358404625640084, 44.18939164855502], [38.17749301381106, 37.97427107522493], [47.675220494889054, 47.58114279434241], [38.93014182413902, 39.01315675193513], [26.401171443530295, 26.47749267299687], [18.22326674690244, 18.150473849710426], [1.6825183371939647, 1.6824153529856076]], 'K117': [[48.10962691854466, 48.10962691854466], [49.75950913188393, 49.54115726078934], [41.65316787937857, 41.51518946952001], [34.638609626863655, 34.507659111417], [34.556766364283625, 34.49596886913676], [36.20666883319868, 36.203461510345754], [27.78869392728618, 27.882721321184203], [28.51932584117606, 28.443034344251906], [20.42568199367165, 20.27717681206194], [1.3449272566160106, 1.3450188882412193]], 'K118': [[69.45683820691396, 69.45683820691396], [65.95599200698935, 65.99959921813941], [67.07832717692023, 67.04457111719626], [58.03871726982838, 57.78716406277676], [54.5238784727085, 54.32689431885816], [53.88001032278761, 53.830295377227756], [40.27362224362716, 40.430454301066774], [34.18759891918707, 34.11090404469383], [24.013028699113953, 23.972966002823824], [1.4626926623727652, 1.4621001886259704]], 'K119': [[39.60119507858329, 39.60119507858329], [35.270026678114014, 35.31393220158869], [33.17296483133959, 33.2081462998181], [25.9962079238273, 25.640553036201464], [23.427006303010554, 23.281800067087026], [17.72220094012885, 17.73292843198911], [15.738614471414465, 15.713455897281426], [16.22017803062577, 16.17796286228436], [12.10666740781275, 12.118633820923382], [1.6977733882941084, 1.6987111939089534]], 'K120': [[37.226125387527624, 37.226125387527624], [33.54576279856265, 33.60269049877242], [30.818121133233166, 30.905339905607207], [27.596757941349935, 27.630516313278658], [26.772306486172376, 26.72099071997795], [27.814515441721817, 27.765659649282274], [23.335158523616684, 23.364938386600112], [20.870253501587076, 20.85454282743488], [13.520866672846186, 13.699317439958802], [1.7535732550784062, 1.7547822878701402]], 'K121': [[63.9596292870765, 63.9596292870765], [59.00382273566212, 59.10131969005443], [50.84453629415571, 51.11477805161908], [47.76941590254003, 47.95948495453943], [41.34010658165277, 41.33783673568206], [32.72388992692894, 32.709224743655035], [26.269591632042918, 26.318915812803827], [21.551864897851175, 21.542053419987553], [20.14656411385534, 19.890747921746676], [1.9610532674874737, 1.960181146342158]], 'K122': [[126.17935960326653, 126.17935960326653], [114.53031691280773, 114.68897819806968], [121.83690047528165, 121.56299007146497], [112.37052980074908, 111.75414386175522], [107.2442616909761, 107.27133875021475], [92.72211500931061, 92.90346230490793], [89.41780189184888, 89.2544421479302], [56.664342952786576, 56.83100313605482], [38.482438896314115, 38.63321674980414], [0.6287570257179703, 0.6307187616345404]], 'K123': [[33.593088342311106, 33.593088342311106], [32.78103480028922, 32.7724675329429], [35.04132884582809, 34.964834573170585], [27.198934634767102, 26.787446695608626], [21.380195062343134, 21.32271463824381], [21.362637526143725, 21.26225738964008], [16.631245927846244, 16.642533737939903], [19.308101161489788, 19.204007211007024], [13.890015641727754, 13.90622647425307], [1.5096748719469701, 1.509440756662678]], 'K124': [[62.22322894453017, 62.22322894453017], [58.509804415921934, 58.54083420657891], [46.50865758576802, 46.69745240365984], [40.10078272925274, 40.1541554115476], [32.96162929634261, 32.891739619261], [35.38477536306083, 35.29276944947698], [28.82576700005978, 28.852112429889853], [19.259562973288638, 19.29081201350204], [17.413316166658788, 17.18335566882175], [1.382642017653232, 1.3819695534683494]], 'K125': [[53.25074065343049, 53.25074065343049], [38.44418687924701, 38.788852135949625], [40.61591268982738, 40.65129481702804], [34.766249337012844, 34.530214147277164], [33.659694557722375, 33.5876370370577], [35.711683944684154, 35.78372401474133], [29.55590030655155, 29.611945977919568], [20.5467015165647, 20.509569969261356], [19.200100116885793, 18.86522037521938], [2.2859354804233747, 2.2862768589421476]], 'K126': [[58.24158570024193, 58.24158570024193], [65.91380659416228, 65.6010349038283], [68.58748773099931, 68.15244990878959], [61.014714137350865, 60.40519716434668], [54.22138156353787, 54.27745266513701], [52.869817860164744, 52.85738152073708], [47.15316179444377, 47.20627166046712], [35.44891044744459, 35.502886888306506], [24.915046349382685, 25.0247527040729], [2.199691355707316, 2.201264115864722]], 'K127': [[55.58251485571247, 55.58251485571247], [70.53793811091481, 69.82911737976335], [69.35717547411359, 68.57723789475885], [70.02450045655944, 70.19329690395605], [81.58892561818958, 81.56543670353082], [83.60836464225078, 83.90687077938924], [80.64103825332103, 80.62393851140001], [62.45143503519474, 62.43020241326788], [48.47041441254223, 47.87379299109874], [1.0864014954113406, 1.092067029819204]], 'K128': [[73.38862529329072, 73.38862529329072], [74.57358166380033, 74.403104356298], [65.00784783271975, 64.96609324027231], [64.08102868932055, 64.50959850042395], [62.76705131142308, 62.69604588071225], [55.80199330710889, 55.86487583660751], [41.370743458322, 41.51121334514283], [32.10745785088284, 32.153610957750615], [20.642398279955987, 20.90671269775058], [1.2698999036908338, 1.2701960468612608]], 'K129': [[77.18607990807581, 77.18607990807581], [70.319423920773, 70.43610045858951], [65.0912558946473, 65.2425129431983], [60.180240349730084, 60.219880194381666], [52.88777727899314, 52.83355993105828], [40.50556663060165, 40.511151766978266], [36.953838039301274, 36.90026157767739], [28.452851086705152, 28.438854740347132], [21.316470924234903, 21.34570336535032], [1.425554121318192, 1.4248819096517527]], 'K130': [[68.10139107187251, 68.10139107187251], [60.57549175669667, 60.75329253264212], [48.867240003172185, 49.195682148615425], [51.850667410757694, 52.583605422748136], [47.519313121268404, 47.52945894005494], [42.55307397815435, 42.55526273687851], [40.68491069265707, 40.6627890703652], [34.41056899119845, 34.43899352236116], [18.957693092883186, 19.366616264855942], [1.78399934201347, 1.786290158333888]], 'K131': [[72.2980186187753, 72.2980186187753], [65.68867210874276, 65.79310255718099], [62.154229722953374, 62.22314207542251], [60.60043422133873, 60.73465371740387], [50.29615493748806, 50.51496928436024], [42.872539435199535, 42.775374834197095], [39.20309954501104, 39.21608827694294], [26.49371064839087, 26.59239321184354], [15.743504355839782, 15.772882235184397], [1.4588820357123706, 1.4588996303189863]], 'K132': [[62.74290612845917, 62.74290612845917], [63.09135443109707, 62.93927175333911], [55.866978411323664, 55.802248240932265], [58.160904506537925, 58.83432582954266], [51.86380541635645, 52.010118998537614], [51.401663660434025, 51.527353484172295], [39.10596493207572, 39.236382664631975], [32.430634869091435, 32.45545389688317], [21.243356650396738, 21.275346332820067], [2.0369129908117056, 2.03987719591385]], 'K133': [[79.32597438592883, 79.32597438592883], [76.3943325044173, 76.3579716137941], [68.76899203640376, 68.85139794677262], [66.47001473947695, 66.96159542642188], [60.02865231050008, 60.19459846237672], [52.6986010173705, 52.69906140622415], [49.275431158121776, 49.18609294157071], [31.58885048964397, 31.733282015448633], [29.940454038043935, 29.613521197120313], [1.6434994487282342, 1.6448181020604693]], 'K134': [[47.84299965818753, 47.84299965818753], [44.05353318372096, 44.04101999645502], [35.5833240734709, 35.63276940594769], [39.149656809977394, 40.10632718070648], [34.516085720255404, 34.75111812096095], [33.21957495345964, 33.165425829980286], [29.406852081373415, 29.428212913000255], [25.719403308744745, 25.657991923337377], [23.193961355344648, 22.954542733990703], [1.4918524827172286, 1.491968896473343]], 'K135': [[27.381158269260684, 27.381158269260684], [26.135673314197483, 26.120104342549592], [20.318847872883445, 20.41215254419889], [17.332518573445235, 17.49098969480365], [19.599258262501195, 19.454319196055742], [21.960272702206897, 21.943789979386487], [18.322974848108444, 18.379248975980673], [16.492695136691705, 16.468053369338186], [10.030428013214784, 10.017722878613744], [1.9127114667405565, 1.9122888365793982]], 'K136': [[30.532672363027014, 30.532672363027014], [31.390440582941675, 31.3227082607342], [24.83436704238097, 24.903086496064773], [20.538777428497955, 20.614004769973192], [21.226342172110247, 21.1120996828958], [24.55794433392081, 24.502799085811088], [21.457383956016667, 21.508301168030464], [18.126741991959516, 18.120278541539392], [10.196877841482491, 10.199815685391531], [2.777971017011518, 2.7779669240727505]], 'K137': [[81.24229252556923, 81.24229252556923], [81.4753489854875, 81.39192121672738], [59.11228520860484, 59.45828519489548], [63.370040265125446, 64.40559832742503], [53.496184003057444, 53.71263990687614], [51.31207960756829, 51.39948279963958], [49.43521805597573, 49.37622471093479], [35.4130480449661, 35.475112102638164], [32.387524047578445, 32.195849917801304], [0.9450218162515387, 0.9410652240185536]], 'K138': [[26.049534484098285, 26.049534484098285], [27.76224144302432, 27.65956435602535], [26.770440834097272, 26.62470527492821], [22.91906046416376, 22.818177024452538], [22.643323135932295, 22.610371371030514], [22.384623714678856, 22.342446275757016], [18.775161882279374, 18.80757368857943], [16.06599898722102, 16.05215046686219], [11.519508935460568, 11.53008875912772], [1.8144974897184434, 1.8153872956991361]], 'K139': [[37.78962915517987, 37.78962915517987], [33.89908161431856, 33.95975983433126], [28.94010415697063, 29.06206572865929], [20.754949174553204, 20.480667349736347], [20.023400546776767, 19.891346225988556], [20.063297877272387, 19.951819641159467], [21.48732255592194, 21.425871292809042], [20.377841865103544, 20.32196952443146], [15.632170326867486, 15.652816924177172], [1.9192105858590258, 1.9196626242498382]], 'K140': [[34.21583160053589, 34.21583160053589], [32.462490440117726, 32.45302283768174], [29.11312439214961, 29.176876255282398], [28.593137679242243, 28.67853189072208], [24.957057792054467, 24.95405962888064], [20.914594801442405, 20.937399741991975], [19.64611300737291, 19.63952640894519], [16.51749978193818, 16.520019232403786], [12.226037615407774, 12.319179381543565], [2.284075265380466, 2.2836733598992502]], 'K141': [[58.66703186355967, 58.66703186355967], [55.31277937583986, 55.31439622328417], [52.26461812842807, 52.25817753412662], [44.298471102532304, 44.00497990662544], [40.6817370658213, 40.58366576701955], [35.28622614116436, 35.30324117522224], [34.143262779878675, 33.97992185670666], [22.587815017545278, 22.695099475857212], [20.26284722066051, 20.098551585683822], [2.76611122808542, 2.7674176291548087]], 'K142': [[64.10116151753216, 64.10116151753216], [63.552997482528404, 63.51825511992456], [58.25466363571198, 58.30327231370136], [55.046414697092416, 55.137552918831986], [46.10818943173515, 46.149878471200395], [38.119878883011495, 38.1237825833588], [28.817162123814747, 28.910332556408203], [28.142328740013145, 28.080250259382957], [22.34578461266301, 22.251298941747056], [1.4873298167650455, 1.4864303456861032]], 'K143': [[108.3940494572028, 108.3940494572028], [96.00062341830947, 96.23598486844004], [81.68183490696799, 82.1342930936765], [79.11331038372673, 79.74383878687419], [66.61032823186999, 66.71911259416436], [62.452514370169276, 62.26484632605074], [54.03876110322553, 53.99414347129069], [37.04414159376102, 37.1409596631272], [26.478337222892783, 26.546093365487597], [1.1819027931695028, 1.1854668034786233]], 'K144': [[44.77879796542054, 44.77879796542054], [44.3000354525535, 44.22599639204502], [40.68079967335468, 40.71246319044656], [31.74050200471962, 31.3540745219784], [31.41948297312457, 31.22931266796294], [32.029490480365304, 31.976574074978917], [27.309770370568895, 27.362198054718867], [20.188854595567403, 20.18510825053134], [14.71626874258878, 14.73350313617054], [1.7153966857802383, 1.717126029062545]], 'K145': [[65.999885219086, 65.999885219086], [69.89571507921734, 69.73079891557731], [58.89405913440175, 58.98267874472544], [54.23263879596638, 54.30862134154519], [47.442799828751916, 47.461163451520775], [42.20382550428249, 42.12915502419545], [36.42603729008554, 36.440527298778946], [37.928618244991945, 37.82733767776752], [29.14210200730239, 29.184446267542924], [1.8807358539992929, 1.882268920343581]], 'K146': [[35.59671968644983, 35.59671968644983], [40.01288545549636, 39.7670750821685], [37.53033673837546, 37.321459295914806], [33.75057643533006, 33.67945580562527], [30.83923446417025, 30.93765623538955], [34.991555066071854, 35.04598119502307], [28.08660213618839, 28.156748979258218], [24.008333800247115, 23.995757506774183], [19.36335949251059, 19.11035552170715], [2.1177075510941474, 2.117662449987994]], 'K147': [[134.34653873036078, 134.34653873036078], [127.41490849015817, 127.37743076893182], [111.92612616435423, 112.13442997534237], [97.60532393834987, 97.5260998872278], [92.50647393423314, 92.06643750037395], [89.06575672681358, 88.87830552150331], [72.00463570991356, 72.13312639527683], [58.78722105903837, 58.790573882089376], [40.099149426434536, 40.14489361792671], [1.4264128391642685, 1.4274119198590336]], 'K148': [[156.36276773223295, 156.36276773223295], [122.21228444906215, 122.89801307000513], [123.53620351823062, 123.9170463434341], [115.54184168564012, 115.6564468886637], [121.00509010434642, 120.70297374354449], [110.75263644548012, 111.05196268756123], [82.85194818735113, 83.08515752904833], [63.58668088109226, 63.67314149295189], [44.856464819314034, 45.076926288707384], [2.155150700908404, 2.1607642051741722]], 'K149': [[107.91582735821603, 107.91582735821603], [112.1913876183557, 111.89095597123575], [103.52001582411935, 103.38437792183022], [94.91587961024501, 95.08757376026148], [89.29965855354887, 89.18011488925468], [71.31213955469703, 71.5553523930101], [57.35227159755704, 57.41550570605758], [41.11703192952589, 41.2207010791978], [25.712886089649864, 25.918916921474157], [1.3976574176257444, 1.3985506249670954]], 'K150': [[141.80851373402385, 141.80851373402385], [111.22658336892812, 111.87791282929079], [108.79137976109617, 109.2103830138776], [101.28647975452893, 101.47873811892339], [105.12510646600292, 104.88450285626446], [96.46447892142291, 96.72279013906824], [72.97103804198144, 73.14718715765028], [56.22867516986545, 56.33416642928891], [37.01950489530211, 37.306638019494365], [1.777396357896709, 1.78300578705792]], 'K151': [[82.15241490938952, 82.15241490938952], [72.1185361836963, 72.29520140078895], [59.99661186045601, 60.364911554250014], [54.267952935834266, 54.55473527419087], [47.83903897478821, 47.628499967701124], [40.90262583044942, 40.89532099864689], [36.00886044997454, 36.010479899919495], [32.92974242297437, 32.85508998337686], [24.50261176769617, 24.335473459415773], [1.0387821197283629, 1.0395804859246385]], 'K152': [[56.55143415988375, 56.55143415988375], [53.53666589360899, 53.55014061703305], [44.05930978834629, 44.16896270168041], [39.1697624073235, 39.2267352742289], [31.343884285095704, 31.35874103334669], [32.174676148973546, 32.09952252830615], [28.479897025602014, 28.47187328842356], [20.04030421203035, 20.07498256041163], [17.22316110605449, 17.020852924011734], [1.971043158867613, 1.9727359922853942]], 'K153': [[73.64353166095589, 73.64353166095589], [63.973873149011716, 64.12209866592286], [63.561584520334684, 63.62543130923414], [52.61217248488823, 52.20187415737701], [52.481838808680344, 52.22170307873826], [44.77324743702517, 44.81020728162448], [43.80283557823608, 43.65535064553948], [31.028227233208174, 31.145344392873614], [24.513230910127696, 24.513920988238347], [2.3074070997072686, 2.3058308404423746]], 'K154': [[77.29843329969151, 77.29843329969151], [73.6224240401102, 73.62211340030906], [68.28500799927168, 68.23370467178347], [49.504909659403644, 48.75583290395102], [49.0738865252928, 48.626115486374985], [50.81702600517512, 50.666923054864235], [48.60867508412315, 48.59170658589243], [47.194025164962305, 47.13465792571316], [26.44755420220497, 26.85281560660143], [1.3207480098357238, 1.3214020618709659]], 'K155': [[37.267943348836404, 37.267943348836404], [38.93074373263181, 38.813557437920714], [36.45767367925511, 36.4117504162202], [27.545930927650538, 27.139220390876226], [23.711687552705335, 23.589118024969807], [22.667712978154334, 22.53856771264877], [17.429148233832432, 17.440546543155154], [18.236974002711, 18.144354400552356], [14.544306333317524, 14.542617628149493], [1.7642149210974005, 1.7633584897336037]], 'K156': [[45.438741225160804, 45.438741225160804], [42.76396973866891, 42.71610805231644], [39.767655647132045, 39.67390361037701], [35.02737596742819, 35.12818261758303], [31.501166876597036, 31.4867882897221], [24.624586013313905, 24.612303772191357], [24.809826244464602, 24.707810433457706], [23.37000393161702, 23.28416017159997], [23.870720661880142, 23.568018864455706], [1.7322169053145644, 1.7341224908207242]], 'K157': [[127.54248727708234, 127.54248727708234], [131.29594718364257, 131.03549317462355], [120.79756492082096, 120.64755720499176], [112.6385378498338, 112.47016329498146], [102.76113798359017, 102.8479066824051], [97.27443826236296, 97.24284869030119], [83.5932308663808, 83.69414980732965], [63.74325421755918, 63.85897087859954], [44.21943640186408, 44.52911691085238], [0.9946218087213093, 0.9942817850383625]], 'K158': [[134.56005207232985, 134.56005207232985], [127.56112062269769, 127.52571021972764], [112.29679589386912, 112.50131434423558], [97.98135377049516, 97.89368239980185], [93.41739195269174, 92.97121101685123], [90.18187566941278, 90.00525774130355], [72.58585826349994, 72.72871726111033], [59.00187412114314, 59.011114701206246], [40.21359479483719, 40.27899439282204], [1.8784588270323843, 1.880979556398481]], 'K159': [[50.142146943391005, 50.142146943391005], [45.334641147974, 45.376185567169365], [44.01527794128564, 44.066098011449476], [39.05527942747369, 39.01179018098925], [38.60918221653274, 38.49264334183001], [33.456618004242685, 33.50788301113986], [25.6937605857026, 25.713468084937745], [19.53479431754885, 19.574730009778964], [18.208669813156373, 18.12056599819037], [1.5947653225194445, 1.5962894777309817]], 'K160': [[44.84683801829599, 44.84683801829599], [42.96878592875604, 42.969468034095], [38.08420185017184, 38.11315219863254], [35.48748832683022, 35.50898051875456], [35.49875718561975, 35.41364242342981], [35.04280261495945, 35.13482642642583], [30.7476942136821, 30.811049297557084], [23.35980590796828, 23.401462771232016], [14.469067276073632, 14.646492579123766], [1.6477152457556445, 1.647622491653118]], 'K161': [[59.23524447600568, 59.23524447600568], [53.12086970220858, 53.20157141529992], [56.30652525230159, 56.238020812217584], [48.08083371132197, 47.68313832144889], [46.48343514133779, 46.38801845231343], [37.91968943317169, 37.99287441897182], [36.0577390205986, 35.9162820196208], [28.600629244938055, 28.642901701580218], [23.425584028288778, 23.494202114516042], [1.5915346660541725, 1.5933504644334808]], 'K162': [[54.90303255188405, 54.90303255188405], [48.70882255078355, 48.75149440886372], [48.60343778254322, 48.61050089586679], [42.63781744637126, 42.41454522401691], [40.937104562069884, 40.847309271846655], [35.54101092834841, 35.644800216089195], [27.244320383060575, 27.24961371822613], [18.520078916938168, 18.543284975134124], [16.811731315617887, 16.606390611237416], [1.3672920196929008, 1.3681439081608466]], 'K163': [[49.445978054420436, 49.445978054420436], [48.070553851508336, 48.03840375486247], [44.62955658654916, 44.65514605590081], [40.006727257597504, 39.997342554037395], [38.08701112965473, 37.96771801735624], [31.53756124465518, 31.57754653508225], [25.387075521641414, 25.428167198399315], [22.28385160193421, 22.247157042594484], [10.808556364112658, 10.917894042942077], [1.623551790106083, 1.6218428448311506]], 'K164': [[27.567609093850365, 27.567609093850365], [22.709938499294918, 22.754087821504175], [23.832665267683883, 23.82331456547799], [26.958641744368194, 27.451334460350026], [25.83500099755523, 25.971501882723505], [19.075164297282285, 19.1716001461102], [19.23335405920518, 19.18597780105395], [15.978966188627956, 15.967792125147698], [10.508030930058561, 10.495934706086917], [1.6324171486376542, 1.630378053092251]], 'K165': [[77.51458682187442, 77.51458682187442], [67.68081926441323, 67.82409410092355], [67.58210729161628, 67.67585433897621], [61.376151608475844, 61.10786907331483], [53.295771106937565, 53.252184570950604], [45.35692168758004, 45.47877664186305], [42.09792731524708, 42.132868940941506], [35.41001052319018, 35.26132582689477], [26.271329558813857, 26.24418332830283], [1.234550991285936, 1.2363781608475612]], 'K166': [[61.57492586701732, 61.57492586701732], [54.52255361249027, 54.67385860500735], [49.31679681187328, 49.51254104423776], [46.98234222272438, 47.15381838306568], [37.3199637420512, 37.40113059519864], [34.66332418714715, 34.52519566314845], [25.34703227554926, 25.42807117797245], [20.319406005942, 20.245707314615103], [17.11986279601747, 16.941472634338332], [1.2975844755926116, 1.2965472444933477]], 'K167': [[37.23800213174722, 37.23800213174722], [35.14042052730453, 35.15307172353503], [36.873858973973356, 36.76963859528511], [32.54375433232545, 32.29658065511031], [31.631033451294375, 31.539945548797757], [29.328354531106275, 29.36102257659044], [26.517338595869443, 26.524783385546023], [19.32359245872925, 19.350649410027174], [12.268784286576327, 12.326473499222585], [1.611278678425998, 1.6111056944237803]], 'K168': [[30.54124244468191, 30.54124244468191], [27.488629598904364, 27.526567594052743], [25.697108148166183, 25.73344359758517], [22.732095816990736, 22.787455910039245], [20.786522759492804, 20.779696072675055], [21.526738457089362, 21.46849188360255], [17.063295574554175, 17.116995329972053], [16.806970114787948, 16.7692974926565], [10.215094550908448, 10.35088810547182], [1.5503154867563222, 1.548906404640236]], 'K169': [[103.37537123428825, 103.37537123428825], [91.26814715348806, 91.48675368856473], [85.31385387298944, 85.60279506612002], [72.48137159577527, 72.332986129212], [77.20856728151439, 76.8181645737729], [51.7333504055454, 52.02637586713134], [47.9728368801192, 47.89243912539438], [44.93381800995096, 44.897320030460435], [33.9813600639009, 33.974250139186864], [2.3569063207342498, 2.3592603678053106]], 'K170': [[71.6360980945843, 71.6360980945843], [70.6406224503569, 70.56465238640038], [59.95141273954474, 60.110626986036685], [55.21012055814613, 55.40188954270465], [54.016671582577665, 53.77554512126662], [51.97188035947733, 51.95387174585326], [39.31488587297613, 39.481185819593925], [30.78785400614401, 30.806428126889486], [20.913384496164714, 20.917918946289443], [1.2817274996189592, 1.2809245009496648]], 'K171': [[86.12461089751466, 86.12461089751466], [82.81058976518001, 82.75022281052448], [67.08328992220707, 67.28052869435031], [57.02377113686548, 57.11131062166416], [54.589580161537405, 54.36607148755542], [57.62298705743851, 57.44735395854767], [48.28468806983607, 48.404713643085515], [39.783231884396656, 39.78253993734002], [27.09852660367386, 26.863742278934982], [1.1730655978286684, 1.1714070928709788]], 'K172': [[71.09590826322238, 71.09590826322238], [64.13379213098594, 64.25781080916543], [60.315269623879985, 60.40693325695243], [51.267065371472945, 51.18925593050848], [41.18441711344533, 41.240836584990944], [38.0238094048426, 37.879056625976155], [30.312146698432336, 30.3355069264762], [22.796654934572565, 22.800886939999536], [22.60702926683181, 22.40048226744426], [1.499021538065772, 1.49889484249321]], 'K173': [[42.1568506139313, 42.1568506139313], [40.4486468824279, 40.39080298638817], [37.08126711069293, 37.003630884745796], [31.67947934907769, 31.734748079210497], [28.280119688248192, 28.24331280765728], [22.546700938468664, 22.50999656880982], [21.870914224375976, 21.789344622751482], [21.157488389606037, 21.069738607905585], [21.72133098408562, 21.438996495126403], [1.5940707723101573, 1.5947142204458904]], 'K174': [[39.683527944169825, 39.683527944169825], [38.28834786582548, 38.29414847832641], [34.83918879152912, 34.871121009090906], [30.246047899947225, 30.21190800038532], [26.345507246552543, 26.26706756624674], [25.7656690633023, 25.70595059073899], [18.801626181127197, 18.86227392138998], [19.6261591552434, 19.53576060441472], [15.255172375143449, 15.138396654719847], [1.8314609750529323, 1.8330731429401745]], 'K175': [[38.64947644543378, 38.64947644543378], [34.44535050007079, 34.52201804002502], [33.36957719060427, 33.4360071740688], [26.49572756242797, 26.15393999353716], [26.962799136306376, 26.82066362495926], [23.748077273703508, 23.75972170826404], [16.51546854356972, 16.565078204739933], [20.450847870483745, 20.32809800259164], [14.783493301638362, 14.765473049564006], [1.7436993012966138, 1.7439475273082823]], 'K176': [[126.67503482819468, 126.67503482819468], [116.9475515831779, 116.79476359252686], [113.51542260727801, 113.09265063946508], [119.27352911771149, 119.7692711598493], [105.874630981916, 106.31411330503174], [109.07684969924411, 108.96356964400144], [63.306736593930616, 63.91281996046832], [59.40247891130073, 59.27988090708278], [51.959742688056984, 51.77263824784444], [1.6170226828837209, 1.6186454921201259]], 'K177': [[66.33634570560994, 66.33634570560994], [63.590083479871915, 63.55875580507032], [47.40329708172611, 47.65139368513732], [48.55534144719856, 49.339336460696906], [40.40920350298864, 40.6064798061182], [41.440624287638975, 41.57356791748532], [40.28345035262812, 40.296051045913536], [30.389052412011324, 30.434024275185394], [29.305830146260778, 29.052562729554115], [1.6157353680461055, 1.612657496214093]], 'K178': [[63.771799209537946, 63.771799209537946], [66.18705842122766, 66.06830134907577], [70.38267321491287, 70.07363594188018], [57.84189481291596, 57.18391895516812], [41.663154446241464, 41.80710499537273], [37.56156847496717, 37.24258336630792], [29.79381757746657, 29.70667517320595], [30.30680299591572, 30.16525339492804], [20.095655531983436, 19.88721986912014], [1.7380082977202362, 1.73960800464152]], 'K179': [[71.92640891957231, 71.92640891957231], [72.04609123359855, 71.96147630577657], [72.87794796504157, 72.61194245595469], [67.68058156468038, 67.42604646514566], [54.006988550535986, 54.179539016697454], [43.08342104566889, 43.15300153382964], [34.770570436347576, 34.76411398475782], [27.925737122516658, 27.853389849845584], [19.76288807718138, 19.79588491383608], [1.5861422734405664, 1.5862545567815334]], 'K180': [[123.17034777762227, 123.17034777762227], [115.11917847317919, 115.23369235018338], [113.00149880972293, 113.07985403043816], [100.00247821117037, 100.01094052251227], [86.92712940567532, 87.10525653087461], [85.82094948558147, 85.78843185178297], [68.90076278739649, 69.03647296252495], [49.75521186084197, 49.894943133942405], [38.61696728338144, 38.51175711501617], [1.06703107905365, 1.0637493701297123]], 'K181': [[89.93014124510248, 89.93014124510248], [84.98060623355242, 84.92801687147872], [72.6060063209231, 72.75923324877819], [65.18425047124997, 65.31735031090354], [60.791191982704035, 60.51375486959329], [60.84219352067299, 60.7430725961894], [48.62417357339446, 48.72087916856335], [41.01980474728331, 41.00815472528493], [28.08009734329183, 28.068487639306532], [1.2494818248692972, 1.2476063056733253]], 'K182': [[73.59660745492029, 73.59660745492029], [63.62717715400124, 63.82197704405179], [52.42315769548072, 52.68549814963027], [51.41065207953851, 51.77610488635648], [48.05342579706235, 47.98450461275539], [45.46235962562886, 45.45610197209021], [38.7227376926668, 38.77926842410162], [32.20749881141591, 32.21741773243791], [21.146009844471152, 21.299067954362876], [2.1983610272776675, 2.1987985072599576]], 'K183': [[94.40257148543598, 94.40257148543598], [81.3556297842149, 81.64170066139927], [72.5231639836864, 72.88300894951242], [62.55966508582072, 62.49969766632481], [51.994095304336625, 51.932489813615604], [51.879092977326394, 51.63727310023188], [44.66672172936072, 44.713740730787045], [31.221815915882388, 31.326382535059345], [24.677042875601973, 24.663057911683648], [1.537979302511515, 1.5382208594329894]], 'K184': [[47.19025960014629, 47.19025960014629], [46.45951538302631, 46.39877287068599], [41.41950186807163, 41.40543826675755], [40.0984768394339, 40.245548251407065], [36.323303871298506, 36.319000676890056], [26.713436553748867, 26.82563763706453], [22.007325105001332, 21.989483113098977], [18.23561500481735, 18.147922239948148], [16.10720229984223, 15.96537845003634], [1.459586605989519, 1.4611517964283631]], 'K185': [[55.55393681335268, 55.55393681335268], [70.99066594706753, 70.27340619935768], [70.04247740853285, 69.2529916151431], [70.50691624596034, 70.64773649927443], [82.15586499261657, 82.1298519280007], [83.80905108766478, 84.11318380902591], [80.97188938953374, 80.95150482614575], [62.01492004834094, 62.00427427763884], [47.995324169935444, 47.39982136707702], [1.4013008468083843, 1.4019350457484634]], 'K186': [[71.57817855853334, 71.57817855853334], [64.79803409727464, 64.87845766292574], [59.82751010267644, 59.91598848032716], [56.80920677387038, 57.12230847996559], [50.16549172605521, 50.173944926516135], [39.38470765837505, 39.460933183214685], [32.35859447646852, 32.37107386124319], [35.267751918703645, 35.14806690239288], [25.376878467389666, 25.296484552729357], [2.1098462075449964, 2.108989534801505]], 'K187': [[96.43421414169711, 96.43421414169711], [90.20169444415134, 90.25948085991567], [86.3341734865888, 86.29038643578605], [60.57435821900792, 59.49749470126073], [59.02804665805853, 58.45419609557981], [57.689548449463196, 57.563567614123315], [59.32051061512794, 59.214641571645245], [54.889357646850314, 54.814433733830555], [32.50802354469977, 32.73537650483982], [1.3836350704104559, 1.3864576634335073]], 'K188': [[43.41000596637968, 43.41000596637968], [40.44587991375852, 40.45368003796464], [33.93628097395779, 33.998678985635806], [29.930914784241, 30.144516218968164], [26.91979509057635, 26.898762403877033], [22.692970520461387, 22.6567974391708], [21.387850944060645, 21.319936510576348], [18.083625578916102, 18.036627676491786], [19.063485956444996, 18.781202012514623], [1.7927809661925187, 1.7931785558092077]], 'K189': [[57.34236938532636, 57.34236938532636], [49.50331490400084, 49.63382327175044], [42.709433279587735, 42.94632167972168], [37.867694894031196, 38.04164808648676], [32.387753821895224, 32.24826560687172], [28.469981483904274, 28.435277898080688], [24.692911295379243, 24.708453632856955], [23.25916625481451, 23.191336793884048], [14.196590812656229, 14.153019745075671], [1.35887337110862, 1.3576321421651414]], 'K190': [[24.27606125777028, 24.27606125777028], [25.81206902585852, 25.73580093970256], [22.780612743678805, 22.72948732496174], [22.09374695452859, 22.269537534340223], [19.935328844260585, 20.024729685881436], [21.29294774064031, 21.292529567516826], [15.952002655636974, 16.022576562589894], [12.571823493494469, 12.55941246973717], [12.83765968861265, 12.714234082988094], [2.2558230907949826, 2.2551034626525928]], 'K191': [[70.06852367338445, 70.06852367338445], [58.94399481076353, 59.19211010305525], [49.69818986563047, 49.90765336893496], [54.39793456945882, 55.1917774287839], [50.25096569870319, 50.33001948375827], [45.732271305775306, 45.779192851850816], [41.68142386618779, 41.698841979916985], [33.591512822512776, 33.62793010912317], [19.740796214914578, 20.00174211034939], [1.7024018847606814, 1.7019852583086554]], 'K192': [[36.511221921642594, 36.511221921642594], [35.36603971100988, 35.31732332613137], [25.267683107538648, 25.333305174658353], [23.609677737206727, 23.896513461758737], [25.151790356880372, 25.10384004829313], [25.827565160363505, 25.93745886769597], [18.872496877019433, 18.954864462648334], [14.144826420983858, 14.134033703169704], [11.611118766520136, 11.603018203203801], [2.079416720798588, 2.0796196811805636]], 'K193': [[50.615737910566, 50.615737910566], [48.204257527574384, 48.19096855099333], [37.49731106333829, 37.48886551233895], [36.325585023653225, 36.717236145317365], [38.64513401497382, 38.60576811166385], [30.901714504473745, 31.01900644934474], [25.96669253529714, 25.9947618654221], [20.817807958028414, 20.82793621274602], [13.887244430114464, 13.771903926547418], [1.0844735051613281, 1.0848930593336428]], 'K194': [[118.61060447116088, 118.61060447116088], [119.80468010609701, 119.6615921389554], [115.82290059626412, 115.51253764266933], [105.18677061328903, 104.77953919867227], [79.82761621735625, 80.10526318437186], [56.22546937060056, 56.26002063248879], [55.715298656954324, 55.450341437961086], [46.01324532975489, 45.934676509333585], [33.7060989541874, 33.606086760550326], [1.5861712917498487, 1.5857192582028663]], 'K195': [[94.0863933156515, 94.0863933156515], [79.95845469288875, 80.25413544526212], [68.84868050033207, 69.2660582295918], [66.32084262203605, 67.10956751535139], [54.772321394019194, 54.93332249411786], [43.512715886671515, 43.41144115230825], [30.566333209261483, 30.609755693602903], [26.622732260538484, 26.477030073104096], [25.61151484852422, 25.347146624530467], [1.7805040111377173, 1.781298113138235]], 'K196': [[31.791455388382232, 31.791455388382232], [28.254398246707638, 28.29079798944855], [28.790536338926856, 28.74622661437127], [25.256889082594842, 25.130080074649445], [20.448415219706988, 20.483342074994084], [23.01764132685139, 22.984461283163984], [18.5388602901646, 18.60342268638721], [14.59885611322378, 14.591719570263818], [10.479165798475535, 10.557646935154132], [2.3802267177897862, 2.3805060473637143]], 'K197': [[80.75704874462146, 80.75704874462146], [62.26759639836531, 62.629735449581624], [63.909131875735085, 64.08860883317382], [60.009662235512856, 60.09613523449496], [62.96203720462651, 62.790149401189154], [54.26338105195075, 54.4519898541651], [41.525519771356144, 41.579602900179246], [31.709852937682804, 31.748398039093896], [25.732048701042444, 25.709264369004895], [2.605501012004044, 2.6060741961735765]], 'K198': [[64.34685277932624, 64.34685277932624], [54.26789626791836, 54.471431935910786], [48.51997242839955, 48.76047785953291], [48.4574590318061, 48.89329925991649], [43.87632281230801, 43.77280925421605], [45.766834861867345, 45.71313158558259], [41.08095161055885, 41.10757664618659], [29.80385234952812, 29.88249873043315], [17.608724966949897, 17.679835148439217], [2.2620883873039315, 2.25969792007889]], 'K199': [[51.98837289999019, 51.98837289999019], [57.538703510346615, 57.24131529752854], [54.07181537988201, 53.77518078577931], [52.24714074514388, 52.22173119174288], [57.978914449466544, 57.84153053690478], [57.778058822744114, 58.01134502105018], [50.595528853303136, 50.6653152179458], [38.81763383787034, 38.74591549703916], [33.00955976256178, 32.47030744220552], [0.7275871637914342, 0.7275764558580684]], 'K200': [[34.76329682282881, 34.76329682282881], [32.02308387338293, 32.04352193971519], [26.981006440389915, 27.10430767717201], [21.912449470603814, 21.950732983218728], [25.792876105210816, 25.571431304317386], [28.394683323338963, 28.38470986637319], [22.30843811267979, 22.399010170082455], [16.924640358129608, 16.92819841357859], [11.884531691115923, 11.867294059447772], [1.6625112869719436, 1.6629875007546313]], 'K201': [[99.71653538717517, 99.71653538717517], [98.17015471346224, 98.08347540471362], [73.06017087607428, 73.43291218005298], [76.19850474744129, 77.58002698744616], [63.63162942257748, 63.92766586765788], [62.11456939790994, 62.334421538559404], [60.57955486836661, 60.56528039296454], [43.574035950135624, 43.67025984423702], [41.99705822651735, 41.655776385940214], [1.4450125842959747, 1.442327430041168]], 'K202': [[30.85542894645952, 30.85542894645952], [29.270111137882317, 29.257864769226746], [26.539059313320912, 26.524924437841726], [23.5275619843268, 23.53585765489631], [23.00141020305896, 22.95659840964158], [25.254726719885195, 25.171659916174796], [19.49689060487099, 19.58836034601736], [15.584194631572256, 15.602033212532787], [10.566225144216622, 10.531809960064571], [1.2158773454280412, 1.2156981509206972]], 'K203': [[57.520847749290446, 57.520847749290446], [62.10947718733536, 61.883204563770946], [54.479007363934386, 54.43045292724997], [48.89410605013528, 48.95780859418647], [49.32350687276901, 49.160090217356014], [36.65627403166686, 36.82185940935482], [32.72182613747115, 32.68398066676168], [24.750871350465353, 24.786239469936856], [18.337290027986544, 18.3622765854837], [2.27941156210852, 2.2778847753639813]], 'K204': [[43.70805275623285, 43.70805275623285], [43.528132895320944, 43.495445727266485], [40.69742481704962, 40.71110804055415], [34.57809654222419, 34.358472497592835], [29.87063016018634, 29.804222815731105], [29.868427765125265, 29.788847576647495], [25.591285372277124, 25.63055910467117], [19.13072971750207, 19.186573563117143], [11.565678231123751, 11.71045115128628], [1.65253466253828, 1.6530853887873913]], 'K205': [[53.35230680691472, 53.35230680691472], [51.27476819935552, 51.256634668466184], [49.02782151253914, 49.02861829678474], [45.32489150339103, 45.29402913874256], [39.86515371802978, 39.88536267620058], [33.599139974056456, 33.68070307982501], [27.0814892653472, 27.152192662609774], [23.461013163101974, 23.424305033198262], [17.955198746413735, 17.814173929424893], [1.6283182878935967, 1.6282384226255766]], 'K206': [[40.9949615672923, 40.9949615672923], [38.009663867643056, 38.00118027763979], [35.621607667045495, 35.572788348291915], [34.341800586350566, 34.44879946121252], [31.467992753219583, 31.489425226195134], [31.77820861714092, 31.696404949117778], [22.92603073248221, 23.03630534298709], [18.984491194229644, 18.999697278942477], [13.369217597087866, 13.354333634097475], [2.2028507380974953, 2.201469117269353]], 'K207': [[34.52656048428531, 34.52656048428531], [35.27108962693975, 35.20779313200247], [29.947226205276014, 29.95905580074108], [25.362196182361355, 25.351745299291533], [25.398622615271183, 25.25535367573855], [21.640110735546315, 21.686108247970846], [17.14454288212267, 17.17249318839146], [17.21992456339736, 17.148653253484547], [13.7327446761186, 13.59115265734213], [3.115279958325302, 3.115077131614282]], 'K208': [[58.47141272934724, 58.47141272934724], [52.382757949131594, 52.46155346628064], [55.61172278826963, 55.539677009939226], [47.37055607555856, 46.971577359942394], [45.46363876922926, 45.37527936372724], [37.038072906549985, 37.104169471535194], [35.56832088189294, 35.41900363193843], [27.82517259126897, 27.871029064738075], [22.7262233434852, 22.78466014669794], [1.2598051545016697, 1.2580231713503225]], 'K209': [[21.296065474429923, 21.296065474429923], [22.564813393045096, 22.498927231951747], [19.3874144090861, 19.35180169215792], [19.21205701787651, 19.40309807781224], [18.06371784554511, 18.153841255769443], [18.226785341728462, 18.23705048556774], [14.221556354051875, 14.276261837529232], [11.18893811159651, 11.171354281040053], [10.361934635378732, 10.26569051398781], [1.7452600799826117, 1.7446739567846234]], 'K210': [[53.287178894310415, 53.287178894310415], [38.60311456309773, 38.94330499201499], [40.44251474631254, 40.48274846628504], [33.936520232936154, 33.662450795857644], [33.2421166149493, 33.1450858852567], [35.51266443097501, 35.58446528172506], [28.704818186147108, 28.773616090818372], [20.711044308383087, 20.65678956504724], [20.006602285264684, 19.648553966528635], [2.0915778581571893, 2.093535218240371]], 'K211': [[49.76343047344208, 49.76343047344208], [52.70929562993661, 52.57725225773252], [45.44606028180263, 45.46602643824877], [40.31756148551566, 40.23913348471016], [34.47804673830203, 34.50246860673851], [30.24153448547436, 30.188009756612878], [25.179640227507228, 25.18921318059006], [26.804978679601653, 26.714834000221117], [19.80368316390671, 19.796273659624205], [1.1375030352298863, 1.136099107336643]], 'K212': [[42.85996592928991, 42.85996592928991], [36.93572914796101, 37.03264706975376], [35.04354652257358, 35.16224868642064], [29.309264578586763, 29.241880756375735], [24.500307377239384, 24.47908255602128], [17.902306108572283, 17.821075667767257], [21.48759480343555, 21.317607604743294], [16.062720135717786, 16.05332679756379], [13.234496737752856, 13.08639780001733], [2.0557501400867455, 2.054877929902908]], 'K213': [[56.286352177611256, 56.286352177611256], [56.35604505294061, 56.29388095762617], [50.591355499704946, 50.64217568803094], [46.84089358811944, 46.859772952883205], [40.874200688792705, 40.86218133320364], [41.24237621052698, 41.11472597975152], [35.92165733258792, 35.95583473976307], [26.79649955102111, 26.819517880423525], [20.045465846730462, 20.002933636275433], [1.4189756985576418, 1.4192252783236161]], 'K214': [[35.67296855015078, 35.67296855015078], [34.384168764491655, 34.33445914295349], [30.0852210916506, 30.055597486030454], [30.90486703779178, 31.343922865130992], [28.32040280503547, 28.360218341125698], [29.01128354900915, 28.96418784978125], [25.005354833995526, 25.020031838585126], [23.543769506694304, 23.479830258040213], [15.43992940972038, 15.522109549430027], [1.5001023227078878, 1.4999724697223606]], 'K215': [[146.56486681122828, 146.56486681122828], [136.3567556203162, 136.52028029576073], [125.02966479164414, 125.26093133688607], [118.91935021691604, 119.04409345447334], [101.61897838362383, 101.89380742510178], [89.65320615797076, 89.53166660427934], [75.83481093812972, 75.93434044379111], [48.351098779875905, 48.56048169592271], [30.860393051183834, 30.822865248952244], [1.27886512044523, 1.277439181646481]], 'K216': [[57.84623626548189, 57.84623626548189], [53.06221756276204, 53.15818674405251], [50.9554810738493, 51.00213435322507], [43.81811880240212, 43.54997684382337], [41.717226984033886, 41.665626916808236], [46.274317352702525, 46.13564418717519], [40.12011739072796, 40.17758232282866], [25.015158583813356, 25.122912344819877], [16.05437007663943, 16.046522643084447], [2.2859345072673167, 2.2875354251878415]], 'K217': [[45.60785657786094, 45.60785657786094], [48.651983795039705, 48.410871078166394], [47.63490199165916, 47.37240444573331], [44.59024989780122, 44.59307790128167], [41.09020511006447, 41.22156179063333], [46.926024420854944, 46.95205426097008], [35.53240281138536, 35.64719854003537], [30.700037399091862, 30.64469266520639], [26.80551412348779, 26.229836527933532], [1.1950556345600944, 1.1955040980247256]], 'K218': [[72.52501372244745, 72.52501372244745], [67.85280005611898, 67.89895168212398], [65.76158661341924, 65.78654932069568], [60.64050353781067, 60.43043872046677], [61.30616699079264, 61.12802036178864], [54.64963800032213, 54.720213828425464], [46.54665552273135, 46.641072529046426], [36.377080749807135, 36.42943907449109], [21.533019083793896, 21.956316541620566], [1.4983384311291215, 1.499044927640622]], 'K219': [[40.28749299374481, 40.28749299374481], [40.328802408477706, 40.26879379194394], [42.25251862002227, 42.07679718532422], [42.28162888020179, 42.25509361221027], [33.90082263289746, 34.096595275373424], [24.619829226176865, 24.664557548131686], [24.806237242131793, 24.73677360456186], [22.35818412508997, 22.340118898768335], [12.529733203826932, 12.655327001318208], [2.4472554778133317, 2.4458352923011297]], 'K220': [[112.78567005658607, 112.78567005658607], [114.52468683602584, 114.32179632065447], [105.41463750882394, 105.2782134953917], [99.17825137453869, 99.10169924775079], [92.49359327144387, 92.52737752781685], [88.42051167634736, 88.44270455013383], [74.57830101553846, 74.69980709741156], [56.36460850776686, 56.49080334143921], [37.96696045327811, 38.23462434551152], [1.5013393410610263, 1.5039947637369917]], 'K221': [[62.50259020974611, 62.50259020974611], [59.64374103918998, 59.49337781329234], [59.57220446205473, 59.09162070822648], [51.82165502232539, 52.27077519893019], [54.34108699003869, 54.26860112023784], [58.214555905921216, 58.24646646452725], [56.73427327672731, 56.57730722618177], [56.90134804529484, 56.780750225071365], [33.418742021175845, 33.861945418658024], [1.2279020952448492, 1.2346044470366306]], 'K222': [[59.892236668629785, 59.892236668629785], [54.812613105801574, 54.89268636277041], [53.46018337001791, 53.52053968742083], [43.750573201578675, 43.46431014063152], [38.628845958123804, 38.53489525886417], [32.9320781066607, 32.91237149912138], [30.77693406919882, 30.729747524380993], [26.19483510447399, 26.109736116168325], [21.110690969853586, 20.855817205434565], [1.5424728795700235, 1.5406663245652303]], 'K223': [[100.90085443578988, 100.90085443578988], [99.47521537112499, 99.38700978554988], [74.33162366724765, 74.70612487078095], [77.25628784616795, 78.61991236992155], [64.2955133193972, 64.59414451463026], [62.93093781981357, 63.13092065532879], [61.57599803018026, 61.55813401983403], [44.6172128580067, 44.71539889362837], [42.48042443101623, 42.17150092416444], [1.373099849267962, 1.376352249644811]], 'K224': [[32.47085549944606, 32.47085549944606], [29.178512028533255, 29.203157610708683], [31.510305889659396, 31.28494301381443], [31.371889779082085, 31.31995144666713], [26.846058029418884, 27.029755157578865], [23.42485524319245, 23.492033950897486], [20.563716512645197, 20.482459883338706], [22.881228252396017, 22.768208774833443], [18.051132840207625, 17.994125034032713], [1.8278891565992896, 1.8266711972750036]], 'K225': [[45.09095580980824, 45.09095580980824], [39.88010540922362, 39.97333923762963], [35.04658626315749, 35.179725533262385], [31.30651950462786, 31.413295977875595], [24.28416588792023, 24.325045752385865], [21.041991848920567, 20.945778626768497], [16.854458778050994, 16.825610952231365], [18.001033475183135, 17.904807845454727], [12.84020292647857, 12.711143963157832], [1.6453939782119047, 1.6453370012084492]], 'K226': [[46.90604776812246, 46.90604776812246], [50.29407272162285, 50.13439712966588], [46.901383240056745, 46.7847039740065], [47.30981253810294, 47.54421036896992], [47.81280786115166, 47.81870696510286], [34.91764972737337, 35.10036108854757], [31.852426638921134, 31.793823130028528], [28.058125171662496, 28.068784382873197], [19.320796844711097, 19.418146768190407], [1.9290641898765921, 1.927311211617721]], 'K227': [[86.62341844107571, 86.62341844107571], [90.91610596168151, 90.64476819861441], [80.96928070374379, 80.89860222994729], [73.25535608775056, 73.36498968754965], [70.46569283982538, 70.29248332008603], [56.36747402627092, 56.595052297853655], [44.67581256671947, 44.747131395100105], [32.774769921337565, 32.83722641633531], [22.12870365386908, 22.192106954590344], [1.5274082694831328, 1.5269173084103993]], 'K228': [[33.946999318115914, 33.946999318115914], [32.7228507987812, 32.72424416232922], [30.018278497546756, 30.051354771856783], [24.039487814800363, 23.77516538778653], [26.145346005671637, 25.976011683061728], [20.9679702553242, 21.045288287377314], [15.375437495593719, 15.387891753667574], [19.255813469520902, 19.148705828957834], [14.07919072792366, 14.085543911411005], [2.0005474090208164, 2.002351596318015]], 'K229': [[25.310581765959107, 25.310581765959107], [26.19365349510625, 26.116201551211716], [24.565211522585976, 24.471059159886224], [20.662677901470765, 20.53792318047732], [19.35441249446839, 19.329645962163653], [20.77501204042175, 20.701337385837025], [17.669077738832627, 17.707411303488055], [15.076347702422918, 15.0627265978347], [10.425407064929466, 10.434345643145456], [1.6023243864079981, 1.602857591508705]], 'K230': [[66.29718397826869, 66.29718397826869], [63.850535413567826, 63.82933504341846], [60.67325071191104, 60.61907492939933], [50.0983551957209, 49.7361829935523], [39.320579409028745, 39.3371735805308], [29.603775137954948, 29.394618887704638], [27.847536848413053, 27.673658191224142], [20.079443564434815, 20.040938728467328], [16.644201290297048, 16.41543427263504], [1.2837369056477315, 1.2851770862585812]], 'K231': [[45.80617027682614, 45.80617027682614], [43.80856649769859, 43.823707779619376], [38.50529244957133, 38.55881206148316], [32.62374777580209, 32.43686937779156], [31.591882460633418, 31.483649330748918], [30.050415933656893, 29.991796517931213], [27.71056485012015, 27.699919232812697], [24.599305508379455, 24.591110073542943], [17.440512853870835, 17.63736959969206], [1.603431576270476, 1.6012586929603374]], 'K232': [[48.7693847793913, 48.7693847793913], [53.35164040298031, 53.14255011504264], [48.15045546680454, 48.07028326387342], [40.279500055957946, 40.18217038556713], [40.14926751346138, 39.931403984919456], [35.49678040058862, 35.531679393462], [28.901987727966308, 28.960628121761566], [20.436953351922366, 20.486755802350256], [16.597072998574287, 16.611172799605665], [1.8037363176060353, 1.80212502562227]], 'K233': [[38.53403179434523, 38.53403179434523], [31.921778709310303, 32.05378539093504], [27.848599802890003, 28.049784426853634], [27.205172240507316, 27.454393081173333], [22.247995992863785, 22.277760461054662], [16.4474384635718, 16.41104728473458], [17.282440996858725, 17.15182283513734], [15.487764212392769, 15.446325225723504], [13.223701009838532, 13.18516967975693], [2.23120176872202, 2.231405393307389]], 'K234': [[64.2914320506177, 64.2914320506177], [60.250733387713666, 60.19884329623396], [58.96456451631065, 58.827732837696985], [52.53720915640249, 52.054913154218355], [50.4907213883921, 50.379515981606154], [47.081696713848075, 47.089777760685756], [38.98344771500192, 39.02804090325745], [33.07511130761113, 33.07475933311759], [21.938017207301492, 22.214568224181708], [2.3363693431097383, 2.3360203493219998]], 'K235': [[32.02958084478098, 32.02958084478098], [31.792443520896487, 31.747988723290455], [31.285049450143482, 31.23463667011887], [26.044019265062865, 25.817700764205366], [22.188428604609037, 22.149897714560755], [21.916373647024287, 21.814925559103333], [17.655023499064487, 17.694502841362493], [16.231296455622726, 16.219967369907213], [12.138877426028715, 12.083120647457486], [1.4848033496153286, 1.4841362828929467]], 'K236': [[43.07124181980545, 43.07124181980545], [40.423103496315996, 40.27485689892694], [45.181862915823835, 44.67783958912866], [36.16001671468897, 36.388481760943556], [38.783168960527, 38.71130396747111], [41.1576604930255, 41.24447528077373], [41.757537525325226, 41.600294342593315], [42.44159965058376, 42.32589485078431], [26.112857668815952, 26.309325450312], [1.0518643436988204, 1.0503371048910868]], 'K237': [[41.07892851499947, 41.07892851499947], [35.025743695526266, 35.108339215015036], [29.502204651237864, 29.571776628580395], [31.151605979954084, 31.785411496643725], [30.221885611304657, 30.32584665957169], [27.154264108841787, 27.29204808732787], [23.783621049920264, 23.740173526146524], [22.528117106404586, 22.483296896663003], [16.184502490033964, 16.17800607095593], [1.8613645651818072, 1.8609483281477401]], 'K238': [[88.92690336781666, 88.92690336781666], [79.84768044840924, 80.00057737512294], [73.10672942006009, 73.27753448383821], [67.49290939386105, 67.63465895674332], [59.46520670880024, 59.38901842788511], [48.96513011557691, 49.068773879629305], [43.41614492574324, 43.40956956617264], [41.86633220824666, 41.76384729242709], [28.72954225547928, 28.598421139019603], [1.391053894181046, 1.3932105048499595]], 'K239': [[39.76965923188647, 39.76965923188647], [44.18755373369599, 43.901758012469244], [44.94547796752035, 44.6041895397728], [40.53706722795415, 40.34668976848918], [39.65639379038022, 39.723212934317836], [44.36244622330335, 44.4189149013151], [35.47550280646334, 35.55743029165363], [29.3708051704103, 29.326545943346197], [23.60605974641852, 23.116614184374583], [1.2702877212850725, 1.268403456003303]], 'K240': [[27.436794462738906, 27.436794462738906], [28.306698374351186, 28.245723031013046], [22.543612258309736, 22.6132064811626], [18.599070786502846, 18.65292894245199], [18.434102597582967, 18.34026627047979], [20.887766957806164, 20.827289542518706], [17.960311600985268, 18.00849440209352], [15.780291986031045, 15.769171838366386], [9.69048274265207, 9.645233690329894], [1.4831536682577149, 1.4841482798119454]], 'K241': [[70.53639393331696, 70.53639393331696], [71.7427871775499, 71.62437616730426], [70.97392541381824, 70.8094812966925], [58.4583090198625, 57.92188501102325], [46.70560754411824, 46.744946048374665], [34.26115607686748, 34.41913332570289], [36.31005728240007, 36.12042319942016], [26.760425836798294, 26.72801238980885], [17.587451005655932, 17.5882167812464], [2.2349678484746938, 2.2349142746799893]], 'K242': [[54.87708315705435, 54.87708315705435], [53.73783136655318, 53.68627056516967], [48.932890746037515, 48.908877391071535], [44.09995719202183, 44.09564410652016], [37.42294707930158, 37.449271951931024], [27.224312316464058, 27.20474114402913], [25.61063268306813, 25.53318993805937], [18.268881997048886, 18.230995846034187], [12.669480030200026, 12.631780115741275], [1.3406607134488326, 1.340811559879486]], 'K243': [[41.187151090566466, 41.187151090566466], [38.21565597182141, 38.21381756883775], [35.792996327362246, 35.76407106504995], [34.964493255798466, 35.09229120347253], [30.321619034015324, 30.37721890344838], [31.262808961294343, 31.151381830291445], [22.34229885751604, 22.452565227421655], [19.149006985525016, 19.158755240644698], [13.181361717694967, 13.18247638291663], [1.6053086398997027, 1.604526348558376]], 'K244': [[58.68411042255937, 58.68411042255937], [60.98391390579438, 60.85694805824661], [58.17530295702294, 58.14212803086208], [51.89175505538082, 51.813290520973695], [45.75656137614868, 45.781558133899445], [35.84293663960266, 35.747799628151974], [32.77031543593657, 32.742875976796896], [26.949863175244893, 26.92378398263829], [22.08781405593368, 22.049274568792868], [2.070856788449879, 2.0705044952409555]], 'K245': [[66.12577452518032, 66.12577452518032], [59.716460512163565, 59.838117522141964], [52.9476664486685, 53.15180684166749], [50.92322331445131, 51.16507197956088], [37.946243728796155, 38.07509170453282], [40.84444628397876, 40.62144944713202], [35.965703849780596, 35.95190524972707], [29.159877793714188, 29.161953933468613], [22.74190275842173, 22.74653105953802], [1.3150634583042367, 1.3147470627407107]], 'K246': [[37.18762981860778, 37.18762981860778], [33.80020298274376, 33.83951807970924], [32.68073493743742, 32.69305727853443], [28.76632106405437, 28.738027722163142], [27.273287124681616, 27.271682864798233], [24.876474428447736, 24.906953002237284], [24.462868599169276, 24.402861802233343], [20.19904598886316, 20.203280319051945], [15.669565786439664, 15.550829164960788], [1.9704509578675915, 1.9715890233830187]], 'K247': [[59.274209040937265, 59.274209040937265], [46.917401033559145, 47.1366639353514], [40.28146043585864, 40.455586391974265], [40.15885876148103, 40.74247717459368], [39.615734986911214, 39.640263237972576], [36.23058149347274, 36.303038153986144], [32.70308444712425, 32.67147465054903], [20.238415119548463, 20.1946147109489], [20.786711728120792, 20.196662491772173], [1.1357383101515337, 1.1346991380592133]], 'K248': [[64.13442869425826, 64.13442869425826], [64.00497552695546, 63.96063471092824], [61.347814084947984, 61.32837791888548], [55.83206092016648, 55.690119267561855], [49.30502353896086, 49.24405477221768], [48.224679226591945, 48.13598133960977], [42.391696060563056, 42.42201955374482], [35.66579323325056, 35.69698748004348], [21.191669955405047, 21.46866173262048], [1.1742127041619783, 1.1733218993726884]], 'K249': [[74.64921626289278, 74.64921626289278], [68.94004176757527, 69.02289422661157], [57.01576178077254, 57.33431069831844], [50.29305989973143, 50.56835296854141], [44.51025505773755, 44.45676369955253], [43.023056990512245, 42.943398312524934], [37.687675146518146, 37.643523013740996], [25.109225866502346, 25.200907563108565], [21.928598911022316, 21.67102108597588], [2.5726887983251037, 2.5717189936691596]], 'K250': [[63.3752758713951, 63.3752758713951], [66.16441106507506, 66.03607900516641], [70.09371226165987, 69.7823921436396], [57.41640998636113, 56.75306469801767], [41.574342945009676, 41.70469074748604], [37.79917826073989, 37.487878848723], [29.76788640263341, 29.6893811491285], [29.861978883825188, 29.72360413697568], [19.7844918879823, 19.563517455476504], [1.3600407190791515, 1.3607817385160794]], 'K251': [[142.89082660619655, 142.89082660619655], [151.81729840518733, 151.44447117817148], [149.8602479275052, 149.29620062476408], [129.0304464296871, 127.42047909412466], [105.36676944644928, 105.3760879345315], [88.62824121120593, 88.35351472870445], [79.84659660167783, 79.6597406478998], [50.242863300641325, 50.438047268241334], [31.300318775826014, 31.479269595675408], [0.6674225711982061, 0.667453200901029]], 'K252': [[53.74536987502143, 53.74536987502143], [55.995319994926014, 55.85639123221875], [57.783780699028775, 57.50751473530295], [42.6152396839738, 41.82354226019303], [44.91245496990465, 44.60153338173492], [46.572079338955085, 46.53330127852714], [44.2275313248912, 44.22547603552135], [37.543275518426135, 37.547420192860336], [16.869399391558904, 17.1242920853546], [1.096684691130958, 1.0932908942480657]], 'K253': [[30.341135139521285, 30.341135139521285], [31.143010310334617, 31.076376538250102], [24.903201874903104, 24.964286355688316], [21.028661622161742, 21.11578065577699], [20.95109294447982, 20.863508497788235], [23.757987389213085, 23.698416120887003], [20.929099345333473, 20.9708974862295], [17.450989906056257, 17.444898640620902], [9.485039486228475, 9.46726615369097], [1.7387790649716142, 1.7377680632589405]], 'K254': [[138.46065610677624, 138.46065610677624], [133.09331170636526, 133.1135021744787], [124.79803436440083, 124.78438719718804], [106.60453321220248, 106.41704604040726], [92.98101504104996, 93.01269649791877], [65.38284886823949, 65.28117106001915], [66.07717826099123, 65.73613669203655], [45.47380425648669, 45.50556000022866], [34.88114978074399, 34.72569680779986], [1.1321317091879797, 1.1318220344919776]], 'K255': [[126.50301865589618, 126.50301865589618], [116.58212427911366, 116.43363076362844], [113.26059629098218, 112.83848105273675], [118.6967306737394, 119.17295495774982], [105.54303329164793, 105.97032280749876], [108.99545283471281, 108.8822584352673], [62.67979022824653, 63.302165201955255], [58.93861079085947, 58.81223080030118], [51.86265828655428, 51.65589727136722], [1.7948374061846302, 1.7945939977832281]], 'K256': [[89.37781922768997, 89.37781922768997], [84.64964613856127, 84.69003387779034], [64.91566064821114, 65.26045707594864], [55.78152137814498, 55.99397137206651], [44.72944549403161, 44.60567636111295], [49.88661641721588, 49.788712515263256], [42.75348034566696, 42.80010945556934], [28.175897171171233, 28.27201319822501], [22.109342631999905, 21.878424939366703], [1.6183945995758608, 1.6174882655126468]], 'K257': [[49.38238983659263, 49.38238983659263], [50.004673201143405, 49.924084771539285], [45.57543596023009, 45.602676906973414], [42.248573616917845, 42.23750326961516], [39.050408713610715, 39.03837911174301], [37.10749550933108, 37.083531529519625], [29.940232142680806, 30.03368020597835], [26.545983771984556, 26.519073309893006], [19.311197046547843, 19.420438020132885], [1.4814952207271677, 1.4797181114497049]], 'K258': [[102.59340559600015, 102.59340559600015], [98.78651709240374, 98.79509557875323], [96.31597589359613, 96.31269710615405], [86.86961449416326, 86.48715188619667], [72.74959520915961, 72.89496313981111], [54.07052359035908, 53.90010727350047], [44.54804722632357, 44.54576018693773], [30.504393285279768, 30.613753134054445], [19.60143400132797, 19.513806472305497], [2.133181488800634, 2.133637658178561]], 'K259': [[33.44575442154473, 33.44575442154473], [31.648740507459525, 31.660031602922], [27.64885259600253, 27.70453162596039], [20.560368566590533, 20.363479498454662], [16.200097947366036, 16.16958018636948], [13.141606206502862, 13.06007593812081], [13.002243802986884, 12.96875060379303], [13.520625531220526, 13.464674992011233], [9.106347902807245, 9.102184154115557], [1.630297408439331, 1.62922122665501]], 'K260': [[28.255645964824236, 28.255645964824236], [25.738918821844678, 25.72333361417353], [24.82180690432987, 24.75462034230976], [26.766487096812867, 26.937120953106316], [23.990928484386217, 24.062952084814608], [19.414841082132323, 19.44141682438517], [14.443664408847834, 14.445373472527784], [17.174251116367152, 17.0832989429835], [14.025661441504669, 13.908172547522744], [1.5206840685573695, 1.521212377321193]], 'K261': [[47.551701121393634, 47.551701121393634], [49.19812903943134, 49.07349238428435], [45.19414457483144, 45.02214745556723], [38.13825249821334, 37.62138509609777], [32.96961136576333, 32.900174814451596], [32.44003896414804, 32.415689556186514], [25.367950998193304, 25.396806087204254], [15.708337731963963, 15.745070540093375], [12.240944105078233, 12.220255033128158], [2.3224401069172353, 2.3219386229373495]], 'K262': [[55.508611618580815, 55.508611618580815], [54.30522974537327, 54.29298601628086], [45.68354551712652, 45.784812218177585], [43.928567793889385, 44.01169821717068], [43.917365716306946, 43.75234342177716], [37.10562868682027, 37.172774435796526], [35.57967529247072, 35.515869131143496], [25.763955477235573, 25.86168120321924], [17.215740878371943, 17.207842250823987], [2.478837590479386, 2.4787432380182572]], 'K263': [[126.53371366274217, 126.53371366274217], [130.72762822818294, 130.45514555240598], [120.3426413422126, 120.17769923244335], [112.35235995902178, 112.18422012508064], [102.3129801297142, 102.4117854376654], [97.04042336113972, 97.00833564391485], [83.66364771296372, 83.7604925570193], [63.2631603162889, 63.38733231413904], [43.38338720874278, 43.70863200969332], [2.419339079730885, 2.414812050508043]], 'K264': [[53.068051635810654, 53.068051635810654], [42.178766697081365, 42.37734816006199], [39.09345798043464, 39.19337274823047], [37.982691559442976, 38.28014207886987], [34.65126989764574, 34.66728510347649], [35.064342103632555, 34.97769313466762], [22.470490800001322, 22.558319316927605], [28.97666047122768, 28.835303429216687], [17.252371071479928, 17.451892195031107], [1.7184526670247904, 1.719059652662435]], 'K265': [[134.66554144703306, 134.66554144703306], [118.29488552950826, 118.62321227597657], [104.02672788748836, 104.5360760700113], [107.90262594730795, 108.82679394648073], [85.55813519248774, 85.8874339806682], [66.94416992831029, 66.92049692231465], [54.78841278885173, 54.862812764574265], [48.70715258616993, 48.63128184458594], [36.88587363264461, 36.47997663214202], [2.155354486119583, 2.153509417964038]], 'K266': [[22.53356555777535, 22.53356555777535], [21.227818224531255, 21.221831946033284], [20.827582305400156, 20.807253149523156], [17.888124529059755, 17.813857862084163], [19.457959630709322, 19.37856994619409], [19.95897390477933, 19.970777971999677], [16.813306232676375, 16.859118863390194], [12.475439937230316, 12.485491898329872], [9.660193953878352, 9.621839662067556], [1.3642439246175506, 1.3638355134590592]], 'K267': [[36.686367417210406, 36.686367417210406], [31.331392636731934, 31.430670379610305], [28.13183468103263, 28.162975881391713], [28.97107761808684, 29.307632613694132], [26.70766302891898, 26.74808751935904], [26.589661249987216, 26.621961767179673], [24.57931409674029, 24.59945136742693], [19.82091385796163, 19.8424314591909], [11.160106588264748, 11.284778275595153], [0.9983804180859424, 0.9993609760805562]], 'K268': [[20.880405740396835, 20.880405740396835], [21.73380430590305, 21.68996997348818], [20.7253273798575, 20.708915996683377], [17.519554897079768, 17.400385007085095], [16.58516548709658, 16.546097396545136], [15.105143153862443, 15.06324068422086], [11.107414679260946, 11.146274672590039], [9.637428330450282, 9.625319845281588], [7.758068251336309, 7.703677510176384], [1.7716829959002987, 1.7711075082505754]], 'K269': [[39.48011434199588, 39.48011434199588], [35.19549553540967, 35.275317905082176], [33.909639639375975, 33.985402473642125], [26.943820591164652, 26.60605993868973], [26.959560263327248, 26.81884668628235], [23.920933928071843, 23.916426856695235], [16.553199325149166, 16.604643889650088], [20.602595969632855, 20.47910337544044], [14.662545884676828, 14.657846153025075], [1.7707619700466242, 1.7708660666905003]], 'K270': [[107.12084302336258, 107.12084302336258], [100.60711977837562, 100.7186273875524], [93.20404543784785, 93.31748887518579], [85.19530987587366, 84.98114019522387], [71.57035348578728, 71.74580284750635], [69.03994943992952, 68.9384570584316], [58.177437023682124, 58.275081579117206], [38.366833315137406, 38.53027362896248], [25.920285808540665, 25.92199111472124], [1.8500256191130804, 1.846702579258654]], 'K271': [[53.337353210737064, 53.337353210737064], [47.01325653340209, 47.14460793126041], [42.878924938256105, 43.05383442688822], [39.89894698148872, 40.09842571205588], [35.82826477727409, 35.756609468717336], [33.97282403446303, 33.94101544541261], [31.708863941976322, 31.68874528821889], [21.27824097291323, 21.3634399896102], [13.910928119648338, 13.883768647411022], [1.789010243412903, 1.7881583699216896]], 'K272': [[87.05324001587661, 87.05324001587661], [69.90572515394906, 70.2625191877924], [68.79363581735167, 69.04852386386435], [55.61743079087592, 55.1965308861489], [52.124218430610036, 51.86912866387412], [47.57736798481557, 47.45686974151026], [44.69385247558845, 44.56520659892313], [33.1162383590653, 33.22798110890259], [26.07415512992976, 25.974662940392186], [2.3767697987571146, 2.378701049444281]], 'K273': [[70.63518942930311, 70.63518942930311], [77.97218682182077, 77.70787842294122], [61.23610830470664, 61.26764148768784], [64.08950655707004, 64.76896748695938], [65.4392880934397, 65.38924533294117], [55.68886613413337, 55.92863478294874], [52.95687909860401, 52.90092190865649], [44.77656707823779, 44.764603713823895], [37.55342132592372, 37.426183842381896], [1.4635895982054397, 1.4676300737385564]], 'K274': [[69.27348799277087, 69.27348799277087], [69.96643173110013, 69.85320946418786], [58.11170159791596, 58.25309525222685], [48.0140633042839, 48.06824440269321], [46.31982246449072, 46.045357662609], [53.64285427758146, 53.496034475604525], [54.14161513037516, 54.11066248486313], [36.675667015105304, 36.73049780379931], [18.53657283782433, 18.611163889863903], [1.5457880518473806, 1.5481685278309025]], 'K275': [[64.19578052639388, 64.19578052639388], [57.31304734428858, 57.42030767832312], [49.89508731759272, 50.01585355254504], [45.87434316858433, 46.029038080758774], [42.44060047189111, 42.49021328968083], [30.867778262301478, 30.953689108885346], [24.975088619634572, 24.949047933427806], [22.290852646709023, 22.241612487385936], [17.597405529442092, 17.405387125582195], [1.180321881454553, 1.1781740613872298]], 'K276': [[70.46547337483001, 70.46547337483001], [77.81238805478807, 77.54770630532742], [60.787228662285514, 60.82512261871474], [64.01396645903792, 64.72355809901589], [65.23050039843763, 65.1878803550668], [55.54550820350919, 55.784785210685456], [53.029133536558014, 52.97010978667272], [44.62154175077729, 44.61278651616565], [37.36024937279506, 37.234057005692975], [1.517460047462156, 1.520004588060164]], 'K277': [[68.60516724568637, 68.60516724568637], [58.09837247269365, 58.29502895466702], [55.972318189482166, 56.13717953154239], [44.69834788760619, 44.27216013899836], [48.7716653360135, 48.340680833151865], [43.3664180633204, 43.445244967979725], [38.41438796953024, 38.3737813095618], [30.108491243327528, 30.150030081527465], [19.955040955172457, 20.151472654930007], [1.744721784266805, 1.7447839057956567]], 'K278': [[77.09053383542646, 77.09053383542646], [60.43198985893978, 60.72801322782013], [51.75964298801078, 52.13678362389144], [54.32537777030013, 55.042806694215905], [50.64613792702836, 50.6774758745985], [49.39234894790984, 49.40997734966701], [37.73143918929585, 37.77595126345192], [37.130764503322816, 37.038666088311174], [21.230778707251698, 21.535217236031965], [0.9240252978009788, 0.9228422346477645]], 'K279': [[50.04119198117973, 50.04119198117973], [43.39143388906179, 43.49017325150523], [44.604964105787374, 44.54051183133214], [42.915850349190094, 42.84749554862265], [34.47940494642461, 34.6794369725129], [32.83685165211167, 32.79571520268574], [25.25429841936548, 25.329105083644873], [17.667775359685876, 17.711247139249892], [12.528153680036356, 12.585366313961858], [1.282727316807187, 1.2822190294291804]], 'K280': [[51.76824467821402, 51.76824467821402], [56.94776277485544, 56.62805730944984], [54.62023236870007, 54.21197260314831], [53.22972444019947, 53.45955241720446], [43.55717962927107, 43.70403893260769], [34.193412894832164, 34.21646513855923], [38.89765454354106, 38.71917102682103], [39.87766060951114, 39.754784886802845], [32.17452055344297, 31.966704291746478], [1.2571158658294943, 1.2541450210883058]], 'K281': [[69.73178481515221, 69.73178481515221], [66.28596260548801, 66.32834174139184], [67.59063031398136, 67.55181070820038], [58.45686736808032, 58.189171128362595], [55.6753638988243, 55.46593758767968], [54.95336944812681, 54.91821869174148], [41.493414943964055, 41.65036997609566], [34.51373212013325, 34.45182594284371], [24.3578760072056, 24.338645239222437], [1.6890237437456934, 1.6907990045051968]], 'K282': [[45.50302111191711, 45.50302111191711], [44.785776859220306, 44.69927856544619], [41.50604116456479, 41.36888981727973], [38.58146534659889, 38.81171289956745], [39.9654094058493, 39.96679980673484], [37.61909016406541, 37.669914123392566], [29.63931934037943, 29.64528576815437], [33.407443627414935, 33.30189624829942], [19.011151502892584, 19.289139148256353], [1.3006391883763007, 1.302723714796568]], 'K283': [[32.314154838526704, 32.314154838526704], [36.16752439284983, 35.936604573882256], [33.36560960837158, 33.1775382701936], [30.064681709216256, 30.02039696979679], [27.655619181911423, 27.70818180589189], [30.67726425098808, 30.716622435285657], [24.163578665036493, 24.22837118921012], [21.22489614562704, 21.200739842258212], [18.912328800458692, 18.596685962424758], [1.8253991703694474, 1.8269841302927015]], 'K284': [[38.767855388969814, 38.767855388969814], [37.33604739223746, 37.28035316792977], [33.96110578517478, 33.893545810545945], [30.171859736447896, 30.29785857812388], [26.05426209594529, 26.074162698542178], [22.015135052763963, 21.96738083020294], [20.08413810703403, 20.034471327277373], [19.200035902733735, 19.12213516586832], [19.693852356965557, 19.45301848460063], [1.8378910143142104, 1.8366215447086462]], 'K285': [[33.47792070114274, 33.47792070114274], [31.157738527938257, 31.149366973435594], [22.800993339705634, 22.852823005748313], [22.3958000254165, 22.69619011933593], [21.7161169314793, 21.681295267665725], [23.215904687826843, 23.26916635298321], [17.440963232189514, 17.511268619333112], [12.386455978999592, 12.368270192405538], [10.26891841980124, 10.213944913375672], [0.7819912292304796, 0.7811951343309309]], 'K286': [[76.22724294197943, 76.22724294197943], [68.02489496497694, 68.1677510672677], [61.80868947732345, 61.977851876820964], [57.768942747526964, 57.89979639811913], [45.747073209163425, 45.89812064046866], [45.71003773270192, 45.47238711211627], [36.62634156264211, 36.610907038333146], [25.251198476057933, 25.299544868200986], [22.19550764653586, 21.915336048379068], [2.1487994469921907, 2.1471847659643855]], 'K287': [[53.34474344326728, 53.34474344326728], [54.29602205038269, 54.17495303978696], [52.26436736516067, 52.08214558436422], [44.210440096230876, 43.80194415843573], [35.295649990771516, 35.29781316393532], [27.189525717960123, 26.963535563426923], [25.898886856062703, 25.745332455501618], [25.819486548319194, 25.701333737732778], [15.695438854310773, 15.740002333015548], [1.5391764268913994, 1.537964384312835]], 'K288': [[63.27175224654207, 63.27175224654207], [59.67968103545612, 59.74066871795353], [59.402248360580415, 59.42453581434633], [50.93664832715148, 50.6664066760875], [46.413505356206755, 46.264653903822584], [46.63376861637182, 46.51099454770205], [34.595109464013866, 34.72410628381487], [26.284052405960253, 26.235352385913913], [19.037859966886256, 18.94594419285899], [1.4781260310884965, 1.4759193710719014]], 'K289': [[51.97431508330645, 51.97431508330645], [48.75747432501018, 48.7271689513033], [46.775781645263145, 46.70471166713569], [37.923153914401425, 37.66978153988692], [36.492374210665865, 36.37958664734575], [38.46913618508538, 38.38870434521262], [35.873776913693284, 35.841554633221996], [30.196589030577883, 30.200854175874046], [16.679862796034353, 16.740390797507583], [0.7620556440408028, 0.7640661647091708]], 'K290': [[30.583031580305157, 30.583031580305157], [29.88143144468867, 29.862337512900638], [27.481117658084514, 27.49381786244738], [24.272193721293654, 24.164268138656823], [23.692104501831686, 23.62373809052993], [20.006032361818058, 20.024497661677444], [15.894927993810365, 15.92284114336739], [13.445780635794861, 13.40932439880964], [11.262625775063984, 11.167728092619408], [2.2812056023715575, 2.2802919940256685]], 'K291': [[46.07031157895794, 46.07031157895794], [48.7006658948284, 48.58531603420733], [37.860631454328754, 37.96004425467989], [37.323692901109666, 37.79319107094628], [28.862814450463386, 28.982964266780357], [26.08795363915489, 26.010741655877727], [23.8520192213358, 23.83066372075346], [18.96103192137203, 18.945094495669213], [17.22470840946421, 16.9387925682155], [1.1412295159757015, 1.1422420362239354]], 'K292': [[108.16819820907735, 108.16819820907735], [95.74058886463679, 95.9767078227115], [81.53499806725742, 81.98439831931118], [79.06593372646418, 79.69839993617866], [66.77610792047255, 66.88400804776202], [62.473312454308235, 62.29439528634082], [53.89307549438472, 53.85125452809634], [36.70565013968535, 36.80480105647163], [25.67316177469623, 25.759136156111484], [0.9127087488766538, 0.9114365902421395]], 'K293': [[57.49842644133194, 57.49842644133194], [55.9023927831637, 55.859902520577556], [53.266744898658196, 53.12791915548396], [54.56665297568605, 54.98718633000617], [43.65529792260355, 43.85064214594093], [41.056635466035026, 41.094763752328866], [36.816338251722776, 36.81269525785796], [28.701279174413497, 28.752174599158554], [18.399353233639548, 18.59124603663628], [2.076026994418276, 2.0761197325288596]], 'K294': [[66.32627436499267, 66.32627436499267], [69.705052679899, 69.53714297187604], [65.72323952349309, 65.58597988758791], [66.07394029118521, 66.19934695620043], [65.29239881799674, 65.33026594735004], [59.19353088028946, 59.31164998334958], [51.54391056275599, 51.60998732926245], [44.52540896293415, 44.55823828348197], [22.303712388229094, 22.993257481675805], [1.3458680363075195, 1.3452771337454916]], 'K295': [[56.751051760792265, 56.751051760792265], [54.4349996992431, 54.445853287537886], [53.1188531703157, 53.07208263840828], [48.34790084568821, 48.22162636303667], [41.59646795654105, 41.57544765948452], [38.1715996052718, 38.29168996193731], [33.19050012431781, 33.22555698966395], [28.550759260337546, 28.52000240828671], [21.69693976467867, 21.470103635596317], [2.1167945432512423, 2.1181594455362442]], 'K296': [[32.218987985825116, 32.218987985825116], [27.184195001332775, 27.213098119473024], [28.48006273501576, 28.392820136045238], [22.86513452878963, 22.692646131535106], [18.733293680446955, 18.72719458361724], [21.147683155304822, 21.02944469107795], [19.951959228788787, 19.938675696838015], [17.63795897248073, 17.62062384922138], [9.886452173562011, 9.937271781066922], [1.8086939859700935, 1.807383880195953]], 'K297': [[81.86874490787868, 81.86874490787868], [71.58162786551623, 71.76533033277047], [59.459488865607156, 59.83470493640144], [53.904151526267114, 54.208427869417356], [47.541290622532316, 47.33144243154091], [40.831455091254846, 40.826596633864234], [36.18255305082858, 36.18218759105939], [33.47422892231031, 33.396709826806074], [24.70773289146408, 24.556215601190576], [1.496010662790781, 1.497593098171255]], 'K298': [[23.095261212177466, 23.095261212177466], [20.9599376512353, 20.994963759018418], [18.713687312287416, 18.773278069296193], [15.990006993386263, 16.02090325931048], [16.16340812512018, 16.117113196360386], [14.699079381495377, 14.689329933630454], [11.435515575087571, 11.46740502904369], [9.954640893536997, 9.946868849129684], [8.410869153646665, 8.340993376776325], [1.7156589799644948, 1.7160826113354326]], 'K299': [[45.29496242515088, 45.29496242515088], [39.62570821823023, 39.71761627973053], [35.55538888993898, 35.658561301346516], [32.38429380274947, 32.49257788333714], [33.30986229365454, 33.22425617872654], [28.079169026455027, 28.096317934515437], [21.81962992535058, 21.798216202397807], [26.042711312002307, 25.937685142358937], [16.54126027070741, 16.775150184636267], [1.9050551374558, 1.9048111786544835]], 'K300': [[94.82707305223478, 94.82707305223478], [88.99938324855248, 89.06808007976477], [80.1722806239392, 80.35550319342647], [71.49368611627693, 71.45257942419957], [63.14499223552724, 63.26427834289842], [54.385054812053056, 54.33282546009046], [46.60889348952802, 46.620910299757035], [38.82951892202419, 38.86821326446514], [23.0188875104765, 23.220329677505898], [0.7815716740241533, 0.7831629510923809]]}}
"""Runtime policy appended to each incumbent to produce standalone submissions."""

from collections import defaultdict as _defaultdict, deque as _deque
import math as _math
import time as _time

import numpy as _np
from rfq.sdk import impact_fill_price as _fill_price, round_quote as _round_quote


class _Round7Envelope:
    """Bounds every subset of independently executable customer and exchange legs."""

    def __init__(self, products, groups, positions, terminal, event):
        self.position = _np.array(list(positions), dtype=float)
        self.lower = self.position.copy()
        self.upper = self.position.copy()
        self.long = _np.asarray([self.product_limit(p, "long", terminal) for p in products])
        self.short = _np.asarray([self.product_limit(p, "short", terminal) for p in products])
        scale = _np.where(event, .7, .9)
        self.long *= scale
        self.short *= scale
        self.groups = groups
        self.limits = [
            .9 * min(g.get("max_risk") or _math.inf,
                     g.get("limit" if terminal else "interval_limit") or _math.inf)
            for _, g in groups
        ]

    @staticmethod
    def product_limit(product, side, terminal):
        key = "max_" + side if terminal else "interval_max_" + side
        return min(float(product.get(key) or _math.inf),
                   float(product.get("max_risk") or _math.inf))

    def reserve(self, index, change):
        self.lower[index] += min(0., change)
        self.upper[index] += max(0., change)

    @staticmethod
    def exposure(weights, gross, lo, hi):
        if gross:
            return float(abs(weights) @ _np.maximum(abs(lo), abs(hi)))
        lower = _np.minimum(weights * lo, weights * hi).sum()
        upper = _np.maximum(weights * lo, weights * hi).sum()
        return max(-float(lower), float(upper))

    def allows(self, index, change):
        lower, upper = self.lower[index], self.upper[index]
        lo, hi = lower + min(0., change), upper + max(0., change)
        if lo < min(lower, -self.short[index]) - 1e-8:
            return False
        if hi > max(upper, self.long[index]) + 1e-8:
            return False
        for (weights, group), limit in zip(self.groups, self.limits):
            weight = weights[index]
            if not weight:
                continue
            gross = group.get("measure") == "gross"
            before = self.exposure(weights, gross, self.lower, self.upper)
            self.lower[index], self.upper[index] = lo, hi
            after = self.exposure(weights, gross, self.lower, self.upper)
            self.lower[index], self.upper[index] = lower, upper
            if after > max(before, limit) + 1e-8:
                return False
        return True

    def contains(self, index):
        if self.lower[index] < -self.short[index] or self.upper[index] > self.long[index]:
            return False
        return all(not weights[index] or
                   self.exposure(weights, group.get("measure") == "gross", self.lower, self.upper) <= limit
                   for (weights, group), limit in zip(self.groups, self.limits))


class _Round7Auction:
    """Monotone tails pooled by customer, side, lot bucket and executable tick width."""

    def __init__(self):
        self.grid = _np.arange(-40., 81.)
        self.stats = {}
        self.cache = {}

    def update(self, key, interval, largest_win, smallest_loss):
        if largest_win is None and smallest_loss is None:
            return
        wins = self.grid <= largest_win if largest_win is not None else _np.zeros(len(self.grid), bool)
        losses = self.grid >= smallest_loss if smallest_loss is not None else _np.zeros(len(self.grid), bool)
        for bucket in (None, key):
            success, total, last = self.stats.get(bucket, (_np.zeros(len(wins)), _np.zeros(len(wins)), interval))
            decay = .98 ** max(0, interval - last)
            self.stats[bucket] = (success * decay + wins, total * decay + wins + losses, interval)
        self.cache.clear()

    def predict(self, key, interval, margins):
        if (key, interval) not in self.cache:
            prior = 1 / (1 + _np.exp((self.grid - 7.) / 4.))
            s, n, last = self.stats.get(None, (0., 0., interval))
            decay = .98 ** max(0, interval - last)
            pooled = (s * decay + 100. * prior) / (n * decay + 100.)
            s, n, last = self.stats.get(key, (0., 0., interval))
            decay = .98 ** max(0, interval - last)
            weight = n * decay + 30.
            probability = (s * decay + 30. * pooled) / weight
            fit = _pava_dec if _R7_BOT == 5 else decreasing_pava
            self.cache[key, interval] = fit(probability, weight + _np.zeros(len(prior)))
        return _np.interp(margins, self.grid, self.cache[key, interval], left=.999, right=.001)


class _Round7Realized:
    """Average-cost realized PnL, charging all paid fees immediately."""

    def __init__(self):
        self.positions = {}
        self.profit = 0.
        self.spent = 0.

    def fill(self, product, signed, price, multiplier, fee):
        position, basis = self.positions.get(product, (0., 0.))
        ending = position + signed
        self.profit -= fee
        if position * signed < 0:
            self.profit += _math.copysign(1., position) * min(abs(position), abs(signed)) * (price - basis) * multiplier
            if position * ending <= 0:
                basis = price
        elif ending:
            basis = (position * basis + signed * price) / ending
        self.positions[product] = (ending, basis)

    def available(self, penalties, outstanding):
        return max(0., .1 * max(0., self.profit - penalties) - self.spent - outstanding)


_Round7Incumbent = Dealer


class Dealer(_Round7Incumbent):
    """Controlled Round 7 RFQ policy with the incumbent exchange path."""

    def __init__(self, **kwargs):
        if _R7_SETTINGS.get("overlay_off"):
            kwargs.update({"ovl_on": False} if _R7_BOT == 5 else {"exchange_overlay": False})
        if _R7_SETTINGS.get("fade_off") and _R7_BOT == 5:
            kwargs["fade_weight"] = 0.
        super().__init__(**kwargs)
        self._r7_interval = None
        self._r7_all_orders = bool(_R7_SETTINGS.get("all_orders"))
        self._r7_open = 0.
        self._r7_live = {}
        self._r7_output = {}
        self._r7_records = {}
        self._r7_mature = _defaultdict(list)
        self._r7_stats = {}
        self._r7_pool = {}
        self._r7_auction = _Round7Auction()
        self._r7_realized = _Round7Realized()
        self._r7_phase = -1
        self._r7_quoted_phase = -1
        self._r7_quoted_fair = None
        self._r7_previous = None
        self._r7_return = None
        self._r7_fast = None
        self._r7_risk = None
        self._r7_marks = {}

    def _r7_sync(self, orders, market):
        if _R7_BOT == 5:
            self._tick(market)
            self._update_caps(market)
            self._ingest(orders)
        else:
            self.sync(market)
        interval = int(market["interval_id"])
        new = self._r7_interval != interval
        if new:
            if self._r7_interval is not None:
                self._r7_marks[self._r7_interval] = self._r7_previous.copy()
            self._r7_interval = interval
            self._r7_open = _time.monotonic()
            self._r7_phase = -1
            self._r7_quoted_phase = -1
            self._r7_quoted_fair = None
            self._r7_output.clear()
            for old in list(self._r7_marks):
                if old < interval - 6:
                    self._r7_marks.pop(old)
            for oid, item in tuple(self._r7_live.items()):
                if item[2] < interval - 1:
                    self._r7_live.pop(oid)
                    if _R7_BOT != 5:
                        self.reservations.pop(oid, None)
        ticks = int(market.get("round", {}).get("PRICE_TICKS_PER_INTERVAL", 10))
        phase = min(ticks - 1, max(0, int((_time.monotonic() - self._r7_open + 1e-6)
                                          * ticks / market["interval_seconds"])))
        if phase != self._r7_phase:
            self._r7_return = (_np.zeros_like(self.fair) if new or self._r7_previous is None else
                               _np.log(self.fair / self._r7_previous) * 10000)
            self._r7_fast = (self._r7_return if new or self._r7_fast is None else
                             .5 * self._r7_return + .5 * self._r7_fast)
            self._r7_phase = phase
        self._r7_previous = self.fair.copy()
        return phase, ticks

    def _r7_pending(self):
        return self.pending_legs if _R7_BOT == 5 else self.pending

    def _r7_event(self, market):
        event = _np.zeros(len(self.names))
        ixs = self.ix if _R7_BOT == 5 else self.idx
        bases = self.base_of if _R7_BOT == 5 else {i: i for i in range(self.f)}
        for announcement in market.get("events", ()):
            first, last = announcement["first_interval"], announcement["last_interval"]
            index = ixs.get(announcement["product_id"])
            factor = bases.get(index)
            if factor is not None and first - 1 <= market["interval_id"] <= last:
                exposure = abs(self.W[:, factor] * self.fair[index] / self.fair)
                event += exposure * float(announcement["mean_abs_pct"]) * 100 / (last - first + 1) ** .5
        return event

    def _r7_native_quote(self, orders, market, portfolio):
        if _R7_SETTINGS.get("availability") and self._r7_pending():
            # Keep native RFQ pricing active while previously submitted legs remain reserved.
            self._r7_quote_pending = True
            try:
                return super().quote(orders, market, portfolio)
            finally:
                self._r7_quote_pending = False
        return super().quote(orders, market, portfolio)

    def quote(self, orders, market, portfolio):
        if _R7_SETTINGS.get("overlay_only"):
            return super().quote(orders, market, portfolio)
        if market.get("closing") or portfolio.get("halted"):
            return {oid: None for oid, price in self._r7_output.items() if price is not None}
        self._trace_decisions = {}
        phase, ticks = self._r7_sync(orders, market)
        risk = (tuple(portfolio["positions"].items()), tuple(map(tuple, self._r7_pending())),
                portfolio.get("breach_count", 0))
        changed = (self._r7_quoted_fair is None or
                   bool(_np.any(abs(self.fair - self._r7_quoted_fair) >= self.tick)))
        same_tick = _R7_SETTINGS.get("physical_timing") and phase == self._r7_quoted_phase
        if same_tick and risk == self._r7_risk:
            return {}
        if (_R7_SETTINGS.get("timing") and self._r7_quoted_phase >= 0 and not changed and
                risk == self._r7_risk and (phase < ticks - 4 or phase == self._r7_quoted_phase)):
            return {}
        self._r7_risk = risk
        self._r7_quoted_fair = self.fair.copy()
        self._r7_quoted_phase = phase
        if _R7_SETTINGS.get("floor"):
            output = self._r7_price(orders, market, portfolio, phase, ticks)
        else:
            output = self._r7_native_quote(orders, market, portfolio)
            if _R7_SETTINGS.get("availability"):
                self._r7_guard_native(orders, output, market, portfolio)
        if same_tick:
            output = {oid: price for oid, price in output.items() if price is None}
        changed_quotes = {oid: price for oid, price in output.items()
                          if self._r7_output.get(oid) != price}
        self._r7_output.update(changed_quotes)
        return changed_quotes

    def _r7_envelope(self, market, portfolio, event):
        names = self.names
        specs = [market["products"][p] for p in names]
        positions = [portfolio["positions"].get(p, 0.) for p in names]
        groups = [( _np.asarray([group["weights"].get(p, 0.) for p in names]), group)
                  for group in market.get("groups", ())]
        horizon = market.get("round", {}).get("NUM_INTERVALS", 400)
        terminal = bool(market.get("closing")) or market["interval_id"] >= horizon - 5
        envelope = _Round7Envelope(specs, groups, positions, terminal, event > 3.)
        for index, change, _, _ in self._r7_live.values():
            envelope.reserve(index, change)
        for index, change in self._r7_pending():
            envelope.reserve(index, change)
        return specs, envelope

    def _r7_reserve(self, oid, index, change, interval, concession):
        self._r7_live[oid] = (index, change, interval, concession)
        if _R7_BOT == 5:
            self.cur_open[oid] = (index, change)
        else:
            self.reservations[oid] = (index, change)

    def _r7_guard_native(self, orders, output, market, portfolio):
        event = _np.zeros(len(self.names))
        _, envelope = self._r7_envelope(market, portfolio, event)
        indexes = self.ix if _R7_BOT == 5 else self.idx
        holding = _R7_SETTINGS.get("hold_pending") and bool(self._r7_pending())
        for order in orders:
            oid = order["order_id"]
            index = indexes[order["product_id"]]
            sign = 1 if order["side"] == "BUY" else -1
            change = -sign * order["quantity"]
            previous = self._r7_output.get(oid)
            if holding:
                decision = self._trace_decisions.get(oid, {})
                floor = decision.get("floor")
                output[oid] = (previous if previous is not None and floor is not None and
                               sign * (previous - floor) > 0 and envelope.contains(index) else None)
            if output.get(oid) is None:
                if _R7_BOT != 5 and oid not in self._r7_live:
                    self.reservations.pop(oid, None)
                continue
            if oid in self._r7_live:
                if not envelope.contains(index):
                    output[oid] = None
            elif envelope.allows(index, change):
                envelope.reserve(index, change)
                self._r7_reserve(oid, index, change, self._r7_interval, 0.)
            else:
                output[oid] = None
                if _R7_BOT != 5:
                    self.reservations.pop(oid, None)
        if _R7_BOT == 5:
            self.cur_open = {oid: item[:2] for oid, item in self._r7_live.items()
                             if item[2] == self._r7_interval}

    def _r7_markout(self, key, horizon, filled):
        customer, direction, size, _ = key
        total, count = self._r7_pool.get((horizon, filled), (0., 0))
        prior = total / (40 + count)
        amount, samples = self._r7_stats.get((horizon, customer, direction, size, filled), (0., 0))
        return (30 * prior + amount) / (30 + samples)

    def _r7_mature_signals(self):
        # An h-interval markout uses two match-time fair anchors h intervals apart.
        for end in sorted(tuple(self._r7_mature)):
            if end not in self._r7_marks:
                continue
            for h, key, index, anchor, filled in self._r7_mature.pop(end):
                group = (h, *key[:3], filled)
                ret = _np.clip(-key[1] * (self._r7_marks[end][index] / anchor - 1.) * 10000, -250, 250)
                for mapping, bucket in ((self._r7_stats, group), (self._r7_pool, (h, filled))):
                    total, count = mapping.get(bucket, (0., 0))
                    mapping[bucket] = (total + float(ret), count + 1)

    def _r7_price(self, orders, market, portfolio, phase, ticks):
        self._r7_mature_signals()
        if self._r7_pending() and not _R7_SETTINGS.get("availability"):
            return {o["order_id"]: None for o in orders}
        event = self._r7_event(market)
        specs, envelope = self._r7_envelope(market, portfolio, event)
        indexes = self.ix if _R7_BOT == 5 else self.idx
        fair_match = self.fair
        if _R7_SETTINGS.get("forecast"):
            x1, x2, x3 = _R7_CALIBRATION["coefficients"][phase]
            move = _np.clip(x1 * self._r7_return + x2 * self._r7_fast + x3 * event, -20., 20.)
            fair_match = self.fair * (1. + move / 10000)
        drift = self._drift()[1] * 10000 if _R7_BOT == 5 else (
            (self.alpha - .3 * (self.fair - self.origin)) / self.fair * 10000)
        output, proposals = {}, []
        signal = _R7_SETTINGS.get("signal", "incumbent")
        margin_grid = _np.arange(-5., 41.)
        for o in orders:
            oid, product = o["order_id"], o["product_id"]
            i = indexes[product]
            spec = specs[i]
            sign = 1 if o["side"] == "BUY" else -1
            qty = float(o["quantity"])
            change = -sign * qty
            lot = spec["lot_size"]
            fair = fair_match[i]
            tick = self.tick[i]
            multiplier = spec["multiplier"]
            cash = qty * multiplier
            tick_bps = tick / fair * 10000
            key = (o["customer_id"], sign, min(4, int(qty / lot)),
                   min(4, int(tick_bps // 2)))
            position = envelope.position[i]
            post = 0. if signal == "zero" else -sign * drift[i]
            if signal in ("online1", "online4"):
                horizon = int(signal[-1])
                pooled = self._r7_markout(key, horizon, False)
                selected = self._r7_markout(key, horizon, True)
                n = self._r7_stats.get((horizon, *key[:3], True), (0., 0))[1]
                post = (pooled * 50 + selected * n) / (50 + n)
            cap = max(lot, envelope.long[i] if change > 0 else envelope.short[i])
            increasing = max(0., abs(position + change) - abs(position)) / qty
            reducing = max(0., abs(position) - abs(position + change)) / qty
            screen = market["prices"][product]
            hedge = _fill_price(screen, "BUY" if sign > 0 else "SELL", qty,
                                spec["liquidity"], lot)
            fee = hedge * spec.get("fee_rate", 0.) + spec.get("fee_per_unit", 0.) / multiplier
            cost = max(0., sign * (hedge - screen)) + fee
            inventory = increasing * (abs(position) + qty / 2) / cap
            errors = _R7_CALIBRATION["product_rmse_bps"][product][phase]
            error = errors[1 if _R7_SETTINGS.get("forecast") else 0]
            reserve = (max(.15 * tick_bps, .07 * error + .03 * _R7_CALIBRATION["rmse_bps"][phase]) +
                       .025 * event[i] + 1.5 * inventory + .15 * increasing)
            carry = cost * (increasing * min(1., abs(position + change) / cap) -
                            reducing * (_R7_SETTINGS.get("hedge") == "internalize"))
            floor = fair * (1. + sign * (reserve + 10000 * carry / fair - post) / 10000)
            ticks_grid = fair * (1. + sign * margin_grid / 10000) / tick
            rounded = _np.round((_np.ceil(ticks_grid) if sign > 0 else _np.floor(ticks_grid)) * tick, 10)
            margin = sign * (rounded / self.fair[i] - 1.) * 10000
            edge = sign * (rounded - floor) * cash
            valid = (rounded > 0) & (edge > 0)
            quote = {"reason": "economic_pass", "fair": float(fair), "floor": float(floor),
                     "inventory": float(position), "phase": phase}
            self._trace_decisions[oid] = quote
            self._r7_records[oid] = (key, i, self._r7_interval, self.fair[i], tick)
            if not valid.any():
                continue
            if _R7_SETTINGS.get("auction"):
                probability = self._r7_auction.predict(key, self._r7_interval, margin)
            elif _R7_BOT == 5:
                self._refresh_curves()
                rec = self.orec[oid]
                probability = _np.interp(margin, self.mu, self.pcurve[rec["bucket"]])
            else:
                probability = _np.interp(margin, GRID, self.win_curve((key[0], int(qty > 2) + int(qty > 4))))
            value = _np.where(valid, edge * probability, -_np.inf)
            best = int(_np.argmax(value))
            bonus = _np.minimum(2. * fair * cash / 10000, .5 * edge)
            with_bonus = (value + probability * bonus
                          if _R7_SETTINGS.get("volume") and (reducing > 0 or post >= -.25) else value)
            volume = int(_np.argmax(with_bonus))
            quote["reason"] = "capacity"
            proposals.append((float(with_bonus[volume]), oid, i, change, best, volume, cash, sign,
                              rounded, floor))
        outstanding = sum(record[3] for record in self._r7_live.values())
        budget = self._r7_realized.available(portfolio.get("penalties_paid", 0.), outstanding)
        for _, oid, i, change, best, volume, cash, sign, rounded, floor in sorted(proposals, reverse=True):
            existing = self._r7_live.get(oid)
            if existing is not None:
                if not envelope.contains(i):
                    continue
            elif not envelope.allows(i, change):
                continue
            side = "BUY" if sign > 0 else "SELL"
            economic = _round_quote(float(rounded[best]), self.tick[i], side)
            chosen = _round_quote(float(rounded[volume]), self.tick[i], side)
            concession = max(0., sign * (economic - chosen) * cash)
            previous = existing[3] if existing else 0.
            extra = max(0., concession - previous)
            if extra > budget + 1e-9:
                chosen, extra = economic, 0.
            if sign * (chosen - floor) <= 0:
                continue
            if existing is None:
                envelope.reserve(i, change)
            budget -= extra
            self._r7_reserve(oid, i, change, self._r7_interval, previous + extra)
            self._trace_decisions[oid].update(reason="quote", price=chosen)
            output[oid] = chosen
            if _R7_BOT != 5:
                q = cash / specs[i]["multiplier"]
                key = (self._r7_records[oid][0][0], int(q > 2) + int(q > 4))
                self.meta[oid] = (key, i, sign, chosen, float(self.fair[i]),
                                  sign * (floor - self.fair[i]), True)
            elif oid in self.orec:
                self.orec[oid]["ref"] = float(self.fair[i])
                self.orec[oid]["mu"] = sign * (chosen / self.fair[i] - 1.) * 10000
        return {o["order_id"]: output.get(o["order_id"]) for o in orders}

    def on_fill(self, fill, portfolio, exchange):
        super().on_fill(fill, portfolio, exchange)
        oid, product = fill.get("order_id"), fill["product_id"]
        exposure = self._r7_live.pop(oid, None)
        if exposure:
            self._r7_realized.spent += exposure[3]
            if _R7_BOT == 5:
                self.cur_open.pop(oid, None)
                self.unres.pop(oid, None)
            else:
                self.reservations.pop(oid, None)
        indexes = self.ix if _R7_BOT == 5 else self.idx
        if product in indexes:
            multiplier = (self.mult_exact if _R7_BOT == 5 else self.mult)[indexes[product]]
            signed = fill["quantity"] * (1 if fill["side"] == "BUY" else -1)
            self._r7_realized.fill(product, signed, fill["price"], multiplier, fill.get("fee", 0.))

    def on_customer_result(self, result):
        super().on_customer_result(result)
        oid = result["order_id"]
        self._r7_live.pop(oid, None)
        record = self._r7_records.pop(oid, None)
        if record is None:
            return
        key, i, interval, anchor, tick = record
        sign = key[1]
        price = result.get("price")
        traded = bool(result.get("traded"))
        if price is not None and price > 0:
            threshold = sign * (price / anchor - 1.) * 10000
            tick_bps = tick / anchor * 10000
            self._r7_auction.update(key, interval, threshold if traded else threshold - tick_bps,
                                    None if traded else threshold + tick_bps)
        # The SDK's expiry cannot prove hidden-limit eligibility or a batch's live quote.
        match = self._r7_marks.get(interval)
        if match is not None:
            for h in (1, 4):
                for selected in ((False, True) if traded else (False,)):
                    self._r7_mature[interval + h].append((h, key, i, match[i], selected))

    def _r7_test_legs(self, trades, market, portfolio):
        if not trades:
            return []
        _, envelope = self._r7_envelope(market, portfolio, self._r7_event(market))
        ix = self.ix if _R7_BOT == 5 else self.idx
        accepted, pending = [], []
        for trade in trades:
            if isinstance(trade, dict):
                product, side, qty = trade["product_id"], trade["side"], trade["quantity"]
            else:
                product, side, qty = trade[:3]
            i = ix[product]
            change = float(qty) * (1 if side == "BUY" else -1)
            if envelope.allows(i, change):
                envelope.reserve(i, change)
                accepted.append(trade)
                pending.append((i, change))
        if _R7_BOT == 5:
            self.pending_legs = pending
        else:
            self.pending = pending
        return accepted

    def on_market(self, market, portfolio, exchange=None):
        parent = getattr(super(), "on_market", None)
        if parent is None:
            return None
        if not (_R7_SETTINGS.get("availability") or _R7_SETTINGS.get("floor")):
            return parent(market, portfolio, exchange)
        if self._r7_pending():
            return None
        actions = parent(market, portfolio, exchange)
        if not actions:
            return actions
        for action in actions:
            if action["type"] == "trades":
                action["trades"] = self._r7_test_legs(action["trades"], market, portfolio)
        return [action for action in actions if action.get("trades", ())]

    def hedge(self, market, portfolio):
        controlled = _R7_SETTINGS.get("availability") or _R7_SETTINGS.get("floor")
        if not controlled:
            return super().hedge(market, portfolio)
        if self._r7_pending():
            return []
        proposed = super().hedge(market, portfolio)
        if _R7_BOT == 5:
            self.pending_legs = []
        else:
            self.pending = []
        if _R7_SETTINGS.get("hedge") == "internalize":
            proposed = self._r7_internalize(proposed, market, portfolio)
        if _R7_SETTINGS.get("fade"):
            proposed = proposed or self._r7_fade(market, portfolio)
        return self._r7_test_legs(proposed, market, portfolio)

    def _r7_internalize(self, trades, market, portfolio):
        """Credit likely RFQ reductions and compare direct and factor-risk exchange legs."""
        closing = bool(market.get("closing"))
        if not trades and not closing:
            return trades
        spec, envelope = self._r7_envelope(market, portfolio, self._r7_event(market))
        ix = self.ix if _R7_BOT == 5 else self.idx
        inventory = envelope.position.copy()
        multipliers = _np.asarray([p["multiplier"] for p in spec])
        factor_risk = self.W * multipliers[:, None]
        residual = inventory @ factor_risk
        candidates = []
        for trade in trades:
            if isinstance(trade, dict):
                product, side, qty = trade["product_id"], trade["side"], trade["quantity"]
            else:
                product, side, qty = trade[:3]
            i = ix[product]
            direction = 1 if side == "BUY" else -1
            change = direction * qty
            urgent = abs(inventory[i]) > .85 * (envelope.long[i] if inventory[i] > 0 else envelope.short[i])
            if closing or urgent or inventory[i] * change >= 0:
                candidates.append(trade)
                inventory[i] += change
                residual += change * factor_risk[i]
                continue
            toward = sum(abs(x[1]) for x in self._r7_live.values() if x[0] == i and x[1] * change > 0)
            if self._r7_phase < 8 and toward >= abs(change):
                continue
            current_risk = float(residual @ residual)
            direct = self._r7_hedge_cost(i, direction, qty, market, spec)
            best = (direct + .001 * float((residual + change * factor_risk[i]) @
                                         (residual + change * factor_risk[i])), i, direction, qty)
            j_candidates = abs(factor_risk @ factor_risk[i]).argsort()[-8:]
            for j in j_candidates:
                loading = factor_risk[j]
                denom = float(loading @ loading)
                if j == i or denom <= 0.:
                    continue
                equivalent = change * float(factor_risk[i] @ loading) / denom
                lot = spec[j]["lot_size"]
                quantity = min(10 * lot, _math.floor(abs(equivalent) / lot) * lot)
                hedge_sign = 1 if equivalent > 0 else -1
                if not quantity or not envelope.allows(j, hedge_sign * quantity):
                    continue
                remaining = residual + hedge_sign * quantity * loading
                risk = float(remaining @ remaining)
                if risk >= current_risk:
                    continue
                cost = self._r7_hedge_cost(j, hedge_sign, quantity, market, spec) + .001 * risk
                if cost < best[0]:
                    best = (cost, j, hedge_sign, quantity)
            _, j, hedge_sign, quantity = best
            direction_side = "BUY" if hedge_sign > 0 else "SELL"
            candidates.append(trade if j == i else
                (self.names[j], direction_side, float(quantity)))
            residual += hedge_sign * quantity * factor_risk[j]
        if closing:
            for i in _np.argsort(-abs(inventory * self.fair))[:8]:
                lot = spec[i]["lot_size"]
                qty = min(3 * lot, _math.floor(abs(inventory[i]) / lot) * lot)
                if qty <= 0:
                    continue
                direction = -1 if inventory[i] > 0 else 1
                product = self.names[i]
                cost = self._r7_hedge_cost(i, direction, qty, market, spec)
                # One interval of settlement risk, discounted because its mean is zero.
                vola = _R7_CALIBRATION["product_rmse_bps"][product][0][0] / 10000
                benefit = .10 * self.fair[i] * vola * qty * spec[i]["multiplier"]
                if cost < benefit:
                    candidates.append((product, "BUY" if direction > 0 else "SELL", float(qty)))
        return candidates

    def _r7_hedge_cost(self, index, direction, quantity, market, specs):
        spec = specs[index]
        screen = market["prices"][self.names[index]]
        fill = _fill_price(screen, "BUY" if direction > 0 else "SELL", quantity,
                           spec["liquidity"], spec["lot_size"])
        return quantity * ((max(0., direction * (fill - screen)) +
                            fill * spec.get("fee_rate", 0.)) * spec["multiplier"] +
                           spec.get("fee_per_unit", 0.))

    def _r7_fade(self, market, portfolio):
        if market.get("closing") or self._r7_interval is None or self._r7_phase > 5:
            return []
        if self._r7_interval >= market.get("round", {}).get("NUM_INTERVALS", 400) - 8:
            return []
        if getattr(self, "_r7_fade_interval", None) == self._r7_interval:
            return []
        event = self._r7_event(market)
        specs, envelope = self._r7_envelope(market, portfolio, event)
        screen = _np.asarray([market["prices"][name] for name in self.names])
        own = (self.own_log_impact if _R7_BOT == 5 else self.own_impact / self.fair)
        residual = _np.log(screen / self.fair) - own
        now = _time.monotonic()
        previous = getattr(self, "_r7_residual", None)
        ratio = getattr(self, "_r7_decay", _np.zeros(len(residual)))
        self._r7_residual = (now, residual)
        half = _np.asarray([p["impact_half_life"] for p in specs])
        default = _np.log(2.) / half
        if previous is not None and now - previous[0] >= .45:
            valid = (residual * previous[1] > 0) & (abs(residual) < abs(previous[1])) & (abs(residual) > .0001)
            observed = -_np.log(_np.maximum(abs(residual), 1e-8) /
                                _np.maximum(abs(previous[1]), 1e-8)) / (now - previous[0])
            ratio = _np.where(valid, .9 * ratio + .1 * _np.clip(observed - default, -.5 * default, default), ratio)
            self._r7_decay = ratio
        expected = residual * (_np.exp(-(default + ratio) * 10.) - 1.) * self.fair
        best = None
        for i in _np.argsort(-abs(expected))[:8]:
            if event[i] > 3.:
                continue
            qty = specs[i]["lot_size"]
            direction = 1 if expected[i] > 0 else -1
            if not envelope.allows(i, direction * qty):
                continue
            round_trip = self._r7_hedge_cost(i, direction, qty, market, specs)
            round_trip += self._r7_hedge_cost(i, -direction, qty, market, specs)
            reserve = self.fair[i] * .00015 * qty * specs[i]["multiplier"]
            gain = abs(expected[i]) * qty * specs[i]["multiplier"] - round_trip - reserve
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, i, direction, float(qty))
        if best is None:
            return []
        _, i, direction, qty = best
        self._r7_fade_interval = self._r7_interval
        return [(self.names[i], "BUY" if direction > 0 else "SELL", qty)]


_Abibot2 = Dealer


class Dealer(_Abibot2):
    """Standalone inventory rotation experiment. Disabled flags reproduce Abibot2."""

    def __init__(self, exit_credit=0., rotation=False, same_match=False, win_model=False,
                 wait=False, residual_hedge=False, terminal_ramp=False, held_labels=False,
                 overlay="inherited", quote_delivery=False, risk_filter=False, **kwargs):
        if exit_credit not in (0., .25, .5, 1.) or overlay not in (
                "inherited", "no_fade", "off"):
            raise ValueError("Unknown credit fraction or overlay control")
        if overlay == "no_fade":
            kwargs["fade_weight"] = 0.
        if overlay == "off":
            kwargs["ovl_on"] = False
        super().__init__(**kwargs)
        self.exit_credit = exit_credit
        self.rotation = rotation
        self.same_match = same_match
        self.win_model = win_model
        self.wait = wait
        self.residual_hedge = residual_hedge
        self.terminal_ramp = terminal_ramp
        self.held_labels = held_labels
        self.quote_delivery = quote_delivery
        self.risk_filter = risk_filter
        self._pricing = bool(exit_credit or rotation or same_match or win_model or risk_filter)
        self._track_quotes = bool(held_labels or self._pricing or wait or quote_delivery)
        self._quote_batches = _deque()
        self._verified = {}
        self._delivery = [0, 0]
        self._quote_phase = None
        self._quote_risk = None
        self._credit_orders = set()
        self._credit_interval = None
        self._order_keys = {}
        self._probability = _Round7Auction()
        self._outcome_counts = _defaultdict(int)
        self._marks = {}
        self._markout_queue = _defaultdict(list)
        self._markouts = _defaultdict(lambda: [0., 0])
        self._risk_key = None
        self._risk_interval = None
        self._risk_anchor = None
        self._deferred = None
        self._last_economic_hedge = None

    def _observe(self, market):
        interval = int(market["interval_id"])
        if not market.get("closing"):
            self._marks[interval] = self.fair.copy()
        for old in tuple(self._marks):
            if old < interval - 7:
                del self._marks[old]
        for horizon in tuple(self._markout_queue):
            if horizon >= interval and not market.get("closing"):
                continue
            mark = self._marks.get(horizon)
            for key, index, anchor in self._markout_queue.pop(horizon):
                if mark is not None:
                    move = float(np.clip(-key[1] * (mark[index] / anchor - 1.) * 1e4, -250, 250))
                    for bucket in (None, key):
                        row = self._markouts[bucket]
                        row[0] += move
                        row[1] += 1

    def _factor_model(self, market):
        """Dollar factor loadings and a shrunk online covariance of interval returns."""
        interval = int(market["interval_id"])
        key = (self._tk_key, bool(market.get("closing")))
        if key == self._risk_key:
            return self._loadings, self._variance_loadings
        levels = self.fair[self.bcol]
        if self._risk_interval is None:
            self._covariance = np.eye(self.nbase) * (.00326 ** 2 * self.tpi)
        elif self._risk_interval != interval:
            previous = self._marks.get(self._risk_interval)
            close = previous[self.bcol] if previous is not None else self._risk_anchor
            change = np.clip(np.log(close / self._risk_anchor), -.035, .035)
            self._covariance = .98 * self._covariance + .02 * np.outer(change, change)
        if self._risk_interval != interval:
            self._risk_anchor = levels.copy()
            self._risk_interval = interval
        covariance = .65 * self._covariance + .35 * np.diag(self._covariance.diagonal())
        self._loadings = (self.mult_exact[:, None] * self.W) * levels
        self._variance_loadings = self._loadings @ covariance
        self._risk_key = key
        return self._loadings, self._variance_loadings

    def _key(self, order, i):
        lots = order["quantity"] / self.lot[i]
        size = 0 if lots <= 2 else 1 if lots <= 4 else 2
        width = self.tick[i] / self.fair[i] * 1e4
        return (order["customer_id"], 1 if order["side"] == "BUY" else -1,
                size, max(-4, min(6, math.floor(math.log2(width)))))

    def _win_probability(self, oid, margin, learned):
        rec = self.orec[oid]
        native = np.interp(margin, self.mu, self.pcurve[rec["bucket"]])
        if not learned:
            return native
        key = self._order_keys[oid]
        n = self._outcome_counts[key]
        local = self._probability.predict(key, self.iid, margin)
        weight = n / (n + 20.)
        return (1. - weight) * native + weight * local

    def _won_markout(self, oid, drift):
        rec = self.orec[oid]
        fallback = -rec["sc"] * drift[rec["i"]] * 1e4
        if not self.win_model:
            return fallback
        total, n = self._markouts[self._order_keys[oid]]
        pooled, all_n = self._markouts[None]
        prior = (20 * fallback + pooled) / (20 + all_n)
        return (24 * prior + total) / (24 + n)

    def _delivery_rate(self):
        delivered, attempted = self._delivery
        return (1. + delivered) / (5. + attempted)

    def _expected_fills(self, inventory, loadings):
        expected = np.zeros(len(self.names))
        uncertainty = 0.
        pending = {oid for interval, output in self._quote_batches if interval == self.iid
                   for oid in output}
        for oid, (interval, price) in self._verified.items():
            if interval != self.iid or oid not in self.orec or oid not in self._order_keys or oid in pending:
                continue
            rec = self.orec[oid]
            i, sign = rec["i"], rec["sc"]
            change = -sign * rec["q"]
            # Use the net offset after allowing fills on either side. A sparse
            # win curve contributes almost no offset even for a delivered price.
            margin = sign * (price / self.fair[i] - 1.) * 1e4
            samples = self._outcome_counts[self._order_keys[oid]]
            p = float(self._win_probability(oid, margin, self.win_model)) * samples / (samples + 20.)
            expected[i] += p * change
            uncertainty += p * (1. - p) * change ** 2 * float(loadings[i] @ self._variance_loadings[i])
        # Do not count forecast opening or flip lots as an offset.
        offset = -np.sign(inventory) * np.minimum(abs(inventory), np.maximum(
            0., -np.sign(inventory) * expected))
        return offset, uncertainty

    def _cost(self, i, signed, delay=0., impact=False):
        side = "BUY" if signed > 0 else "SELL"
        quantity = abs(signed)
        screen = float(self.px[i])
        if delay:
            screen = float(self.fair[i] * math.exp(
                self.imp[i] * math.exp(-math.log(2.) * delay / self.half_life[i])))
        fill = _fill_price(screen, side, quantity, self.liq[i], self.lot[i])
        sign = 1 if signed > 0 else -1
        entry = screen - self.fair[i] if impact else 0.
        return float(quantity * (self.mult_exact[i] *
            (max(0., sign * (fill - screen)) + self.fee_rate_exact[i] * fill + sign * entry)
            + self.fee_unit_exact[i]))

    def _cheapest_equivalent(self, i, signed, envelope):
        """Price the direct order and any exact, executable basket decomposition."""
        if not signed:
            return 0.
        best = self._cost(i, signed) if self.tradable[i] and envelope.allows(i, signed) else math.inf
        if self.is_base[i]:
            return best
        basket = [(int(self.bcol[k]), float(weight * signed * self.mult_exact[i] / self.mult_exact[self.bcol[k]]))
                  for k, weight in enumerate(self.W[i]) if abs(weight) > 1e-10]
        if not basket or any(not self.tradable[j] or
                             abs(round_lot(abs(q), self.lot[j]) - abs(q)) > 1e-8
                             for j, q in basket):
            return best
        cost, reserved = 0., []
        for j, quantity in basket:
            if not envelope.allows(j, quantity):
                cost = math.inf
                break
            envelope.reserve(j, quantity)
            reserved.append((j, quantity))
            cost += self._cost(j, quantity)
        for j, quantity in reserved:
            envelope.lower[j] -= min(0., quantity)
            envelope.upper[j] -= max(0., quantity)
        return min(best, cost)

    def _exit_value(self, i, change, remaining, envelope):
        """Spend marginal hedge savings only on the inventory this batch can close."""
        if not self.exit_credit or remaining[i] * change >= 0:
            return 0., 0.
        signed_size = math.copysign(min(abs(remaining[i]), abs(change)), change)
        return self._exit_credit_value(i, change, remaining[i], signed_size, envelope), signed_size

    def _exit_credit_value(self, i, change, remaining, signed_size, envelope):
        if abs(remaining + change) >= abs(remaining):
            return 0.
        full = math.copysign(round_lot(abs(remaining), self.lot[i]), change)
        tail = math.copysign(round_lot(max(0., abs(full) - abs(signed_size)), self.lot[i]), change)
        before = self._cheapest_equivalent(i, full, envelope)
        after = self._cheapest_equivalent(i, tail, envelope)
        own = self._cheapest_equivalent(i, signed_size, envelope)
        if not all(math.isfinite(x) for x in (before, after, own)):
            return 0.
        # Do not value the removed lots above their independently feasible cost.
        saved = max(0., min(before - after, own)) * self.exit_credit
        excess = abs(change - signed_size)
        flip = self._cost(i, -math.copysign(excess, change)) if excess else 0.
        return max(0., saved - flip)

    def _rotation_value(self, i, change, inventory, exposure, remaining, envelope):
        if not self.rotation or inventory[i] * change < 0:
            return 0., None
        loadings, weighted = self._loadings, self._variance_loadings
        move = change * loadings[i]
        after = exposure + move
        weighted_move = change * weighted[i]
        standalone = float(move @ weighted_move)
        improvement = -float((exposure + after) @ weighted_move)
        gross = max(0., abs(inventory[i] + change) - abs(inventory[i]))
        if improvement <= 0 or not gross:
            return 0., None
        equivalent_cost = self._cheapest_equivalent(i, change, envelope)
        if not math.isfinite(equivalent_cost):
            return 0., None
        reduction = np.where(remaining * move < 0,
                             -np.sign(remaining) * np.minimum(abs(move), abs(remaining)), 0.)
        if not np.any(reduction):
            return 0., None
        overlap = float(abs(reduction) @ abs(weighted_move)) * 2.
        proportion = min(1., improvement / max(standalone, 1e-12),
                         overlap / max(standalone, 1e-12))
        gross_charge = gross * self.fair[i] * self.mult_exact[i] * .00010
        basis_charge = (float(abs(change) * self.fair[i] * self.mult_exact[i]) * .00010
                        if not self.is_base[i] else 0.)
        return max(0., .5 * equivalent_cost * proportion - gross_charge - basis_charge), reduction

    def _pair_credits(self, candidates, inventory, envelope, drift):
        """Value paired, independently profitable RFQs using delivered joint-fill odds."""
        if not self.same_match:
            return {}
        pairs = _defaultdict(lambda: [[], []])
        credit = {}
        for oid, i, change, price in candidates:
            # Existing inventory exits have their own budget.
            if inventory[i] != 0 or not self.tradable[i]:
                continue
            rec = self.orec[oid]
            margin = rec["sc"] * (price / self.fair[i] - 1.) * 1e4
            if margin + self._won_markout(oid, drift) <= 0.:
                continue
            p = float(self._win_probability(oid, margin, self.win_model))
            pairs[i][change > 0].append([oid, abs(change), p])
        for i, (sells, buys) in pairs.items():
            left = right = 0
            while left < len(sells) and right < len(buys):
                sell, buy = sells[left], buys[right]
                quantity = min(sell[1], buy[1])
                if envelope.allows(i, quantity) and envelope.allows(i, -quantity):
                    for row, other, direction in ((sell, buy, -1), (buy, sell, 1)):
                        delivery = 1. if other[0] in self._verified else self._delivery_rate()
                        saved = self._cost(i, direction * quantity) * other[2] * delivery
                        credit[row[0]] = credit.get(row[0], 0.) + .5 * saved
                sell[1] -= quantity
                buy[1] -= quantity
                left += sell[1] <= 1e-9
                right += buy[1] <= 1e-9
        return credit

    def _optimize_quote(self, oid, price, credit, standalone, filter_risk, markout):
        rec = self.orec[oid]
        i, sign, reference = rec["i"], rec["sc"], rec["ref"]
        tick = float(self.tick[i])
        margin = sign * (price / reference - 1.) * 1e4
        tick_bps = tick / reference * 1e4
        if not (credit > 0. or self.win_model or filter_risk):
            return price
        # The standalone win model may share positive customer edge. The
        # inventory arms remain subject to their separate concession budget.
        budget = credit
        if self.win_model and not credit and not filter_risk:
            n = self._outcome_counts[self._order_keys[oid]]
            budget = min(4., max(0., margin + markout)) * n / (n + 20.)
        # Bound work for instruments with very fine ticks.
        tighten = min(48, math.floor(budget / tick_bps + 1e-9))
        widen = min(48, math.ceil(max(0., -margin - markout + 12.) / tick_bps)) if filter_risk else 0
        if not (tighten or widen or filter_risk):
            return price
        offsets = np.arange(-tighten, widen + 1)
        prices = np.round(price + sign * tick * offsets, 10)
        margins = sign * (prices / reference - 1.) * 1e4
        economics = margins + markout + credit
        valid = (prices > 0.) & (economics > 0.)
        if standalone:
            valid &= margins + markout > 0.
        score = np.where(valid, self._win_probability(oid, margins, self.win_model) * economics, -np.inf)
        native = tighten
        best = int(np.argmax(score))
        if not np.isfinite(score[best]):
            return None if filter_risk else price
        if best != native and score[best] > score[native] + 1e-10:
            return float(prices[best])
        return price

    def _r7_native_quote(self, orders, market, portfolio):
        output = super()._r7_native_quote(orders, market, portfolio)
        if not self._pricing or not self.ready:
            return output
        loadings, weighted = self._factor_model(market)
        _, envelope = self._r7_envelope(market, portfolio, np.zeros(len(self.names)))
        inventory = envelope.position
        lower, upper = inventory.copy(), inventory.copy()
        for i, change in self._r7_pending():
            lower[i] += min(0., change)
            upper[i] += max(0., change)
        for i, change, interval, _ in self._r7_live.values():
            if interval < self.iid:
                lower[i] += min(0., change)
                upper[i] += max(0., change)
        remaining = np.where(lower > 0., lower, np.where(upper < 0., upper, 0.))
        exposure = inventory @ loadings
        _, drift = self._drift()
        candidates = []
        holding = bool(self._r7_pending())
        for order in orders:
            oid = order["order_id"]
            rec = self.orec.get(oid)
            if rec is None:
                continue
            price = self._r7_output.get(oid) if holding else output.get(oid)
            if price is not None:
                candidates.append((oid, rec["i"], -rec["sc"] * rec["q"], price))
        candidates.sort(key=lambda item: (item[0] not in self._credit_orders, item[0]))
        listed = {oid for oid, *_ in candidates}
        for oid, (i, change, interval, _) in self._r7_live.items():
            if interval == self.iid and oid not in listed and remaining[i] * change < 0:
                remaining[i] += math.copysign(min(abs(remaining[i]), abs(change)), change)
        exits = {}
        for oid, i, change, _ in candidates:
            if remaining[i] * change < 0:
                value, _ = self._exit_value(i, change, remaining, envelope)
                exits[oid] = value
                # Reserve this fill even at native price, to avoid also paying
                # a related product to remove the same factor exposure.
                remaining[i] += math.copysign(min(abs(remaining[i]), abs(change)), change)
        factor_left = remaining @ loadings
        paired = self._pair_credits(candidates, inventory, envelope, drift)
        next_credits = set()
        for oid, i, change, price in candidates:
            exit_value = exits.get(oid, 0.)
            rotate_value, factor_reduction = self._rotation_value(
                i, change, inventory, exposure, factor_left, envelope)
            pair_value = paired.get(oid, 0.)
            credit = (exit_value + rotate_value + pair_value) / (
                abs(change) * self.mult_exact[i] * self.fair[i]) * 1e4
            move = change * loadings[i]
            adds_risk = float((2. * exposure + move) @ (change * weighted[i])) > 0.
            markout = self._won_markout(oid, drift)
            rec = self.orec[oid]
            margin = rec["sc"] * (price / rec["ref"] - 1.) * 1e4
            filter_risk = self.risk_filter and adds_risk and margin + markout < 1.
            decision = self._trace_decisions.get(oid, {})
            if holding:
                if credit or self.win_model or filter_risk:
                    reserve = rec["ref"] * (1. + rec["sc"] * (-markout - credit) / 1e4)
                    if pair_value:
                        standalone_floor = rec["ref"] * (1. - rec["sc"] * markout / 1e4)
                        reserve = rec["sc"] * max(rec["sc"] * reserve, rec["sc"] * standalone_floor)
                    decision["floor"] = reserve
            else:
                output[oid] = self._optimize_quote(oid, price, credit, bool(pair_value),
                                                   filter_risk, markout)
            if credit > 0. and (holding or output[oid] != price):
                next_credits.add(oid)
                decision["inventory_credit_bps"] = credit
            if factor_reduction is not None and rotate_value > 0.:
                factor_left += factor_reduction
        self._credit_orders.update(next_credits)
        return output

    def _r7_sync(self, orders, market):
        clock = super()._r7_sync(orders, market)
        if self._track_quotes:
            self._observe(market)
            for order in orders:
                oid = order["order_id"]
                if oid not in self._order_keys and order["product_id"] in self.ix:
                    self._order_keys[oid] = self._key(order, self.ix[order["product_id"]])
        return clock

    def quote(self, orders, market, portfolio):
        if not self._track_quotes:
            return super().quote(orders, market, portfolio)
        interval = int(market["interval_id"])
        if self._credit_interval != interval:
            self._credit_orders.clear()
            self._credit_interval = interval
            self._verified = {oid: item for oid, item in self._verified.items() if item[0] >= interval - 1}
            self._order_keys = {oid: key for oid, key in self._order_keys.items() if oid in self.orec}
        if self.quote_delivery and not market.get("closing"):
            elapsed = _time.monotonic() - (self._r7_open if interval == self._r7_interval else _time.monotonic())
            phase = max(0, int((elapsed + 1e-6) * 10 / market["interval_seconds"]))
            slot = (interval, phase // 3)
            risk = (tuple(portfolio["positions"].items()), tuple(self._r7_pending()))
            if slot == self._quote_phase and risk == self._quote_risk:
                return {}
            if any(sent_interval == interval for sent_interval, _ in self._quote_batches):
                return {}
            self._quote_phase, self._quote_risk = slot, risk
        output = super().quote(orders, market, portfolio)
        if output:
            self._quote_priority_tick = self.physical_tick
            self._quote_batches.append((interval, output.copy()))
            self._delivery[1] += sum(price is not None for price in output.values())
        return output

    def on_ack(self, ack):
        super().on_ack(ack)
        if not self._quote_batches or ack.get("duplicate"):
            return
        code = ack.get("code")
        if code != "STALE_QUOTE" and ("executions" in ack or "execution" in ack or
                                     code in ("STALE_PRICE", "POSITION_LIMIT")):
            return
        interval, output = self._quote_batches.popleft()
        if ack.get("status") != "accepted":
            return
        errors = ack.get("errors", {})
        for oid, price in output.items():
            if oid in errors:
                continue
            if price is None:
                self._verified.pop(oid, None)
            else:
                self._delivery[0] += 1
                if interval >= (self._credit_interval or interval) - 1:
                    self._verified[oid] = (interval, price)

    def on_customer_result(self, result):
        oid = result["order_id"]
        if not self._track_quotes or oid in self.seen_results:
            super().on_customer_result(result)
            return
        live = self._verified.pop(oid, None)
        rec, key = self.orec.get(oid), self._order_keys.pop(oid, None)
        if rec is not None and key is not None:
            interval, i, sign = rec["iid"], rec["i"], rec["sc"]
            anchor = self._marks.get(interval)
            reference = float(anchor[i]) if anchor is not None else rec["ref"]
            traded, price = result.get("traded"), result.get("price")
            verifiable = live is not None and live[0] == interval
            unresolved = any(oid in output for _, output in self._quote_batches)
            if self.held_labels:
                rec["ref"] = reference
                # Only an acknowledged and still verifiable quote can label expiry.
                label = price if traded else live[1] if verifiable and not unresolved else None
                rec["mu"] = sign * (label / reference - 1.) * 1e4 if label else None
            if price and (traded or result.get("winner") is not None):
                margin = sign * (price / reference - 1.) * 1e4
                tick_bps = self.tick[i] / reference * 1e4
                if self.win_model:
                    self._probability.update(key, interval,
                        margin if traded else margin - tick_bps,
                        None if traded else margin + tick_bps)
                self._outcome_counts[key] += 1
            elif verifiable and not unresolved:
                if self.win_model:
                    margin = sign * (live[1] / reference - 1.) * 1e4
                    self._probability.update(key, interval, None, margin)
                self._outcome_counts[key] += 1
            if traded and self.win_model:
                self._markout_queue[interval + 1].append((key, i, reference))
        super().on_customer_result(result)

    def _overlay(self, pos, wc=None, limit_tol_bps=None):
        if self.quote_delivery and self.physical_tick == getattr(self, "_quote_priority_tick", None):
            return []
        return super()._overlay(pos, wc, limit_tol_bps)

    def _urgent(self, market, portfolio):
        if self._halted(portfolio) or portfolio.get("halted"):
            return True
        position = self._vec_pos(portfolio)
        if np.any(position > self.int_long) or np.any(position < -self.int_short):
            return True
        if any(first - 1 <= self.iid <= last for _, first, last, _ in self.ev):
            return True
        for group in market.get("groups", ()):
            value = sum(w * (abs(position[self.ix[p]]) if group.get("measure") == "gross"
                            else position[self.ix[p]]) for p, w in group["weights"].items())
            if abs(value) > min(group.get("interval_limit") or math.inf,
                                group.get("max_risk") or math.inf):
                return True
        return False

    def _hedge_options(self, inventory, exposure, weighted, budget, native):
        """Enumerate direct and liquid factor legs on the venue's lot grid."""
        direct = {i: abs(q) for i, q in native if inventory[i] * q < 0.}
        if self.residual_hedge or self.terminal_ramp:
            contribution = -np.sign(inventory) * (weighted @ exposure)
            indices = np.argsort(-abs(contribution * inventory))[:12]
            for i in indices:
                if self.tradable[i] and inventory[i]:
                    direct.setdefault(i, abs(inventory[i]))
        for i, quantity in direct.items():
            upper = min(abs(inventory[i]), quantity, 16 * self.lot[i])
            sign = -1 if inventory[i] > 0 else 1
            for qty in sorted({round_lot(f * upper, self.lot[i]) for f in (.25, .5, 1.)}
                              | {min(self.lot[i], upper)}):
                if qty >= self.lot[i] and budget.allows(i, sign * qty):
                    yield i, float(sign * qty), True
        if not self.residual_hedge:
            return
        variance = (self._loadings * weighted).sum(axis=1)
        projection = weighted @ exposure
        maximum_improvement = np.where(
            self.is_base & self.tradable & (self.kt > 0),
            projection ** 2 / np.maximum(variance, 1e-12), 0.)
        for i in np.argsort(-maximum_improvement)[:8]:
            if maximum_improvement[i] <= 0.:
                break
            optimum = -projection[i] / variance[i]
            upper = min(abs(optimum), 12 * self.lot[i])
            sign = 1 if optimum > 0. else -1
            for qty in sorted({round_lot(f * upper, self.lot[i]) for f in (.25, .5, 1.)}
                              | {self.lot[i]}):
                if qty >= self.lot[i] and budget.allows(i, sign * qty):
                    yield int(i), float(sign * qty), False

    def _economic_hedge(self, proposed, market, portfolio):
        specs, envelope = self._r7_envelope(market, portfolio, self._r7_event(market))
        inventory = envelope.position
        if not np.any(inventory):
            return proposed
        loadings, weighted = self._factor_model(market)
        interval = int(market["interval_id"])
        closing = bool(market.get("closing"))
        left = intervals_left(market)
        left = max(0, 400 - interval) if left is None else left
        ramp = max(0., (20. - left) / 20.) if self.terminal_ramp else 0.
        if not (self.wait or self.residual_hedge or ramp):
            return proposed
        carried = getattr(self, "_deferred_legs", ()) if self._deferred == interval - 1 else ()
        may_wait = (self.wait and not closing and bool(market.get("active_orders"))
                    and self._deferred != interval - 1)
        offset, uncertainty = (self._expected_fills(inventory, loadings) if may_wait
                               else (np.zeros_like(inventory), 0.))
        exposure = inventory @ loadings
        weighted_exposure = inventory @ weighted
        post_match = exposure + offset @ loadings
        weighted_post = weighted_exposure + offset @ weighted
        variance = max(0., float(post_match @ weighted_post))
        risk_weight = .24 + 1.20 * ramp ** 2
        base_risk = risk_weight * math.sqrt(variance + uncertainty)
        delay = max(0., (10 - self._tick_in_iv(market)) * market["interval_seconds"] / 10)
        _, drift = self._drift()
        reducing = {}
        retained = []
        for trade in proposed:
            product, side, quantity = (trade[:3] if not isinstance(trade, dict) else
                                       (trade["product_id"], trade["side"], trade["quantity"]))
            i = self.ix[product]
            change = quantity if side == "BUY" else -quantity
            if inventory[i] * change < 0. and abs(inventory[i] + change) < abs(inventory[i]):
                reducing[i] = change
            else:
                retained.append(trade)
        if not (self.residual_hedge or ramp or carried) and (
                not reducing or not np.any(offset)):
            return proposed
        # Preserve unrelated alpha orders and their worst-case risk reservations.
        for trade in retained:
            product, side, quantity = (trade[:3] if not isinstance(trade, dict) else
                                       (trade["product_id"], trade["side"], trade["quantity"]))
            envelope.reserve(self.ix[product], quantity if side == "BUY" else -quantity)
        blocked = {self.ix[t["product_id"] if isinstance(t, dict) else t[0]] for t in retained}
        native = list(reducing.items()) + list(carried)
        best = (base_risk, None)
        best_defer = (math.inf, None)
        for i, change, direct in self._hedge_options(inventory, post_match, weighted, envelope, native):
            if i in blocked:
                continue
            move = change * loadings[i]
            unit_risk = max(0., float(loadings[i] @ weighted[i]))
            new_variance = max(0., variance + 2. * float(move @ weighted_post) + change ** 2 * unit_risk)
            if new_variance >= variance:
                continue
            gross = max(0., abs(inventory[i] + change) - abs(inventory[i]))
            basis = gross * self.fair[i] * self.mult_exact[i] * (.00010 + .00005 * (not self.is_base[i]))
            alpha = change * self.fair[i] * self.mult_exact[i] * float(np.clip(drift[i], -.0005, .0005))
            cost = self._cost(i, change, impact=True) - alpha + basis
            risk = risk_weight * math.sqrt(new_variance + uncertainty)
            value = cost + risk
            if value < best[0]:
                best = (value, (i, change))
            if may_wait and direct and offset[i] * change > 0.:
                left_to_trade = max(0., abs(change) - abs(offset[i]))
                # A new hedge is sent after the match, rounded to an executable lot
                # using confirmed positions. Charge risk during the wait separately.
                quantity = round_lot(left_to_trade, self.lot[i])
                later = math.copysign(quantity, change)
                later_variance = max(0., variance + 2. * later * float(loadings[i] @ weighted_post)
                                     + later ** 2 * unit_risk)
                holding = .12 * math.sqrt(delay / market["interval_seconds"]) * abs(change) * math.sqrt(unit_risk)
                deferred_cost = (self._cost(i, later, delay, impact=True) if later else 0.) + holding
                deferred_risk = risk_weight * math.sqrt(later_variance + uncertainty)
                if deferred_cost + deferred_risk < best_defer[0]:
                    best_defer = (deferred_cost + deferred_risk, (i, change))
        if best_defer[0] < best[0] and self._deferred != interval:
            self._deferred = interval
            self._deferred_legs = (best_defer[1],)
            return retained
        if self._deferred == interval and not closing:
            deferred_i = self._deferred_legs[0][0]
            if best[1] and best[1][0] == deferred_i:
                return retained
        if best[1] is not None:
            i, change = best[1]
            if closing and abs(inventory[i] + change) >= abs(inventory[i]):
                return retained
            side = "BUY" if change > 0. else "SELL"
            fill = _fill_price(self.px[i], side, abs(change), specs[i]["liquidity"], self.lot[i])
            limit = float(fill * (1. + math.copysign(.0002, change)))
            retained.append((self.names[i], side, abs(change), limit))
        return retained

    def hedge(self, market, portfolio):
        if not (self.wait or self.residual_hedge or self.terminal_ramp or self.win_model):
            return super().hedge(market, portfolio)
        if not self._r7_pending():
            self._tick(market)
            self._observe(market)
        proposed = super().hedge(market, portfolio)
        if not (self.wait or self.residual_hedge or self.terminal_ramp):
            return proposed
        if (self._r7_pending() and not proposed) or not self.ready or self._urgent(market, portfolio):
            return proposed
        closing = bool(market.get("closing"))
        if closing and (proposed or not self.terminal_ramp):
            return proposed
        if proposed and self.r_left is not None and self.r_left <= self.tau:
            return proposed
        # Keep the native per-tick limit, even after a partial or delayed acknowledgement.
        key = (self.iid, self.physical_tick, closing, _time.monotonic() if closing else None)
        if key == self._last_economic_hedge:
            return proposed
        self._last_economic_hedge = key
        # The inherited method reserved its proposals. Replace that reservation
        # before comparing alternatives, then reserve only the actual submitted legs.
        self.pending_legs = []
        economic = self._economic_hedge(proposed, market, portfolio)
        return self._r7_test_legs(economic, market, portfolio)


_ExperimentalDealer = Dealer


class Dealer(_ExperimentalDealer):
    def __init__(self, **kwargs):
        defaults = {'same_match': True, 'overlay': 'no_fade', 'quote_delivery': True}
        defaults.update(kwargs)
        super().__init__(**defaults)
