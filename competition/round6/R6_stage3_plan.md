# Stage-3 plan: fair estimator and exchange ideas inside a hard 2-hour budget (master plan)

Deadline: Fri 13 Nov 2026, 23:59 IST. **Everything in this plan, including the final decision, takes at most
120 minutes of wall clock from the first command.** If you start by 14:00 IST you have the answer by 16:00 and a
huge safety margin. Freeze: whatever has not passed by then is not shipped; the control (x) is.

## 0. What is tested

Control = `1960_round6_x.py` (Stage-1 champion). `1960_round6_y.py` with every flag at its default is the same logic
(checked offline; step `pre` checks it again in the real harness). Four arms, each one switch on top of the control:

| Arm | Flags (on top of control) | Hypothesis |
|---|---|---|
| `fade` | `fair_mode=e3, e3_use=hedge, fade_on, fade_thr_bps=10, size_mode=marginal` | M2 with A1/M1 sizing: trade formula products whose screen is 10+ bps off the estimated fair, hold to settlement. Quotes untouched, so no order loss. |
| `e3cost` | `fair_mode=e3, e3_use=cost` | E3's displacement enters the markup cost; quotes stay anchored to the screen (the fix for the 58% order loss). |
| `slice` | `slice_unwind` | A2 alone, now actually working (FINDINGS §2). |
| `slicesign` | `fair_mode=e3, e3_use=hedge, slice_unwind, sign_aware` | A2 + M3 timing. |

Dropped to save time: the old E3-as-reference arm (`e3_use=ref`). It was already measured at n=10 (+3.2k, t=0.7,
orders -58%), and it is the one with a known defect.
A3 (half-life 0.9 m) lives inside every E3 arm; A1/M1 live inside the fade.

## 1. The clock (minutes at 0.5 min per session; measure yours on the first run)

| Phase | What | Sessions | Min |
|---|---|---|---|
| `pre` | x, x, y-off in parallel (P0/P1) + SDK zero/max check with all flags on | 3 + 2 short | ~8 |
| `s` | screening, F1, seeds 1100-1119: control + 4 arms, n = 20 each | 100 | 50 |
| `c` | confirmation, F1, fresh seeds 1120-1139: control + best survivor (+ the stack if two survived) | 40-60 | 20-30 |
| `h` | do-no-harm tripwire on the one candidate: F0, F2, F1M, n = 8 each, control + candidate | 48 | 24 |
| | **worst case** | | **112** |

If `s` finds no survivor, stop after about 58 min: the answer is x. A guard in the script skips any run that would
push the wall clock past 120 minutes (`BUDGET`), so it cannot overrun silently.

One command does it all: `bash harness/run_stage3.sh auto` (or run the phases one at a time and read the output
between them). Everything is resumable: finished runs are skipped.

## 2. Fields and seeds

All fields are 20 bots (arm + 19 rivals); live has 23, which does not matter for paired deltas.

| Field | What | Seeds |
|---|---|---|
| F1 | main field from the Stage-2 engine (vulture, sniper, SHARK, HOG, ..., two own bots, 4 random-markup dealers) | s: 1100-1119, c: 1120-1139 |
| F0 | no exchange rivals; own bots now run with the overlay off (fixed) | 1140-1147 |
| F2 | hostile: BERSERKER, vacuum, frozen botBase, padded basestarter | 1150-1157 |
| F1M | mirror field: F1 with three random-markup dealers replaced by an exact copy of x and two variants of x | 1160-1167 |

Seeds 1100+ were not used when tuning the champion (that was 1020-1099), so there is no selection bias against it.
Control and arm in each comparison use the same seeds (paired).

## 3. Decision rules (fixed before any run; applied by `decide.py` and `pick.py`)

1. **Hard gates (any one = DROP):** a max-risk breach or halted session; max quote time >= 250 ms; mean customer orders
   < 90% of control unless the PnL gain has t > 3; a dead run (0 trades) is a harness failure: re-run it.
2. **Screening (`s`, n = 20):** an arm ADVANCEs if mean paired delta > 0 and (t > 1.0 or >= 65% of sessions positive).
   At most the top 2 by t go on; `slice` and `slicesign` count as one idea (the better one).
3. **Confirmation (`c`, fresh seeds):**
   - one survivor: it is the candidate if the pooled n = 40 comparison (s + c) has t > 2.0 or >= 80% positive, and the
     confirmation set alone has mean > 0, orders >= 92% of control, no breach;
   - two survivors: the stack is the candidate if on the confirmation set alone t > 1.5, >= 65% positive, mean > 0,
     orders >= 92%; if the stack fails, the best single arm is judged by the previous bullet (its pooled run);
   - how arms combine: `e3cost` wins over `hedge` for the E3 mode (the fade works in both).
4. **Do-no-harm tripwire (`h`, n = 8 per field):** the candidate fails a field if t < -1.5, or t < -1.0 with a delta
   worse than -5% of control. It is a tripwire for big harm like the -30% seen in R10, not a significance test.
5. **Ship rule:** ship the candidate only if it passes 1-4 and the SDK zero/max checks on the final file (0 breaches).
   Otherwise **ship x**. No new ideas after the freeze.

What 2 hours can and cannot do (a simulation of these exact rules with an assumed paired SD of about 14k per session, taken from the Stage-2 data; it tests the decision machinery, not the bot):
- If no arm has a real effect, the rules ship something in about 5% of cases (2 of 40 simulated worlds).
- If an arm really adds +5k (about 14% of the control's mean), the rules ship it about 40% of the time (16 of 40
  worlds). A real +10k is shipped in 38 of 40.
- So effects below about +5k cannot be established in 2 hours, and the default for an unproven effect is x. That is
  deliberate: the control is already a validated +74k edge.

## 4. Steps

```
bash harness/run_stage3.sh pre        # read P0 / P1 / the SDK lines. P1 False on a deterministic harness: STOP, ship x.
bash harness/run_stage3.sh auto       # s, c, h, ship  (pre is included in auto; skip it if already run)
```
`ship` prints either `SHIP: control (x)` with the file path, or the candidate and the exact
`make_submission.py` command that bakes its flags into the submission file. Then run the README zero-quote and
max-quote checks on that file.

## 5. What to send back

After `pre`: the P0/P1 lines. After `s`: the survivors line. At the end: the `ship` output. I will check it against the
rules above before you submit.

## 6. What the new code does (y)

- `e3_use="ref"`: x behaviour. `"cost"`: `g_bps += sc * lambda * clip(ln(screen_ref / E3_fair) * 1e4, +-15)`; quote
  anchored to the screen reference. `"hedge"`: quotes bit-identical to control (offline test T3); E3 only feeds the
  fade and the sign-aware unwinds.
- `slice_unwind`: at most one slice of `ceil(excess / intervals_left)` per product per interval during the last `tau`
  intervals, on the right side's cap, never in the same call as an emergency trade. `sign_aware`: do that slice on the
  first tick where the screen is on our side of fair, else at tick 8.
- `stats` counters (printed by decide.py as the mechanism check): `n_fade_trades`, `n_fade_lots`, `n_slice_trades`,
  `n_slice_lots`, `n_e3_ticks`, `n_e3_guard_ticks`. An arm with zero fades or slices was not really tested.

## 7. Risks

- No backtest harness in my environment: the new code is tested offline (equivalence, logic, latency), not in a full
  session. `pre` P1 closes that gap.
- Harness PnL is only for paired deltas (R5: harness champions 1.35M vs live top about 820k).
- The E3 acceptance hypothesis (FINDINGS §3) may be wrong; then `e3cost` will show the same order loss and be dropped.
