# Hybrid Round 3 Generator (`hybrid_gen_v2_orig_defaults.py`)

Synthetic test-data generator for IMC Round 3 (Autonomous Dealer Bot, Inter IIT Tech Meet 15.0).
Numpy only. Status: **smoke-tested** (runs; 104 price rows and 500 RFQs per session); **not yet validated** against `check_live.py`.
All percentages below are the **original defaults** (nothing tuned).

---

## 1. TL;DR

- Every **world** = one possible "reality" of who the customers are and how informed flow moves prices. Roles are **fixed for all sessions of that world**.
- Every **session** = one fresh 10-interval price path, drawn from a **price family** (mostly the fitted model, some stress).
- The two are **crossed**: any customer world can meet any price family.
- Use many worlds to avoid betting on one guess about the live customers, then **report results per slice** (see section 10).

---

## 2. The exchange / live format

### 2.1 What the organisers told us (via the team)

| Fact | Value |
|---|---|
| Intervals per session | 10 |
| Sessions | 500 |
| RFQs per interval | 50 (so 500 RFQs per session) |
| Customer ids | Same ids used for testing |
| Customer type per id | Informed / random / uninformed, **same in all sessions** |
| Does an informed customer stay informed on every order? | Yes |
| Training-data informed ids stay informed in test data? | Yes |

### 2.2 Round 3 exchange (from `r3_exchange.py`)

| Item | A | B | C |
|---|---|---|---|
| Settlement rule | LAST_PRICE | LAST_PRICE | A + B |
| Session-end position limit (long / short) | 50 | 50 | 25 |
| Interval-boundary limit | 2x (100) | 2x (100) | 2x (50) |
| Breach penalty per unit | 1.0 | 0.5 | 1.5 |
| Exchange fee per unit | 0.01 | 0.01 | 0.02 |
| Tick size / lot size | 0.01 / 1 | 0.01 / 1 | 0.01 / 1 |

| Item | Value |
|---|---|
| Price ticks per interval | 10 (0.5 s each, so 5 s per interval) |
| Customer picks | best eligible price (lowest ask for BUY, highest bid for SELL); ties random |
| Hidden customer limit | max distance from exchange price, **unique per order, never published** (demo uses offset U(0.05, 0.25)) |
| Callback timeout | 1.0 s; max 200 actions per callback; max 500 actions per second |
| Allowed imports | standard library, numpy, `rfq.sdk` |

### 2.3 Released history vs live

| | Released R3 history | Live (expected) |
|---|---|---|
| Path | one long file (3,001 rows) | fresh path per session, 104 rows |
| RFQs per interval | 20 | 50 |
| Start | 100 / 50, gap 0 | 100 / 50, gap 0 |
| Customers | 12 ids | same 12 ids |

---

## 3. Architecture: two independent axes

| Axis | Level | Drawn | What it decides |
|---|---|---|---|
| **Customer world** | per world, fixed for all its sessions | once | mechanism, informed set, kappa, kernel, delay, size tilt |
| **Price world** | per session | once per session | A / B / gap parameters, optional stress event |

---

## 4. Customer world

### 4.1 Mechanism (allocated exactly across worlds; CLI-controlled)

| Mechanism | Default share | CLI | What it is |
|---|---|---|---|
| **push** | ~80.75% | (remainder) | Informed customers' RFQs move the price of their product |
| **strong-push** | ~4.25% (5% of push worlds) | `--strong-share` | Push with larger kappa (1.2-1.9) |
| **peek** | 10% | `--peek-share` | No push. Hidden slow price drift; informed customers pick the side of the realised future move |
| **null** | 5% | `--null-share` | Nobody informed, clean random walk (eligibility / premium-cost check) |

### 4.2 Push mechanism (main one)

| Rule | Detail |
|---|---|
| Trigger | An informed customer's RFQ (side `s`, quantity `q`, product `P`) |
| Effect | Drifts the product's base by `s * q * weight * kappa * price` per interval |
| Duration | `kernel` intervals, starting `delay` intervals after the ask |
| Needs a fill? | **No**, it happens whether or not anyone fills the RFQ |
| Product C | Half the push goes to A, half to B |
| Sides | Fair coin per RFQ; the information is in what the order does to the price |

### 4.3 Peek mechanism

| Parameter | Value |
|---|---|
| Hidden drift size | 16% of tick vol |
| Drift half-life | 150 ticks |
| Informed side | direction of realised future move with probability `hit` |
| `hit` | U(0.55, 0.62) |
| Horizon | 3 intervals (50%) or 10 intervals (50%); clipped at session end |

### 4.4 World parameters

| Parameter | Distribution / default | Notes |
|---|---|---|
| **kappa** (push worlds) | U(0.3, 1.0) bp per unit per interval | strong-push worlds: U(1.2, 1.9) |
| **kernel** | 20 intervals (75%) / 10 (15%) / 5 (10%) | shared by all ids; in a 10-interval session, 20 and 10 behave the same |
| **delay** | 0 (85%) / 1 (10%) / 2 (5%) | shared by all ids |
| **Size tilt** | none in 60% of worlds; else informed ids pick size 10 with prob 1/3 to 1/2 | other sizes share the rest equally |
| **Customer id frequencies** | Dirichlet(1000/12 each): near uniform, about +-10% relative spread | 12 ids |
| **Side bias** | 0 by default (`--side-bias-sd`) | per-id BUY bias knob |

Continuous parameters use a **Latin hypercube** across worlds (even coverage with few worlds).

### 4.5 Who is informed (per world, independent draws)

| Customer | P(informed) | Weight if informed |
|---|---|---|
| FK5S | 0.90 minus world shift | U(0.7, 1.2) |
| H3VN | 0.90 minus world shift | U(0.7, 1.2) |
| VG2P | 0.80 minus world shift | U(0.7, 1.2) |
| B7TR | 0.80 minus world shift | U(0.7, 1.2) |
| MR8Y | 0.06 x scale (cap 0.15) | U(0.2, 0.5) |
| Other 7 ids | 0.03 x scale (cap 0.15) | U(0.2, 0.5) |

| Knob | Value |
|---|---|
| World shift (core confidence drop) | U(0, 0.10) |
| Extras scale | U(0.7, 1.5) |
| P(all four core informed in a world) | about 40% |
| Expected informed extras per world | about 0.3 |
| Null worlds | nobody informed |
| `--core-only` | four core ids always informed, weight 1, uniform ids, kernel 20, no size tilt (C-like history check) |

---

## 5. Price world (per session)

### 5.1 Base model (organisers' R2-live style)

| Item | Value |
|---|---|
| A, B | multiplicative Gaussian, independent, start 100 / 50 |
| sigma A / sigma B | 0.316% / 0.395% per tick |
| Gap S | `S = (1 - k) S + sg * N(0,1)`, starts at 0 |
| k (mean reversion) | 0.067 (phi about 0.933) |
| sg (gap shock) | 0.0361 |
| C | `A + B + S` |
| Rows per 10-interval session | 104 (10 x 10 ticks + start row + 3-tick closing tail) |

### 5.2 Family mix (per session, allocated exactly)

| Family | Default share | What changes |
|---|---|---|
| **base** | 60% | fitted model, jitter per session |
| **wide** | 15% | same model, jitter x2 |
| **shift** | 15% | one fixed parameter shift for the whole session |
| **regime** | 10% | an event at 25-75% of the session |

### 5.3 Parameter jitter (lognormal sd per session)

| Parameter | base | wide |
|---|---|---|
| sigma A, sigma B | 3% | 6% |
| k | 12% | 24% |
| sg | 3% | 6% |

### 5.4 Shift kinds (equal chance within the family, 3% of sessions each)

| Kind | Change |
|---|---|
| hivol | sigma A, B x1.5; sg x1.2 |
| lovol | sigma A, B x0.7 |
| fastrev | k x2 (cap 0.5) |
| slowrev | k x0.5 |
| widegap | sg x1.4 |

### 5.5 Regime kinds (equal chance within the family; `pushflip` only in push worlds)

| Kind | Event |
|---|---|
| volshift | volatility x0.5 or x2.0 |
| revbreak | k x0.15 (gap stops reverting) |
| corrshift | A/B correlation set to +0.6 or -0.6 |
| jump | one-off A or B move of +-1.5% to 2.5% |
| spreadshock | gap jumps by +-0.35 |
| pushflip | informed push flips sign from the next interval. **Contradicts "informed stays informed"; use as a crash test only** |

---

## 6. Per-RFQ draws (every session)

| Field | Distribution |
|---|---|
| Customer id | world's id probabilities (near uniform over 12) |
| Product | uniform A / B / C |
| Size | uniform {2, 4, 10} (informed ids may tilt toward 10 in tilt worlds) |
| Side | fair coin (BUY prob 0.5 plus optional per-id bias); in peek worlds informed sides follow the future move |
| Count | 50 per interval (`--rfqs`) |

---

## 7. Output layout

Per world folder (`world_NN/`):

| File | Contents |
|---|---|
| `manifest.json` | sessions, intervals, RFQs per interval, seed, mechanism, file names and SHA-256 hashes |
| `session_NNNN_prices.csv` | `time_s, round, price_version, A, B, C` (104 rows for 10 intervals) |
| `session_NNNN_rfqs.csv` | `interval_id, order_id, customer_id, product_id, side, quantity` (500 rows) |
| `world_truth.json` | **research only**: kappa, informed weights, id probabilities, kernel, delay, size tilt, hit rate, horizon |
| `sessions_meta.csv` | per session: family, kind, sigma A / B, k, gap sd, event tick |

Top level: `worlds.csv` (one row per world: label, mechanism, kappa, kernel, delay, size10 prob, `n_informed`, **`n_core_informed`**, informed ids).

---

## 8. CLI

| Flag | Default | Meaning |
|---|---|---|
| `--out` | required | output folder (must not exist) |
| `--worlds` | 20 | number of customer worlds |
| `--sessions` | 25 | sessions per world |
| `--intervals` | 10 | intervals per session |
| `--rfqs` | 50 | RFQs per interval |
| `--tail` | 3 | closing-window ticks after last interval |
| `--seed` | 7 | master seed |
| `--mix` | 60/15/15/10 | price-family shares, e.g. `base=.6,wide=.15,shift=.15,regime=.1` |
| `--null-share` | 0.05 | share of null worlds |
| `--peek-share` | 0.10 | share of peek worlds |
| `--strong-share` | 0.05 | share of push worlds with kappa 1.2-1.9 |
| `--kappa` | none | fix kappa for push worlds |
| `--core-only` | off | four core ids always informed, C-like history |
| `--side-bias-sd` | 0 | per-id BUY-probability bias sd |

```bash
# default run
python hybrid_gen_v2_orig_defaults.py --out hybrid_data --worlds 20 --sessions 25 --seed 7

# tiny smoke
python hybrid_gen_v2_orig_defaults.py --out smoke --worlds 4 --sessions 3 --seed 1 --null-share .25 --peek-share .25

# history-style, C-like (to compare with the real history statistics)
python hybrid_gen_v2_orig_defaults.py --out hist --worlds 1 --sessions 50 --intervals 300 --rfqs 20 --tail 0 \
       --core-only --kappa 0.85 --mix base=1
```

---

## 9. Measured vs assumed

| Item | Status |
|---|---|
| sigma 0.316% / 0.395%, k about 0.067, sg 0.0361, uniform product / size / side, 12 ids about uniform | **Taken from the review docs** (not re-checked here) |
| Push as the source of R3 momentum; four core ids informed (FK5S, H3VN, VG2P, B7TR) | **Measured** in our analysis (joint fit posterior above 0.99; momentum disappears without the push; placebo does not) |
| kappa range, scaling from 20 to 50 RFQs, per-id probabilities, extra-id weights | **Judgement** |
| Kernel / delay odds, size tilt, peek hit rate and horizon, hidden-drift size | **Judgement** (kernel 20 and delay 0 are what the data showed; the rest are hedges) |
| Family mix shares, jitter widths, regime sizes | **Judgement** (R2 live showed none of the shift / regime effects) |

---

## 10. How to read results (without changing the generator)

| Slice | Why | Where to filter |
|---|---|---|
| **Price family** | headline on base + wide; shift + regime are checks only | `sessions_meta.csv` |
| **Mechanism** | push is the headline; peek and null are checks | `worlds.csv` |
| **`n_core_informed`** | 4 = the closest to what we believe is live; fewer = robustness | `worlds.csv` |
| **Exclude `pushflip`** | contradicts organisers' confirmation | `sessions_meta.csv` (`kind`) |
| **Per world** | shows whether the bot depends on one world | per `world_NN` |
| **Validation seed** | tune on worlds from one seed, confirm on another (the real protection against overfitting) | `--seed` |

---

## 11. Not modelled

| Not modelled | Note |
|---|---|
| Dealer competition | other dealers' quotes |
| Hidden customer limits | not in the generator; the exchange demo draws them |
| Fees | exchange fees and breach penalties are applied by the exchange, not the generator |
| Side vs price context | `--side-bias-sd` is only a per-id BUY-bias knob (default 0) |
| Contrarian customers | CN1W / SA4L / YD7H were not significant in our fits |

---

## 12. Known caveats and open items

| Item | Status |
|---|---|
| `check_live.py` not yet run on hybrid output | would confirm fingerprints and that the recovered kappa matches the set kappa (seconds) |
| Core ids are informed in only about 40% of worlds at default | intentional spread; slice by `n_core_informed` when tuning |
| Peek ignores customer weights; peek lookahead is clipped at session end | minor, peek is 10% of worlds; clipping is unavoidable because prices do not exist past the session |
| Kernel 10 and 20 identical inside a 10-interval session | harmless |
| Size tilt has no support in the real data (no size preference per id) | present in about 40% of worlds as a hedge; slice if you suspect it |

*Written 2026-10-29. Added to the original v2: `n_core_informed` column in `worlds.csv`. All defaults unchanged.*