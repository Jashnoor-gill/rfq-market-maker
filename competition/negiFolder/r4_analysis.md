# Round 4 analysis (stages 1-9: structure, settlement, rand, gaps, specs, exchange mechanics, R1/R2 benchmarks, customers v1, hedging/edge, customer informedness, asset dependence, link to settlement, session-length and customer-level review, hit rate and finer horizons)

Source: `r4_data.csv` (3,001 rows = 300 intervals x 10 updates, 200 products), `r4_settlement_rules.csv`, `PRODUCT_SPECS` in `r4_exchange.py`.
All numbers recomputed from the files. History is ONE simulated path: treat levels as illustrative, behaviours as the signal.
Prices quoted below are history means unless stated.

**Live format (used throughout):** 50 RFQs per interval, 100 intervals per session (1,000 price updates + 3-update final window), 100 sessions, about 5,000 RFQs per session (about 25 per product). Stated by the team; the kit does not fix it (demo default is 12 intervals). The 300-interval history can be cut into three 100-interval windows; live sessions are fresh paths from the same model.

## TL;DR (what to use)
1. Bases are independent martingales: fair = exchange price. Derived fair value = expanded formula on BASE prices + `rand` midpoint, blended with the exchange price (section 5).
2. The gap (derived price vs formula) is AR(1), half-life about one interval, and only the derived price converges. This is the main exchange-side edge (section 4). Over 100 intervals it is a RECYCLING edge limited by position limits, fees and per-interval penalties (section 10, marked for redo).
3. Customer types are real at the type level: smart moves the price their way, dumb against, normal none (sections 11, 13). All customers of a type are treated at the SAME level (section 14). Size in vol units, not price units.
4. Informed move is permanent and plateaus at about +0.3 to +0.38 vol by 5-20 intervals (no reversal out to 50+). Use the plateau for positions carried past about 10 intervals.
5. Effect is larger on expensive / deep / limit-5 derived products (tilt, not rule; section 12).
6. Winning customer flow only pays at about breakeven edge; PnL comes from exchange convergence (section 8); penalties (1% of price per unit per checkpoint) make a breach never worth it.
7. Open: redo section 10 for 100 intervals; re-estimate carry cost on 100-interval windows.
8. Hit rate of informed flow is only about 51% (best 51.6% on the base-implied move at h = 50 updates, 53.5% on the expensive limit-5 derived third), NOT 56%. This is what a 0.3 vol drift against sqrt(h) vol noise implies. Use it as a quote skew of about 0.25 vol (wider to smart, tighter to dumb), not as a carry strategy (section 15).

## 1. What changed vs R3
| | R3 | R4 |
|---|---|---|
| Products | 3 (A, B, C=A+B) | 200 (P001-P200) |
| Settlement | LAST_PRICE / A+B | 30 LAST_PRICE (bases) + 170 formulas, 30 of them with `rand(lo,hi)` |
| RFQs / interval | 20 | 50 (all 200 products) |
| Customers | 12, informed ones unlabeled | 12, typed smart / dumb / normal in `r4_participant.py` |
| Limits | A/B 50, C 25 | per product 5..50 at settlement, 2x during session |
| Fee / unit | 0.01-0.02 | 0.01-0.05 |
| Breach penalty / unit | 0.5-1.5 | 0.26-198.87 (= 1% of price, see 6) |
| API / scoring | - | unchanged |
Kit issues: `rfq/settlement.py` cannot parse `rand()` (30 of 200 rules fail locally); PARTICIPANTS.md/README still say R4 = "A-G".

## 2. Settlement structure
- Bases P001-P030 settle at their own last exchange price. They are mutually independent (mean return correlation about 0).
- Derived P031-P200 settle on a linear formula of OTHER products' settlement prices, nested up to 12 levels. The derived product's own last exchange price is ignored.
- Holding 1 derived unit to settlement = holding its fully expanded base basket + constant + `rand` draw:
  `S(p) = sum_b w_b * LAST(b) + C_p + R_p`, expansion done recursively (`C_p`, `w_b` collapse through the chain).
- Depth histogram (derived): d1:49, d2:32, d3:19, d4:22, d5:19, d6:10, d7:5, d8:5, d9:3, d10:3, d11:2, d12:1.
- Median derived product depends on 5 bases (max 26). 67 of 170 formulas carry a constant; 37 have a negative weight.
- The `rand` is uniform on [lo,hi], drawn once per session, hidden until settlement.
- Realised vol of a derived product matches the vol implied by its independent bases (corr 0.994): derived products add no volatility of their own, only the gap (3) and `rand`.

## 3. The 30 `rand` products
Table (price = history mean; span = hi-lo; sd = propagated settlement noise through the chain, in price units):

| product | lo | hi | midpoint | span | price | span / price | mid / price | propagated sd | limit | penalty | category |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P031 | -5 | 5 | +0 | 10 | 316 | 3.17% | +0.00% | 2.9 | 10 | 3.26 | zero-mean symmetric |
| P036 | 0 | 10 | +5 | 10 | 230 | 4.34% | +2.17% | 2.9 | 25 | 2.07 | positive shift |
| P099 | -5 | 5 | +0 | 10 | 225 | 4.44% | +0.00% | 2.9 | 15 | 2.24 | zero-mean symmetric |
| P108 | -5 | 5 | +0 | 10 | 3348 | 0.30% | +0.00% | 9.3 | 5 | 33.49 | zero-mean symmetric |
| P135 | 0 | 10 | +5 | 10 | 553 | 1.81% | +0.90% | 2.9 | 5 | 6.03 | positive shift |
| P153 | 0 | 10 | +5 | 10 | 1420 | 0.70% | +0.35% | 3.0 | 10 | 14.24 | positive shift |
| P167 | 0 | 10 | +5 | 10 | 89 | 11.28% | +5.64% | 2.9 | 25 | 0.91 | positive shift |
| P173 | -5 | 5 | +0 | 10 | 5961 | 0.17% | +0.00% | 24.0 | 5 | 58.64 | zero-mean symmetric |
| P183 | -5 | 5 | +0 | 10 | 302 | 3.32% | +0.00% | 3.4 | 25 | 3.07 | zero-mean symmetric |
| P196 | -5 | 5 | +0 | 10 | 55 | 18.26% | +0.00% | 2.9 | 25 | 0.58 | zero-mean symmetric |
| P054 | -6 | 6 | +0 | 12 | 111 | 10.82% | +0.00% | 3.5 | 25 | 1.2 | zero-mean symmetric |
| P064 | -7 | 8 | +0.5 | 15 | 157 | 9.57% | +0.32% | 4.3 | 25 | 1.53 | asymmetric (mid +0.5) |
| P053 | -10 | 10 | +0 | 20 | 536 | 3.73% | +0.00% | 7.2 | 15 | 4.64 | zero-mean symmetric |
| P055 | -10 | 10 | +0 | 20 | 119 | 16.76% | +0.00% | 5.8 | 25 | 1.07 | zero-mean symmetric |
| P056 | 0 | 20 | +10 | 20 | 780 | 2.56% | +1.28% | 5.8 | 5 | 7.45 | positive shift |
| P065 | -10 | 10 | +0 | 20 | 120 | 16.70% | +0.00% | 5.8 | 25 | 1.29 | zero-mean symmetric |
| P067 | 0 | 20 | +10 | 20 | 528 | 3.79% | +1.89% | 5.8 | 15 | 5.18 | positive shift |
| P076 | 0 | 20 | +10 | 20 | 2252 | 0.89% | +0.44% | 11.9 | 5 | 21.95 | positive shift |
| P079 | 0 | 20 | +10 | 20 | 6187 | 0.32% | +0.16% | 115.6 | 5 | 63.39 | positive shift |
| P101 | -10 | 10 | +0 | 20 | 1911 | 1.05% | +0.00% | 6.6 | 5 | 19.26 | zero-mean symmetric |
| P160 | 0 | 20 | +10 | 20 | 9629 | 0.21% | +0.10% | 58.1 | 5 | 95.78 | positive shift |
| P163 | -10 | 10 | +0 | 20 | 5415 | 0.37% | +0.00% | 86.8 | 5 | 55.76 | zero-mean symmetric |
| P180 | -12 | 13 | +0.5 | 25 | 248 | 10.07% | +0.20% | 7.2 | 25 | 2.48 | asymmetric (mid +0.5) |
| P042 | 0 | 50 | +25 | 50 | 515 | 9.70% | +4.85% | 14.4 | 10 | 5.3 | positive shift |
| P032 | 0 | 60 | +30 | 60 | 597 | 10.04% | +5.02% | 17.3 | 5 | 6.34 | positive shift |
| P134 | 0 | 71 | +35.5 | 71 | 738 | 9.62% | +4.81% | 20.5 | 10 | 7.5 | positive shift |
| P078 | 0 | 76 | +38 | 76 | 834 | 9.11% | +4.56% | 22.4 | 5 | 7.99 | positive shift |
| P116 | 0 | 82 | +41 | 82 | 918 | 8.93% | +4.47% | 23.7 | 5 | 8.56 | positive shift |
| P117 | 0 | 86 | +43 | 86 | 1022 | 8.41% | +4.21% | 24.8 | 5 | 9 | positive shift |
| P132 | -776 | 777 | +0.5 | 1553 | 15621 | 9.94% | +0.00% | 450.2 | 5 | 155.26 | giant range |

Findings:
- Bounds are mostly fixed integers (100% of the 29 non-P132 spans are in 10..86, median 20), NOT proportional to price.
  Pearson(span, price): all 30 = +0.736, excluding P132 = -0.117. Spearman: +0.342 / +0.269. Midpoint vs price: Pearson -0.137 / -0.071 (excl P132). The 0.73 is driven by P132 alone.
- So the relative impact is very uneven: P160 (9,629) span 20 = 0.21%; P079 span 0.32%; P173 span 0.17%; versus P078 (834) span 76 = 9.1%, P117 (1,022) span 86 = 8.4%, P054 (111) span 12 = 10.8%, P042 span 9.4%. P132 span 1,553 = 10% of price but zero-mean.
  (Correction to a circulated note: it lists P078 at 450 and P054 at 80, giving 17% / 15%; the history means are 834 and 111, so the true shares are about 9% / 11%.)
- **The midpoint is already in the exchange price.** Positive-shift products (P117 +43, P116 +41, P078 +38, P134 +35.5, P032 +30, P042 +25, ...) trade that much above the plain formula; the mean gap to formula + midpoint is ~0 (0.027 median). A fair value that omits the midpoint is off by up to 4.8% of price on those products.
- `rand` is unhedgeable variance, not a mispricing: 106 of 200 products carry settlement noise (30 direct + propagation). 75 of them have limit 5. Noise sd x limit (risk of carrying the full settlement limit to the end): median 79, max 2251, versus markups of ~0.1/unit.
- Largest propagated noise sd: P132 450, P182 234, P193 176, P191 176, P147 127, P176 117.

## 4. Gap to the formula (trading price minus expanded formula incl. `rand` midpoint)
- Median lag-1 autocorrelation 0.931 -> half-life 9.7 updates (~4.9 s, about one interval).
- One-way convergence: next-update change regressed on the gap: derived leg beta about -0.07, basket leg beta about -0.003 -> the DERIVED price does the converging; bases do not react to derived mispricings. (Horizon 10 updates: gap shrinks by ~50%; horizon 50: ~99%.)
- Gap noise accumulates with dependency depth:

| depth | n | median gap sd | median mean-abs-gap / entry cost | median #bases |
|---|---|---|---|---|
| 1 | 49 | 0.11 | 2.5x | 2 |
| 2 | 32 | 0.29 | 3.1x | 3 |
| 3 | 19 | 0.42 | 3.5x | 5 |
| 4 | 22 | 1.02 | 5.4x | 10 |
| 5 | 19 | 1.13 | 6.1x | 9 |
| 6 | 10 | 1.85 | 7.3x | 13 |
| 7 | 5 | 2.49 | 8.8x | 11 |
| 8 | 5 | 5.87 | 10.8x | 14 |
| 9 | 3 | 7.06 | 11.3x | 15 |
| 10 | 3 | 10.03 | 12.1x | 16 |
| 11 | 2 | 14.58 | 12.8x | 22 |
| 12 | 1 | 17.35 | 13.1x | 19 |

- Entry cost = fee(product) + sum |w_b| x fee(base b) (one way; add another round if you also unwind before settlement). Median mean|gap| / cost = 3.64x; min 1.27x (P083); all 170 above 1x; median share of time |gap| > cost = 83%.
- Largest gaps vs cost:

| product | mean abs gap | entry cost | ratio | % time gap > cost | limit | penalty | depth |
|---|---|---|---|---|---|---|---|
| P132 | 10.12 | 0.156 | 64.7x | 99% | 5 | 155.26 | 5 |
| P171 | 6.31 | 0.213 | 29.6x | 98% | 5 | 111.84 | 6 |
| P140 | 4.34 | 0.163 | 26.6x | 98% | 5 | 106.59 | 5 |
| P069 | 3.84 | 0.162 | 23.6x | 98% | 5 | 66.37 | 4 |
| P157 | 1.96 | 0.085 | 23.2x | 97% | 10 | 44.26 | 7 |
| P160 | 5.58 | 0.312 | 17.9x | 96% | 5 | 95.78 | 9 |
| P170 | 2.14 | 0.129 | 16.6x | 96% | 5 | 35.07 | 10 |
| P092 | 1.32 | 0.083 | 16.0x | 96% | 10 | 22.82 | 4 |

Caveats: (a) history only, no live competition or order-book/market impact (later rounds); (b) lots are whole units and many weights are 0.25 / 0.5 / 1.5 - with limit 5 a base leg often rounds to 0, so the replicating hedge is inexact on small positions; (c) these big-ratio products are also the ones with penalties of 100+/unit and limit 5, so size is capped hard; (d) the convergence edge assumes you hedge with the bases or hold to settlement.

## 5. Quoting implication
- Fair value for a derived product: `F = (1-w) * exchange_price + w * (expanded formula + sum of rand midpoints)`.
- w -> 1 if the position will be hedged on the bases or held to settlement (value is then the formula, up to `rand`). Closer to 0.5 if the plan is to offload on the same product's exchange price within an interval (only ~half the gap closes in 10 updates).
- Use expanded weights/constants on BASE prices only: intermediate derived prices carry their own gaps and add noise.
- Base products: fair = exchange price (independent martingales).
- Widen quotes with depth and with propagated `rand` sd, not with a fixed % of price.

## 6. Specs: fee, penalty, limit vs price
- **Breach penalty = 1.00% of the starting price per unit** (all 200 within 0.988-1.007%), charged at every interval boundary for units beyond the during-session limit and at settlement beyond the settlement limit. Per unit per checkpoint this is ~6.6 one-update moves (median) - a breach is never worth it.
- **Fee is a step function**, not proportional: 0.01 (limit 50) up to 0.05 (limit 5). In bps of price it FALLS with price (0.95 bp bases, 0.29 bp in the limit-5 tier). Median fee = 3.5% of a one-update move: hedging cost is dominated by the move between match and hedge, not by the fee.
- **Limit is roughly inverse to price/complexity** (Spearman -0.89 with price) but tiers overlap; all 30 bases are limit 50.

| settlement limit | n | price range | median price | fee(s) | median penalty | median vol / update |
|---|---|---|---|---|---|---|
| 50 | 30 | 44–212 | 105 | 0.01 | 1.06 | 0.33 |
| 25 | 41 | 22–674 | 184 | 0.01/0.02 | 1.86 | 0.35 |
| 20 | 4 | 217–647 | 336 | 0.02 | 3.35 | 0.52 |
| 15 | 15 | 180–637 | 401 | 0.03 | 3.73 | 0.86 |
| 10 | 24 | 270–4452 | 553 | 0.03/0.04/0.05 | 5.96 | 0.75 |
| 5 | 86 | 450–19211 | 1671 | 0.05 | 17.13 | 1.68 |

- During-session limit = 2 x settlement limit; 2,087 of 15,000 history RFQs (14%) have quantity above the settlement limit, none above the during-session limit.
- Spearman with price: penalty +1.00, fee +0.90, limit -0.89.

## 7. Exchange and matching mechanics (read from `rfq/engine.py`)
- **Order of events at each interval boundary:** (1) penalty check on during-session limits, (2) match every RFQ at the CURRENT price, (3) prices make ONE more move, (4) new RFQs and market go out, then fills, results, portfolio, then `hedge()` once. Every customer fill therefore carries one price step of risk (sd = per-update vol) before you can react.
- **Winner:** best price (lowest ask for a customer BUY, highest bid for a SELL) among eligible quotes; ties broken at random; all-or-nothing at your quoted price.
- **Eligibility:** quote must be within the customer's hidden `limit_offset` of the match-time price (`reference +/- offset`), plus an optional `reservation_price`. The skip-if-breach switch `customer_fills_respect_limits` is False by default, so winning a quote that takes you past the limit is allowed and then penalised.
- **Demo vs live limits (important):** the R4 demo draws `limit_offset ~ U(0.05, 0.25)` in ABSOLUTE price units for every product (the generic demo default is U(0.03, 0.30)). Prices range 26-19,887 and vol 0.09-20.8 per update, so on expensive products almost any quote farther than 0.25 from mid never fills in the demo. Demo fill rates on expensive products say nothing about live. The PS example ("0.158*X above the exchange price") suggests the live limit may be proportional to something; the live distribution is not published.
- **Penalties:** `excess x breach_penalty_per_unit`, on the during-session limit at every boundary (before matching) and on the settlement limit at the end.
- **Exchange trades:** execute immediately at the latest price (no spread), fee = qty x fee_per_unit (+ notional x fee_rate; R4 specs set only fee_per_unit); rejected if they would take you further beyond the during-session limit (trades that reduce a breach are always allowed); price view may be up to 2 updates stale.
- **Settlement:** formula prices from the base last prices; the `rand` is drawn once per session and hidden until the end.

## 8. Benchmarks from the published R1/R2 live sessions (100 sessions each, 23 teams, real competitors)
Same exchange, earlier products (R1: A, B=2A; R2: A-E). Computed from each session's `trades.csv`, `rfq.csv`, `settlement_value.csv`.
- **Competition level:** 22-23 dealers quoted EVERY RFQ and 100% of RFQs filled. The hidden customer limit never blocked the best quote: the best winning markup over mid was at most +0.018. What decides a fill is being the best price among ~22 dealers, not the customer's limit.
- **Winning markup vs mid at match (dealer side, price units; negative = winner quoted through mid):**
  R2 median -0.066 (p10 -0.117, p90 -0.025); R1 median -0.097. Against the settlement-formula fair value it is the same (R2 medians -0.049 to -0.081 by product). In units of one-update vol this is about 0.11-0.27x (median ~0.17x).
- **Bigger orders win with a smaller giveaway:** R2 winning markup median by size: qty 2 = -0.101, qty 4 = -0.061, qty 10 = -0.032 (competitors price size wider).
- **Where the money was made (marking every trade to the settlement price, summed over 100 sessions):**

| | R1 (23 teams) | R2 (23 teams) |
|---|---|---|
| Customer trades | -1.8k | -25.4k |
| Exchange trades (before fees) | +28.8k | +209.9k |
| Exchange fees | -11.0k | -84.8k |
| Total PnL | +16.0k | +99.7k |

  All the profit came from EXCHANGE trading (harvesting the gap to the settlement formula and holding to settlement), not from customer flow.
- **Top PnL teams** (R2: 5709, 9309, 1960, 4389, 6739): customer gain about 0 (-206 to +1,263), exchange gain 8.6-10.4k each, 230-265k units traded on the exchange, fees 3.4-3.9k. Several did very little customer trading (5709: 68 units).
- **Volume leaders lost money:** R2 team 6621 traded 83.8k customer units, customer gain -5.8k, PnL -1,447 (so no volume or order points); team 7114: 50k units, customer gain -12.8k.
- **Same price model across rounds:** the gap between a derived price and its formula is AR(1) in every round: R1 B-2A rho 0.936 (half-life 10 updates); R2 C-2A 0.946, D-2B 0.947, E-(C+D) 0.943 (12-13 updates); R3 C-(A+B) 0.931 (10 updates); R4 median 0.931. Per-edge gap sd is ~0.10-0.11 in all rounds (R4 depth 1: 0.111). R4 is this same model scaled to 200 products with `rand` added.
- **Scoring implication:** PnL rank earns P; customer volume and customer order rank each earn P/2 but only for teams with positive average PnL. So customer flow is worth buying only at about breakeven edge, with PnL coming from exchange convergence trades; negative-PnL volume gets nothing.
- **Caveats:** R1/R2 competitors are what they were then; R4 has 50 RFQs/interval, 200 products, fees up to 0.05 and limits down to 5, and the gap edge per unit is capped by those limits. Treat the benchmarks as priors, not targets.

## 9. Customers (r4_rfqs.csv: 15,000 RFQs, 300 intervals)
**Structure**
- Exactly 50 RFQs per interval, from all 12 customers (about 4 each), spread over a median of 45 distinct products per interval. A given product gets an RFQ about every 4-5 intervals (52-111 RFQs per product over 300 intervals), so most RFQs are isolated: you win one, you hold it, nothing offsets it soon.
- Every customer trades every one of the 200 products. Sides are balanced (48-53% BUY), quantities are uniform over {2, 4, 10} (31-36% are 10) for every customer.
- Smart, dumb and normal customers are indistinguishable on product mix (14-15% base products, 42-43% limit-5 products), side and size. The only handle is the `customer_id` itself (types listed in `r4_participant.py`).
- 43% of RFQs are on limit-5 products and 14% have quantity above the settlement limit: winning a qty-10 RFQ on a limit-5 product puts you at the during-session limit (10) and 5 over the settlement limit.

**Signal test** (mean forward move of the product price after the RFQ, signed in the customer's favour, in units of that product's one-update vol; h = updates from the interval start; t-stat in brackets, RFQs treated as independent so t-stats are optimistic because RFQs overlap in time):

| group | n | h1 | h5 | h10 | h20 | h50 | h100 |
|---|---|---|---|---|---|---|---|
| smart | 3,803 | +0.009 (0.6) | 0.000 (0.0) | +0.077 (1.5) | +0.114 (1.5) | +0.222 (1.9) | +0.251 (1.5) |
| dumb | 3,791 | -0.007 (-0.5) | -0.023 (-0.6) | -0.044 (-0.9) | -0.067 (-0.9) | -0.275 (-2.4) | -0.362 (-2.1) |
| normal | 7,406 | -0.014 (-1.2) | +0.008 (0.3) | +0.032 (0.8) | +0.058 (1.1) | +0.046 (0.6) | -0.106 (-0.9) |

Per customer (h10 / h50 / h100): CJ4N dumb -0.187 (t -2.1) / -0.591 (-3.0) / -0.881 (-2.9); DQ2W dumb -0.044 / -0.205 / -0.242 (all |t| < 1.1); RT3B dumb +0.089 / -0.040 / +0.019 (no effect, even wrong sign at h10-20); AU3P smart +0.164 (1.8) / +0.300 (1.4) / +0.331 (1.0); ZE1K smart +0.043 / +0.308 (1.5) / +0.398 (1.4); WX2F smart +0.026 / +0.058 / +0.021 (no effect); the six normal customers scatter around 0 with |t| < 2 at h50 (e.g. GY8M +0.373, HV6S -0.325).
Dumb effect is stronger on derived products (h50 -0.337, t -2.7) than on bases (+0.070, n = 578 only).

**Reading**
- The direction matches the labels (smart up, dumb down, normal flat) but only at LONG horizons (tens of updates = several intervals) and with small size: 0.2-0.35 of a one-update vol over 50-100 updates, against a per-update vol path of sd about 1.0 x sqrt(h). At h <= 5 (the time you would take to hedge) every group is within +/-0.05 vol and not significant.
- So if you hedge within the interval, customer type carries almost no adverse selection. It matters only if you CARRY the position for 10+ updates, e.g. the gap/settlement strategy: after selling to a smart BUY you are short into a drift of about +0.08 vol at h10 and +0.22 at h50.
- Per-customer, the strongest and most credible case is CJ4N (dumb): t about -3 at h50, -0.9 vol at h100. AU3P and ZE1K are weakly supportive; WX2F and RT3B show nothing in this history; DQ2W is too noisy. Do not trust the labels customer by customer on one path.
- Rule of thumb (tentative, one 300-interval path, no out-of-sample test): adjust your edge for a customer only by a fraction of a one-update vol when you plan to hold, and not at all when you hedge at once. For reference the R1/R2 winners gave away about 0.17 vol per fill and fee is about 0.035 vol, so a 0.1-0.2 vol type adjustment is comparable to the whole competitive margin.

## 10. Hedging and edge economics (stage 4)
Session length: the simulation below uses 20-interval windows (the R2 prior: R2 sessions ran 20 intervals x 50 RFQs, R1 12 x 3). The LIVE R4 session is 100 intervals, so read every number in this section as "per 20-interval window, hold to window end, no recycling", NOT as a session total. It needs a redo at 100 intervals (see the box at the end of this section).
**Hedging a derived fill with its base legs**
- Expanded weights per derived unit: max |base weight| median 2.0, p90 6.0, max 33.8. No single unit needs more than 50 base units on one leg, but 7.6% of derived products have a base-hedge cap below their settlement limit (largest weights).
- Whole-lot rounding is almost harmless for RFQ sizes 2/4/10 because weights are multiples of 0.25 (residual risk share about 0 at qty 4 and 10, 0.07-0.14 at qty 2 in tiers 5-20). All legs round to zero only for 5% of tier-25 products at qty 2 and for none at qty 4 or 10.
- Cost: leg fees are about equal to the product's own fee (ratio 0.8-1.2) except the limit-5 tier (about 2.1x, 9 legs median). Hedge fee per unit is 0.034-0.065 of a one-update vol.
- Aggregate base exposure is the real constraint: if every gap-edge fill below is hedged on the bases, net exposure per base reaches a median of 201 units and a max of 735 per 20-interval window, against a base limit of 50. So full base hedging of all positions is NOT feasible; positions must be capped or hedged only partly.

**Gap-edge simulation (illustrative upper bound).** Assumptions: win every RFQ you choose to quote at (mid -/+ g x vol); quote a derived RFQ only if its expected profit vs the expanded formula fair value is positive; positions kept within the SETTLEMENT limit; hold to the window end, no exchange trades; the 300-interval history only (one path); competitors not modelled.

| giveaway g (vol) | fills / 20 intervals | units | edge PnL vs fair | realised mean (sd) |
|---|---|---|---|---|
| 0.00 | 315 | 1,357 | 1,002 | 1,308 (1,544) |
| 0.10 | 249 | 1,054 | 862 | 1,123 (1,542) |
| 0.17 (R1/R2 competitive level) | 211 | 867 | 777 | 1,002 (1,448) |
| 0.30 | 151 | 600 | 655 | 1,012 (1,189) |

- Windows starting at the session start (gap = 0 at row 0, so the edge builds up) earn less: edge 663 at g = 0.17, realised -597 on that one path.
- 650 of the 777 edge PnL comes from the limit-5 tier (high prices, big absolute gaps); the 25/20/15/10 tiers add 24/6/17/80. Raising the entry threshold from 0 to 0.4 vol leaves edge about 717-780 while fills drop from 211 to 80, so selectivity is nearly free.
- Risk: the realised sd per session (about 1,450) is larger than the edge. Even with a perfect base hedge, unhedgeable `rand` noise leaves an sd of about 1,700 (independence approximation), and the hedge costs about 73 in fees (9% of edge). The edge per unit of noise is what should rank products for capacity, not the edge alone.
- Caveats: upper bound (wins every quoted RFQ); one path; the live gap starts at 0 (history row 0), so the first intervals carry less edge (diluted over 100 intervals); no market impact or order book (later rounds).
- **Why this section does not transfer to 100 intervals (needs redo):** (a) limit-5 products (86 products, 650 of the 777 edge) sit at their limits for most of a 100-interval session, so edge per cycle is capped by the limit, not by RFQ count; (b) the gap half-life is about one interval, so the right strategy is recycling (enter on the gap, exit as it closes, repeat), paid for with fees of 0.01-0.05 per unit each way, which this hold-to-end simulation cannot model; (c) penalties are charged at EVERY interval boundary (100 per session), so inventory control is a first-order cost; (d) aggregate base-leg exposure (median 201, max 735 per 20 intervals vs a base limit of 50) gets worse, so hedge only part and net opposite customer flow; (e) scoring is average PnL over 100 sessions, so per-session noise (sd about 1,450) averages to about 145 on the mean (independence approximation): it matters for the positive-PnL gate, much less for the ranking.

## 11. Customer informedness: method and results (stage 5)
**What the literature suggests (and how it maps here)**
- Hasbrouck (1991, J. Finance 46(1)): model trades and price changes jointly and measure a trade's information content as the CUMULATIVE impulse response of price to the trade innovation (the long-run impact), not the instant reaction; full impact can arrive after a long lag. -> use cumulative forward moves over several intervals, not the first update.
- Time-varying price-impact work extending Hasbrouck (arXiv 2212.12687): sign-only flow regressors, with lags aggregated into groups (lag 1, average of lags 2-10, average of lags 11-100) to estimate long memory with few parameters; trade size adds little beyond sign. -> sign-only signed-RFQ flow with lag groups.
- Dealer client-toxicity work in RFQ markets (arXiv 2605.30643): toxicity is the expected post-fill markout by client bucket, and only the RESIDUAL markout (after removing systematic factor/carry components) should define it. -> remove the predictable gap reversion in derived products before measuring (expected drift (rho^b - rho^a) x gap, rho = 0.931).
- Statistics: per-customer estimates are noisy; a hierarchical (partial pooling) view with type means shrinks them; overlap between windows needs cluster-robust or block-bootstrap errors; testing 12 customers x several horizons needs a permutation null.

**Design used**
1. Residual markout z per RFQ, signed in the customer's direction, normalised by the product's sd over the same window; windows [0,10], [10,20], [20,50], [50,100] and cumulative [0,50], [0,100] updates from RFQ creation.
2. Reverse-causality checks: signed move BEFORE the RFQ and signed gap at the RFQ.
3. Pooled by type and per customer; interval-block bootstrap (10-interval blocks) for errors.
4. Joint distributed-lag regression of each product's next-interval residual move on all customers' (or types') signed RFQ counts at lags 0-9 intervals (clustered by interval). This is the proper fix for overlap: 71% of RFQs have another RFQ on the same product in the previous 5 intervals.
5. Model comparison on per-customer estimates (log marginal likelihood, BIC): no effect; type means from the labels; type means plus customer spread; label-free; free per customer.
6. Permutation test: shuffle customer IDs within each interval (5,000 draws) for the smart-minus-dumb contrast, a heterogeneity statistic and the max |t|.
7. Split-half stability (intervals 1-150 vs 151-300); size dependence; where the effect lands for derived RFQs (formula/base part vs gap part).

**Results**
- No reverse causality: signed pre-RFQ move is about 0 for all types (-0.007 / -0.015 / -0.005, se about 0.015); signed gap at RFQ is about 0 (customers do not trade on the mispricing).
- Pooled by type, cumulative z (sd units): cum[0,50] smart +0.033 (t 2.1), dumb -0.041 (t -2.4), normal +0.009 (t 0.9); cum[0,100] smart +0.030 (2.3), dumb -0.042 (-2.2), normal -0.008 (-0.7). Increments are spread across windows, no single-lag jump; no reversal by 100 updates.
- Joint distributed-lag (effect per signed RFQ, in units of one-interval sd, cumulative over lags): smart +0.076 (t 2.0) by lag 4, +0.099 (1.9) by lag 9; dumb -0.084 (-2.2) by lag 4, -0.115 (-2.2) by lag 9; normal +0.019 (0.7) by lag 4, fading to -0.020 (-0.5). The effect builds over 3-5 intervals and then plateaus, as an information effect should (Hasbrouck-style cumulative response). HAR-style groups: smart lag0 +21e-3 (t 1.3), lags 1-4 +13.7e-3 per lag (1.6); dumb lag0 -14.8e-3 (-0.9), lags 1-4 -17.3e-3 per lag (-2.0).
- Per-customer joint fit (per-lag effect over lags 0-4, x1e-3, t): CJ4N dumb -37.0 (-3.0); DQ2W dumb -13.6 (-1.0); RT3B dumb -0.3 (0.0); AU3P smart +20.2 (1.5); ZE1K smart +18.9 (1.5); WX2F smart +6.9 (0.6); normals scatter -20.7 to +24.2 (GY8M +24.2, t 1.9; HV6S -20.7, t -1.6). Multiply the per-lag value by 5 for the 5-interval total.
- Joint tests: all 12 customers equal to 0: chi2(12) = 22.7, p = 0.030; within-type equality not rejected (smart p 0.71, dumb p 0.11, normal p 0.15); smart-minus-dumb contrast t = +3.0. Permutation (labels shuffled within interval): smart-minus-dumb p = 0.0014 at cum[0,50], 0.0030 at cum[0,100]; max-|t| p = 0.019 (driven by CJ4N).
- Model comparison (cum[0,50], BIC, lower is better): type means from the labels -43.7 < no effect -42.2 < label-free spread -41.7 < free per customer -33.3. Likelihood-ratio test of type means vs none: chi2(3) about 8.9, p about 0.03. Extra customer-level spread beyond the type mean estimated at 0.000: partial pooling collapses to the type means.
- Split halves: type means replicate (first half smart +0.031, dumb -0.032, normal +0.002; second half +0.036, -0.051, +0.016); customer-level estimates only correlate +0.44 across halves, and GY8M (normal) goes from +0.106 to -0.008: single-customer "informed" readings are mostly noise.
- Size: no clean dose-response (qty 2 / 4 / 10: smart +0.043 / -0.010 / +0.066, dumb -0.031 / -0.009 / -0.082). Treat information as sign-only, as the literature does.
- Where the move lands for derived RFQs: in the formula (base-implied) part: smart +0.036 (t 2.1), dumb -0.052 (t -2.6); gap residual: smart -0.030 (t -1.5), dumb -0.010. So it is a persistent move in the underlying value, not a transient gap. For base-product RFQs the estimates are small and noisy (smart +0.038, dumb +0.010, n about 550 each).

**Best estimate (what to use)**
- Type-level, partially pooled estimates are the best supported: smart is INFORMED (price moves their way), dumb is NEGATIVELY informed (price moves against them), normal is about 0. Individual customers are not separately resolvable except CJ4N (clearly dumb, strongest and stable in both halves; its own estimate is about 2x the dumb type mean, but shrinkage to the type mean is statistically justified). RT3B and WX2F show no effect on their own; their labels cannot be confirmed or rejected with this sample.
- Size in vol units (per unit, over 5 intervals; the plateau for longer carries is +0.31 to +0.38 vol, see section 13): smart about +0.24 vol (0.076 x sqrt(10)), dumb about -0.27 vol, of which about 0.07 / -0.05 vol happens in the same interval (visible while you quote) and about +0.17 / -0.22 vol over the 4 intervals AFTER the earliest hedge (`TYPE_DRIFT_VOL` in `r4_tables.py`).
- Use: the drift hurts you only on positions you CARRY unhedged for several intervals (selling to a smart BUY, buying from a smart SELL); a dumb customer's flow earns about 0.2 vol per unit if carried. If you hedge on the bases at once the exposure is neutralised, except for the part that already moved before the match. For comparison: R1/R2 winners gave away about 0.17 vol per fill and fee is about 0.035 vol, so the type adjustment is the same size as the whole competitive margin on carried positions.
- Caveats: one 300-interval path; the labels come from the organisers, so the test is "do the labels hold", not discovery; p-values of 0.003-0.03 across several tests are real evidence at the type level but the per-customer picture is weak; the live customer roster may differ in R4 sessions (the docstring says the roster is fixed across history and sessions).

## 12. Does informedness depend on the asset? (stage 6)
Label-aligned markout = smart customers' signed z and dumb customers' sign-flipped z, cumulative [0,50] updates (positive = as the label predicts); pooled mean +0.037 (n = 7,493 RFQs). Group differences are tested by permuting the group label across PRODUCTS (keeps each product's own correlation intact); errors from the 10-interval block bootstrap.

| split (derived products unless stated) | groups: mean aligned z (t) | heterogeneity p |
|---|---|---|
| Base vs derived | base +0.013 (0.4, n 1,123); derived +0.041 (3.1, n 6,370) | 0.385 |
| Settlement-limit tier | limit 5 +0.064 (3.5); 10-15 +0.030 (0.9); 20-25 +0.010 (0.4) | 0.168 |
| Price tercile (cuts 433 / 1,311) | low +0.014 (0.7); mid +0.010 (0.5); **high +0.100 (4.3)** | **0.004** |
| Chain depth | 1-2 +0.017; 3-4 +0.040; 5-7 +0.102 (3.4); 8+ +0.046 | 0.091 |
| Rand noise in chain | none +0.021; some +0.054 (3.5) | 0.188 |
| Number of base products | 1-2 +0.018; 3-6 +0.025; 7-12 +0.059; 13+ +0.096 (3.0) | 0.201 |

**Findings**
- **No product-specific effect.** Product-by-product heterogeneity of the aligned effect: Q = 189 over 200 products, label-shuffled null mean 206 (95th pct 240), p = 0.79. Individual assets are not different from each other beyond noise.
- **Base vs derived is not different** (p = 0.39). The base-product estimate is just noisy (n about 1,100): smart +0.038 (t 0.9) and dumb +0.010 (0.2) on bases, smart +0.033 (1.9) and dumb -0.050 (-2.6) on derived.
- **One real-looking pattern: expensive / complex derived products carry the effect.** Top price third: +0.100 vs about +0.01 for the rest (p = 0.004; about 0.02 after Bonferroni over the 6 splits). It shows up for smart (+0.095 vs +0.002) AND dumb (+0.104 vs +0.023), and in both history halves (first half +0.137 vs -0.017; second half +0.061 vs +0.041, so it shrinks in the second half). 70% of the 57 high-price products have a positive aligned mean; the top 5 contribute 34% of the group's effect (P108, P140, P074, P050, P185, each about +0.35 on about 40 RFQs).
- **Cannot say which attribute drives it.** Price, chain depth, number of bases and (inverse) limit tier are strongly collinear (log price vs depth 0.83, vs #bases 0.82, vs log limit -0.79). Univariately price is the strongest (p = 0.018; depth 0.067, #bases 0.066, limit 0.054); in a joint regression none is significant (price p = 0.24). Treat it as "expensive / complex / limit-5 cluster".
- **Size where it lives:** in one-update-vol units over 50 updates the aligned move is +0.64 vol for the high-price third vs +0.09 vol for the rest of derived (about +0.28 vol averaged over all derived, consistent with section 11). These are the high-vol products, so the money impact is concentrated there.
- **Where the shock lands (derived RFQs):** the effect is spread over the constituent bases, not one dominant base: weighted formula move t = 3.4, equal share per base t = 3.1, dominant base only t = 1.8. Per base (30 tests): |t| > 2 for 4 (about 1.5 expected by chance), 19 of 30 positive, mean t +0.69; the largest are P026 (t 3.1), P021 (2.9), P014 (2.3), consistent with multiplicity. No base is singled out.

**What to do with it**
- Treat informedness as a CUSTOMER property (type-level), not an asset property: no evidence that specific assets are more or less informed.
- Scale the post-fill drift adjustment up for expensive, deep, many-base derived products (limit-5 tier); keep it small for cheap shallow ones. Concretely, section 11's `TYPE_DRIFT_VOL` (+0.17 / -0.22 vol after the first hedge) is an average; on the high-price third it is likely several times larger, on the rest close to zero. Evidence is moderate (p about 0.02 corrected, weaker in the second half), so apply it as a tilt, not a hard rule.
- This overlaps with where the gap edge is largest (650 of 777 simulated edge came from the limit-5 tier): the products with the most gap profit are also where smart flow is most expensive to carry. Hedge those fills or decline smart-customer RFQs on them; dumb-customer RFQs there are the most attractive.
- Caveats: one history path; six grouping tests plus per-base scans (multiplicity); the attributes cannot be separated; the first-half/second-half gap suggests the size may be unstable.

## 13. How customer type relates to the other results (stage 7)
| Other result | Relation to smart / dumb / normal |
|---|---|
| Gap to the settlement formula (section 4) | None. Signed gap at the RFQ is about 0 for every type (smart -0.006, dumb +0.000, normal +0.019; se 0.015-0.021): customers do not trade on the mispricing. The information they carry lands in the base-implied value, not the gap residual (smart -0.030 t -1.5, dumb -0.010). So gap-capture edge and customer informedness are separate sources of profit/loss. |
| Settlement price | The informed move is permanent: aligned markout stays +0.03 to +0.04 sd out to 500 updates and the move in vol units rises to a plateau (see below), with no reversal. It therefore feeds the base prices that the settlement formulas use. |
| `rand` terms (section 3) | Not testable (the draw is hidden until settlement and not in the data); no reason to expect a relation. |
| Asset characteristics (section 12) | Effect concentrated in expensive / deep / many-base / limit-5 derived products; no product-specific or base-vs-derived difference. |
| Product mix, side, size | None: base share 14-15%, limit-5 share 42-43%, BUY share 48-53%, same {2,4,10} mix for all types. Types are about 25% smart / 25% dumb / 49% normal of RFQ volume. |
| Fees, limits, penalties | Only indirectly, through the assets above. |
| R1/R2 benchmarks (section 8) | Customers are anonymous in those logs (customer-1 ...), so no types to link. Customer trades were net negative for all teams (R2: -25k); consistent with, but not proof of, informed flow. |

**Horizon to the end (label-aligned, residualised for gap reversion; smart +z, dumb -z):**

| horizon | aligned z (t) | move in one-update vol units |
|---|---|---|
| 1 interval (10 updates) | +0.020 (1.9) | +0.06 |
| 2 intervals | +0.021 (1.8) | +0.09 |
| 5 intervals | +0.037 (3.1) | +0.25 |
| 10 intervals | +0.036 (3.2) | +0.31 |
| 19 intervals (a 20-interval session) | +0.037 (2.9) | +0.38 |
| 30 / 50 intervals | +0.029 (2.4) / +0.031 (2.1) | +0.32 / +0.35 |
| 100 / 200 intervals | +0.019 (0.9) / +0.028 (0.4) | +0.28 / +0.24 (noisy, few RFQs) |

- Implication for a session of any length (100 intervals live): an RFQ with r intervals left only realises the cumulative move for horizon r: about +0.06 vol at 1, +0.09 at 2, +0.25 at 5, +0.31 at 10, +0.38 at 19, then a plateau of about +0.3 (+0.32 at 30, +0.35 at 50; the 100/200-interval values +0.28/+0.24 are noisy). So for the first roughly 80-90 intervals of a 100-interval session a carried position pays the full plateau cost; only fills in the last 1-2 intervals (and the final hedge window) are nearly free of it. A longer session does not make the move bigger; it just means almost every carried position pays the plateau.
- By position in the history: intervals 1-20 +0.097 (t 2.3, n 518), 21-60 +0.039, 61-100 -0.006, 101-150 +0.029, 151-200 +0.035, 201-250 +0.057, 251-290 +0.021. The early bump is a single bin among seven (weak evidence); do not rely on it.

## 14. Stage 8: review of method, session length, and customer levels (with a per-customer heterogeneity test)
Checked against the problem statement PDF and the kit (`r4_participant.py`, `r4_exchange.py`, `rfq/models.py`). The session-length review is a read of the files; the per-customer test below was run on r4_data.csv / r4_rfqs.csv. Kit untouched.

**Method:** the customer-informedness method (sections 9, 11-13) is sound and independent of session length. Section 10 and the 20-interval wording were the part tied to a wrong session length; both are now corrected in place above.

**Does each customer need its own informedness level, or is every customer in a category at the same level? Answer: same level within a category.**
- The kit defines only three types (`CUSTOMER_TYPES`): smart (price moves in the customer's favour after the RFQ), dumb (against), normal (no effect). No per-customer strength is published, and the move happens whether or not anyone fills the RFQ. So the category is the only thing the organisers tell us.
- Smart: AU3P, WX2F, ZE1K. Dumb: CJ4N, DQ2W, RT3B. Normal: GY8M, HV6S, KM7Q, NB5T, PL9D, SF7C.
- **Test run (stage 8, same data as sections 9-13):** signed markout z per RFQ (customer's direction, divided by the product's per-update sd x sqrt(h)), h = 20 / 50 / 100 updates from RFQ creation. Per-customer means with 10-interval block-bootstrap errors (about 0.02-0.033 each, n about 1,200 RFQs per customer). Null "all customers of a type are the same" tested by permuting customer labels within (interval, type), 2,000 permutations, statistic Q = sum n_c (mean_c - type mean)^2 per type (the standard random-effects heterogeneity idea: Cochran Q / between-customer variance tau^2). Because Q-type tests are known to be low-power, a power check was added (inject true customer spread tau, re-test).
- **Results (h = 50 updates):** type means smart +0.031, dumb -0.039, normal +0.007. Customers: smart AU3P +0.042, ZE1K +0.044, WX2F +0.008; dumb CJ4N -0.084, DQ2W -0.029, RT3B -0.006; normal all within +-0.05 of 0 (GY8M +0.053, HV6S -0.046, the rest about 0).
- **Within-type heterogeneity (permutation p, h50 / h100 / avg of 20,50,100):** smart 0.64 / 0.66 / 0.67 (estimated spread tau = 0); dumb 0.11 / 0.08 / 0.015 (tau about 0.024-0.035); normal 0.27 / 0.90 / 0.63 (tau 0-0.014). All 12 customers together: p 0.28 / 0.60 / 0.24. The one small p (dumb, avg horizon, 0.015) is the best of 9 tests (Bonferroni about 0.14) and is driven by CJ4N (-0.084, t -2.8 to -3.3 vs zero) against RT3B (about 0).
- **Stability:** split-half correlation of customers' deviations from their type mean (intervals 1-150 vs 151-300) = +0.12 (null sd 0.33, p 0.36): who looks stronger in one half is not who looks stronger in the other.
- **Power (h50, 12 customers):** if true customers within a type differed by tau = 0.04 (about the size of the type effect itself) the test would reject 80% of the time; tau = 0.06: 92%; tau = 0.10: 100%; tau = 0.02: only 22%. So large differences between customers of the same type are ruled out; differences of 0.02 or less cannot be excluded.
- **Verdict:** treat all customers of a type at the same level. Smart: clearly the same. Normal: the same (zero). Dumb: the only place with a hint (CJ4N stronger, RT3B weaker), not significant after multiple testing and not stable across halves. Even if real, partial pooling with the estimated spread (overall tau about 0.013 vs per-customer error about 0.03, shrinkage weight about 0.15; for dumb alone about 0.4) moves CJ4N from -0.039 to about -0.045 to -0.055 and RT3B to about -0.03: a change of at most 0.01-0.02 sd, far smaller than the type effect and the pricing noise. Rule for the bot: one level per type; optional small tilt (at most 25% of the customer's own deviation) for CJ4N and RT3B only; none for smart or normal.
- **Is dumb less wrong than smart is right? No (stage 8b test).** Move in the customer's favour in one-update-vol units, h = 50 / 100 / 200 updates: smart +0.22 / +0.25 / +0.31, dumb -0.28 / -0.36 / -0.51 (block-bootstrap SE about 0.12-0.26). Asymmetry smart + dumb = -0.05 / -0.11 / -0.20 with SE 0.17 / 0.22 / 0.30 (t about -0.3 to -0.7): consistent with equal magnitude; if anything the dumb point estimate is larger. Use a SYMMETRIC edge magnitude for smart and dumb (about 0.25-0.3 vol at 50-100 updates), signed opposite. Smart is where we are adversely selected (widen), dumb is where we earn (tighten).
- **Is a 100-update horizon enough? For sizing yes, for proving permanence over a 1,000-update session no.** Increments of the customer-favourable move: [0,50] smart +0.22 +-0.12, dumb -0.28 +-0.13 (the bulk); [50,100] +0.05 / -0.10; [100,200] +0.09 / -0.15; [200,500] -0.01 / +0.09 (SE 0.16-0.25); [500,1000] smart +0.49 +-0.45, dumb +0.60 +-0.22 (wrong sign for dumb). The effect is built within about 50-100 updates and no later increment is statistically distinguishable from zero out to 500 updates; there is no sign of reversal. Beyond about 500 updates the history cannot say anything: the noise of a move grows with sqrt(h) (about 30 vol at 1,000 updates) while the effect is about 0.3 vol, and only RFQs from the first 200 history intervals have a 1,000-update future. Placebo warning: the NORMAL group shows +0.29 +-0.09 in [100,200] (t about 3), so the bootstrap errors are too small at long horizons; treat |t| below about 3 there as noise (the +1.1 smart+dumb at h = 1000, t 3.2, has the wrong sign for dumb and is not credible). Rule: price the carry cost at the plateau (about 0.3 vol, do not assume further growth, do not count on reversal); the mechanism (a shock completing within a few intervals, section 13) is the argument for the plateau, the history only supports it to about 500 updates.
- Implementation: `CUSTOMER_EDGE` is absolute price units per customer, but vol per update is 0.09 to 20.8 across the 200 products, so one number per customer is far too wide on cheap products and too tight on expensive ones. Compute the edge in code as (type sign) x (vol-unit size) x (the product's own vol), with the larger size on the expensive / deep / limit-5 derived cluster (section 12).
- Because the move happens whether or not the RFQ is filled, every smart or dumb RFQ is also a signal on the base prices for the exchange side, not only a quoting adjustment.

## 15. Stage 9: hit rate and finer horizons of smart / dumb flow

Data: `r4_data.csv` / `r4_rfqs.csv` (7,594 smart + dumb RFQs). "Hit" = price moves in the customer's favour over h updates from RFQ creation (smart as is, dumb sign-flipped). Block-bootstrap (10-interval blocks) errors. Scripts: `hit.py`, `hit2.py`.

**Result: the hit rate is about 51%, not 56%.**

| h (updates) | price move: mean (vol), t, hit % | base-implied move: mean (vol), t, hit % |
|---|---|---|
| 5 | +0.01, 0.5, 49.7 | +0.01, 0.2, 49.5 |
| 10 | +0.06, 1.9, 50.6 | +0.06, 2.0, 50.2 |
| 20 | +0.09, 1.7, 50.2 | +0.10, 2.1, 50.5 |
| 30 | +0.17, 2.4, 50.8 | +0.19, 3.1, 50.7 |
| 40 | +0.21, 2.4, 51.2 | +0.26, 3.2, 51.6 |
| **50** | +0.25, 2.7, 51.2 | **+0.32, 3.9, 51.6** |
| 100 | +0.31, 2.7, 51.1 | +0.35, 3.2, 51.3 |
| 200 | +0.41, 2.0, 51.1 | +0.49, 2.2, 50.8 |
| 300 | +0.32, 1.2, 50.7 | +0.38, 1.2, 50.6 |

By type at h = 50 / 100: smart 51.2% / 50.8%, dumb 48.9% / 48.5% (i.e. 51.1% / 51.5% "wrong"), normal 50.5% / 49.5%. Per customer everything sits at 46.5-52.3% (CJ4N h100 46.5%, ZE1K h50-100 52%); no single customer is resolvable.

**Reading**
- Hit rate follows from the drift: hit ~ Phi(drift / sqrt(h)) in one-update-vol units. Drift 0.3 vol at h = 50 gives 51.7%, matching the measurement. 56% would need a drift of about 1 vol, 3-4x the plateau, which R4 does not show.
- Nothing at h <= 5 (hit 49.5-50.5%); the edge builds to h about 40-50 updates (4-5 intervals) and plateaus, no reversal; beyond about 300 it is noise.
- The base-implied (formula) move is cleaner than the raw price (t 3.9 vs 2.7 at h = 50): the information lands in the underlying value, consistent with section 11.
- Expensive limit-5 derived products (top price third) are higher: h50 hit 53.5% (+0.63 vol), h100 53.3% (+0.87 vol); other thirds 49-51%. Treat as a tilt (shrinks in the second half of history).
- 51% is a weak hit rate but a real edge in money terms: 0.3 vol is larger than the 0.17 vol R1/R2 winners gave away per fill and about 9x the fee (about 0.035 vol). Edge / noise is only about 0.04 per carried unit, so it shows up only when averaged over many trades, and position limits cap how many can be carried.

**Trust**
- For: types are labelled by the organisers (`CUSTOMER_TYPES`); smart-minus-dumb permutation p = 0.001-0.003; type means replicate in both halves; best t is 3.9.
- Against: one path; magnitude about +-0.12 vol (0.2-0.45); per customer unreliable (dumb driven by CJ4N); normal group shows spurious t about 3 at h >= 100, so ignore |t| < 3 there.

**Rule for the bot:** trust the sign at the type level, size about 0.25 vol (not 0.4+), same level per customer in a type, applied only to positions carried 5+ intervals (none when hedged within an interval), with a larger tilt on expensive limit-5 derived products.

**Caveat:** I could not reproduce the R3 "56%" figure; it may have used a different definition (shorter window, sign convention, product subset). Rerun with that definition if the script is available.

**Is a 51% hit rate enough?** Not as a standalone strategy.
- Hit rate only counts direction, not size. What matters is the average payoff: about +0.3 vol per carried unit vs a fee of about 0.035 vol, so expected value is positive but small against per-trade noise of about 7 vol over 50 updates.
- Gain vs noise (independent units): 100 units: +30 vol vs 70 vol noise (0.4); 1,000 units: +300 vs 220 (1.4); 10,000 units: +3,000 vs 700 (4.3). It needs thousands of carried units to be reliably positive; one session will not show it. Scoring averages over 100 sessions, but position limits (limit 5 on many products) and per-interval penalties cap how many units can be carried.
- Use: shift quotes by about 0.25 vol (wider to smart, tighter to dumb). This is nearly free since we quote anyway, and it avoids adverse selection on smart flow.
- Do not hold positions only to collect the drift. If the true drift is nearer 0.15 vol (the estimate is about +-0.12 vol, one path), the carry edge mostly disappears after costs.
- Main PnL stays with gap recycling (section 4 / 10: 650 of 777 simulated edge came from limit-5 gaps).

## Open items
- Rank products by gap edge per unit of `rand` noise and per unit of limit, net of customer adverse selection on high-price products.
- Redo section 10 as a recycling-edge model at 100 intervals with per-boundary penalties and fees.
- Re-estimate the carry cost on 100-interval windows of the history (three cuts of the 300 intervals).
- Confirm the mechanism (basket-wide vs single-base shock) and the early-session strength with live R4 results.
- Simulate the PnL of a +-0.25 vol quote skew vs a fixed edge on a 100-interval session (section 15).
- Reconcile the R3 "56% correct" figure with the R4 hit-rate definition (section 15).
- Bot-side lookup: see `r4_tables.py`.
