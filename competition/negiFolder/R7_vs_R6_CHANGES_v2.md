# R7 vs R6: what changed, what did not, and what really matters (v2, corrected)

Written 2026-11-16 from the new upload `17293155-drive-download-20261115T203610Z-1-001.zip` (folders `r6/` and `r7/`, 9 files each). **This replaces the v1 of this file**, which had errors (section 0). Rounds 6–9 share one rule set, so this is also the pattern for R8 and R9.

Tags, as in `R6_CONTEXT.md`: **[KIT]** read from the official files; **[RECOMPUTED]** I computed it from the CSVs and the exchange files while writing this; **[SIM]** toy simulation, not evidence about the live game; **[REASONING]** my deduction, not tested; **[ASSUMPTION]** needs confirming.

---

## 0. Corrections to what I said before

These are things I told you earlier (in the v1 file or in chat) that are wrong. Please use this table instead.

| # | What I said | What is true | Evidence |
|---|---|---|---|
| 1 | `r7_events.csv` is the one new thing in R7; R6 had no event history | **Both kits have an events file** (`r6_events.csv`, 6 rows; `r7_events.csv`, 6 rows). The R6 copy in your earlier context pack was an older issue of the R6 kit | [KIT] |
| 2 | Hitting a limit stops you quoting; a max-risk breach halts you at once | **Nothing is ever blocked.** A max-risk fill costs `max_risk_penalty_per_unit` per unit beyond, plus one breach. **Only the 11th max-risk breach in a session halts you** | note.md lines 98–108 [KIT] |
| 3 | Interval breaches add to the breach count | They do not. Interval and session checkpoint breaches cost money only | note.md line 103 [KIT] |
| 4 | Limits and penalties have nothing to do with price | Every product's penalty is **exactly 1.00% (ordinary) and 5.00% (max-risk) of its screen price per unit**. "High-penalty" just means "high-priced" | all 300 products, both rounds [RECOMPUTED] |
| 5 | A group's penalty equals its smallest member's | Group *i* carries the penalties of **product number *i*** (KG01 = K001's 0.53 / 2.65, and so on), 50 of 50 groups, both rounds | [RECOMPUTED] |
| 6 | Groups can hold independents; K240 has weight about 2 | **Groups hold formula products only** (150 of 150 members, 3 per group). K240's weights are 3.0 to 12.0 | [RECOMPUTED] |
| 7 | Group breaches are a soft throttle | Money per unit is small, but **every group breach counts toward the 10**, and groups bind before the members' own limits for 3 products in R7 (section 4.5) | [RECOMPUTED] |
| 8 | Deeper settlement formulas are riskier; fair price is known "depth + 1" intervals later | All formulas are linear, so `P_fair = W · P_base`. Settlement delay is 1 interval for everything. **Depth is not a risk measure**; coefficient sums and the number of legs are | R6_CONTEXT 1.3 [KIT] |
| 9 | The "independent products" statistics table | Those means and ranges were computed over **all 300 products** but labelled A001–A050 / K001–K050. Correct values are in section 4.3 | [RECOMPUTED] |
| 10 | Penalties are about 20% higher in R7 | That is a **price** effect (formula products cost 21% more). The percentages did not change | section 4.3 |
| 11 | Breaching K240 at max-risk could cost about 52k | The penalty is per unit **beyond** the limit. Five units over is about 1.7k (worked example in 4.5) | [RECOMPUTED] |
| 12 | Formula liquidity is identical in both rounds | R6: one value per tier. **R7 has 7 tier-5 products with higher liquidity** (3,340 to 4,790) | section 4.3 |
| 13 | K173 and K243 are in 1 group each | Each is in **2** | [RECOMPUTED] |
| 14 | You can fit event timing and size distributions from the events file | There are **6 events per round**. It is a check on the mechanism, not a sample to fit | section 4.2 |

**Errata for `R6_CONTEXT.md`** (not edited, so you can decide):
- Section 1.10 and open question 6 say `r6_events.csv` is missing. It now exists.
- Section 5.1 says the history shows no jumps (max |z| 3.77). That was true of the **older R6 data file**. The re-issued `r6_data.csv` has the six events applied: single-tick moves up to 23 tick-sd (A018) at exactly the event interval (section 4.2).
- Open question 5b (does pre-event flow predict the event?) is still untestable, and the reason is now clearer (section 4.2).
- Everything else I re-checked in section 5.3 (customer roles, 5-interval window) still holds; hit rates move by about 0.002 on the new tape.

---

## 1. The picture in one page

### 1.1 What is logically NEW in R7 vs R6
**No rule, mechanic or code path is new.** `note.md` differs only in names, the worked example and one constant. `r7_participant.py` and `r7_demo.py` are identical to the R6 ones after renaming. `r7_exchange.py` differs only in its docstring, `MAX_RFQS_PER_INTERVAL` and the product and group tables. [KIT, diffed]

The one rule-level number that changed: **`MAX_RFQS_PER_INTERVAL` 300 → 280.**

### 1.2 What is the SAME (old)
Everything else in the rule set: 400 intervals, 1,000 sessions, 10-breach budget, settlement 1 interval after close, walk-the-book impact with a hidden cap and random decay, events on independents only, three limit tiers in a 1 : 2 : 3 ratio (session : interval : max-risk) for all 300 products and 50 groups, max-risk penalty = 5 × ordinary penalty for all 300 products, 12 customers (3 informed, 3 wrong-way, 6 noise), RFQ quantities 2 / 4 / 10 in thirds, 300 products (50 independent + 250 linear formulas), 50 groups of 3 formula products, nothing blocked for limits.

### 1.3 What CHANGED (new numbers, same mechanics)

| Area | R6 | R7 |
|---|---|---|
| Product IDs | A001–A300, AG01–AG50 | K001–K300, KG01–KG50 |
| RFQ cap per interval | 300 | **280** (history mean 158.4 → 137.2 per interval) |
| Mean formula-product price | 569 | **686** (+21%); max 3,977 (A233) → **6,926 (K240)** |
| Tier-5 products (limit 5, max-risk 15) | 74 | **84** |
| Share of RFQs on tier-5 | 24.5% | **27.7%** |
| Share of RFQ notional on tier-5 | 60.8% | **67.2%** |
| Mean notional per RFQ | 2,566 | **3,197** (+25%) |
| Independents' liquidity (median / mean) | 7,605 / 8,777 | 7,220 / 7,955 |
| Impact half-life range | 5.0 – 29.7 s | **5.0 – 24.9 s** |
| Customer edge (informed / wrong-way) | 0.551 / 0.440 | **0.537 / 0.460** |
| Largest group weight | 18.0 (A233) | **20.25 (K284)** |
| Products whose group limit is stricter than their own | 2 | **3** |

### 1.4 What was REMOVED
Nothing. Both kits have the same nine files.

---

## 2. What really impacts, ranked

My judgement, tied to the evidence in section 4. "Changed?" means R7 vs R6.

| Rank | Item | Changed? | Why it matters | Verdict |
|---|---|---|---|---|
| 1 | **Breach budget and the risk layer** around tier-5 products | Rules same; exposure up | 84 products have max-risk 15 but 10-lot RFQs are a third of flow, so two same-way fills breach. Tier-5 is 27.7% of RFQs and 67% of notional. A toy bot that accepts everything and never hedges is halted at **interval 4** in both rounds [SIM] | **HIGH** |
| 2 | **Three group-bound products: K284, K240, K173** | Yes (3 vs 2) | A group limit is stricter than the product's own. K284: effective session / interval / max-risk of 2.5 / 4.9 / 7.4 lots, and one 10-lot fill alone breaks KG41. K240: 4.2 / 8.3 / 12.5, with weight 12 in KG14 | **HIGH** |
| 3 | **Price scale of K240 and K284** | Yes | K240 is $6,926 per lot; one 10-lot fill is about $69k notional and each unit past max-risk costs $346 | **HIGH** (money), but the percentage is unchanged |
| 4 | **Customer signal is weaker** (about 30% less edge) | Yes | Informed and wrong-way customers still pay, but the margin over hedge cost is thinner and online learning is about 2× slower, so history priors matter more | **MEDIUM** |
| 5 | **Hedge cost up about 10–14%** and faster impact decay | Yes | Median one-way cost for 4 and 10 lots rises 4.3 → 4.8 and 7.8 → 8.9 bps; upper half-life bound drops from about 30 s to about 25 s | **MEDIUM** |
| 6 | **Leg-hedging limits** | Slightly | One 10-lot fill needs a leg hedge above an independent's interval limit (100) for 3 products in R7 vs 2 in R6 | **MEDIUM** |
| 7 | RFQ cap 300 → 280 | Yes | About 6.7% less expected flow. Fewer fills means slower inventory build-up and fewer orders for everyone. The 1 s callback limit is easier | **LOW** |
| 8 | Events | Same mechanic | 6 per round, mean size about 1.2%, direction a coin flip. One event is about one extra interval of normal volatility on one independent | **LOW** |
| 9 | Formula depth (max 8 vs 6) | Yes | Irrelevant for settlement (linear). Only coefficient sums and legs matter (4.6) | **NONE** |
| 10 | Product renaming and per-product redraws | Yes | Parameterise by round; nothing to learn from the old numbers | **NONE** |

---

## 3. Constants and flow [KIT / RECOMPUTED]

| Constant | R6 | R7 |
|---|---|---|
| `NUM_INTERVALS` / `NUM_SESSIONS` | 400 / 1,000 | 400 / 1,000 |
| `MAX_RFQS_PER_INTERVAL` | 300 | **280** |
| `MAX_BREACHES` / `SETTLE_DELAY_INTERVALS` | 10 / 1 | 10 / 1 |

History flow (300 intervals each):

| | R6 | R7 |
|---|---|---|
| RFQ rows | 47,534 | 41,154 |
| Mean RFQs per interval | 158.4 | 137.2 |
| Max RFQs in one interval | 300 (one interval; 20 at 280+) | 279 |
| Compatible with uniform 0..cap? (KS p) | 0.056 | 0.179 |
| Quantities 2 / 4 / 10 | thirds | thirds |
| Customers | 12, each about 8.5% | 12, each about 8.5% |
| Independents' share of RFQs | 16.9% | 16.8% |
| RFQ notional per interval | 408k | 440k (+8%) |

So expected live flow falls about 6.7% (cap ratio), but the notional per RFQ rises 25% because the formula products are dearer. The history gap (158 vs 137, 13%) is larger than the 6.7% cap effect (expected gap about 10 RFQs per interval). With a standard error of about 7 on the difference of means, the excess of about 11 is roughly 1.6 sd, so I treat it as noise [REASONING].

---

## 4. Evidence

### 4.1 What is in the new zip, and how it relates to what you sent before

| File | Relation to your earlier copy |
|---|---|
| All R7 files (`r7_data`, `r7_rfqs`, `r7_events`, exchange, rules, note, bot, demo, hidden config) | **Byte-identical** |
| R6 `r6_exchange.py`, `r6_settlement_rules.csv`, bot, demo | Identical |
| R6 `note.md` | Two additions: the `r6_events.csv` file line and the "History" paragraph under Price events |
| R6 `r6_events.csv` | New file |
| R6 `r6_data.csv` | **Re-issued with the six events applied** (4.2) |
| R6 `r6_rfqs.csv` | Same 47,534 rows; **4 sides differ** (4.2) |

### 4.2 Events

Both rounds have 6 events in the history, all with a 10-interval window (`last − first = 9`).

| Round | Product | Window | Announced mean | Landed (position in window) | Recorded pct | Tick return at that interval start (tick sd) |
|---|---|---|---|---|---|---|
| R6 | A011 | 49–58 | 1.24% | 54 (5) | +1.0948 | +1.26% (0.32%) |
| R6 | A009 | 136–145 | 0.94% | 145 (9) | +0.8290 | +0.37% (0.25%) |
| R6 | A018 | 150–159 | 1.50% | 156 (6) | **−5.4869** | −5.32% (0.23%) |
| R6 | A014 | 199–208 | 0.62% | 206 (7) | −0.7353 | −0.70% (0.35%) |
| R6 | A018 | 248–257 | 0.67% | 252 (4) | −0.5688 | −0.67% (0.23%) |
| R6 | A040 | 283–292 | 1.37% | 288 (5) | −1.6522 | −1.93% (0.37%) |
| R7 | K002 | 52–61 | 1.16% | 58 (6) | −1.2714 | −0.82% (0.40%) |
| R7 | K042 | 64–73 | 1.24% | 68 (4) | −1.4864 | −1.70% (0.46%) |
| R7 | K019 | 174–183 | 1.25% | 181 (7) | +1.0088 | +0.84% (0.19%) |
| R7 | K006 | 191–200 | 1.35% | 194 (3) | +0.8769 | +1.02% (0.32%) |
| R7 | K027 | 216–225 | 1.24% | 221 (5) | −1.8689 | −2.29% (0.21%) |
| R7 | K024 | 257–266 | 1.45% | 260 (3) | −1.4693 | −1.30% (0.34%) |

What this shows [RECOMPUTED]:
- **The jump is in the tape at exactly the interval-start tick**, equal to the recorded `pct` plus ordinary tick noise. On a single tick, 3 of 6 R6 events and 5 of 6 R7 events exceed 3 tick-sd; the rest hide inside normal noise.
- **Timing** is compatible with uniform in the window (positions 3–9 in 12 draws). **Direction**: 8 of 12 negative, consistent with a coin flip. **Size**: 11 of 12 realised sizes sit within the lognormal law from the organizers' answer (|x| = m·e^(0.5z − 0.125)); A018's −5.49% against an announced 1.5% is a 2.8-sigma draw. Mean realised / announced: 1.44 in R6 (one outlier), 1.05 in R7.
- **n = 6 per round.** Nothing here can be fitted; it only confirms the mechanism.

**How the R6 kit was re-issued.** New `r6_data.csv` ÷ old `r6_data.csv` is exactly 1 until each event tick and then a permanent constant step (A018: 0.94513 at tick 1550, i.e. −5.487%, matching the −5.4869% recorded). 96 of 300 products moved (the independents with events and every formula built on them); 84% of price cells are unchanged. [RECOMPUTED]

**The RFQs did not react to the events in the file.** Only 4 of 47,534 RFQ sides differ between the old (event-free) and new (event-inclusive) R6 files; they are in intervals 267, 298 and 300 and none is tied to an event. So the history's customer sides were generated from the event-free path and the events overlaid on the prices afterwards. `note.md` says the RFQs "react" to the jump; for the history file that is not visible. A direct check on the 126 directional RFQs whose 5-interval window contains an event on a leg of their product (value share at least 10%): role-adjusted hit rate 0.524 on the old path vs 0.492 on the new path (paired difference −0.032, about 22 flips, so roughly −0.9 sd). Inconclusive, leaning towards "overlay". [RECOMPUTED]

**Pre-event flow leak (R6_CONTEXT 5b).** Directional customers' RFQs in the 4 intervals before an event, on products carrying at least 25% of the event product's value: n = 50 (R6) and 55 (R7), role-adjusted agreement with the event direction 0.440 and 0.527 (z −0.85 and +0.40). With an edge of at most 0.05 you would need about 780. **Untestable with this data.** [RECOMPUTED]

**R7 history is probably built the same way.** I cannot compare it with an event-free version, so treat this as unverified.

### 4.3 Product universe

**Penalties are a fixed share of price.** Ordinary penalty 1.00% (min 0.99, max 1.01) and max-risk 5.00% of screen price per unit, for all 300 products in both rounds. Starting prices: independents about 120 (R6 54–200, R7 51–199). Formula products: mean 569 → 686, median 404 → 422, max 3,977 → 6,926.

**Tiers** (session limit; interval = 2×, max-risk = 3×):

| Session limit | 5 | 10 | 15 | 20 | 25 | 50 (independents) |
|---|---|---|---|---|---|---|
| R6 products | 74 | 49 | 35 | 17 | 75 | 50 |
| R7 products | **84** | 41 | 43 | 22 | 60 | 50 |
| R6 share of RFQs / notional | 24.5% / 60.8% | 16.3% / 16.0% | 11.7% / 8.4% | 5.7% / 2.8% | 24.9% / 8.0% | 16.9% / 4.1% |
| R7 share of RFQs / notional | **27.7% / 67.2%** | 13.6% / 11.2% | 14.4% / 9.1% | 7.3% / 3.4% | 20.2% / 5.7% | 16.8% / 3.4% |

**Liquidity.** Formula products carry one standard value per tier (3,330 / 6,670 / 10,000 / 13,300 / 16,700) in R6. In R7 the same standard values hold except **7 tier-5 products with higher liquidity: K102 4,420, K202 3,510, K207 3,530, K235 3,690, K266 4,100, K268 4,790, K298 3,340**. Independents (own values): R6 median 7,605, mean 8,777, range 2,480–21,200; R7 median 7,220, mean 7,955, range 3,160–17,500.

**Half-life.** All 300 products: R6 5.0–29.7 s, mean 13.85, median 11.70; R7 5.0–24.9 s, mean 11.70, median 10.35. R6 is consistent with the organizers' log-uniform 5–30 s (KS p = 0.57). **R7 is not** (p < 0.0001); a log-uniform 5–25 s fits better (p = 0.02, still marginal). So the hidden generator's upper bound looks lower in R7: impact decays faster.

**One-way hedge cost** (uncapped walk plus 2 bps fee; the cap and decay are ignored), median across 300 products:

| Lots | R6 | R7 |
|---|---|---|
| 2 | 3.2 bps | 3.4 bps |
| 4 | 4.3 bps | 4.8 bps |
| 10 | 7.8 bps | 8.9 bps |

The R7 maximum is lower (17.8 vs 22.2 bps at 10 lots) because R7 has no 2,480-type illiquid independent.

### 4.4 Customers (same structure, weaker edge)

Hit rate = share of RFQs whose side matches the sign of the next-50-tick screen move [RECOMPUTED; method from R6_CONTEXT 5.3, on the re-issued R6 tape].

| R6 customer | Hit rate | z | | R7 customer | Hit rate | z |
|---|---|---|---|---|---|---|
| UU9Y | 0.5587 | +7.3 | | VE4H | 0.5469 | +5.4 |
| FR3J | 0.5566 | +7.1 | | XC0Y | 0.5366 | +4.3 |
| CJ2K | 0.5367 | +4.6 | | YW1W | 0.5259 | +3.0 |
| six noise | 0.494–0.512 | ≤ 1.5 | | six noise (OY0D, UA9J, FO6W, UK4Z, LG9T, TC6O) | 0.485–0.509 | ≤ 1.7 |
| TN8B | 0.4513 | −6.1 | | GN9K | 0.4630 | −4.3 |
| TJ3G | 0.4351 | −8.0 | | GW3U | 0.4615 | −4.5 |
| CE3M | 0.4340 | −8.3 | | VS9Y | 0.4560 | −5.1 |

- **Same split as R6: 3 informed, 3 wrong-way, 6 noise**, with new IDs. Roles are chosen on the same data they are scored on; YW1W (z 3.0) is the one borderline pick.
- **Pooled accuracy:** informed 0.551 → **0.537**; wrong-way 0.440 → **0.460**. Edge over 0.5 falls from 0.051 to 0.037 (−28%) and from 0.060 to 0.040 (−34%). The difference over all six is about 3.6 standard errors, so probably real, but the generator may simply have redrawn the accuracies.
- **Signed move per fill:** about 16.4 bps (R6) vs 13.7 bps (R7), on average over the six.
- **Learning speed** [REASONING]: with one informed customer's edge of 0.0365 and 11.4 RFQs per customer per interval, reaching |z| = 3 online takes about 148 intervals, against about 66 in R6. History priors carry more of the session.
- Fewer RFQs also means about 3,370 per customer instead of 3,880, so each customer's estimate is a little noisier.

### 4.5 Limits and groups

**Group structure** (same in both rounds): 50 groups, 3 formula products each, `measure: net`, limits (interval 100, session 50, max-risk 150). Weights: R6 median 2.25, mean 3.31, max 18.0; R7 median 2.62, mean 3.33, max 20.25.

**Which products are held back by a group** (effective limit = the smaller of the product's own limit and group limit ÷ weight):

| Product | Price | Own limits (session / interval / max-risk) | Effective | Because |
|---|---|---|---|---|
| **K284** | 4,713 | 5 / 10 / 15 | **2.47 / 4.94 / 7.41** | weight 20.25 in KG41 |
| **K240** | 6,926 | 5 / 10 / 15 | **4.17 / 8.33 / 12.5** | weight 12 in KG14 |
| **K173** | 2,867 | 5 / 10 / 15 | **3.70 / 7.41 / 11.1** | weight 13.5 in KG41 |
| A233 (R6) | 3,977 | 5 / 10 / 15 | 2.78 / 5.56 / 8.33 | weight 18 in AG28, AG31 |
| A276 (R6) | 2,155 | 5 / 10 / 15 | 3.92 / 7.84 / 11.76 | weight 12.75 in AG07 |

- 37 of 50 R7 groups (35 of 50 in R6) can be exceeded while every member is still inside its own max-risk, so a per-product check is never enough.
- **One 10-lot fill that breaks a group by itself:** R6 has 2 such (product, group) pairs (A233 in AG28 and AG31, so 2 breaches per fill); **R7 has 1 (K284 in KG41: 10 × 20.25 = 202.5 > 150).** No 2-lot or 4-lot fill does this in either round.
- **K240 sits in 9 groups** with weights KG11 6.75, KG14 12.0, KG16 3.0, KG17 5.5, KG29 4.5, KG32 4.5, KG34 4.5, KG36 6.0, KG39 4.0. K283 (5 groups): KG29 4.0, KG31 8.5, KG37 6.0, KG45 6.0, KG46 4.0. K094 (5 groups): KG11 3.0, KG14 6.0, KG32 2.25, KG34 2.25, KG36 3.0. K284 (3 groups): KG28 9.0, KG33 9.0, KG41 20.25.
- **Money per group unit is small** because group *i* uses product *i*'s penalties (an independent worth about 50–200). **The breach count is the cost.**

**Worked example, K240 [ASSUMPTION: the excess is charged at each breaching fill; note.md does not say whether the same excess is charged again].** Two same-way 10-lot customer fills:
- Fill 1: position 10 (limit 15), KG14 = 120 (limit 150). No breach.
- Fill 2: position 20, so 5 over the product's max-risk of 15 → 5 × $346.30 = **$1,731.50**. KG14 = 240, so 90 over 150 → 90 × $3.25 (K014's max-risk penalty) = **$292.50**. Total about **$2,024 and 2 breaches** from one fill.

### 4.6 Formula structure (what depth hides)

Because every formula is linear, a formula position's economic exposure is `Wᵀq` on the 50 independents, whatever the nesting. The useful numbers:

| | R6 | R7 |
|---|---|---|
| Mean coefficient sum per lot (base units) | 5.0 | 5.9 |
| Max coefficient sum | 49.5 (A233) | **61.0 (K240)** |
| Max legs (non-zero independents) | 15 | **24** |
| Products where one 10-lot fill needs a leg hedge above 50 / 100 / 150 lots | 11 / 2 / 1 | 12 / 3 / 1 |
| Max base exposure at own session limit | 248 | 305 |

K240's largest legs: K014 12.0, K011 6.75, K036 6.0, K017 5.5, K029 4.5. A 10-lot K240 fill needs a 120-lot K014 hedge, above K014's interval limit of 100. Hedging such a product through its legs without breaching an independent's limit is impossible in one step; quoting it with discipline matters more.

Top R7 products by price and penalty (all tier 5):

| Product | Price | Max-risk pen. | Groups | Largest weight |
|---|---|---|---|---|
| K240 | 6,926 | 346.30 | 9 | 12.0 |
| K284 | 4,713 | 235.65 | 3 | 20.25 |
| K283 | 4,371 | 218.55 | 5 | 8.5 |
| K173 | 2,867 | 143.35 | 2 | 13.5 |
| K094 | 2,843 | 142.15 | 5 | 6.0 |
| K168 | 2,826 | 141.30 | 3 | 5.0 |
| K243 | 2,805 | 140.25 | 2 | 7.0 |
| K268 | 2,378 | 118.90 | 0 | – |

R6 equivalents: A233 3,977 (5 groups, weight 18), A151 3,682, A242 3,379, A123 3,244 (7 groups), A065 3,228 (6 groups). The top-5 products carry about 12% of RFQ notional in both rounds, but the single largest rises from A233's 2.8% to **K240's 3.7%**.

### 4.7 Naive breach toy [SIM]

A bot that accepts every RFQ and never hedges, simulated for 300 sessions per round with random 0..cap RFQs, uniform products, sides 50/50 and sizes 2/4/10: the 11th max-risk breach (halt) arrives at **interval 4 in the median (p10 3, p90 6–7) in both rounds**, and every simulated session is halted. The point is not the number (no sensible bot does this). It is that the cap change from 300 to 280 does not move the answer, so the risk layer is the dominant design problem in both rounds.

---

## 5. What I did not verify

- Live values: customer hidden limits, impact cap, per-trade half-life spread, live event counts and announced sizes. The demo's hidden config is made up.
- Whether live customers react to events (the history file shows no reaction, 4.2).
- Whether the R7 history was built with an overlay (cannot compare).
- Out-of-sample stability of the R7 customer roles; YW1W is borderline.
- Whether repeated max-risk fills re-charge the same excess (4.5).
- Scoring for R7 (R6_CONTEXT 3 applies; not re-checked).

---

## 6. What to do with this (suggestions, not tested)

1. Parameterise everything by round; read limits, liquidity and penalties from `market["products"]`.
2. Hard-code awareness of K284, K240 and K173 effective limits, and treat K284's 10-lot RFQ as a guaranteed group breach.
3. Check every quote for both product and group max-risk, with all of an interval's quotes added up (note.md checklist).
4. Use history priors for customers (about 0.54 informed, 0.46 wrong-way, 0.50 noise) with an online learner that expects to be slow.
5. Do not spend effort on event models or formula depth.

---

## Appendix: method

Python scripts run on the unzipped `r6/` and `r7/` folders: exchange tables parsed with `ast` (the module cannot be imported without `kit/`); formulas resolved to a 300×50 matrix `W` and checked against screen prices at t=0 (gap 0.0 bps); hit rates as in R6_CONTEXT Appendix A (side × sign of `log(P[t0+50]/P[t0])`, `t0 = 10 × (interval − 1)`, last five intervals dropped); events checked on the single tick at `t0` of each event interval; R6 old/new compared cell by cell. Intermediate tables (per-product price, penalties, effective limits) are in `r6_product_table.csv` and `r7_product_table.csv`.
