# Round 4 Quant Trading - Working Context

> **Purpose:** A compact handoff document for designing and implementing Round 4 dealer bots. It keeps the competition rules, R4 market structure, prior analysis, strategic hypotheses, and working preferences in one place. It deliberately excludes unrelated conversation history and raw implementation logs.

## 1. Objective and current task

Build a family of autonomous dealer bots for the Inter-IIT / IMC market-making challenge, adapting the useful architecture of the earlier R3 bots to the different R4 market structure.

The bot must balance:

- **Net PnL** from customer quotes, exchange trades, fees, penalties, and final settlement.
- **Customer order count and notional**, which also contribute to competition points when the team's round PnL is positive.
- **Inventory and settlement risk**, especially across 200 connected products with different limits, fees, and settlement formulas.
- **Execution risk**, including hidden customer limits, one-price-move exposure after a customer fill, and the possibility of multiple RFQs filling together.

**Current build request:** make the bots one at a time, starting with **Bot 1 - GapGov**. Do not build the entire bot family in one step.

## 2. Round 4 operating facts

### User-provided evaluation setup

- 50 RFQs per interval.
- 100 intervals per evaluation session.
- 100 evaluation sessions.

Treat these as the intended competition setup supplied by the user. The historical replay file has a different length; see the data note below.

### Scoring

Round 4 is in the 1,000-point tier. Competition points are based on three rankings across the round's sessions:

- Net PnL: up to 1,000 points, ranked across all teams.
- Customer notional / volume: up to 500 points, ranked only among teams with positive net PnL.
- Number of customer RFQs filled: up to 500 points, ranked only among teams with positive net PnL.

Exchange hedge trades do not count toward customer volume or order-count points. The best possible total is 2,000 points. This makes customer flow valuable, but only when acquired without sacrificing positive net PnL.

### What is in the supplied R4 kit

| Item | Verified from the uploaded kit |
|---|---:|
| Products | 200 (`P001`-`P200`) |
| Base products | 30 (`P001`-`P030`, settle at `LAST_PRICE`) |
| Derived products | 170 (`P031`-`P200`, settle by formula) |
| Formula rows with a `rand(lo, hi)` term | 30 |
| Formula rows without a random term | 140 |
| Historical price rows | 3,001 (300 intervals x 10 updates, plus one post-interval terminal row) |
| Historical RFQs | 15,000 (300 intervals x 50 RFQs) |
| Customer IDs in the history | 12 |
| RFQ quantity in the history | 2-10 lots; median 4, mean about 5.30 |

**Important distinction:** the supplied historical `r4_data.csv` / `r4_rfqs.csv` replay covers **300 intervals**, not 100. This is a historical training/replay window and should not be confused with the user-provided 100-interval evaluation-session assumption. The kit's RFQ file has exactly 50 RFQs in each of its 300 intervals. The price file has 10 rows for each of those 300 intervals, followed by one additional row (`round = 301`); it should not be interpreted as 301 RFQ intervals.

### Product specifications

- Tick size: `0.01` for the R4 products.
- Lot size: `1` for the R4 products.
- Exchange fee per unit ranges from `0.01` to `0.05` across products.
- End-of-session limits (`max_long`, `max_short`) range from 5 to 50 units.
- During-session limits (`interval_max_long`, `interval_max_short`) are exactly twice the end-of-session limits in the supplied R4 specs.
- Limits are product-specific; read the live values from `market["products"]` rather than using one global limit.
- Breach penalties are product-specific and vary widely. Do not assume one flat penalty for every product; use `breach_penalty_per_unit` from the live product spec.

End-limit distribution in the supplied R4 product specs:

| End limit per side | Number of products |
|---:|---:|
| 5 | 86 |
| 10 | 24 |
| 15 | 15 |
| 20 | 4 |
| 25 | 41 |
| 50 | 30 |

This means many derived products have very small capacity (especially the 86 products with a 5-unit end limit) and relatively high exchange fees. Position capacity cannot be allocated uniformly across all assets.

## 3. Settlement structure and dependencies

### Settlement rules

- `P001`-`P030` settle at their own final exchange price (`LAST_PRICE`). These are the 30 base assets.
- `P031`-`P200` settle using published linear combinations of other products, constants, and sometimes a random term.
- Formula dependencies are ordered so a formula can reference base assets and earlier formula products. They can therefore be recursively expanded into weights on the 30 base assets plus constants and random components.
- Each `rand(lo, hi)` term is drawn once per session and is not revealed until settlement. Its midpoint is a useful expected-value estimate, but the random residual remains risk.
- A derived product's **exchange price need not equal its formula-implied settlement value**. This difference is the main R4 relative-value opportunity.

### Core fair-value representation

For each derived product `p`, expand its settlement formula into:

`settlement_fair[p] = sum(weight[p, b] * final_price[b] for base b) + constant[p] + expected_random_component[p]`

At a live time before settlement, replace `final_price[b]` with the current exchange price of each base asset to form a live formula-implied value.

Use the signed gap:

`gap[p] = exchange_price[p] - formula_implied_value[p]`

Interpretation:

- Positive gap: the product trades above its formula-implied settlement value; a short position has positive expected convergence value, before fees, random residual, inventory cost, and execution risk.
- Negative gap: the product trades below its formula-implied settlement value; a long position has positive expected convergence value, subject to the same costs and risks.
- Base products have no formula gap against their own `LAST_PRICE` settlement; they are mainly the underlying risk factors used to value and hedge derived products.

A formula parser/expander must correctly handle coefficients, constants, negative coefficients, nested derived products, and `rand(lo, hi)`. The expanded formula and product parameters must be embedded as constants in the submitted bot because file I/O is forbidden during a competition session.

## 4. Customer behaviour

The R4 starter file documents a fixed customer roster and three types:

| Customer ID | Type |
|---|---|
| `AU3P` | smart |
| `CJ4N` | dumb |
| `DQ2W` | dumb |
| `GY8M` | normal |
| `HV6S` | normal |
| `KM7Q` | normal |
| `NB5T` | normal |
| `PL9D` | normal |
| `RT3B` | dumb |
| `SF7C` | normal |
| `WX2F` | smart |
| `ZE1K` | smart |

The R4 template describes the effects as follows:

- **Smart:** after an RFQ, the price tends to move in the customer's favour (for example, up after a customer BUY).
- **Dumb:** after an RFQ, the price tends to move against the customer.
- **Normal:** no systematic price effect.

A smart customer's flow is potentially adverse for the dealer; a dumb customer's flow can be more attractive. A practical first version can widen quotes against smart customers and tighten them against dumb customers, with the adjustment scaled by product volatility and inventory risk. Do not assume all customer IDs are equally informative.

Hidden customer price limits are unique to each RFQ and are never shown. A quote only qualifies if it is within that RFQ's hidden distance from the exchange price at matching time.

## 5. Market mechanics that matter to strategy

- Customer BUY means the dealer is selling and must quote an **ask**. Lowest eligible ask wins.
- Customer SELL means the dealer is buying and must quote a **bid**. Highest eligible bid wins.
- Ties are broken randomly.
- Customer fills are all-or-nothing and customer trades have no exchange fee.
- The latest quote for an RFQ replaces the previous quote. Returning `None` withdraws a quote; omitting the RFQ leaves the previous quote active.
- RFQs are matched at the interval boundary. The dealer learns about its fills only after one further price move, so every customer fill carries one price-update of adverse-move exposure before the fill can be hedged.
- The supplied kit uses 10 exchange price updates per 5-second interval (one update every 0.5 seconds).
- There is a final hedge-only window after the last RFQ interval. The challenge brief gives a 2-second default; the previous engine inspection recorded three additional 0.5-second updates in that window. No new customer RFQs arrive in this window.
- Exchange trades execute immediately at the latest exchange price and incur the configured per-unit fee (and any fee rate).

**Implication:** quoting a small markup and automatically hedging every fill can lose money when the next price move is larger than the markup. Quote edges must account for the one-update risk, customer type, product volatility, formula gap, and inventory value.

## 6. Limits, penalties, and inventory controls

There are two limit tiers per product:

- `interval_max_long` / `interval_max_short`: during-session limit.
- `max_long` / `max_short`: end-of-session settlement limit; in the supplied R4 specs this is half the during-session limit.

Key mechanics from the participant guide and R4 implementation:

- Exchange trades that make an existing breach worse are rejected; trades that reduce a breach are allowed.
- Customer fills can take the portfolio beyond a limit. Multiple individually safe quotes can all fill together and jointly breach a limit.
- The participant guide describes penalty checks at interval boundaries and at settlement; the boundary check occurs before that interval's matching. The previous engine inspection also noted that a post-match overshoot may be reduced with exchange trades before the next checkpoint. Treat this as a mechanic to verify with a tiny event-order smoke test before relying on it.
- Position-limit penalties are charged per unit beyond the applicable limit at each checkpoint until the position is reduced.
- R4 has 50 RFQs per interval, so aggregate fills can be large relative to small per-product limits. Quote capacity must account for the combined worst-case fills, not just each RFQ independently.
- The final window should deliberately glide inventory toward the end-of-session limits. Do not carry a position acceptable under the larger during-session limit into settlement if it exceeds the smaller final limit.

### Inventory design principles

1. Track inventory per product and compute the post-fill position for each RFQ.
2. Reserve headroom for simultaneous fills; do not assess each live RFQ in isolation.
3. Use a soft inventory target or reservation-price skew before the hard limit is reached.
4. Charge inventory for its expected settlement gap, base-factor exposure, volatility, exchange fee, and breach risk.
5. Use exchange hedging selectively. Hedge when the expected reduction in risk/penalty exceeds the fee and lost convergence value.
6. Use a closing schedule that transitions from the during-session capacity to the smaller settlement capacity.

## 7. Prior analysis findings (from the earlier R4 research log)

These are **reported results from the earlier analysis recorded in the pasted handoff**, not tests rerun in this consolidation pass. Preserve them as working priors and revalidate only when a specific implementation decision needs it.

### Base assets: trend-following edge appears absent

- The 30 R4 base assets were reported to have variance ratios around `1.00-1.13` out to lag 100, consistent with martingale-like behaviour within noise.
- The R3 control had a reported variance ratio of about `2.96`.
- EMA predictability was reported as approximately `t = 2.4` in R4 versus `t = 7.8` in R3.
- The prior conclusion was that the R3 drift/trend engine is not the main R4 alpha source. Avoid carrying the R3 momentum strategy over unchanged.

### Derived-product gaps: primary expected source of PnL

- The prior analysis reports an AR(1)-like mean-reverting gap with `phi` around `0.93`.
- The earlier formula-expansion run reported 170 derived products. The absolute mean-gap / gap-standard-deviation ratio had median about `0.071`, 90th percentile about `0.169`, and maximum about `0.258`.
- The prior work reported one-update price-unit volatility spanning roughly `0.09` to `20.8`, so edge thresholds should be expressed in volatility units rather than one fixed price amount.
- For a long derived-product position, the settlement convergence component is approximately `-gap`; for a short it is approximately `+gap`, before costs and uncertainty.
- The previous analysis estimated that directly hedging every derived-product position into base assets could imply a median base exposure around 201 units against a 50-unit base end limit. This supports netting and shadow-price controls instead of blindly hedging every formula leg.

### Customer-flow information

- The prior research summary characterized customer-induced base drift as small (about `0.05` volatility units per interval) relative to the settlement-gap opportunity.
- Treat customer behaviour as a quote-skew overlay at first, not the primary directional engine. Size the skew in volatility units and test it separately.

## 8. Strategy ideas to implement

These are proposed hypotheses, not proven performance claims.

### A. Formula-gap engine - highest priority

- Precompute the expanded settlement formula for every product.
- Compute each live product's formula-implied value and signed gap.
- Convert the gap into volatility units and compare it with exchange fees, one-update risk, and a product-specific threshold.
- Use a dynamic no-trade band / threshold policy: do nothing for small gaps; increase the target position when the gap is large enough to cover expected costs and risk.
- Because the gap is reported to be mean-reverting, use a compact per-product dynamic-programming (DP) or threshold table to price the marginal value of holding inventory and capacity.

### B. Terminal formula arbitrage

- In the final hedge window, the last base prices determine the base settlement values.
- Recompute the formula-implied settlement values using the latest base prices and expected random midpoints.
- Trade derived products toward the favourable side of their exact terminal gap, subject to end limits, fees, residual random risk, and execution freshness.
- Test the final-update timing and price staleness before trusting an aggressive terminal order.

### C. Formula-aware customer quoting

- Anchor quotes to formula-implied fair value rather than blindly to the product's own exchange price.
- Add the DP's marginal value of inventory/capacity as a reservation-price adjustment.
- Require expected customer-trade value to cover one-update adverse movement, volatility, customer type, and expected inventory cost.
- Learn win rates by quote distance in volatility units; adapt edges to improve fills without buying negative expected value.

### D. Customer-type skew

- Start by widening quotes toward smart customers and tightening toward dumb customers.
- A prior proposal was approximately `0.25` volatility units of adjustment in either direction, with larger protection for expensive, low-limit derived products.
- Keep this as a tunable hypothesis, not a fixed rule; customer type effects may vary by product and RFQ size.

### E. Limits and capacity-aware DP

- Solve inventory decisions with the actual two-tier limits and product-specific breach penalties.
- Reserve enough room for several RFQs to fill at once. A quantity-10 order can consume the entire during-session capacity of a product whose end limit is 5.
- Prefer a ramp in position size over jumping immediately to the maximum, especially where product limits are small or the gap signal is noisy.
- Use a closing glide from during-session capacity toward end-session capacity.

### F. Base-asset netting / shadow prices

- For each base asset `b`, estimate net exposure as `sum(weight[p,b] * position[p])` across derived-product holdings and any direct base position.
- Assign a shadow price or risk penalty to scarce base capacity. Adjust each derived product's effective gap by its weighted base exposure cost.
- Prefer trades that improve the overall portfolio's formula-gap value while using scarce base capacity efficiently.
- Hedge residual net exposure only when the risk reduction justifies the base trading fee and capacity use.

### G. Volume and order-count governor

- Round scoring rewards positive-PnL teams for customer notional and customer RFQ count in addition to PnL.
- Add a controlled volume/order governor: only spend quote edge to win additional flow when the expected value remains positive after inventory and one-update risk.
- The earlier analysis estimated that competitive volume can cost on the order of 5 bp of notional; treat that as an initial tuning reference, not a universal constant.
- Focus volume on low-risk products and RFQs where formula gap, customer type, quantity, and remaining capacity are favourable.

### H. Graph-aware hedge routing - lower priority

- A derived product's expanded formula gives its exposure to base assets; its settlement-gap contribution can also be decomposed across formula descendants.
- Compare direct-product inventory reduction with alternative leg combinations and choose the route with the best expected value after fees and limits.
- Implement only after the simpler gap, DP, and netting logic is stable.

## 9. Proposed bot family

Build and compare these as separate bot variants, one at a time:

| Order | R4 bot | Referenced source bot | Main idea |
|---:|---|---|---|
| 1 | **GapGov** | `NegianchorBot.py` | Lean gap-based position ramp, volume/dividend governor, and adaptive quote-edge controller. **Build first.** |
| 2 | **Specialist** | `NegiCustomerNotionExploiter.py` | Quote selectively when the formula gap and expected customer-trade value favour us. |
| 3 | **Balanced** | `NegiBasicGovBalanced.py` | Full per-product DP, win-rate learning, and a controlled volume governor. |
| 4 | **Conservative** | `NegiConvservativeBalanced.py` | Base netting / shadow prices and conservative capacity caps. |
| 5 | **Endgame** | `NegiEndgame3Harcode.py` | Terminal formula arbitrage and inventory glide into settlement. |
| 6 | **SuperAgro** | `NegiHardCode4SuperAgro.py` | Aggressive use of during-session capacity with minimal hedging and a larger volume subsidy; highest risk. |
| 7 | **Cherry** | `r3_cherry_champion.py` | Paced customer order/notional acquisition layered over the R4 gap engine; remove R3 trend alpha. |

Useful reusable components identified in the earlier bot review:

- Settlement-rule parser and recursive formula expander (extended for `rand()` terms).
- Per-instrument DP / threshold solver.
- Online win-rate learner by quote-distance tier.
- Volume/dividend governor and pacing controller.
- Adaptive quote-edge controller (TFT in the earlier notes).
- Position-limit guards, lot/tick rounding, and defensive `try/except` fallbacks.

## 10. API and implementation constraints

The uploaded kit's technical contract is strict:

- Submission: one self-contained Python file with a class named `Dealer`.
- Required methods: `quote(orders, market, portfolio)` and `hedge(market, portfolio)`.
- Python 3.11.
- Allowed imports: Python standard library, `numpy`, and `rfq.sdk` only (`round_quote`, `round_lot`).
- No file I/O, network access, threads, subprocesses, or runtime data loading. Compute data-derived constants offline and embed them.
- Every constructor parameter must have a default so `Dealer()` works.
- Every call must finish within 1 second. Keep `quote` and `hedge` comfortably below that because they are called repeatedly on price updates.
- R4 kit environment also lists a maximum of 200 actions per callback and 500 messages per second.
- An exception, timeout, or wrong return type disconnects the bot for the rest of the session; open inventory remains and can still incur settlement risk and penalties.
- Use the live `market["products"]` fields for tick, lot, fees, tradability, and limits.
- Convert NumPy scalar outputs to plain Python `float` / `int` before returning them.
- Return `None` for a quote to withdraw it; do not omit an order if the intention is to cancel a previously sent quote.

## 11. Working preferences and next step

- Do not run large analyses, simulations, or multi-session sweeps without asking first.
- Do not install or depend on `websockets` for strategy development. A small syntax/interface smoke test is acceptable; full simulation is not requested by default.
- Work in small stages and report what was completed, what changed, and the next proposed step at natural checkpoints.
- Ask clarifying questions only when a real ambiguity blocks progress. Otherwise make a sensible assumption and state it.
- Build one bot at a time. The requested next implementation is **Bot 1 - GapGov**, followed by a short smoke test only if useful.

## 12. File inventory and provenance

### Files actually present in the current upload

- `Pasted text(20261101-220806).txt` - user instructions plus prior research notes, strategy ideas, and an interrupted Bot 1 build log.
- `drive-download-20261101T183021Z-1-001.zip` - R1-R4 development kit, including:
  - `r4/r4_participant.py`
  - `r4/r4_exchange.py`
  - `r4/r4_data.csv`
  - `r4/r4_rfqs.csv`
  - `r4/r4_settlement_rules.csv`
  - `rfq/sdk.py`, `rfq/runner.py`, `rfq/engine.py`
  - `PARTICIPANTS.md`, `README.md`, `environment.json`
- `IMC_TRADING(4).pdf` - official challenge brief.

### Referenced but not included as separate files in the current upload

- `r4_analysis.md`
- `NegiBasicGovBalanced.py`
- `NegiEndgame3Harcode.py`
- `NegiHardCode4SuperAgro.py`
- `NegiConvservativeBalanced.py`
- `r3_cherry_champion.py`
- `NegianchorBot.py`
- `NegiCustomerNotionExploiter.py`

The pasted handoff records that an earlier assistant read `r4_analysis.md` and inspected/diffed older bot headers, but those source files are not in the current R4 ZIP. Its summary findings are preserved in Section 7; code-level ports should wait until the actual scripts are available.

### Previous Bot 1 build status

The pasted handoff ends with a request to build Bot 1 first. The earlier attempt began a shared settlement-table generator and created intermediate files such as `tables_snippet.py` and `bot1_body.py` in a different working environment, but it stopped before delivering a complete R4 bot. Those intermediate files are not present in the current upload. **No complete R4 GapGov submission is included here.**

---

## Source map

- **Official challenge brief:** `IMC_TRADING(4).pdf` - especially the challenge definition, difficulty tiers, round format, limits, API, and scoring sections.
- **Technical API and rule details:** `PARTICIPANTS.md` - especially Sections 3-10.
- **Round-specific mechanics and customer roster:** `r4/r4_participant.py`.
- **Product specs, exchange ordering, and replay configuration:** `r4/r4_exchange.py`.
- **Settlement dependencies:** `r4/r4_settlement_rules.csv`.
- **Historical prices / RFQs:** `r4/r4_data.csv`, `r4/r4_rfqs.csv`.
- **Prior quant findings and strategy proposals:** `Pasted text(20261101-220806).txt` (earlier research log; not recomputed in this consolidation).
