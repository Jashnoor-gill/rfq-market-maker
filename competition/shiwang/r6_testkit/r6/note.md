# Round 6: what's new

Rounds 6–9 share one set of rules; only the products and numbers differ. Round 6's products are `A001`–`A300`. Its files are in this folder:
- `r6_data.csv`, `r6_rfqs.csv` and `r6_settlement_rules.csv`: the history and the rules
- `r6_events.csv`: the price events in that history, with when each one landed (`interval`) and its size (`pct`, in percent)
- `r6_exchange.py`: `PRODUCT_SPECS`, `PRODUCT_GROUPS` and the round constants
- `r6_participant.py`: the starter bot
- `r6_demo.py`: the demo runner
- `hidden_demo_config_r6.py`: **made-up** stand-ins for the hidden settings, so the demo can run. They are not the live values.

`PARTICIPANTS.md` "Rounds 6–9" has the full rules.

## Round constants

These are in `r6_exchange.py`, and live in `market["round"]` (`rfq.sdk.round_info(market)`). The demo publishes its own session length as `NUM_INTERVALS`, so `rfq.sdk.intervals_left(market)` is right there too.

| Constant | Round 6 |
| --- | --- |
| `NUM_INTERVALS` (per session) | 400 |
| `NUM_SESSIONS` | 1000 |
| `MAX_RFQS_PER_INTERVAL` | 300 |
| `MAX_BREACHES` (per session) | 10 |
| `SETTLE_DELAY_INTERVALS` | 1 |

**The number of RFQs varies at random every interval, from 0 to `MAX_RFQS_PER_INTERVAL`.** Don't assume a fixed count:
- In an interval with **0 RFQs**, `quote()` is not called and no `customer_results` arrive. `hedge()` still runs on every price update, so track time with `market["interval_id"]` (or `rfq.sdk.intervals_left(market)`), not with RFQs.
- Keep every callback well inside the 1-second limit with `MAX_RFQS_PER_INTERVAL` RFQs. Wrap every callback so it can never raise.

## Customers are right some of the time

Each `customer_id` has a hidden accuracy x:
- With probability x, the customer's side agrees with where the product's fair value goes over the next few intervals (a `BUY` before a rise).
- Otherwise its side is the opposite.
- x = 0.5 means the customer is uninformed. The accuracies and the horizon aren't published; estimate them from `r6_rfqs.csv` and `r6_data.csv`.

**RFQs no longer move prices.**

Customers' hidden limits are a fraction of the price (a few basis points), not a fixed amount.

**Customers judge your quote against the fair price, not the screen.** The fair price is the exchange price without any dealer's impact. Pushing the exchange price up doesn't make a customer accept a higher ask.

## Liquidity impact (walk the book)

`market["products"][p]` has the product's liquidity index `liquidity` (k) and the mean impact half-life `impact_half_life` (seconds). An exchange order of n lots at price P:
- fills lot i (i = 1…n) at P·e^(i/k) for a BUY, or P·e^(−i/k) for a SELL;
- is filled as a whole at their **average**, plus `fee_rate` × notional. A `limit_price` is compared with that average.
- moves the price to P·e^(±n/k) at once. Every dealer sees a `prices` update straight away; these updates don't count towards staleness.

**Impact cap:**
- The total outstanding impact on a product is **capped**, at a hidden cap that is smaller for more liquid products.
- Lots beyond the cap fill at the capped price, and the price stays at the cap.
- k still sets the walk until the cap is reached.

**Decay:** the impact then decays back towards the unimpacted price. Each trade's impact has its own **random** half-life, whose average is `impact_half_life`. Splitting an order at the same moment costs exactly the same as one order.

**Which prices move:**
- Trading an **independent** product moves the formula products built on it only **slightly**: a small hidden fraction of its own move.
- Trading a **formula** product moves only that product (multiplicatively, so a price can never reach zero).

**Prices are published rounded to the tick.**

**Worked example.** P = 160.27, k = 21,200, mean half-life 11.2 s:
- **Buy 10 lots:** the average fill is **160.3116** (lot 1 at 160.2776, lot 10 at 160.3456). Walking the book costs 0.42 in total.
- **After the trade:** the price is 160.3456. With a half-life of exactly 11.2 s, about 160.3078 after 11.2 s.
- **Buy 20 lots:** the average is 160.3494 and the price ends at 160.4213.

**Helpers in `rfq.sdk`:** `impact_fill_price(price, side, quantity, liquidity, lot_size)`, `impact_price_after(...)` and `impact_cost(...)`.

## Price events

`rfq.sdk.price_events(market)`, or `market["events"]`, announces every event of the session from the start:
- **What's announced:** `{"product_id", "first_interval", "last_interval", "mean_abs_pct"}`.
- **What's random, and only seen when it happens:**
  - the interval: uniform in `[first_interval, last_interval]`
  - the direction: up or down, 50/50
  - the size |x|: random, averaging `mean_abs_pct` percent
- **When it lands:** at the start of the interval. The fair price is multiplied by (1 + x/100) **for good**.
- **Which products:** events are only on **independent** products. Formula products move with their formulas.
- **Direction is a coin flip**, so knowing the window doesn't tell you which way to position.
- **History:** `r6_events.csv` lists the events in `r6_data.csv`. Each row has the announced fields plus `interval` and `pct`; the jump is already in the prices, and the RFQs that follow react to it. The demo (`r6_demo.py`) announces these same events when it replays the history, in the demo's own interval numbers. With `--data` set to another file, it applies made-up events from `hidden_demo_config_r6.py` instead.

## Settlement

- **Independent products** settle at their **fair price 1 interval(s) after trading closes**. The price keeps moving, unobserved, for that long. Dealers' impact is **not** included.
- **Formula products** settle on their formula over those prices (`r6_settlement_rules.csv`). There are no `rand()` terms or constants.
- Nothing settles at a price you saw or pushed.

## Limits: three tiers, per product and per group

`PRODUCT_GROUPS` (also `rfq.sdk.risk_groups(market)`) are combinations of products sharing an underlying. A group's position is the sum of weight × position (`rfq.sdk.group_position`). Products and groups both have three tiers:

| Tier | Product fields | Group fields | Checked | Cost |
| --- | --- | --- | --- | --- |
| Interval | `interval_max_long` / `interval_max_short` | `interval_limit` | at the **end of every interval**, right after its RFQs are matched, so that interval's fills count | `breach_penalty_per_unit` per unit beyond |
| Session | `max_long` / `max_short` | `limit` | at the **end of the session** | `breach_penalty_per_unit` per unit beyond |
| Max risk | `max_risk` | `max_risk` | after **every** exchange trade and customer fill, throughout the session | `max_risk_penalty_per_unit` per unit beyond, plus one **breach** |

**Nothing is ever blocked because of a limit.** Exchange trades aren't rejected and quotes stay eligible: you are penalised at the checkpoint instead.

**Breaches and halting:**
- Every exchange trade or customer fill that leaves a product or group beyond its `max_risk` counts as one breach per product or group affected.
- The count is in your portfolio (`rfq.sdk.breach_count(portfolio)`).
- Interval and session checkpoint breaches don't count.
- **The 11th breach in a session (more than 10) halts your bot for the rest of that session:**
  - your quotes are ignored and your trades rejected (`TRADING_HALTED`)
  - **the runner stops calling your bot**, so it never sees `is_halted()` become true. Watch `breach_count(portfolio)` against `MAX_BREACHES` yourself.
  - your positions still carry to settlement and to the checkpoints
  - halting is not a crash

## Sessions

Sessions are not reproducible from the sample data: every live session has its own unpredictable prices, RFQs and events.

## What to check in your bot

- [ ] It handles 0 RFQs, and `MAX_RFQS_PER_INTERVAL` RFQs, within the time limit (`python r6/r6_demo.py --rfq-mode zero` / `--rfq-mode max`).
- [ ] It reads `liquidity`, `impact_half_life`, `fee_rate` and `max_risk` from `market["products"]`, not from hard-coded values.
- [ ] It prices the cost of hedging (walking the book) into quotes, and doesn't hedge high-impact formula products directly when their legs are cheaper.
- [ ] It never lets a fill take a product or group past `max_risk`. It checks all of its quotes in an interval together, because they can all fill at once.
- [ ] It knows where each position is against the interval limit at the end of each interval, and against the session limit at the end.
- [ ] It reads `price_events(market)` and decides how much risk to hold through each announced window.
- [ ] It doesn't rely on settling at the last price it saw.
- [ ] It prices quotes from the fair value, not from a screen price that its own or others' trades have pushed.
- [ ] Every callback is wrapped (try/except) and returns quickly.
