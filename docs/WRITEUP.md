# Design write-up and lessons

## Problem
A dealer receives about 50-150 RFQs per interval, on hundreds of products that are public linear formulas over a
few dozen base assets. A customer accepts the best quote within a hidden limit of the reference price. Customers
come in three kinds: informed (the market moves with them), dumb (against them) and normal. Positions are capped
per product, breaches are fined every interval, hedging on the exchange costs a spread plus fees, and the score
combines PnL with volume.

## How the competition approach evolved (rounds 3-9, from the team's notes)
1. **Round 3-4 - fixed-spread and tit-for-tat dealers.** Fast to write; fine until rivals undercut or limits bind.
2. **Round 5 - structure.** Formula/base netting, AR(1) gap, customer
   types had to be *inferred* because labels were no longer given.
3. **Round 6-7 - adverse selection and limits.** Per-customer informedness, size-dependent skew, a governor to stop
   limit breaches (bots without one halted in team tests), message-rate guards.
4. **Round 8-9 - risk and volume.** Hedge timing, capacity reservation for batches of RFQs, volume governor.

## What `rfqmm` keeps from that
Fair value from the formula, an online per-customer adverse-selection estimate, a pricer that maximises
`p(win | edge) x (edge - cost)`, a limit governor with same-interval reservation, and base-netting hedging.

## Iteration log of the framework itself (including what went wrong)
* **v0 - impact only after hedging.** The informed customer's price impact arrived *after* the dealer had hedged.
  Ablation showed the customer model was **worse than useless** (-1,800) because a perfect hedge made adverse
  selection harmless. The competition notes say the opposite ("half the move is pre-match"). Fix: a configurable
  `pre_match_frac = 0.5` of the impact lands before the match, so the hedge price already moved.
* **Degenerate baseline.** The first "all off" baseline never traded: its untuned prior win curve said "quote 12 bp"
  and every rival undercut it. The baseline is now "pricing only, win curve learned".
* **Small-universe bug** found by a unit test (`make_universe` with fewer bases than formula legs).
* **Rivals were deterministic** so the dealer either always or never beat them; added per-quote jitter.
* **A weak test** (`<= 0.5 + 2`) is now exact (`<= 0.5`).

## Findings worth defending in an interview
* Mean PnL alone is misleading: the hedge and inventory skew *lower* mean PnL a little (n.s. for hedge) and cut
  drawdown by 45% / 17x. Judge them by PnL per drawdown.
* The customer model has a real cost when there is no signal (about -360/session): shrinkage matters.
* The governor looks irrelevant for a well-behaved dealer and is decisive for a badly-behaved one (-97k).
* Paired-by-seed comparisons are necessary; unpaired standard errors are 3-10x larger.

## Limits and next steps
Synthetic market; simple rivals; no latency or message-rate model; single product-class mix. Next: adaptive
rivals (self-play), a volume/points objective, calibration against real RFQ logs, and a Rust/NumPy-vectorised
matcher for 1000-session runs.
