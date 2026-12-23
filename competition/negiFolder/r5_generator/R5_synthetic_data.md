# R5 synthetic data generator (v0.1): method log
Package: `gen_r5.py` (generator), `common.py` (loader and expanded formulas from the R5 files in `r5/`), `calibrate.py` (how every constant was fitted), `validate.py` (generated vs history), `make_sets.py` / `check_sets.py`. Light-tested only (see section 6).

## 1. Design: RFQs first, causal overlay (no look-ahead)
R4 had two generators: D (noise skeleton + RFQ stream, then an additive customer overlay on the base prices) and A (prices first, informed customers pick sides by looking at the realised future). R5 keeps only D. Reason: the history shows no pre-RFQ drift and the move starts at the RFQ, so the causal order is RFQ -> price; a look-ahead generator can only reproduce first-order statistics and adds nothing a bot can use.
Per session: draw the RFQ stream (customer uniform over the 12 ids, product uniform over 300, side 50/50, quantity uniform {2,4,10}, `n_rfq` per interval, default 150); draw independent base noise (50 bases, geometric, relative vol per base from the history); at each interval start every informed RFQ adds, to the bases of its product, a push that builds with a per-customer kernel from that row on; derived products = formula on direct constituents + constant + `rand` midpoint + an independent AR(1) gap; the session starts at the history's row-0 prices; 100 intervals x 10 updates + 1 start row + 3 final-window rows = 1004 rows. Paired scenarios reuse the same random numbers (common random numbers), so a stress set differs from its baseline only in one knob.

## 2. What was calibrated from the R5 history (all in `calibrate.py`)
| item | value | evidence |
|---|---|---|
| relative vol per base | 0.19%-0.49% per update (median 0.33%) | history, per base |
| edge-gap sd | max(0.05, 5 bp of price) | fitted 4.9 bp, cv 6.6% |
| gap AR(1) rho | 0.933 | median of 250 products (R4: 0.931) |
| RFQ stream | uniform customer, product, 50/50 side, qty thirds | history: 100/interval, BUY 50.3%, qty 33.3/33.5/33.2%, 85.1 distinct products per interval (uniform predicts 85.6) |
| informed customers | smart TC8R BL2Y PG1H UD5M; dumb YK3S VN9G MW1V XF7A; normal EK6B JH4X LR8E QS3Z | sections 3f and 3k of R5_ANALYSIS.md |
| plateau (average RFQ, vol units) | 0.46; Weibull kernel tau 10, k 1.6 (fast) | pooled fit of the six solid customers |
| kernel per customer | fast (six solid customers), medium (UD5M: tau 20, k 1.3, plateau 0.91x), slow (XF7A: tau 45, k 3, plateau 0.83x) | per-customer aligned moves at h10/20/30/40/60: UD5M .15/.27/.36/.35/.44, XF7A .05/.05/.10/.25/.36 |
| same strength inside a class | TC8R, BL2Y, PG1H equal; YK3S, VN9G, MW1V equal (plateau about the same for all eight informed customers) | section 3k: p 0.20 and 0.76 |
| size effect | push proportional to lots, mean over {2,4,10} kept at 1 (`qty_exp`=1) | history h20 by qty 2/4/10: .12/.46/.99; proportional predicts .20/.39/.99 |
| price tilt | base/low/mid/high third x 0.80/0.82/0.99/1.31 | raw h20 .31/.34/.52/.85, half-shrunk toward the pooled .53 (as in R4); thirds cut at derived price 487 / 1993 |
| allocation over bases | by formula weight (`alloc`=weight) | R3 live and R4 history evidence; NOT re-tested on R5 (`alloc_var` stress) |
| base autocorrelation | AR(1) 0.01 per update on base returns | history VR10 1.02 / VR50 1.08 (full path), windows 1.02 / 1.01; real in the file, not tradable |
| jitter tiers | R4 v0.5.3 tiers (none/tiny/mild) | R1/R2 live; no R5 live data |

## 3. What is new vs the R4 generator
- 300 products / 50 bases, depth up to 12; 150 RFQs per interval (`rfq_100` = history density).
- Per-customer kernels: the effect builds from RFQ creation, about half done at the match (9 updates), plateau by 20-30 updates (R4: tau 45, plateau by 100). UD5M and XF7A are slow, not weak (section 3k).
- No look-ahead dataset.
- Small positive base autocorrelation (`base_ar`).
- New stresses for an unlabelled roster: `flip_TC8R` (a smart customer behaves dumb), `promote_EK6B` (a normal customer becomes smart), `weak_normals` (QS3Z and JH4X weakly smart), `all_fast`, `no_base_ar`, `base_ar_x2`, `rfq_100`, plus the R4 ladder (informed_low/high, drift_zero/inverted/x2, qty_flat/half, alloc_var, adverse_vol/gap/combined, homogeneous_amp, dumb_not_dumb_0).
- Removed: look-ahead generator A, the stack_cap option, the qty "full" alias.

## 4. Validation (12 baseline sessions, seeds 5000-5011; full table in `validation_baseline_12.txt`)
Matches the history within noise: relative vol, gap sd by depth (0.133 / 0.789 / 2.72 / 18.6 vs 0.137 / 0.813 / 2.67 / 19.2 at depth 1 / 3-4 / 7-8 / 11-12), gap rho (0.927 vs 0.933), solid-customer aligned move at h5/10/20 (0.119 / 0.275 / 0.449 vs 0.137 / 0.274 / 0.526 full path, 0.12 / 0.28 / 0.44 windows), hit rate at h20 (0.538 vs 0.54), UD5M and XF7A timing. Roster-shift checks (6 sessions): TC8R aligned h20 +0.50 baseline, -0.45 under `flip_TC8R`, +0.02 under `drift_zero`; EK6B +0.08 baseline, +0.53 under `promote_EK6B`.
Known differences: (1) the expensive third carries a smaller effect than the history (0.58 vs 0.73 in 1004-row windows, 0.85 full path): half-shrunk on purpose. (2) the edge-gap sd is 4% above the history. (3) The history is one path; calibration error on the plateau is about +-0.1 vol (`informed_low/high` cover it). (4) VR50 in 1004-row windows is noisy (history windows 1.01 / 0.96 / 1.05).

## 5. NOT in the files (supplied by the exchange at run time)
Customer hidden limit (the demo draws an absolute U(0.05, 0.25): unrepresentative on expensive products, see the open question to the organisers), `rand(lo,hi)` draws (the kit settlement parser cannot read them; use `r5_settlement_rules_mid.csv`, which replaces each by its midpoint), fees, limits, penalties, rival quotes. No PnL is stored.

## 6. Status and what to run locally
Tested here: schema (kit `ReplayPrices` / `ReplayCustomers` load a generated session), 13-session tiny set (`check_sets.py`: no problems, about 0.6 s per session), validation on 12 sessions, roster-shift knobs. NOT tested: a bot run through the kit exchange on generated sessions; a full set; the paired-scenario knob ratios (pilot) at many sessions.
Use with the demo (from the kit folder):
`RFQ_DEMO_DATA=<s>/r5_data.csv RFQ_DEMO_RFQ_HISTORY=<s>/r5_rfqs.csv RFQ_DEMO_RULES=<sets>/r5_settlement_rules_mid.csv python r5/r5_demo.py --bot <bot.py> --rfqs 150`
