# Round 3 submission candidates (2026-10-28)

All three are `r3bots/r3_hybrid.py` with a different `PRESET` line (regenerate with `sh r3bots/make_presets.sh`, then
copy). Each passes the kit pre-flight, reproduces its tuned settings exactly in `sim_r3.py`, and timing is exact.

| File | What | Strong field, held-out sessions 250-449, kappa .85 |
|---|---|---|
| `r3_max_value.py` | **Pick.** Full-exposure follower (cap 150, end 75, cut only in the closing window) + value quoter at high spend | 108 pts, PnL +672, 139 orders, 52k notional |
| `r3_max_pace.py` | Same follower + budget-paced bidder (dual-gradient pacing) at high spend | (tuning set: 108 pts, PnL -55 vs no spend) |
| `r3_rival_fixed_hi.py` | Rival to test against: same follower + fixed heavy subsidy (-0.02 - 0.25/qty per unit), ~330 orders | rival only, not a submission |

Held-out confirmation (sessions 250-449; `results/r3/confirm_*.log`), points out of 200:

| Field | no spend (max_pnl) | value_hi (r3_max_value) | pace / m45 |
|---|---|---|---|
| weak | 100 | 200 | 200 |
| strong | 100 | 108 | 108 |
| sparse | 64 | 164 | 164 |
| strong, kappa .34 | 100 | 108 | 108 |
| arms (rivals = full followers that also buy ~195 orders) | 100 | 81 | 80 |
| strong, 29 real-history windows | 33 | 108 | 108 |
| worst / mean | 33 / 83 | 81 / 128 | 80 / - |

value_hi has the best worst case and mean. Its one loss is the arms field (a fixed_hi-style follower takes the order
and notional ranks; outbidding it would cost ~117 PnL/session). kappa .34: +167/session, eligible. Real history: +398.

Known risk: with no informed signal (kappa 0) every variant has negative round-average PnL (ineligible); spending
makes it worse (value_hi -23 vs no spend).
