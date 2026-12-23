# Inter IIT IMC Quant Challenge 2026: participant kit

Everything you need to build and test a dealer bot locally.

| Read | For |
| --- | --- |
| **[Inter IIT IMC Quant Challenge.md](Inter%20IIT%20IMC%20Quant%20Challenge.md)** | the challenge, round dates, round format, submission format, scoring |
| **[PARTICIPANTS.md](PARTICIPANTS.md)** | the technical guide: how sessions run, your bot's interface, data formats, rules |

## Quick start

You need Python 3.12 or later. Submissions run on Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate                       # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

cp r1/r1_participant.py myteam_round1.py        # start from the baseline bot
python r1/r1_demo.py --bot myteam_round1.py    # check it, then run a full demo session

cp r2/r2_participant.py myteam_round2.py        # Round 2: products A-E
python r2/r2_demo.py --bot myteam_round2.py

cp r3/r3_participant.py myteam_round3.py        # Round 3 (r4/, r5/ the same way)
python r3/r3_demo.py --bot myteam_round3.py

cp r6/r6_participant.py myteam_round6.py        # Round 6 (r7/, r8/, r9/ the same way); read r6/note.md first
python r6/r6_demo.py --bot myteam_round6.py
```

**Useful variations:**

```bash
python r1/r1_demo.py --bot myteam_round1.py --check-only             # pre-flight check only, a few seconds
python r1/r1_demo.py --bot myteam_round1.py --seed 7 --start-row 600 # other RFQs and another stretch of prices
python r1/r1_demo.py --bot myteam_round1.py --rfqs 100               # the RFQ load of later rounds
python r1/r1_demo.py --help                                          # every option
python r6/r6_demo.py --bot myteam_round6.py --rfq-mode zero          # Rounds 6-9: an interval with no RFQs
python r6/r6_demo.py --bot myteam_round6.py --rfq-mode max           # Rounds 6-9: MAX_RFQS_PER_INTERVAL RFQs every interval
```

The demo replays the same data every run, so a result on rows you tuned on is in-sample. See PARTICIPANTS.md §2 and §11 for testing your bot honestly.

## Contents

| Path | What it is |
| --- | --- |
| `r1/r1_participant.py` | Round 1 baseline bot and template; fill in the marked sections |
| `r1/r1_demo.py` | development simulator for Round 1: pre-flight checks your bot, then runs a session against example opponents |
| `r1/r1_exchange.py` | Round 1 demo exchange: replays `r1_data.csv`, settles with `r1_settlement_rules.csv` |
| `r1/r1_data.csv`, `r1/r1_settlement_rules.csv` | Round 1 data release |
| `r1/sessions/` | published Round 1 results: prices, RFQs, trades, settlement and PnL for each of the 100 sessions, plus `total_pnl.csv` |
| `r2/` | the same for Round 2 (products A-E): `r2_participant.py`, `r2_demo.py`, `r2_exchange.py`, `r2_data.csv`, `r2_settlement_rules.csv` |
| `r3/`, `r4/`, `r5/` | the same for Rounds 3–5 (Round 3: products A-C), plus `rN_rfqs.csv`: the customer RFQs of the history, with a `customer_id` per RFQ |
| `r6/`, `r7/`, `r8/`, `r9/` | Rounds 6–9 (products `A001`–`A300`, `K001`–`K300`, `M001`–`M300`, `T001`–`T300`): the same files plus `rN_events.csv` (the history's price events), `note.md` (what changed; read it first) and `hidden_demo_config_rN.py` (**made-up** stand-ins for the hidden settings, so the demo can run) |
| `kit/` | the simulator and replay exchanges shared by the round folders (`round_kit.py`: the Rounds 6–9 demo exchange) |
| `examples/dealer.py` | baseline opponent used by the simulator |
| `rfq/sdk.py` | helpers you may import: `round_quote`, `round_lot`; Rounds 6–9: impact (`impact_fill_price`, ...), `price_events`, `round_info`, `intervals_left`, `risk_groups`, `group_position`, `breach_count` |
| `rfq/` (everything else) | runner and local exchange used by the simulator; your bot doesn't import these |
| `requirements.txt`, `environment.json` | the pinned packages and the submission contract (limits, allowed imports) |

**Messages you may see:**

| Message | Meaning |
| --- | --- |
| `✗` during pre-flight | your file breaks a rule or would be rejected; the line says what to fix |
| `SLOW:` | a call took more than half its time limit |
| `BOT STOPPED:` | your bot raised, exited, or took longer than 1 s; its traceback follows |
| `SESSION PROBLEM:` | a connection or login problem, e.g. a wrong port or token, or the session already ended |

Need a Python module that isn't in the environment? Ask the organisers (see the challenge document).
