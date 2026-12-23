# rfqmm - RFQ market making: simulator, adaptive dealer, ablation harness

A dealer answers customers' **requests for quotes (RFQ)** on a book of derived products. Each product is a
public linear formula over a set of base assets, customers differ in how informed they are, positions have
limits with breach penalties, and several dealers compete for the same flow. This repository is a clean, tested **research framework**: synthetic market, customer/RFQ flow, session simulator,
a modular dealer, rival dealers, and a tournament + ablation harness (`pip install -e .`). Results and the design
write-up are in `docs/`.

It is a **clean-room re-implementation of the approach** that evolved while a ten-person IIT Mandi team worked on
the IMC trading problem at the Inter-IIT Tech Meet (rounds 3-9). It runs on a synthetic market and contains no
organiser data or code.

## The dealer in one picture

```
RFQ flow ──► fair value ──► customer model ──► win-curve optimiser ──► quote
              (formula +      (learned adverse     (maximise p(win)·edge,
               AR(1) gap)      selection per        inventory-risk aware)
                               customer)                     │
positions ◄── hedger (net exposure through the bases) ◄──────┤
limits    ◄── governor (never quote past a limit) ◄──────────┘
```

| Module | What it does |
|---|---|
| `market.py` | base martingales; derived = formula + mean-reverting gap; limits, fees, penalties |
| `customers.py` | informed / dumb / normal customers; sqrt-quantity impact; hidden customer limits |
| `session.py` | multi-dealer RFQ auction, exchange hedging with costs, breach penalties, accounting |
| `fairvalue.py` | expected next price incl. gap reversion |
| `informedness.py` | online, shrunk estimate of each customer's adverse-selection slope |
| `pricing.py` | online-learned win curve; choose the edge that maximises expected value |
| `risk.py` | limit governor (with same-interval reservation), base-netting hedger, trim-to-limit |
| `tournament.py` | seeded leaderboards, paired ablations, impact sweep |

## Install

Requires Python 3.10+ and NumPy (matplotlib only for the report script).

```bash
git clone https://github.com/Jashnoor-gill/rfq-market-maker.git
cd rfq-market-maker
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scriptsctivate
pip install -e ".[dev]"
python -m rfqmm demo
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest                                   # full test suite
python -m rfqmm demo                     # 3-session leaderboard in seconds
python -m rfqmm ablation --seeds 30      # reproduce docs/RESULTS.md
python scripts/make_report.py            # rebuild tables and figures from results/*.csv
```

```python
from rfqmm import MarketMaker, FixedSpreadDealer, Session
field = [MarketMaker("mm"), FixedSpreadDealer("rival", 6.0, hedge=True)]
result = Session(field, seed=7, n_intervals=60, rfq_per_interval=60).run()
print(result.table())
```

## Results (synthetic market, 30 seeded sessions each; full tables in [docs/RESULTS.md](docs/RESULTS.md))

| Variant | PnL vs full (paired, ± SE) | Max drawdown |
|---|---:|---:|
| full dealer | - | 194 |
| − gap-aware fair value | −2,185 ± 106 | 269 |
| − win-curve learning | −5,601 ± 171 | 10 (almost no trades) |
| − customer (informedness) model | −342 ± 92 | 216 |
| − inventory skew | +722 ± 85 | 348 |
| − hedging | +1,367 ± 955 (n.s.) | **3,242** |
| pricing only (no governor/hedge) | −102,239 ± 5,907 | 96,748 (limit-breach penalties) |

Take-aways: the learned win curve and gap-aware fair value carry the PnL; hedging and inventory skew are
**risk controls** (they trade a little mean PnL for far lower drawdown); the customer model only pays when
adverse selection is real (it *costs* ~360 when there is none and gains ~970 at strong impact).
The write-up, including an honest list of what the first version got wrong, is in
[docs/WRITEUP.md](docs/WRITEUP.md).

## Credits and competition archive

The approach comes from the team's competition work (about 670 commits, 26 Oct to 20 Dec 2026). Team members by
commit count: Jashnoor-gill (131), Aditya-mittal21 (115), wrathrager (110), Divyansh-tech-new (93),
mohakkk18-cpu (84), Pranay-1624 (68), DarkMatterCompiler (44), abinvkod (19), DhmalTPS (9). This framework
(`src/rfqmm`, `tests/`, `scripts/`, `docs/`) was written afterwards by Jashnoor-gill. All results here are from a
synthetic market, not competition scores.

[`competition/`](competition/NOTICE.md) holds the team's rounds 3-9 bots and analysis notes plus the problem material
the organiser supplied, as a file snapshot without git history. See its NOTICE for licence and attribution.

## Licence
MIT, see [LICENSE](LICENSE).
