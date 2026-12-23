"""Round 3 offline session driver on the organisers' Round 3 engine (src/rfq, copied unchanged from the IMC Round 3
kit), plus the Round 3 game constants.

The driver mirrors rfq/runner.py's call order: two-tier limits are native in this engine
(Product.interval_max_long/short), customers come from rfq.models.ReplayCustomers (named customer_id, hidden limit
drawn per RFQ), settlement C = A + B.
"""
from __future__ import annotations

import copy
import csv
import itertools
import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE                                                    # src/: holds the rfq package
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))
for _m in [m for m in sys.modules if m == "rfq" or m.startswith("rfq.")]:
    if not str(getattr(sys.modules[_m], "__file__", "")).startswith(str(KIT)):
        del sys.modules[_m]                                   # never mix kits

from rfq.engine import Engine                                 # noqa: E402
from rfq.models import HostConfig, Product, ReplayCustomers, ReplayPrices   # noqa: E402
from rfq.sdk import trades_action                             # noqa: E402
from rfq.settlement import parse_settlement                   # noqa: E402

assert Path(sys.modules["rfq"].__file__).resolve().is_relative_to(KIT.resolve()), "wrong rfq kit imported"

PRODUCTS = ("A", "B", "C")
RULES = {"C": "A + B"}
END_LIMITS = {"A": 50, "B": 50, "C": 25}
PENALTY = {"A": 1.0, "B": 0.5, "C": 1.5}
FEE = {"A": 0.01, "B": 0.01, "C": 0.02}
LIMIT_OFFSET = (0.05, 0.25)
RFQS_PER_INTERVAL = 20
TICKS_PER_INTERVAL = 10
FINAL_WINDOW_TICKS = 3


def rows_needed(intervals):
    return intervals * TICKS_PER_INTERVAL + FINAL_WINDOW_TICKS + 1


def make_config(price_rows, rfq_rows, seed, start_interval=0, limit_offset=LIMIT_OFFSET, limit_multiple=2):
    settlements = {k: parse_settlement(v) for k, v in RULES.items()}
    prices = ReplayPrices(price_rows, settlements, start_row=0)
    products = [Product(p, price_rows[0][p], tick_size=0.01, lot_size=1, max_long=END_LIMITS[p],
                        max_short=END_LIMITS[p], interval_max_long=limit_multiple * END_LIMITS[p],
                        interval_max_short=limit_multiple * END_LIMITS[p], breach_penalty_per_unit=PENALTY[p],
                        fee_per_unit=FEE[p]) for p in PRODUCTS]
    customers = ReplayCustomers(rfq_rows, start_interval=start_interval, limit_offset=tuple(limit_offset))
    return HostConfig(products=products, price_model=prices, customer_model=customers, interval_seconds=5.0,
                      price_ticks_per_interval=TICKS_PER_INTERVAL, final_hedge_seconds=2.0, seed=seed)


# ============================================================ driver (check/sim/driver.py on the R3 kit)
class FastStore:
    """In-memory rfq.store.Store with the same commit() return shape (driver action ids are unique)."""

    def __init__(self):
        self.session_id = "offline"
        self.seq = itertools.count(1)

    def lookup(self, name, action_id):
        return None

    def commit(self, events, accounts=None, action=None):
        return [(r, {**p, "seq": next(self.seq), "session_id": self.session_id}) for r, p in events]

    def close(self):
        pass


class _Seat:
    def __init__(self, name, bot):
        self.name, self.bot = name, bot
        self.market, self.portfolio, self.sent_quotes = None, None, {}
        self.hedge_after_fills = False

    def timed(self, fn, *args):
        return fn(*args)


class Session:
    def __init__(self, config, dealers, intervals=12, record=True):
        self.engine = Engine(config, FastStore())
        self.intervals, self.record = intervals, record
        self.ids = (f"a{i}" for i in itertools.count())
        self.seats = [_Seat(n, b) for n, b in dealers.items()]
        for seat in self.seats:
            self.engine.register(seat.name)
        self.products = {k: asdict(p) for k, p in self.engine.products.items()}
        self.rfq_log, self.tick_log = [], []
        self.paths = {s.name: [] for s in self.seats}

    def _call(self, seat, method, *args):
        fn = getattr(seat.bot, method, None)
        return fn(*args) if callable(fn) else None

    def _send_quotes(self, seat, quotes):
        if not quotes:
            return
        try:
            changed = {str(k): (None if v is None else float(v)) for k, v in quotes.items()
                       if seat.sent_quotes.get(k, ...) != v}
            if not changed:
                return
            seat.sent_quotes.update(changed)
            self.engine.action(seat.name, {"type": "quotes", "quotes": changed,
                                           "interval_id": seat.market["interval_id"], "action_id": next(self.ids)})
        except Exception as ex:                       # malformed output disconnects only this bot
            kill = getattr(seat.bot, "kill", None)
            if kill:
                kill(f"invalid quotes: {type(ex).__name__}: {ex}")

    def _hedge(self, seat):
        try:
            batch = trades_action(seat.timed(seat.bot.hedge, seat.market, seat.portfolio))
            if not batch:
                return
            events = self.engine.action(seat.name, {**batch[0], "price_version": seat.market["price_version"],
                                                    "action_id": next(self.ids)})
        except Exception as ex:
            kill = getattr(seat.bot, "kill", None)
            if kill:
                kill(f"invalid hedge: {type(ex).__name__}: {ex}")
            return
        for _, ev in events:
            if ev["type"] == "portfolio":
                seat.portfolio = ev
            elif ev["type"] == "ack":
                if ev.get("errors"):
                    self._call(seat, "on_reject", ev)
                for execution in ev.get("executions", []):
                    self._call(seat, "on_fill", execution, seat.portfolio)

    def _quote_and_hedge(self, seat):
        orders = seat.market["active_orders"]
        if orders:
            self._send_quotes(seat, seat.timed(seat.bot.quote, copy.deepcopy(orders), seat.market, seat.portfolio))
        self._hedge(seat)

    def _accept_market(self, seat, market, after_match):
        if not seat.market or seat.market["interval_id"] != market["interval_id"]:
            seat.sent_quotes = {}
        seat.market = {**market, "products": copy.deepcopy(self.products)}
        self._call(seat, "on_market_info", seat.market)
        if after_match:
            orders = seat.market["active_orders"]
            if orders:
                self._send_quotes(seat, seat.timed(seat.bot.quote, copy.deepcopy(orders), seat.market, seat.portfolio))
            seat.hedge_after_fills = True
        else:
            self._quote_and_hedge(seat)

    def _tick(self):
        self.engine.tick()
        prices, version = self.engine.prices.copy(), self.engine.price_version
        self._log_prices()
        for seat in self.seats:
            seat.market = {**seat.market, "prices": prices.copy(), "price_version": version}
            self._quote_and_hedge(seat)

    def _log_prices(self):
        eng = self.engine
        if self.record:
            self.tick_log.append({"price_version": eng.price_version, "interval_id": eng.interval_id, **eng.prices})
        sc = eng.config.starting_cash
        for name, acc in eng.accounts.items():
            self.paths[name].append(acc["cash"] + sum(q * eng.prices[k] for k, q in acc["positions"].items()) - sc)

    def _advance(self, final):
        eng = self.engine
        orders, quotes = dict(eng.orders), copy.deepcopy(eng.quotes)
        ref = eng.prices.copy()
        events = eng.advance(final=final)
        self._log_prices()
        results = next((ev["results"] for r, ev in events if ev["type"] == "customer_results"), [])
        if self.record:
            self._record_rfqs(orders, quotes, ref, results)
        for seat in self.seats:
            for target, ev in events:
                if target not in ("*", seat.name):
                    continue
                kind = ev["type"]
                if kind == "market":
                    self._accept_market(seat, ev, after_match=True)
                elif kind == "fill":
                    self._apply_fill(seat, ev)
                    self._call(seat, "on_fill", ev, seat.portfolio)
                elif kind == "customer_results":
                    for item in ev["results"]:
                        self._call(seat, "on_customer_result",
                                   {"type": "customer_result", **item, "traded": item["winner"] == seat.name})
                elif kind == "portfolio":
                    seat.portfolio = ev
                    if seat.hedge_after_fills:
                        seat.hedge_after_fills = False
                        self._hedge(seat)

    def _apply_fill(self, seat, ev):
        if not seat.portfolio:
            return
        mult = {k: (v.get("multiplier") or 1.0) for k, v in self.products.items()}
        p = {**seat.portfolio, "positions": seat.portfolio["positions"].copy()}
        signed = ev["quantity"] if ev["side"] == "BUY" else -ev["quantity"]
        p["cash"] -= signed * ev["price"] * mult.get(ev["product_id"], 1.0) + ev.get("fee", 0.0)
        p["positions"][ev["product_id"]] += signed
        counter = "customer_trades" if ev.get("source") == "customer" else "exchange_trades"
        p[counter] = p.get(counter, 0) + 1
        prices = seat.market["prices"]
        p["equity"] = p["cash"] + sum(q * prices[k] * mult.get(k, 1.0) for k, q in p["positions"].items())
        p["pnl"] = p["equity"] - (seat.portfolio["equity"] - seat.portfolio["pnl"])
        seat.portfolio = p

    def _record_rfqs(self, orders, quotes, ref, results):
        by_id = {r["order_id"]: r for r in results}
        for oid, o in orders.items():
            res = by_id.get(oid, {})
            row = {"interval_id": res.get("interval_id"), "order_id": oid, "customer_id": o.customer_id,
                   "product_id": o.product_id, "side": o.side, "quantity": o.quantity, "ref_price": ref[o.product_id],
                   "winner": res.get("winner"), "win_price": res.get("price")}
            for seat in self.seats:
                row[f"quote_{seat.name}"] = quotes.get(oid, {}).get(seat.name)
            self.rfq_log.append(row)

    def run(self):
        eng = self.engine
        self._log_prices()
        for seat in self.seats:
            seat.portfolio = eng.portfolio(seat.name)
            self._accept_market(seat, eng.market(), after_match=False)
        for k in range(1, self.intervals + 1):
            for _ in range(TICKS_PER_INTERVAL - 1):
                self._tick()
            self._advance(final=(k == self.intervals))
        for _ in range(FINAL_WINDOW_TICKS):
            self._tick()
        events = eng.finish()
        end = next(ev for _, ev in events if ev["type"] == "session_end")
        self.settlement_prices, self.results, self.trades = end["prices"], end["results"], eng.trades
        return self.results


# ============================================================ data
def load_prices(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        miss = [p for p in PRODUCTS if p not in (rd.fieldnames or [])]
        if miss:
            raise ValueError(f"{Path(path).name}: missing columns {miss}")
        rows = [{p: float(r[p]) for p in PRODUCTS} for r in rd]
    if not all(math.isfinite(v) and v > 0 for r in rows for v in r.values()):
        raise ValueError(f"{Path(path).name}: non-positive/non-finite price")
    return rows


def load_rfqs(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
