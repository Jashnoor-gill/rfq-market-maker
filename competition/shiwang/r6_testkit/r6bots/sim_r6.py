"""Round 6 sessions in-process on the organisers' R6 engine (copy in data/r6kit), no network, no wall clock.

The engine, price model, customers, events, groups and limits are THEIR code, unmodified: the config comes from
r6.r6_exchange.build() exactly as the demo builds it (env vars RFQ_DEMO_*), or from kit.round_kit.build() with another
hidden-settings module (--hidden). What this file adds is only the network around the engine:
  * the exchange server's clock (rfq/exchange.py): start() re-sends interval 1's market; 9 ticks per interval, the 10th
    move inside advance(); after the final match 3 closing ticks (2 s window at 0.5 s ticks), then finish();
  * one runner per dealer (rfq/runner.py DealerRunner.receive/accept_market/callback, ported line by line) reading an
    inbox in order. R6 needs this rather than a fixed quote/hedge schedule: every exchange trade publishes a `prices`
    update to every dealer (impact), the trading dealer sees it before its own ack (so its hedge is deferred and re-run
    after the ack), a `halted` event stops all calls, 0-RFQ intervals get no quote() call.
  * messages travel as JSON (encode/decode as the wire does) and callback arguments are pickled (as the worker pipe).

Exact for ONE dealer (golden-gated, r6bots/golden_r6.py). With rivals, live arrival order between dealer processes is
nondeterministic (shared impact, shared impact_rng); the sim fixes one order (servers events, then each dealer drains its
inbox in turn), so a field run is a model, not a replay.
Not modelled: late/skipped messages from slow bots (flagged by timing), on_timer (once per update, flagged), trades sent
from on_market/on_fill/on_customer_order (flagged: live they race their own replies, so which price updates the runner
skips depends on wall-clock latency; the gate's offcb case diverged at interval 12 of 40 after the demo skipped 447).

usage (from D:/Inter IIT):
  python r6bots/sim_r6.py --bot r6/r6_participant.py --starts 0,1000,2000 --intervals 80 --jobs 3      (history windows: start rows)
  python r6bots/sim_r6.py --bot <bot> --gen data/r6gen/<set> --starts 0-49 --jobs 8 --variants '{"base":{}, "v":{...}}'
  --field demo (default: the demo's 2 impact_dealer.py opponents) | none | dir:<folder> | spec:<json>;  --hidden <module.py> (live-like hidden settings)
"""
import argparse, collections, copy, filecmp, importlib.util, json, math, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "data" / "r6kit"
ORG = {"kit": ROOT / "r6_rfq_kit" / "kit", "rfq": ROOT / "r6_rfq_kit" / "rfq", "r6": ROOT / "r6"}
for sub, src in ORG.items():                      # the sim and the demo must run the organisers' files, byte for byte
    for f in (src.glob("*.py") if src.is_dir() else ()):  # (a shared test kit has only data/r6kit: nothing to compare)
        assert filecmp.cmp(f, KIT / sub / f.name, shallow=False), f"data/r6kit/{sub}/{f.name} differs from {src / f.name}"
sys.path.insert(0, str(KIT))
from rfq.engine import Engine                     # noqa: E402
from rfq.models import LAST_PRICE, ReplayPrices, add_impact   # noqa: E402
from rfq.sdk import quotes_action, trades_action  # noqa: E402
from rfq.store import encode                      # noqa: E402

TICKS = 10                  # price updates per interval (the 10th inside advance)
CALL_LIMIT_S = 1.0          # runner --callback-timeout
MAX_ACTIONS = 200           # runner.callback: more actions from one call ends the bot
MAX_MSGS = 500              # exchange handler: more than this in a 1 s window closes the connection
CHUNK = 500                 # runner: batches split into messages of at most this many items
CALLBACKS = ("quote", "hedge", "on_market", "on_customer_order", "on_fill", "on_timer", "on_customer_result", "on_ack")
OPPONENT = KIT / "examples" / "impact_dealer.py"     # the R6-9 demo opponent (kit/run_demo.py opponent_list)
# --latency: a deterministic model of the live runner's reaction time. Each callback is a pipe round trip to the bot's
# worker process (~0.3 ms), quote() also pays per RFQ, and every message to or from the exchange ~0.5 ms. Runners work in
# parallel and the exchange serves trades first come, first served (organiser answer 1), so a dealer that trades from
# on_market beats one that trades from hedge() after hundreds of on_customer_result calls.
CALL_S, QUOTE_RFQ_S, NET_S = 0.0003, 0.00003, 0.0005


class FastPrices(ReplayPrices):
    """Their ReplayPrices with exact incremental repricing. An exchange trade on `key` changes only key's own impact, so
    only key (and, for an independent, the formula products built on it) can change price. Those are recomputed with
    ReplayPrices' own expressions; every other price is copied, which equals what row() would recompute bit for bit.
    The engine takes this path because the model has `reprice` (the live price model has it too). Gated in gate_r6.sh."""
    reprice = True

    def _kids(self, key):
        if not hasattr(self, "_kid_map"):
            self._kid_map = {}
            for p, expo in self.exposures.items():
                if self.settlements[p] != LAST_PRICE:
                    for b in expo:
                        self._kid_map.setdefault(b, []).append(p)
        return self._kid_map.get(key, [])

    def _own(self, state, keys):
        own = {}
        for p in keys:
            entries = state["impacts"].get(p)
            if entries is not None:                      # as outstanding_impacts, for these products only
                total = sum(a for a, _ in entries)
                cap = self.caps.get(p)
                own[p] = total if cap is None else max(-cap, min(cap, total))
        return own

    def _need(self, keys):
        need = set(keys)
        for k in keys:
            if self.settlements[k] != LAST_PRICE:
                need.update(self.exposures[k])
        return need

    def impact_position(self, state, key):
        state = self.overlay(state)
        own = self._own(state, self._need([key]))
        return own.get(key, 0.0), self.unimpacted(state, key, own), self.caps.get(key)

    def move_price(self, state, key, factor, half_life=None, prices=None):
        new = self.overlay(state)
        new["impacts"] = add_impact(new["impacts"], key, math.log(factor),
                                    math.inf if half_life is None else float(half_life), self.caps.get(key))
        if prices is None:
            return new, self.row(new)
        keys = [key] + (self._kids(key) if self.settlements[key] == LAST_PRICE else [])
        own = self._own(new, self._need(keys))
        out = dict(prices)
        for k in keys:
            out[k] = self.unimpacted(new, k, own) * math.exp(own.get(k, 0.0))
        return new, out


class MemStore:
    session_id = "mem"

    def commit(self, events, accounts=None, action=None):
        return list(events)

    def lookup(self, *a):
        return None


def build_config(data, rfqs, start, intervals, seed, interval_s=5.0, hidden=None, rfq_mode="history"):
    """The demo's config: run_demo's env vars, then r6_exchange.build() (or round_kit.build with another hidden module),
    then what rfq/exchange.py main() overrides (interval). The seed reaches the engine through RFQ_DEMO_SEED, as in the demo."""
    os.environ.update({"RFQ_DEMO_DATA": str(data), "RFQ_DEMO_RULES": str(KIT / "r6" / "r6_settlement_rules.csv"),
                       "RFQ_DEMO_START": str(start), "RFQ_DEMO_SEED": str(seed), "RFQ_DEMO_PRODUCTS": "{}",
                       "RFQ_DEMO_INTERVALS": str(intervals), "RFQ_DEMO_RFQ_MODE": rfq_mode,
                       "RFQ_DEMO_RFQ_HISTORY": str(rfqs)})
    if hidden is None:
        from r6.r6_exchange import build
        config = build()
    else:
        import r6.r6_exchange as x
        from kit.round_kit import build as build_kit
        spec = importlib.util.spec_from_file_location("hidden_cfg", hidden)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        config = build_kit(KIT / "r6", "r6", x.PRODUCT_SPECS, x.PRODUCT_GROUPS, x.ROUND_INFO, mod)
    config.interval_seconds = interval_s
    config.price_model.__class__ = FastPrices
    return config


_classes = {}


def load_dealer(path, params):
    path = str(Path(path).resolve())
    if path not in _classes:
        spec = importlib.util.spec_from_file_location(f"dealer_{len(_classes)}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _classes[path] = mod.Dealer
    return _classes[path](**params)


def wire(x):
    return json.loads(encode(x))


def nonfinite(v):
    if isinstance(v, float):
        return not math.isfinite(v)
    if isinstance(v, dict):
        return any(nonfinite(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return any(nonfinite(x) for x in v)
    return False


class Runner:
    """rfq/runner.py DealerRunner for one dealer, synchronous; the bot is called in-process with pickled arguments."""

    def __init__(self, sim, name, bot):
        self.sim, self.id, self.bot = sim, name, bot
        self.methods = {m for m in CALLBACKS if callable(getattr(bot, m, None))}
        self.market = self.portfolio = self.products = None
        self.pending, self.sent_quotes = {}, {}
        self.hedge_wanted = self.hedge_after_fills = self.halted = False
        self.inbox = collections.deque()        # (arrival time, event)
        self.vt = 0.0                           # latency mode: this runner's virtual clock (seconds)
        self.dead = None
        self.rejects = self.late = self.skipped = 0
        self.timing = {"max_call_s": 0.0, "slow": 0, "behind": 0, "max_actions": 0, "max_msgs": 0, "msgs": 0,
                       "timer": "on_timer" in self.methods, "max_boundary_s": 0.0, "bslow": 0, "calls": 0, "offcb_trades": 0}
        self.busy, self.msgs, self.win = 0.0, 0, [0.0, 0]
        self.quoted = set()

    # ---- worker ----
    def callback(self, method, **data):
        if method not in self.methods or self.halted or self.dead:
            return
        data = pickle.loads(pickle.dumps(data))     # the worker pipe: the bot never shares objects with the runner
        f = getattr(self.bot, method)
        acts = []
        try:
            from rfq.sdk import Customers, Exchange
            ex, cu = Exchange(acts), Customers(acts)
            t0, c0 = time.perf_counter(), time.thread_time()
            if method == "quote":
                returned = quotes_action(f(data["orders"], data["market"], data["portfolio"]))
            elif method == "hedge":
                returned = trades_action(f(data["market"], data["portfolio"]))
            elif method == "on_market":
                returned = f(data["market"], data["portfolio"], ex)
            elif method == "on_customer_order":
                returned = f(data["order"], data["market"], cu)
            elif method == "on_fill":
                returned = f(data["fill"], data["portfolio"], ex)
            elif method == "on_timer":
                returned = f(data["market"], data["portfolio"], ex, cu)
            elif method == "on_customer_result":
                returned = f(data["result"])
            else:
                returned = f(data["ack"])
            if returned:
                acts.extend(returned)
            if nonfinite(acts):
                raise ValueError(f"{method}() returned a NaN or infinite number")
            acts = pickle.loads(pickle.dumps(acts))
            encode(acts)
            dt = time.perf_counter() - t0
            if self.sim.latency:                 # deterministic reaction time: a pipe round trip per call, quote() per RFQ
                self.vt += CALL_S + (QUOTE_RFQ_S * len(data.get("orders") or ()) if method == "quote" else 0.0)
            if dt > 0.25:                            # slow by the clock: CPU time decides (a busy machine is not the bot)
                dt = min(dt, time.thread_time() - c0)
            self.busy += dt
            tm = self.timing
            tm["calls"] += 1
            tm["max_call_s"] = max(tm["max_call_s"], dt)
            tm["max_actions"] = max(tm["max_actions"], len(acts))
            if dt > CALL_LIMIT_S:
                raise TimeoutError(f"{method}() took {dt:.2f} s (limit {CALL_LIMIT_S:g} s)")
        except Exception as exc:
            return self.die(f"{method}: {type(exc).__name__}: {exc}")
        if method not in ("quote", "hedge") and any(isinstance(x, dict) and x.get("type") in ("trade", "trades") for x in acts):
            self.timing["offcb_trades"] += 1         # live, these race their own replies (wall-clock latency): not exact
        if not isinstance(acts, list) or len(acts) > MAX_ACTIONS:
            return self.die(f"{method}() produced more than {MAX_ACTIONS} actions in one call")
        for action in acts:
            if not isinstance(action, dict) or action.get("type") not in ("quote", "quotes", "trade", "trades", "get_snapshot"):
                return self.die(f"{method}() produced an invalid action: {action!r}")
            action = dict(action)
            if action["type"] == "quote":
                action = {"type": "quotes", "quotes": {action.get("order_id"): action.get("price")}}
            if action["type"] == "trades" and len(action.get("trades") or []) > CHUNK:
                items = action["trades"]
                for s in range(0, len(items), CHUNK):
                    self.send_action({"type": "trades", "trades": items[s:s + CHUNK]})
                continue
            if action["type"] == "quotes":
                if not isinstance(action.get("quotes"), dict):
                    return self.die(f"{method}(): quotes must map order IDs to prices")
                changed = {k: v for k, v in action["quotes"].items() if self.sent_quotes.get(k, ...) != v}
                if not changed:
                    continue
                self.sent_quotes.update(changed)
                keys = list(changed)
                for s in range(0, len(keys), CHUNK):
                    self.send_action({"type": "quotes", "quotes": {k: changed[k] for k in keys[s:s + CHUNK]}})
                continue
            self.send_action(action)

    def die(self, why):                              # runner exits; the exchange withdraws its quotes on disconnect
        if not self.dead:
            self.dead = f"interval {self.sim.engine.interval_id}: {why}"
            self.sim.publish(self.sim.engine.withdraw(self.id))

    def send_action(self, action):
        if self.dead:
            return
        if action["type"] == "quotes":
            action["interval_id"] = self.market["interval_id"]
            self.quoted.update(k for k, v in action["quotes"].items() if v is not None)
        elif action["type"] in ("trade", "trades"):
            action["price_version"] = self.market["price_version"]
        self.sim.aid += 1
        action["action_id"] = f"a{self.sim.aid}"
        self.pending[action["action_id"]] = action
        w = self.win                                 # exchange handler: tumbling 1 s window on the (sim) clock
        if self.sim.clock - w[0] >= 1:
            w[0], w[1] = self.sim.clock, 0
        w[1] += 1
        self.msgs += 1
        self.timing["msgs"] += 1
        if w[1] > MAX_MSGS:
            return self.die(f"action rate exceeded ({w[1]} messages in a 1 s window)")
        self.sim.publish(self.sim.engine.action(self.id, wire(action)), self.vt + NET_S)

    # ---- runner logic ----
    def trades_in_flight(self):
        return any(a["type"] in ("trade", "trades") for a in self.pending.values())

    def quote_and_hedge(self):
        orders = self.market["active_orders"]
        if orders:
            self.callback("quote", orders=orders, market=self.market, portfolio=self.portfolio)
        self.hedge()

    def hedge(self):
        if self.trades_in_flight():
            self.hedge_wanted = True
            return
        self.hedge_wanted = False
        self.callback("hedge", market=self.market, portfolio=self.portfolio)

    def accept_market(self, market, after_match=False):
        if not self.market or self.market["interval_id"] != market["interval_id"]:
            self.sent_quotes = {}
        self.market = {**market, "products": self.products}
        self.callback("on_market", market=self.market, portfolio=self.portfolio)
        for order in market["active_orders"]:
            self.callback("on_customer_order", order=order, market=self.market, portfolio=self.portfolio)
        if after_match:
            orders = self.market["active_orders"]
            if orders:
                self.callback("quote", orders=orders, market=self.market, portfolio=self.portfolio)
            self.hedge_after_fills = True
        else:
            self.quote_and_hedge()

    def connect(self, snapshot):
        self.products, self.portfolio = snapshot["products"], snapshot["portfolio"]
        self.halted = self.halted or bool(snapshot["portfolio"].get("halted"))
        self.market = {**snapshot["market"], "products": self.products}
        self.sent_quotes = {}
        self.accept_market(snapshot["market"])

    def newer_prices_waiting(self):
        return any(item.get("type") in ("prices", "market") for t, item in self.inbox if t <= self.vt)

    def handle(self, event):
        kind = event["type"]
        if kind == "market":
            self.accept_market(event, after_match=self.market is not None
                               and (event["interval_id"] != self.market["interval_id"] or event.get("closing")))
        elif kind == "prices":
            if event["price_version"] > self.market["price_version"]:
                self.market = {**self.market, "prices": event["prices"], "price_version": event["price_version"]}
                if self.newer_prices_waiting():
                    self.skipped += 1
                else:
                    self.quote_and_hedge()
        elif kind == "portfolio":
            self.portfolio = event
            if self.hedge_after_fills:
                self.hedge_after_fills = False
                self.hedge()
        elif kind == "fill":
            if self.portfolio:
                p = {**self.portfolio, "positions": self.portfolio["positions"].copy()}
                signed = event["quantity"] if event["side"] == "BUY" else -event["quantity"]
                p["cash"] -= signed * event["price"] * self.products[event["product_id"]]["multiplier"] + event.get("fee", 0.0)
                p["positions"][event["product_id"]] += signed
                p["customer_trades" if event["source"] == "customer" else "exchange_trades"] += 1
                p["equity"] = p["cash"] + sum(q * self.market["prices"][k] * self.products[k]["multiplier"]
                                              for k, q in p["positions"].items())
                p["pnl"] = p["equity"] - (self.portfolio["equity"] - self.portfolio["pnl"])
                self.portfolio = p
            self.callback("on_fill", fill=event, portfolio=self.portfolio)
            if event["source"] == "customer":
                self.hedge_after_fills = True
        elif kind == "halted":
            self.halted = True
        elif kind in ("customer_result", "customer_results"):
            for item in event.get("results", [event]):
                self.callback("on_customer_result", result={"type": "customer_result", **item, "traded": item["winner"] == self.id})
        elif kind == "ack":
            original = self.pending.pop(event.get("action_id"), None)
            if event["status"] == "rejected" and event.get("code") != "STALE_QUOTE":
                self.rejects += 1                    # runner prints REJECT; run_demo counts one item
            elif event.get("errors"):
                self.rejects += len(event["errors"])  # PARTIAL REJECT: one item per entry
            if event.get("code") in ("STALE_QUOTE", "STALE_PRICE"):
                self.late += 1
            if original and original["type"] == "trades":
                for execution in event.get("executions", []):
                    self.callback("on_fill", fill=execution, portfolio=self.portfolio)
            self.callback("on_ack", ack=event)
            if original and original["type"] in ("trade", "trades") and self.hedge_wanted and not self.trades_in_flight():
                self.hedge()


class Sim:
    """rfq/exchange.py ExchangeServer's clock and publish around their Engine, with Runners as peers."""

    def __init__(self, config, bots, intervals, me_last=False, latency=False):
        self.latency, self.now = latency, 0.0
        self.engine = Engine(config, MemStore())
        self.intervals, self.aid, self.clock = intervals, 0, 0.0
        self.peers = {}
        for name, bot in bots.items():
            self.engine.register(name)
            self.peers[name] = Runner(self, name, bot)
        names = list(self.peers)
        self.order = names[1:] + names[:1] if me_last else names    # me_last: rivals act first on every update (they win races)

    def publish(self, events, at=None):
        at = self.now if at is None else at
        for target, event in events:
            for name, r in self.peers.items():
                if target == "*" or target == name:
                    if not r.dead:
                        r.inbox.append((at, wire(event)))

    def pump(self):
        if self.latency:                         # every runner works in parallel: next is whoever reaches a message first
            rs = [self.peers[n] for n in self.order]
            while True:
                live = [r for r in rs if r.inbox]
                if not live:
                    return
                r = min(live, key=lambda r: max(r.vt, r.inbox[0][0]))   # ties: dealer order (min keeps the first)
                t, ev = r.inbox.popleft()
                r.vt = max(r.vt, t)
                r.handle(ev)
                if r.dead:
                    r.inbox.clear()
        while any(r.inbox for r in self.peers.values()):
            for r in (self.peers[n] for n in self.order):
                while r.inbox:
                    r.handle(r.inbox.popleft()[1])
                    if r.dead:
                        r.inbox.clear()

    def burst(self, boundary=False):
        """At every clock move: close the previous update's work (a burst > 0.5 s means live the bot falls behind)."""
        for r in self.peers.values():
            tm = r.timing
            tm["slow"] += r.busy > 0.25
            tm["behind"] += r.busy > 0.5
            tm["max_msgs"] = max(tm["max_msgs"], r.msgs)
            if boundary:
                tm["max_boundary_s"] = max(tm["max_boundary_s"], r.busy)
                tm["bslow"] += r.busy > 0.25
            r.busy, r.msgs = 0.0, 0

    def timers(self):                                # ponytail: on_timer once per update; live it is wall-clock (0.5 s)
        for r in self.peers.values():
            if r.timing["timer"]:
                r.callback("on_timer", market=r.market, portfolio=r.portfolio)
        self.pump()

    def run(self):
        e = self.engine
        cfg = e.config
        tick = cfg.interval_seconds / cfg.price_ticks_per_interval
        e.closes_at = time.time() + cfg.interval_seconds
        snaps = {n: wire(e.snapshot(n)) for n in self.peers}
        self.publish([("*", e.market())])            # start(): interval 1's market re-sent to every dealer
        for n, r in self.peers.items():
            r.connect(snaps[n])                      # the connect snapshot is handled before the inbox (runner.run)
        self.pump()
        for r in self.peers.values():
            r.busy, r.msgs = 0.0, 0                  # start-up is not on the clock
        for i in range(self.intervals):
            final = e.interval_id >= self.intervals
            for _ in range(cfg.price_ticks_per_interval - 1):
                self.clock += tick
                self.now = self.clock
                self.burst()
                self.publish(e.tick())
                self.pump()
                self.timers()
            self.clock += tick
            self.now = self.clock
            self.burst()
            e.closes_at = time.time() + (cfg.final_hedge_seconds if final else cfg.interval_seconds)
            self.publish(e.advance(final=final))
            self.pump()
            self.timers()
            self.burst(boundary=not final)
        k = 1                                        # closing window: ticks while k * tick < final_hedge_seconds
        while k * tick < cfg.final_hedge_seconds - 1e-9:
            self.clock += tick
            self.now = self.clock
            self.burst()
            self.publish(e.tick())
            self.pump()
            self.timers()
            k += 1
        self.burst()
        e.finish()
        return e


def run_session(bot, params, data, rfqs, start=0, intervals=50, seed=1, field="demo", interval_s=5.0, hidden=None,
                rfq_mode="history", trades=None, me_last=False, diag=False, latency=False):
    """One session; returns ({dealer: result}, engine). dealer_1 = bot."""
    config = build_config(data, rfqs, start, intervals, seed, interval_s, hidden, rfq_mode)
    rows = len(config.price_model.rows)
    need = intervals * TICKS + 3 + 1 + config.round_info["SETTLE_DELAY_INTERVALS"] * TICKS
    assert need <= rows, f"{data}: {rows} rows from {start}, session needs {need} (else prices freeze)"
    if field == "demo":
        rivals = [("impact", OPPONENT, {"seed": seed + i + 2}) for i in range(2)]   # as run_demo: seed + i + 2
    elif field == "none":
        rivals = []
    elif field.startswith("spec:"):                  # json list of {label, path, params}; "seed" in params is offset per session
        rows = json.loads(Path(field[5:]).read_text(encoding="utf-8"))
        rivals = [(r["label"], ROOT / r["path"], {**r.get("params", {}), **({"seed": seed * 100 + i} if "seed" in r.get("params", {}) else {})})
                  for i, r in enumerate(rows)]
    else:
        d = Path(field.split(":", 1)[1])
        rivals = [(p.stem, p, {}) for p in sorted(d.glob("*.py")) if p.resolve() != Path(bot).resolve()]
    bots = {"dealer_1": load_dealer(bot, params)}
    labels = {"dealer_1": "ME"}
    for i, (label, path, prm) in enumerate(rivals):
        bots[f"dealer_{i + 2}"] = load_dealer(path, prm)
        labels[f"dealer_{i + 2}"] = label
    sim = Sim(config, bots, intervals, me_last, latency)
    if diag:                                         # true fair (the customers' reference) of every trade, for decomposition
        pm, orig = sim.engine.config.price_model, sim.engine.fill

        def fill(name, product_id, side, quantity, price, source, **extra):
            out = orig(name, product_id, side, quantity, price, source, **extra)
            st = pm.overlay(sim.engine.price_state)
            sim.engine.trades[-1]["fair"] = pm.unimpacted(st, product_id, {})
            return out
        sim.engine.fill = fill
    e = sim.run()
    if trades is not None:
        trades.extend(e.trades)
    out = {}
    for n, r in sim.peers.items():
        out[n] = {**e.portfolio(n), "label": labels[n], "crash": r.dead, "rejects": r.rejects, "late": r.late,
                  "skipped": r.skipped, "timing": r.timing, "breaches": e.breaches.get(n, 0), "halted_at": e.halted.get(n),
                  "quoted": len(r.quoted)}
    out["_events"] = e.events
    return out, e


def session_seed(seed, k):
    return seed + k


def job(j):
    name, params, k, a = j
    if a["gen"]:
        g = Path(a["gen"])
        data, rfqs, start = g / f"data_{k}.csv", g / f"rfqs_{k}.csv", 0
    else:
        data, rfqs, start = KIT / "r6" / "r6_data.csv", KIT / "r6" / "r6_rfqs.csv", k
    tr = []
    t0 = time.time()
    res, e = run_session(a["bot"], params, data, rfqs, start, a["intervals"], session_seed(a["seed"], k), a["field"],
                         a["interval_s"], a["hidden"], a["rfq_mode"], trades=tr, me_last=a["me_last"], latency=a["latency"])
    events = res.pop("_events")
    me = res.pop("dealer_1")
    me["wall_s"] = time.time() - t0
    me["events"] = events
    me["fills"] = [{x: t[x] for x in ("interval_id", "customer_id", "product_id", "customer_side", "quantity", "price",
                                       "reference_price")} for t in tr if t["dealer_id"] == "dealer_1" and t["counterparty"] == "customer"]
    me["rfqs"] = sum(len(v) for kk, v in e.config.customer_model.by_interval.items()
                     if start // TICKS + 1 <= kk <= start // TICKS + a["intervals"]) if hasattr(e.config.customer_model, "by_interval") else 0
    me["field"] = {n: {x: r[x] for x in ("label", "pnl", "customer_trades", "customer_notional", "penalties_paid",
                                         "breaches", "crash", "timing")} for n, r in res.items()}
    return name, k, me


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", required=True)
    ap.add_argument("--params", default="{}", help="JSON Dealer params shared by every variant (a variant's own keys win)")
    ap.add_argument("--variants", default='{"base":{}}')
    ap.add_argument("--gen", help="r6gen set (data_k.csv, rfqs_k.csv, truth.json); else history windows of r6_data.csv")
    ap.add_argument("--starts", default="0", help="history: start rows (a-b steps by intervals*10); --gen: session numbers")
    ap.add_argument("--intervals", type=int, default=50, help="history windows (max ~296); --gen sets use truth.json")
    ap.add_argument("--prefix", type=int, help="--gen: run only the first N intervals of each session (published as NUM_INTERVALS)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--interval", type=float, default=5.0, help="seconds per interval; impact decay is per second, keep 5")
    ap.add_argument("--hidden", help="hidden-settings module (as r6/hidden_demo_config_r6.py); default the demo's")
    ap.add_argument("--field", default="demo", help="demo | none | dir:<folder> | spec:<json list of {label, path, params}>")
    ap.add_argument("--me-last", action="store_true", help="rivals handle every update before us (they win exchange races)")
    ap.add_argument("--latency", action="store_true", help="runners in parallel with a deterministic reaction-time model "
                    "(CALL_S per callback, QUOTE_RFQ_S per RFQ in quote, NET_S per message); first come, first served")
    ap.add_argument("--rfq-mode", default="history", choices=("history", "zero", "max"),
                    help="as r6_demo.py: replay the RFQ file, no RFQs, or MAX_RFQS_PER_INTERVAL random RFQs every interval")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", help="jsonl: one row per (variant, session)")
    a = ap.parse_args()
    variants = {n: {**json.loads(a.params), **v} for n, v in json.loads(a.variants).items()}
    if a.gen:
        t = json.loads((Path(a.gen) / "truth.json").read_text())
        a.intervals = a.prefix or t["intervals"]
        if t.get("hidden") and (t["sim_seed"] != a.seed or not a.hidden or Path(a.hidden).name != t["hidden"]):
            print(f"** WARNING: this set's customer sides know the events of --hidden {t['hidden']} at --seed {t['sim_seed']}; "
                  f"running with --hidden {a.hidden} --seed {a.seed} gives other events **")
        print(f"{a.gen}: {t['sessions']} sessions x {t['intervals']} intervals")
    if "-" in a.starts:
        lo, hi = map(int, a.starts.split("-"))
        starts = list(range(lo, hi + 1, 1 if a.gen else a.intervals * TICKS))
    else:
        starts = [int(s) for s in a.starts.split(",")]
    args = dict(bot=str(Path(a.bot).resolve()), gen=a.gen and str(Path(a.gen).resolve()), intervals=a.intervals,
                seed=a.seed, field=a.field, interval_s=a.interval, hidden=a.hidden and str(Path(a.hidden).resolve()),
                rfq_mode=a.rfq_mode, me_last=a.me_last, latency=a.latency)
    jobs = [(n, p, k, args) for k in starts for n, p in variants.items()]
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for name, k, r in ex.map(job, jobs):
            rows[(name, k)] = r
            if out:
                out.write(json.dumps({"variant": name, "session": k, **r}) + "\n")
                out.flush()
            print(f"  {name:>10} s{k}: pnl {r['pnl']:+10.1f} orders {r['customer_trades']:5d} pen {r['penalties_paid']:8.1f} "
                  f"breaches {r['breaches']}{' HALTED@' + str(r['halted_at']) if r['halted_at'] else ''} "
                  f"wall {r['wall_s']:.0f}s" + (f"  CRASH {r['crash']}" if r["crash"] else ""), flush=True)
    print(f"{len(rows)} sessions in {time.time() - t0:.0f}s")
    summary(variants, starts, rows)
    field_table(variants, starts, rows)
    cust_table(variants, starts, rows)
    timing_table(variants, starts, rows)


def summary(variants, starts, rows):
    import numpy as np
    base = next(iter(variants))
    print(f"\n{'variant':>12} {'n':>4} {'pnl':>10} {'se':>8} {'orders':>7} {'notional':>11} {'fees':>8} {'pen':>8} {'brch':>5} {'halt':>4}"
          f"   paired d_pnl vs {base}: mean se wins")
    for name in variants:
        r = [rows[(name, k)] for k in starts if (name, k) in rows]
        if not r:
            continue
        pn = np.array([x["pnl"] for x in r])
        line = (f"{name:>12} {len(r):4d} {pn.mean():+10.1f} {pn.std(ddof=1) / len(r) ** .5 if len(r) > 1 else 0:8.1f} "
                f"{np.mean([x['customer_trades'] for x in r]):7.1f} {np.mean([x['customer_notional'] for x in r]):11.0f} "
                f"{np.mean([x['fees_paid'] for x in r]):8.1f} {np.mean([x['penalties_paid'] for x in r]):8.1f} "
                f"{np.mean([x['breaches'] for x in r]):5.1f} {sum(bool(x['halted_at']) for x in r):4d}")
        if name != base:
            d = np.array([rows[(name, k)]["pnl"] - rows[(base, k)]["pnl"] for k in starts if (name, k) in rows and (base, k) in rows])
            line += f"   {d.mean():+9.1f} {d.std(ddof=1) / len(d) ** .5 if len(d) > 1 else 0:7.1f} {(d > 0).sum()}/{len(d)}"
        print(line)


def points(teams):
    """PDF rules on round averages {team: (pnl, orders, notional)}: only pnl > 0 teams score; ((N - r) / N)^2 * P."""
    n = len(teams)
    elig = {t: v for t, v in teams.items() if v[0] > 0}
    out = {t: [0.0, 0.0, 0.0] for t in teams}
    for i, prize in ((0, 100), (1, 50), (2, 50)):
        pool = {t: v[i] for t, v in elig.items() if i == 0 or v[1] >= 1}
        for t, v in pool.items():
            r = sum(x > v for x in pool.values())
            out[t][i] = ((n - r) / n) ** 2 * prize
    return out


def field_table(variants, starts, rows):
    import numpy as np
    for name in variants:
        r = [rows[(name, k)] for k in starts if (name, k) in rows]
        if not r or not r[0]["field"]:
            continue
        acc = {"ME": [[x["pnl"], x["customer_trades"], x["customer_notional"]] for x in r]}
        for x in r:
            for dn, v in x["field"].items():
                acc.setdefault(f"{v['label']}:{dn}", []).append([v["pnl"], v["customer_trades"], v["customer_notional"]])
        avg = {t: np.mean(v, axis=0) for t, v in acc.items()}
        pts = points({t: tuple(v) for t, v in avg.items()})
        print(f"\n[{name}] field round averages ({len(r)} sessions; points among {len(avg)} teams)")
        for t, v in sorted(avg.items(), key=lambda kv: -kv[1][0]):
            p = pts[t]
            print(f"  {t:>24}: pnl {v[0]:+10.1f}  orders {v[1]:7.1f}  notional {v[2]:11.0f}   pts {sum(p):6.1f} ({p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f})")


def cust_table(variants, starts, rows):
    """Our fills by customer: count, mean edge vs the screen at the match (bp, + = we charged)."""
    import numpy as np
    for name in variants:
        f = [x for k in starts if (name, k) in rows for x in rows[(name, k)]["fills"]]
        if not f:
            continue
        by = collections.defaultdict(list)
        for x in f:
            sg = 1 if x["customer_side"] == "BUY" else -1    # customer BUY = we sold
            by[x["customer_id"]].append(sg * (x["price"] - x["reference_price"]) / x["reference_price"] * 1e4)
        print(f"\n[{name}] our fills by customer (edge bp vs screen at the match, + = we charged): "
              + "  ".join(f"{c} {len(v)} {np.mean(v):+.1f}" for c, v in sorted(by.items())))


def timing_table(variants, starts, rows):
    for name in variants:
        tm = [rows[(name, k)]["timing"] for k in starts if (name, k) in rows]
        if not tm:
            continue
        mx = max(t["max_call_s"] for t in tm)
        behind = sum(t["behind"] > 0 for t in tm)
        slow = sum(t["slow"] > 0 for t in tm)
        mm = max(t["max_msgs"] for t in tm)
        offcb = sum(t["offcb_trades"] > 0 for t in tm)
        ok = not behind and not tm[0]["timer"] and mx < CALL_LIMIT_S / 4 and mm <= 250 and not offcb
        print(f"timing {name:>12}: max call {mx * 1000:.0f} ms; sessions with a >0.25 s burst {slow}, behind {behind}; "
              f"max msgs/update {mm}; interval start max {max(t['max_boundary_s'] for t in tm) * 1000:.0f} ms"
              + ("   (exact)" if ok else "   ** NOT EXACT: confirm with run_r6.py (real demo)"
                 + (f"; trades from non-hedge callbacks in {offcb} sessions" if offcb else "") + " **"))


if __name__ == "__main__":
    main()
