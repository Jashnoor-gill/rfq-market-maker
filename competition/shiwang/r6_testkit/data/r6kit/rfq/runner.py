"""Run a submitted Python file in a supervised strategy worker."""
import argparse
import asyncio
import collections
import importlib.util
import json
import multiprocessing
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
import uuid

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from rfq.sdk import Customers, Exchange, quotes_action, trades_action
from rfq.store import encode

CALLBACKS = ("quote", "hedge", "on_market", "on_customer_order", "on_fill", "on_timer",
             "on_customer_result", "on_ack")
KIT_ROOT = str(Path(__file__).resolve().parents[1])
# Large batches are split so each message stays well under the exchange's size limit.
CHUNK = 500
MAX_RECONNECTS = 5


class SessionError(Exception):
    """A problem with the session, not the strategy: refused login, lost exchange, aborted session."""


def find_nonfinite(value, path="result"):
    """Location of the first NaN/inf number in a strategy's output, or None."""
    if isinstance(value, float) and not math.isfinite(value):
        return path
    if isinstance(value, dict):
        for key, item in value.items():
            found = find_nonfinite(item, f"{path}[{key!r}]")
            if found:
                return found
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = find_nonfinite(item, f"{path}[{index}]")
            if found:
                return found
    return None


class StrategyError(Exception):
    """The submitted strategy failed: an exception, a slow call, or invalid output.

    Deliberately not an OSError, so it is never mistaken for a network problem.
    """


def user_traceback():
    """The current exception's traceback without the runner's own frames."""
    kind, value, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if Path(f.filename).resolve() != Path(__file__).resolve()]
    text = "".join(traceback.format_list(frames)) + "".join(traceback.format_exception_only(kind, value))
    return text.rstrip()


def isolate_imports(workdir, bot_dir):
    """Live sessions (--isolate): the bot can import the standard library, numpy, its own folder and
    rfq.sdk, and nothing else of the repository (no organiser configs). rfq.sdk is copied into the
    worker's empty folder as a package of its own, and the repository is taken off sys.path and out of
    sys.modules (only rfq.sdk is left)."""
    sandbox = Path(workdir) / "_kit"
    (sandbox / "rfq").mkdir(parents=True, exist_ok=True)
    (sandbox / "rfq" / "__init__.py").write_text("")
    shutil.copyfile(Path(__file__).with_name("sdk.py"), sandbox / "rfq" / "sdk.py")
    root = Path(KIT_ROOT).resolve()

    def inside_repo(entry):
        try:
            return Path(entry or os.getcwd()).resolve().is_relative_to(root)
        except OSError:
            return False
    sys.path[:] = [str(sandbox), str(bot_dir)] + [e for e in sys.path if e and not inside_repo(e)]
    for name in [n for n in sys.modules if n == "rfq" or n.startswith("rfq.")]:
        del sys.modules[name]


def strategy_worker(pipe, filename, params, workdir, isolate=False):
    try:
        # Submissions may not read files: run in an empty folder, as in the competition.
        if isolate:
            isolate_imports(workdir, Path(filename).resolve().parent)
        elif KIT_ROOT not in sys.path:
            sys.path.insert(0, KIT_ROOT)
        os.chdir(workdir)
        spec = importlib.util.spec_from_file_location("submitted_dealer", filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dealer = module.Dealer(**params)
        pipe.send({"ready": True, "methods": [m for m in CALLBACKS if callable(getattr(dealer, m, None))]})
        while True:
            call = pipe.recv()
            if call is None:
                break
            method, data = call
            actions = []
            exchange, customers = Exchange(actions), Customers(actions)
            callback = getattr(dealer, method, None)
            if callback:
                if method == "quote":
                    returned = quotes_action(callback(data["orders"], data["market"], data["portfolio"]))
                elif method == "hedge":
                    returned = trades_action(callback(data["market"], data["portfolio"]))
                elif method == "on_market":
                    returned = callback(data["market"], data["portfolio"], exchange)
                elif method == "on_customer_order":
                    returned = callback(data["order"], data["market"], customers)
                elif method == "on_fill":
                    returned = callback(data["fill"], data["portfolio"], exchange)
                elif method == "on_timer":
                    returned = callback(data["market"], data["portfolio"], exchange, customers)
                elif method == "on_customer_result":
                    returned = callback(data["result"])
                elif method == "on_ack":
                    returned = callback(data["ack"])
                else:
                    returned = None
                if returned:
                    actions.extend(returned)
            # Explicitly validate before moving data back into the network runner.
            bad = find_nonfinite(actions, "actions")
            if bad:
                raise ValueError(f"{method}() returned a NaN or infinite number ({bad}); "
                                 f"prices and quantities must be finite")
            encode(actions)
            pipe.send({"actions": actions})
    except BaseException:
        try:
            pipe.send({"error": user_traceback()})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        pipe.close()


class Worker:
    def __init__(self, filename, params, timeout=1.0, isolate=False):
        context = multiprocessing.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.workdir = tempfile.mkdtemp(prefix="rfq_bot_")
        self.process = context.Process(target=strategy_worker,
                                       args=(child, filename, params, self.workdir, isolate), daemon=True)
        self.timeout = timeout
        self.process.start()
        child.close()
        try:
            response = self.receive(timeout=10, what="loading the file and Dealer()")
        except BaseException:
            self.close()
            raise
        self.methods = set(response["methods"])

    def receive(self, timeout, what="the call"):
        if not self.pipe.poll(timeout):
            self.close()
            raise StrategyError(f"{what} took longer than {timeout:g} s (the time limit)")
        try:
            result = self.pipe.recv()
        except EOFError:
            self.close()
            raise StrategyError(f"the bot's process exited during {what}") from None
        if "error" in result:
            self.close()
            raise StrategyError(f"{what} raised an exception:\n{result['error']}")
        return result

    def call(self, method, data):
        self.pipe.send((method, data))
        return self.receive(self.timeout, what=f"{method}()")["actions"]

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1)
        self.pipe.close()
        shutil.rmtree(self.workdir, ignore_errors=True)


class DealerRunner:
    def __init__(self, args):
        self.args = args
        self.worker = Worker(str(Path(args.file).resolve()), json.loads(args.params), args.callback_timeout,
                             isolate=getattr(args, "isolate", False))
        self.market, self.portfolio, self.products = None, None, None
        self.pending = {}
        # Latest quote price sent per order this interval; unchanged quotes are not resent.
        self.sent_quotes = {}
        self.hedge_wanted = False
        self.slow_warnings = 0
        self.skipped_updates = 0
        # Customer fills from one match arrive one by one; hedge once, after the last of them.
        self.hedge_after_fills = False
        # Rounds 6-9: set when the exchange halts this dealer (too many max-risk breaches).
        self.halted = False
        self.session_id = None
        self.last_reported_interval = None
        self.running = True
        self.callback_lock = asyncio.Lock()

    def trades_in_flight(self):
        return any(a["type"] in ("trade", "trades") for a in self.pending.values())

    async def callback(self, websocket, method, **data):
        if method not in self.worker.methods or self.halted:
            return
        async with self.callback_lock:
            started = time.monotonic()
            try:
                actions = await asyncio.to_thread(self.worker.call, method, data)
            except StrategyError as exc:
                interval = self.market["interval_id"] if self.market else "?"
                raise StrategyError(f"interval {interval}: {exc}") from None
            elapsed = time.monotonic() - started
        if elapsed > self.worker.timeout / 2 and self.slow_warnings < 5:
            self.slow_warnings += 1
            print(f"[{self.args.id}] SLOW: {method}() took {elapsed:.2f} s (limit {self.worker.timeout:g} s). Prices "
                  f"update every {self.market.get('interval_seconds', 5) / 10:g} s, so your bot will fall behind"
                  + ("; further slow-call warnings are suppressed" if self.slow_warnings == 5 else ""), flush=True)
        if not isinstance(actions, list) or len(actions) > 200:
            raise StrategyError(f"{method}() produced more than 200 actions in one call")
        for action in actions:
            if not isinstance(action, dict) or action.get("type") not in (
                    "quote", "quotes", "trade", "trades", "get_snapshot"):
                raise StrategyError(f"{method}() produced an invalid action: {action!r}")
            action = dict(action)
            if action["type"] == "quote":
                action = {"type": "quotes", "quotes": {action.get("order_id"): action.get("price")}}
            if action["type"] == "trades" and len(action.get("trades") or []) > CHUNK:
                items = action["trades"]
                for start in range(0, len(items), CHUNK):
                    await self.send_action(websocket, {"type": "trades", "trades": items[start:start + CHUNK]})
                continue
            if action["type"] == "quotes":
                if not isinstance(action.get("quotes"), dict):
                    raise StrategyError(f"{method}(): quotes must map order IDs to prices")
                changed = {oid: price for oid, price in action["quotes"].items()
                           if self.sent_quotes.get(oid, ...) != price}
                if not changed:
                    continue
                self.sent_quotes.update(changed)
                keys = list(changed)
                for start in range(0, len(keys), CHUNK):
                    await self.send_action(websocket, {"type": "quotes",
                                                       "quotes": {k: changed[k] for k in keys[start:start + CHUNK]}})
                continue
            await self.send_action(websocket, action)

    async def send_action(self, websocket, action):
        if action["type"] == "quotes":
            action["interval_id"] = self.market["interval_id"]
        elif action["type"] in ("trade", "trades"):
            action["price_version"] = self.market["price_version"]
        action["action_id"] = uuid.uuid4().hex
        self.pending[action["action_id"]] = action
        await websocket.send(encode(action))

    async def quote_and_hedge(self, websocket):
        orders = self.market["active_orders"]
        if orders:
            await self.callback(websocket, "quote", orders=orders, market=self.market,
                                portfolio=self.portfolio)
        await self.hedge(websocket)

    async def hedge(self, websocket):
        # Hedging against positions that in-flight trades will change would double-hedge.
        if self.trades_in_flight():
            self.hedge_wanted = True
            return
        self.hedge_wanted = False
        await self.callback(websocket, "hedge", market=self.market, portfolio=self.portfolio)

    async def accept_market(self, websocket, market, after_match=False):
        if not self.market or self.market["interval_id"] != market["interval_id"]:
            self.sent_quotes = {}
        self.market = {**market, "products": self.products}
        await self.callback(websocket, "on_market", market=self.market, portfolio=self.portfolio)
        for order in market["active_orders"]:
            await self.callback(websocket, "on_customer_order", order=order,
                                market=self.market, portfolio=self.portfolio)
        if after_match:
            # This match's fills follow; hedge once, after the portfolio that ends them.
            orders = self.market["active_orders"]
            if orders:
                await self.callback(websocket, "quote", orders=orders, market=self.market,
                                    portfolio=self.portfolio)
            self.hedge_after_fills = True
        else:
            await self.quote_and_hedge(websocket)

    async def read_inbox(self, websocket):
        """Read messages as fast as they arrive, so a slow strategy can skip stale price updates."""
        try:
            async for raw in websocket:
                self.inbox.append(json.loads(raw))
                self.inbox_ready.set()
        finally:
            self.inbox_closed = True
            self.inbox_ready.set()

    async def messages(self, websocket):
        self.inbox, self.inbox_ready, self.inbox_closed = collections.deque(), asyncio.Event(), False
        reader = asyncio.create_task(self.read_inbox(websocket))
        try:
            while True:
                while not self.inbox:
                    if self.inbox_closed:
                        reader.result()          # re-raise the connection error, if any
                        return
                    self.inbox_ready.clear()
                    await self.inbox_ready.wait()
                yield self.inbox.popleft()
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    def newer_prices_waiting(self):
        return any(item.get("type") in ("prices", "market") for item in self.inbox)

    async def receive(self, websocket):
        async for event in self.messages(websocket):
            kind = event["type"]
            if kind == "snapshot":
                if self.session_id and self.session_id != event["session_id"]:
                    raise SessionError("the exchange restarted with a new session; restart your bot")
                self.session_id = event["session_id"]
                self.products, self.portfolio = event["products"], event["portfolio"]
                # A dealer halted earlier in the session stays halted after a reconnect or restart.
                self.halted = self.halted or bool(event["portfolio"].get("halted"))
                if event["ended"]:
                    self.running = False
                    return
                await self.accept_market(websocket, event["market"])
            elif kind == "market":
                # A new market means a match just happened (or the session is starting).
                await self.accept_market(websocket, event, after_match=self.market is not None
                                         and (event["interval_id"] != self.market["interval_id"]
                                              or event.get("closing")))
            elif kind == "prices":
                if event["price_version"] > self.market["price_version"]:
                    self.market = {**self.market, "prices": event["prices"],
                                   "price_version": event["price_version"]}
                    # Behind? Act only on the newest prices; older updates are just recorded.
                    if self.newer_prices_waiting():
                        self.skipped_updates += 1
                    else:
                        await self.quote_and_hedge(websocket)
            elif kind == "portfolio":
                self.portfolio = event
                if self.last_reported_interval != event["interval_id"]:
                    self.last_reported_interval = event["interval_id"]
                    print(f"[{self.args.id}] PnL={event['pnl']:.4f} customer_trades={event['customer_trades']}", flush=True)
                # The portfolio follows the last fill of a match: positions now include them all.
                if self.hedge_after_fills:
                    self.hedge_after_fills = False
                    await self.hedge(websocket)
            elif kind == "fill":
                # on_fill sees an account snapshot which already reflects the fill.
                if self.portfolio:
                    p = {**self.portfolio, "positions": self.portfolio["positions"].copy()}
                    signed = event["quantity"] if event["side"] == "BUY" else -event["quantity"]
                    p["cash"] -= (signed * event["price"] * self.products[event["product_id"]]["multiplier"]
                                  + event.get("fee", 0.0))
                    p["positions"][event["product_id"]] += signed
                    counter = "customer_trades" if event["source"] == "customer" else "exchange_trades"
                    p[counter] += 1
                    p["equity"] = p["cash"] + sum(
                        q * self.market["prices"][key] * self.products[key]["multiplier"]
                        for key, q in p["positions"].items())
                    p["pnl"] = p["equity"] - (self.portfolio["equity"] - self.portfolio["pnl"])
                    self.portfolio = p
                await self.callback(websocket, "on_fill", fill=event, portfolio=self.portfolio)
                if event["source"] == "customer":
                    self.hedge_after_fills = True
            elif kind == "penalty":
                checkpoint = event.get("checkpoint")
                when = ("at settlement" if checkpoint == "settlement" else
                        f"MAX-RISK BREACH {event.get('breach_count')} in interval {event['interval_id']}"
                        if checkpoint == "max_risk" else f"interval {event['interval_id']}")
                what = event.get("product_id") or f"group {event.get('group_id')}"
                print(f"[{self.args.id}] PENALTY {when} {what}: {event['excess']:g} units beyond "
                      f"limit, charged {event['charge']:.4f}", flush=True)
            elif kind == "halted":
                # Not a failure: the session goes on, the strategy is just not called any more.
                self.halted = True
                print(f"[{self.args.id}] TRADING HALTED: {event.get('message')}", flush=True)
            elif kind in ("customer_result", "customer_results"):
                for item in event.get("results", [event]):
                    result = {"type": "customer_result", **item, "traded": item["winner"] == self.args.id}
                    await self.callback(websocket, "on_customer_result", result=result)
            elif kind == "ack":
                original = self.pending.pop(event.get("action_id"), None)
                # Rejected trades did not execute; the strategy decides again on the next price.
                # A quote racing an interval boundary is expected and needs no report.
                if event["status"] == "rejected" and event.get("code") != "STALE_QUOTE":
                    print(f"[{self.args.id}] REJECT {event.get('code')}: {event.get('message')}", flush=True)
                elif event.get("errors"):
                    print(f"[{self.args.id}] PARTIAL REJECT {event['errors']}", flush=True)
                # Exchange fills of a batch arrive inside its ack; the portfolio already includes them.
                if original and original["type"] == "trades":
                    for execution in event.get("executions", []):
                        await self.callback(websocket, "on_fill", fill=execution, portfolio=self.portfolio)
                await self.callback(websocket, "on_ack", ack=event)
                if (original and original["type"] in ("trade", "trades") and self.hedge_wanted
                        and not self.trades_in_flight()):
                    await self.hedge(websocket)
            elif kind in ("session_end", "session_abort"):
                self.running = False
                if kind == "session_end":
                    result = event["results"].get(self.args.id, {})
                    print(f"[{self.args.id}] FINAL PnL={result.get('pnl', 0):.4f} "
                          f"customer_trades={result.get('customer_trades', 0)}", flush=True)
                    if self.skipped_updates:
                        print(f"[{self.args.id}] NOTE: your bot fell behind and skipped {self.skipped_updates} stale "
                              f"price update(s); quote() and hedge() were called on the newest prices only", flush=True)
                else:
                    raise SessionError(f"the exchange aborted the session: {event['message']}")
                return
            elif kind == "protocol_error":
                raise SessionError(f"the exchange rejected a message: {event['message']}")

    async def timers(self, websocket):
        while self.running:
            await asyncio.sleep(self.args.timer_interval)
            if self.market:
                await self.callback(websocket, "on_timer", market=self.market,
                                    portfolio=self.portfolio)

    async def run(self):
        attempts = 0
        try:
            while self.running:
                tasks = []
                try:
                    async with connect(self.args.url, proxy=None, max_size=4_000_000,
                                       ping_interval=10, ping_timeout=10, close_timeout=1) as websocket:
                        await websocket.send(encode({"type": "hello", "dealer_id": self.args.id,
                                                     "token": self.args.token}))
                        # Verify session identity before replaying ANY old instruction.
                        initial = json.loads(await asyncio.wait_for(websocket.recv(), timeout=5))
                        if initial.get("type") != "snapshot":
                            raise SessionError("the exchange did not send an account snapshot")
                        if self.session_id and initial["session_id"] != self.session_id:
                            raise SessionError("the exchange restarted with a new session; restart your bot")
                        self.session_id = initial["session_id"]
                        # Connected: the retry budget is per outage, not per session.
                        attempts = 0
                        self.products, self.portfolio = initial["products"], initial["portfolio"]
                        # A dealer halted earlier in the session stays halted after a restart.
                        self.halted = self.halted or bool(initial["portfolio"].get("halted"))
                        self.market = {**initial["market"], "products": self.products}
                        if initial["ended"]:
                            self.running = False
                            return
                        # The server withdrew our quotes on disconnect.
                        self.sent_quotes = {}
                        # Replay unacknowledged actions unchanged; server deduplicates.
                        for action in list(self.pending.values()):
                            await websocket.send(encode(action))
                        await self.accept_market(websocket, initial["market"])
                        tasks = [asyncio.create_task(self.receive(websocket))]
                        if "on_timer" in self.worker.methods:
                            tasks.append(asyncio.create_task(self.timers(websocket)))
                        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        for task in done:
                            task.result()
                        if self.running:
                            raise ConnectionError("exchange disconnected")
                except (ConnectionClosed, OSError, ConnectionError) as exc:
                    frame = getattr(exc, "rcvd", None)
                    if frame is not None and frame.code == 1008:
                        # Refused by policy (credentials, duplicate ID, session over): retrying won't help.
                        raise SessionError(frame.reason or "connection refused by the exchange") from None
                    attempts += 1
                    if attempts > MAX_RECONNECTS:
                        if frame is not None and frame.reason:
                            reason = f"the exchange closed the connection ({frame.code} {frame.reason})"
                        elif isinstance(exc, ConnectionRefusedError) or "refused" in str(exc).lower():
                            reason = f"nothing is listening at {self.args.url}: is the exchange running, " \
                                     f"on this port, and has the session not ended?"
                        else:
                            reason = f"the connection kept failing ({exc})"
                        raise SessionError(f"gave up after {MAX_RECONNECTS} attempts: {reason}") from None
                    print(f"[{self.args.id}] connection lost ({type(exc).__name__}: {exc}); reconnecting "
                          f"({attempts}/{MAX_RECONNECTS})", flush=True)
                    await asyncio.sleep(min(0.5 * attempts, 2))
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.worker.close()


def run_dealer(file, dealer_id, token, url="ws://127.0.0.1:8765", params=None,
               callback_timeout=1.0, timer_interval=0.5, isolate=False):
    """Run a strategy file as a dealer until the session ends. Blocks; Ctrl+C stops it."""
    args = argparse.Namespace(file=file, id=dealer_id, token=token, url=url,
                              params=json.dumps(params or {}), callback_timeout=callback_timeout,
                              timer_interval=timer_interval, isolate=isolate)
    try:
        asyncio.run(DealerRunner(args).run())
    except KeyboardInterrupt:
        pass
    except StrategyError as exc:
        print(f"[{dealer_id}] BOT STOPPED: {exc}", flush=True)
        print(f"[{dealer_id}] Your account stays as it is; open positions are settled at the end.", flush=True)
        raise SystemExit(1) from None
    except SessionError as exc:
        hints = {"invalid credentials": "check --id and --token",
                 "dealer already connected": "another runner is already connected with this --id",
                 "session ended": "this session is over; start a new exchange"}
        hint = next((v for k, v in hints.items() if k in str(exc)), "")
        print(f"[{dealer_id}] SESSION PROBLEM: {exc}" + (f" ({hint})" if hint else ""), flush=True)
        raise SystemExit(1) from None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--token", required=True, help="the login token, or - to read it from stdin (live sessions: "
                                                   "keeps it off the process list)")
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--params", default="{}", help="JSON constructor kwargs for the strategy")
    p.add_argument("--callback-timeout", type=float, default=1.0)
    p.add_argument("--timer-interval", type=float, default=0.5)
    p.add_argument("--isolate", action="store_true",
                   help="live sessions: the bot may import only the standard library, numpy, its folder and rfq.sdk")
    args = p.parse_args()
    if args.token == "-":
        args.token = sys.stdin.readline().strip()
    if not 0 < args.callback_timeout < float("inf") or not 0 < args.timer_interval < float("inf"):
        p.error("timeouts must be finite and positive")
    run_dealer(args.file, args.id, args.token, args.url, json.loads(args.params),
               args.callback_timeout, args.timer_interval, args.isolate)


if __name__ == "__main__":
    main()
