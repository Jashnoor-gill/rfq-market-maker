"""WebSocket service around the sequential market engine."""
import argparse
import asyncio
import csv
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import time

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from rfq.engine import Engine
from rfq.events import write_events
from rfq.models import HostConfig
from rfq.store import Store, encode


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"number {text[:20]!r} is not finite")
    return value


def load_config(module):
    config = importlib.import_module(module).build()
    if not isinstance(config, HostConfig):
        raise TypeError("organiser module build() must return HostConfig")
    return config


MAX_MESSAGE_BYTES = 4_000_000


class Peer:
    def __init__(self, websocket):
        self.websocket = websocket
        # Generous: a match can send hundreds of fills and results to one dealer at once.
        self.queue = asyncio.Queue(maxsize=100_000)
        self.active = True

    def send(self, event):
        if self.active:
            try:
                self.queue.put_nowait(event)
            except asyncio.QueueFull:
                self.active = False
                asyncio.create_task(self.websocket.close(code=1013, reason="slow consumer"))

    async def pump(self):
        while True:
            await self.websocket.send(encode(await self.queue.get()))


TRADE_COLUMNS = ["trade_no", "time_utc", "interval_id", "price_version", "dealer_id", "counterparty",
                 "order_id", "customer_id", "product_id", "side", "customer_side", "quantity", "price", "notional", "fee",
                 "reference_price", "position_after", "cash_after", "action_id"]


def write_trades(path, trades):
    """Write every executed trade as CSV; side is the dealer's side."""
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRADE_COLUMNS)
        writer.writeheader()
        for trade in trades:
            row = {k: trade[k] for k in TRADE_COLUMNS if k in trade}
            row["time_utc"] = datetime.fromtimestamp(trade["time"], timezone.utc).isoformat(timespec="milliseconds")
            writer.writerow(row)
    temporary.replace(path)


def write_breaches(path, engine):
    """Max-risk breach counts and halts per dealer (Rounds 6-9)."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dealer_id", "breach_count", "halted", "halted_interval"])
        for name in sorted(engine.accounts):
            writer.writerow([name, engine.breaches.get(name, 0), name in engine.halted,
                             engine.halted.get(name, "")])


def leaderboard(results):
    """Format final accounts as a table, best PnL first."""
    header = (f"{'Dealer':<14}{'PnL':>12}{'Cust orders':>13}{'Cust notional':>16}"
              f"{'Exch notional':>16}{'Total notional':>16}{'Fees':>10}{'Penalties':>11}")
    lines = [header, "-" * len(header)]
    for name, r in sorted(results.items(), key=lambda item: -item[1]["pnl"]):
        total = r["customer_notional"] + r["exchange_notional"]
        lines.append(f"{name:<14}{r['pnl']:>12.4f}{r['customer_trades']:>13}"
                     f"{r['customer_notional']:>16,.2f}{r['exchange_notional']:>16,.2f}{total:>16,.2f}"
                     f"{r['fees_paid']:>10.4f}{r['penalties_paid']:>11.4f}")
    lines.append("Total notional includes exchange trades (hedges); customer volume is Cust notional.")
    return "\n".join(lines)


class ExchangeServer:
    def __init__(self, config, host="127.0.0.1", port=8765, rounds=0, output="run",
                 wait_for_dealers=0, start_timeout=60.0):
        self.host, self.port, self.rounds = host, port, rounds
        # Interval 1 starts once this many dealers are connected (or after start_timeout).
        self.wait_for_dealers, self.start_timeout = wait_for_dealers, start_timeout
        self.started = False
        self.start_by = 0.0
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.store = Store(str(self.output / "audit.sqlite"))
        self.engine = Engine(config, self.store)
        self.peers = {}
        self.deadline = self.next_tick = 0
        self.done = asyncio.Event()
        self.ready = asyncio.Event()
        self.failure = None

    def publish(self, events):
        for target, event in events:
            if target == "*":
                for peer in list(self.peers.values()):
                    peer.send(event)
            elif target in self.peers:
                self.peers[target].send(event)

    def schedule_interval(self, now, seconds):
        """Start a quoting (or final hedge) window of the given length."""
        self.deadline = now + seconds
        self.next_tick = now + self.engine.tick_seconds
        # Dealers see wall-clock time; the organiser runs all dealers on synchronised hosts.
        self.engine.closes_at = time.time() + seconds

    def wake_time(self):
        return self.start_by if not self.started else min(self.next_tick, self.deadline)

    def start(self):
        """Start interval 1; re-send its market so every dealer has the real deadline."""
        self.started = True
        self.schedule_interval(time.monotonic(), self.engine.config.interval_seconds)
        print(f"START interval 1 with {len(self.peers)} dealer(s) connected", flush=True)
        self.publish(self.store.commit([("*", self.engine.market())]))

    def step_clock(self):
        if self.done.is_set():
            return
        now = time.monotonic()
        if not self.started:
            if now >= self.start_by:
                self.start()
            return
        try:
            if now >= self.deadline:
                if self.engine.closing:
                    self.publish(self.engine.finish())
                    self.write_results("completed")
                    self.done.set()
                    return
                final = bool(self.rounds and self.engine.interval_id >= self.rounds)
                # Intervals never overlap; a delayed engine doesn't skip matches.
                self.schedule_interval(now, self.engine.config.final_hedge_seconds if final
                                       else self.engine.config.interval_seconds)
                self.publish(self.engine.advance(final=final))
            elif now >= self.next_tick:
                tick, due = self.engine.tick_seconds, self.next_tick
                self.next_tick = max(due + tick, now + tick / 2)
                # The last price move of an interval happens in advance(), at the boundary.
                if self.engine.closing or due < self.deadline - tick / 2:
                    self.publish(self.engine.tick())
        except Exception as exc:
            self.fail(exc)

    def write_results(self, status):
        result = {"session_id": self.store.session_id, "status": status,
                  "interval_id": self.engine.interval_id, "prices": self.engine.prices,
                  "results": {name: self.engine.portfolio(name) for name in self.engine.accounts}}
        if self.failure:
            result["error"] = self.failure
        result["note"] = {"completed": "session completed",
                          "aborted": "session ABORTED by an exchange failure; results are incomplete",
                          "stopped": "session STOPPED early; results are incomplete"}[status]
        target = self.output / "results.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)
        write_trades(self.output / "trades.csv", self.engine.trades)
        if self.engine.events is not None:
            # Price events (Rounds 6-9): the realised events, and what dealers saw.
            write_events(self.output / "events.csv", self.engine.events)
            write_events(self.output / "events_public.csv", self.engine.events, realised=False)
        if self.engine.max_risk_on:
            write_breaches(self.output / "breaches.csv", self.engine)
        print(f"RESULTS {target}", flush=True)
        print(f"TRADES {self.output / 'trades.csv'} ({len(self.engine.trades)} trades)", flush=True)
        if result["results"]:
            if status != "completed":
                print(f"\n*** {result['note']} ***", flush=True)
            print("\n" + leaderboard(result["results"]), flush=True)

    def fail(self, error):
        self.failure = f"{type(error).__name__}: {error}"
        print(f"EXCHANGE FAILURE {self.failure}", flush=True)
        self.publish([("*", {"type": "session_abort", "message": self.failure})])
        self.done.set()
        self.write_results("aborted")

    async def handler(self, websocket):
        peer = Peer(websocket)
        name = None
        pump = None
        try:
            hello = json.loads(await asyncio.wait_for(websocket.recv(), timeout=5))
            if not isinstance(hello, dict) or hello.get("type") != "hello":
                await websocket.close(code=1008, reason="hello required")
                return
            name, token = hello.get("dealer_id"), hello.get("token")
            if not isinstance(name, str) or not isinstance(token, str):
                await websocket.close(code=1008, reason="invalid identity")
                return
            expected = self.engine.config.dealers.get(name)
            if expected is None or not secrets.compare_digest(expected, token):
                await websocket.close(code=1008, reason="invalid credentials")
                return
            if name in self.peers:
                await websocket.close(code=1008, reason="dealer already connected")
                return
            self.step_clock()
            if self.done.is_set():
                await websocket.close(code=1008, reason="session ended")
                return
            self.engine.register(name)
            self.peers[name] = peer
            pump = asyncio.create_task(peer.pump())
            for _, event in self.store.commit([(name, self.engine.snapshot(name))]):
                peer.send(event)
            if not self.started and len(self.peers) >= self.wait_for_dealers:
                self.start()
            window, count = time.monotonic(), 0
            async for raw in websocket:
                self.step_clock()
                if self.done.is_set():
                    continue
                now = time.monotonic()
                if now - window >= 1:
                    window, count = now, 0
                count += 1
                if count > 500:
                    await websocket.close(code=1008, reason="action rate exceeded")
                    break
                try:
                    # NaN/Infinity, and numbers too large to be finite (1e999), are rejected here,
                    # before anything can act on them.
                    message = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
                                         parse_float=finite_float)
                    if not isinstance(message, dict):
                        raise ValueError("JSON object required")
                    events = self.engine.action(name, message)
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    peer.send({"type": "protocol_error", "message": str(exc)})
                    continue
                except Exception as exc:
                    self.fail(exc)
                    break
                self.publish(events)
        except (ConnectionClosed, asyncio.TimeoutError, json.JSONDecodeError):
            pass
        finally:
            if name and self.peers.get(name) is peer:
                self.peers.pop(name, None)
                if not self.done.is_set():
                    self.publish(self.engine.withdraw(name))
            peer.active = False
            if pump:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)

    async def run(self):
        try:
            async with serve(self.handler, self.host, self.port, max_size=MAX_MESSAGE_BYTES,
                             ping_interval=10, ping_timeout=10, close_timeout=1) as server:
                self.port = server.sockets[0].getsockname()[1]
                self.ready.set()
                print(f"READY ws://{self.host}:{self.port} products={len(self.engine.products)}", flush=True)
                if self.wait_for_dealers > 0:
                    self.start_by = time.monotonic() + self.start_timeout
                    # Provisional deadline for early dealers; start() sends the real one.
                    self.engine.closes_at = time.time() + self.start_timeout + self.engine.config.interval_seconds
                    print(f"WAITING for {self.wait_for_dealers} dealer(s), at most {self.start_timeout:g} s", flush=True)
                else:
                    self.started = True
                    self.schedule_interval(time.monotonic(), self.engine.config.interval_seconds)
                while not self.done.is_set():
                    try:
                        # While waiting for dealers, poll so a start() from a new connection takes effect at once.
                        wait = self.wake_time() - time.monotonic() if self.started else 0.02
                        await asyncio.wait_for(self.done.wait(), timeout=max(0.001, wait))
                    except asyncio.TimeoutError:
                        self.step_clock()
                # Let every dealer receive everything queued, including the session end, before closing.
                # A bot that fell behind may still be working through a backlog.
                drain_by = time.monotonic() + 5
                while time.monotonic() < drain_by and any(peer.queue.qsize() for peer in self.peers.values()):
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.2)
        finally:
            if not self.done.is_set():
                self.write_results("stopped")
            self.store.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="r1.r1_exchange", help="Importable exchange config module (r1.r1_exchange ... r9.r9_exchange)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--rounds", type=int, default=0, help="0: run until Ctrl+C")
    p.add_argument("--interval", type=float, default=None)
    p.add_argument("--output", default="run")
    p.add_argument("--wait-for-dealers", default="0",
                   help="start interval 1 when this many dealers are connected ('all' = every registered dealer)")
    p.add_argument("--start-timeout", type=float, default=60.0,
                   help="start anyway after this many seconds of waiting")
    p.add_argument("--seed", type=int, default=None,
                   help="session seed (customers, tie-breaks, random prices); overrides the config's seed. "
                        "Use a different seed for every session of a round")
    args = p.parse_args()
    if args.rounds < 0:
        p.error("rounds must be nonnegative")
    if args.rounds:
        # A demo exchange run by hand publishes the session length it is given (round kits).
        os.environ.setdefault("RFQ_DEMO_INTERVALS", str(args.rounds))
    config = load_config(args.config)
    if args.interval is not None:
        config.interval_seconds = args.interval
    if args.seed is not None:
        config.seed = args.seed
    wait = len(config.dealers) if args.wait_for_dealers == "all" else int(args.wait_for_dealers)
    service = ExchangeServer(config, args.host, args.port, args.rounds, args.output, wait, args.start_timeout)
    # Treat termination like Ctrl+C, so results are still written.
    def interrupt(*_):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    try:
        asyncio.run(service.run())
    except KeyboardInterrupt:
        pass
    if service.failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
