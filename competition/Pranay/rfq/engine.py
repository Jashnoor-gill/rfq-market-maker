"""Authoritative, sequential market engine, independent of networking."""
import copy
from dataclasses import asdict
from decimal import Decimal
import math
import random
import time

MAX_BATCH = 1000
RESERVED_NAMES = {"CONSTANT", "LAST_PRICE"}


class Reject(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Reject("INVALID", f"{label} must be a number")
    try:
        n = float(value)
    except OverflowError:
        raise Reject("INVALID", f"{label} is too large") from None
    if not math.isfinite(n) or n <= 0:
        raise Reject("INVALID", f"{label} must be finite and positive")
    return n


def increment_ok(value, increment):
    return Decimal(str(value)) % Decimal(str(increment)) == 0


class Engine:
    def __init__(self, config, store):
        self.config, self.store = config, store
        ids = [p.product_id for p in config.products]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("product IDs must be nonempty and unique")
        self.products = {p.product_id: p for p in config.products}
        for p in config.products:
            if not isinstance(p.product_id, str) or not p.product_id:
                raise ValueError("product IDs must be strings")
            if p.product_id.upper() in RESERVED_NAMES:
                raise ValueError(f"{p.product_id!r} is reserved and cannot be a product name")
            if not isinstance(p.tradable_against_exchange, bool):
                raise ValueError(f"{p.product_id}: tradable_against_exchange must be true or false")
            for field in ("initial_price", "tick_size", "lot_size", "multiplier"):
                positive(getattr(p, field), field)
            for field in ("max_long", "max_short", "interval_max_long", "interval_max_short",
                          "breach_penalty_per_unit", "fee_per_unit", "fee_rate"):
                value = getattr(p, field)
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                          or not math.isfinite(value) or value < 0):
                    raise ValueError(f"{p.product_id}: {field} must be a finite nonnegative number")
        if config.penalty_checkpoints not in ("interval", "settlement"):
            raise ValueError("penalty_checkpoints must be 'interval' or 'settlement'")
        positive(config.interval_seconds, "interval_seconds")
        positive(config.starting_cash, "starting_cash")
        if type(config.price_ticks_per_interval) is not int or config.price_ticks_per_interval < 1:
            raise ValueError("price_ticks_per_interval must be a positive integer")
        if type(config.max_trade_lag_versions) is not int or config.max_trade_lag_versions < 0:
            raise ValueError("max_trade_lag_versions must be a nonnegative integer")
        if not math.isfinite(config.final_hedge_seconds) or config.final_hedge_seconds < 0:
            raise ValueError("final_hedge_seconds must be finite and nonnegative")
        self.price_rng = random.Random(config.seed)
        self.customer_rng = random.Random(config.seed + 1)
        self.tie_rng = random.Random(config.seed + 2)
        self.price_state, prices = config.price_model.initialise(self.products, self.price_rng)
        self.prices = self.validate_prices(prices)
        self.interval_id = 1
        self.price_version = 1
        self.customer_state = None
        self.customer_state, self.orders = self.generate_orders(self.prices, self.customer_state, 1)
        self.quotes = {}
        self.accounts = {}
        # Every executed trade, customer and exchange, in execution order (written to trades.csv).
        self.trades = []
        # Wall-clock (epoch seconds) when submissions close; set by the network service.
        self.closes_at = None
        self.closing = False
        self.ended = False
        self.store.commit([("*", {"type": "session_config", "products": [asdict(p) for p in config.products],
                                  "interval_seconds": config.interval_seconds, "seed": config.seed,
                                  "price_ticks_per_interval": config.price_ticks_per_interval,
                                  "max_trade_lag_versions": config.max_trade_lag_versions,
                                  "final_hedge_seconds": config.final_hedge_seconds})])

    @property
    def tick_seconds(self):
        return self.config.interval_seconds / self.config.price_ticks_per_interval

    def validate_prices(self, prices):
        if not isinstance(prices, dict) or set(prices) != set(self.products):
            raise ValueError("price model must return exactly every product ID")
        return {key: positive(value, f"price[{key}]") for key, value in prices.items()}

    def step_prices(self):
        state, prices = self.config.price_model.step(
            copy.deepcopy(self.price_state), self.tick_seconds, self.price_rng)
        return state, self.validate_prices(prices)

    def generate_orders(self, prices, state, interval_id):
        next_state, orders = self.config.customer_model.generate(
            interval_id, {"prices": prices.copy(), "interval_id": interval_id,
                          "products": {k: asdict(p) for k, p in self.products.items()}},
            state, self.customer_rng,
        )
        result = {}
        for order in orders:
            if not isinstance(order.order_id, str) or not order.order_id or order.order_id in result:
                raise ValueError("customer order IDs must be nonempty and unique within an interval")
            if order.product_id not in self.products or order.side not in ("BUY", "SELL"):
                raise ValueError("invalid customer product or side")
            if type(order.expires_interval) is not int or order.expires_interval != interval_id:
                raise ValueError("this version uses one-interval customer orders")
            positive(order.quantity, "customer quantity")
            if not increment_ok(order.quantity, self.products[order.product_id].lot_size):
                raise ValueError("customer quantity violates product lot size")
            if order.reservation_price is not None:
                positive(order.reservation_price, "reservation price")
            if order.limit_offset is not None and (not math.isfinite(order.limit_offset) or order.limit_offset < 0):
                raise ValueError("customer limit_offset must be finite and nonnegative")
            result[order.order_id] = order
        return next_state, result

    def register(self, name):
        if name not in self.accounts:
            self.accounts[name] = {"cash": self.config.starting_cash,
                                   "positions": {key: 0.0 for key in self.products},
                                   "customer_trades": 0, "exchange_trades": 0,
                                   # Gross traded value: sum of quantity * price * multiplier.
                                   "customer_notional": 0.0, "exchange_notional": 0.0,
                                   "fees_paid": 0.0, "penalties_paid": 0.0}
            self.store.commit([], {name: self.accounts[name]})

    def portfolio(self, name):
        account = self.accounts[name]
        equity = account["cash"] + sum(q * self.prices[key] * self.products[key].multiplier
                                         for key, q in account["positions"].items())
        if not math.isfinite(equity):
            raise ValueError("portfolio valuation is non-finite")
        return {"type": "portfolio", **copy.deepcopy(account), "equity": equity,
                "pnl": equity - self.config.starting_cash, "interval_id": self.interval_id,
                "price_version": self.price_version}

    def market(self):
        return {"type": "market", "interval_id": self.interval_id,
                "price_version": self.price_version, "prices": self.prices.copy(),
                "interval_seconds": self.config.interval_seconds, "closes_at": self.closes_at,
                "closing": self.closing,
                "active_orders": [o.public() for o in self.orders.values()]}

    def price_update(self):
        return {"type": "prices", "interval_id": self.interval_id,
                "price_version": self.price_version, "prices": self.prices.copy()}

    def snapshot(self, name):
        return {"type": "snapshot", "session_id": self.store.session_id,
                "products": {k: asdict(p) for k, p in self.products.items()},
                "market": self.market(), "portfolio": self.portfolio(name), "ended": self.ended}

    def withdraw(self, name):
        for quotes in self.quotes.values():
            quotes.pop(name, None)
        return self.store.commit([("*", {"type": "dealer_disconnected", "dealer_id": name})])

    def excess(self, product_id, position, checkpoint="interval"):
        """Units by which a position is beyond its long or short limit (0 if within).

        "interval" uses the during-session limits, "settlement" the end-of-session limits.
        """
        max_long, max_short = self.products[product_id].limits(checkpoint)
        over = position - max_long if max_long is not None else 0.0
        under = -max_short - position if max_short is not None else 0.0
        return max(0.0, over, under)

    def worsens_breach(self, name, product_id, signed):
        """Against the during-session limits; trades that reduce a breach are always allowed."""
        position = self.accounts[name]["positions"][product_id]
        return self.excess(product_id, position + signed) > self.excess(product_id, position) + 1e-12

    def fill(self, name, product_id, side, quantity, price, source, **extra):
        account = self.accounts[name]
        signed = quantity if side == "BUY" else -quantity
        p = self.products[product_id]
        notional = quantity * price * p.multiplier
        fee = quantity * p.fee_per_unit + notional * p.fee_rate if source == "exchange" else 0.0
        new_cash = account["cash"] - signed * price * p.multiplier - fee
        new_quantity = account["positions"][product_id] + signed
        if not math.isfinite(new_cash) or not math.isfinite(new_quantity):
            raise Reject("INVALID", "trade would overflow accounting")
        # Other positions are unchanged and already finite; only the traded one needs checking.
        if not math.isfinite(new_quantity * self.prices[product_id] * p.multiplier):
            raise Reject("INVALID", "trade would overflow portfolio valuation")
        account["cash"] = new_cash
        account["positions"][product_id] = new_quantity
        account["customer_trades" if source == "customer" else "exchange_trades"] += 1
        account["customer_notional" if source == "customer" else "exchange_notional"] += notional
        account["fees_paid"] += fee
        self.trades.append({
            "trade_no": len(self.trades) + 1, "time": time.time(), "interval_id": self.interval_id,
            "price_version": self.price_version, "dealer_id": name,
            "counterparty": "exchange" if source == "exchange" else "customer",
            "order_id": extra.get("order_id", ""), "customer_id": extra.get("customer_id", ""),
            "action_id": extra.get("action_id", ""), "product_id": product_id, "side": side,
            "customer_side": ("SELL" if side == "BUY" else "BUY") if source == "customer" else "",
            "quantity": quantity, "price": price, "notional": notional, "fee": fee,
            "reference_price": self.prices[product_id], "position_after": new_quantity,
            "cash_after": new_cash})
        return {"type": "fill", "dealer_id": name, "product_id": product_id,
                "side": side, "quantity": quantity, "price": price, "fee": fee, "source": source,
                "counterparty": "exchange" if source == "exchange" else "customer",
                "interval_id": self.interval_id, "price_version": self.price_version, **extra}

    def set_quote(self, name, oid, price):
        if not isinstance(oid, str) or oid not in self.orders:
            raise Reject("UNKNOWN_ORDER", "unknown customer order")
        if price is None:
            self.quotes.get(oid, {}).pop(name, None)
            return
        price = positive(price, "quote price")
        order = self.orders[oid]
        p = self.products[order.product_id]
        if not increment_ok(price, p.tick_size):
            raise Reject("BAD_TICK", "quote violates tick size")
        if not math.isfinite(price * order.quantity * p.multiplier):
            raise Reject("INVALID", "quote notional is non-finite")
        self.quotes.setdefault(oid, {})[name] = price

    def check_price_version(self, version):
        # Trades are market orders at the latest price; the version bounds how stale the
        # dealer's view may be, so replayed or delayed instructions cannot execute much later.
        lag = self.price_version - version if type(version) is int else -1
        if not 0 <= lag <= self.config.max_trade_lag_versions:
            raise Reject("STALE_PRICE", "request the current price snapshot and resubmit")

    def trade(self, name, item, action_id):
        if not isinstance(item, dict):
            raise Reject("INVALID", "trade must be an object")
        key, side = item.get("product_id"), item.get("side")
        if not isinstance(key, str) or key not in self.products or side not in ("BUY", "SELL"):
            raise Reject("INVALID", "unknown product or side")
        p = self.products[key]
        if not p.tradable_against_exchange:
            raise Reject("NOT_TRADABLE", "direct exchange trading disabled")
        quantity = positive(item.get("quantity"), "quantity")
        if not increment_ok(quantity, p.lot_size):
            raise Reject("BAD_LOT", "quantity violates lot size")
        if self.config.reject_breaching_trades and self.worsens_breach(
                name, key, quantity if side == "BUY" else -quantity):
            raise Reject("POSITION_LIMIT", "trade would take the position further beyond its limit")
        price = self.prices[key]
        if item.get("limit_price") is not None:
            limit = positive(item["limit_price"], "limit price")
            if price > limit if side == "BUY" else price < limit:
                raise Reject("LIMIT", "current price is outside the limit price")
        return self.fill(name, key, side, quantity, price, "exchange", action_id=action_id)

    def action(self, name, msg):
        action_id = msg.get("action_id")
        if not isinstance(action_id, str) or not 0 < len(action_id) <= 128:
            return self.store.commit([(name, {"type": "ack", "status": "rejected",
                "code": "INVALID", "message": "valid action_id required", "action_id": None})])
        previous = self.store.lookup(name, action_id)
        if previous:
            request, response = previous
            if request != msg:
                response = {"type": "ack", "action_id": action_id, "status": "rejected",
                            "code": "ID_REUSED", "message": "action_id reused with different content"}
            return [(name, {**response, "duplicate": True, "session_id": self.store.session_id})]
        events, changed = [], {}
        ack = {"type": "ack", "action_id": action_id, "status": "accepted"}
        try:
            if self.ended:
                raise Reject("ENDED", "session ended")
            kind = msg.get("type")
            if kind in ("quote", "quotes"):
                if type(msg.get("interval_id")) is not int or msg["interval_id"] != self.interval_id:
                    raise Reject("STALE_QUOTE", "quote belongs to another interval")
            if kind in ("trade", "trades"):
                self.check_price_version(msg.get("price_version"))
            if kind == "quote":
                self.set_quote(name, msg.get("order_id"), msg.get("price"))
                ack["order_id"] = msg.get("order_id")
            elif kind == "quotes":
                quotes = msg.get("quotes")
                if not isinstance(quotes, dict) or len(quotes) > MAX_BATCH:
                    raise Reject("INVALID", f"quotes must be an object of at most {MAX_BATCH} entries")
                errors = {}
                for oid, price in quotes.items():
                    try:
                        self.set_quote(name, oid, price)
                    except (Reject, TypeError) as exc:
                        errors[oid] = getattr(exc, "code", "INVALID")
                if errors:
                    ack["errors"] = errors
            elif kind == "trade":
                fill = self.trade(name, msg, action_id)
                events += [(name, fill), (name, self.portfolio(name))]
                changed[name] = self.accounts[name]
                ack["execution"] = fill
            elif kind == "trades":
                trades = msg.get("trades")
                if not isinstance(trades, list) or not 0 < len(trades) <= MAX_BATCH:
                    raise Reject("INVALID", f"trades must be a list of 1 to {MAX_BATCH} entries")
                executions, errors = [], {}
                for index, item in enumerate(trades):
                    try:
                        fill = self.trade(name, item, f"{action_id}:{index}")
                    except (Reject, TypeError) as exc:
                        errors[str(index)] = getattr(exc, "code", "INVALID")
                        continue
                    # Fills travel inside the ack: one message per batch, however large.
                    executions.append(fill)
                if executions:
                    events.append((name, self.portfolio(name)))
                    changed[name] = self.accounts[name]
                ack["executions"] = executions
                if errors:
                    ack["errors"] = errors
            elif kind == "get_snapshot":
                events.append((name, self.snapshot(name)))
            else:
                raise Reject("INVALID", "unknown action type")
        except (Reject, TypeError) as exc:
            ack.update(status="rejected", code=getattr(exc, "code", "INVALID"), message=str(exc))
        # Account writes, fills, and the deduplication response commit together.
        events.append((name, ack))
        return self.store.commit(events, changed, (name, action_id, msg, ack))

    def tick(self):
        """Move prices within an interval. Customer matching happens only in advance()."""
        if self.ended:
            return []
        self.price_state, self.prices = self.step_prices()
        self.price_version += 1
        return self.store.commit([("*", self.price_update())])

    def matches(self, order):
        eligible = {}
        reference = self.prices[order.product_id]
        for name, price in self.quotes.get(order.order_id, {}).items():
            buy = order.side == "BUY"
            # A customer BUY makes the dealer sell.
            if self.config.customer_fills_respect_limits and self.worsens_breach(
                    name, order.product_id, -order.quantity if buy else order.quantity):
                continue
            limit = order.reservation_price
            if limit is not None and (price > limit if buy else price < limit):
                continue
            if order.limit_offset is not None:
                limit = reference + order.limit_offset if buy else reference - order.limit_offset
                if price > limit if buy else price < limit:
                    continue
            eligible[name] = price
        return eligible

    def apply_penalties(self, checkpoint="interval"):
        """Charge every account for units held beyond its position limits."""
        events = []
        for name, account in self.accounts.items():
            for key, position in account["positions"].items():
                units = self.excess(key, position, checkpoint)
                charge = units * self.products[key].breach_penalty_per_unit
                if units > 0:
                    account["cash"] -= charge
                    account["penalties_paid"] += charge
                    events.append((name, {"type": "penalty", "dealer_id": name, "product_id": key,
                                          "position": position, "excess": units, "charge": charge,
                                          "interval_id": self.interval_id, "checkpoint": checkpoint}))
        return events

    def advance(self, final=False):
        """Match the current interval. A final match starts the hedge-only closing window."""
        if self.ended or self.closing:
            return []
        # Validate all future model outputs BEFORE changing current accounts. Prices move once
        # after every match, including the final one, so every fill carries one move of risk.
        next_state, prices = self.step_prices()
        if not final:
            customer_state, orders = self.generate_orders(
                prices, copy.deepcopy(self.customer_state), self.interval_id + 1)
        # Positions held through the interval are checked before this interval's matching.
        fills = self.apply_penalties() if self.config.penalty_checkpoints == "interval" else []
        results = []
        for oid, order in self.orders.items():
            eligible = self.matches(order)
            winner, best = None, None
            if eligible:
                best = (min if order.side == "BUY" else max)(eligible.values())
                winner = self.tie_rng.choice(sorted(name for name, price in eligible.items() if price == best))
                fills.append((winner, self.fill(winner, order.product_id,
                                                "SELL" if order.side == "BUY" else "BUY",
                                                order.quantity, best, "customer", order_id=oid,
                                                customer_id=order.customer_id)))
            results.append({"order_id": oid, "interval_id": self.interval_id, "winner": winner,
                            "price": best, "quantity": order.quantity, "product_id": order.product_id,
                            "status": "filled" if winner else "expired"})
        self.quotes = {}
        self.price_state, self.prices = next_state, prices
        self.price_version += 1
        if final:
            self.closing = True
            self.orders = {}
        else:
            self.customer_state, self.orders = customer_state, orders
            self.interval_id += 1
        # The new market precedes fills, so hedges triggered by a fill see current prices.
        # All RFQ outcomes of a match travel in one message.
        events = [("*", self.market())] + fills
        if results:
            events.append(("*", {"type": "customer_results", "interval_id": results[0]["interval_id"],
                                 "results": results}))
        events += [(name, self.portfolio(name)) for name in self.accounts]
        return self.store.commit(events, self.accounts)

    def finish(self):
        """End the session; inventory is valued at settlement prices.

        Settlement prices come from the price model's optional settle(state); otherwise they are
        the latest reference prices.
        """
        if self.ended:
            return []
        settle = getattr(self.config.price_model, "settle", None)
        if settle:
            # Validate before ending, so a broken model cannot leave a half-settled session.
            self.prices = self.validate_prices(settle(copy.deepcopy(self.price_state)))
        self.ended, self.closing = True, False
        self.orders, self.quotes = {}, {}
        events = self.apply_penalties(checkpoint="settlement")
        events += [(name, self.portfolio(name)) for name in self.accounts]
        events.append(("*", {"type": "session_end", "prices": self.prices.copy(),
                             "settlement": bool(settle),
                             "results": {name: self.portfolio(name) for name in self.accounts}}))
        return self.store.commit(events, self.accounts)
