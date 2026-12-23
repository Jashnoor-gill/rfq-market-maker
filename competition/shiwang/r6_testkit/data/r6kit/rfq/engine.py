"""Authoritative, sequential market engine, independent of networking."""
import bisect
import copy
from decimal import Decimal, InvalidOperation
import math
import random
import time

from rfq.events import public as public_event, session_rng
from rfq.models import product_info
from rfq.sdk import impact_fill_price

MAX_BATCH = 1000
RESERVED_NAMES = {"CONSTANT", "LAST_PRICE", "RANDOM"}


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
    try:
        return Decimal(str(value)) % Decimal(str(increment)) == 0
    except (InvalidOperation, ValueError, OverflowError):
        return False


def walk_the_book(unimpacted, x0, cap, side, lots, liquidity):
    """Average fill and new outstanding log impact of an exchange order of `lots` lots.

    The product's price is unimpacted x e^(x), with x its outstanding log impact (x0 now). Lot i fills
    at unimpacted x e^(x0 +- i/k), clipped to +-cap (lots beyond the cap fill at the capped price).
    Splitting an order costs exactly the same: each part starts where the last one left x.
    """
    s = 1.0 if side == "BUY" else -1.0
    n = round(lots) if abs(lots - round(lots)) < 1e-9 else lots
    if cap is None:
        within = n
    else:
        within = max(0, min(n, math.floor((cap - s * x0) * liquidity + 1e-9)))
    start = unimpacted * math.exp(x0)
    total = impact_fill_price(start, side, within, liquidity) * within if within else 0.0
    if within < n:
        total += (n - within) * unimpacted * math.exp(s * cap)
        x_after = s * cap
    else:
        x_after = x0 + s * n / liquidity
    return total / n, x_after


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
            for field in ("liquidity", "impact_half_life"):
                k = getattr(p, field)
                if k is not None and (isinstance(k, bool) or not isinstance(k, (int, float))
                                      or not math.isfinite(k) or k <= 0):
                    raise ValueError(f"{p.product_id}: {field} must be a finite positive number (or None)")
            for field in ("max_risk", "max_risk_penalty_per_unit"):
                k = getattr(p, field)
                if k is not None and (isinstance(k, bool) or not isinstance(k, (int, float))
                                      or not math.isfinite(k) or k < 0):
                    raise ValueError(f"{p.product_id}: {field} must be a finite number >= 0 (or None)")
        sigma = config.impact_half_life_sigma
        if not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma < 0:
            raise ValueError("impact_half_life_sigma must be finite and >= 0")
        if config.customer_reference not in ("price", "fair"):
            raise ValueError("customer_reference must be 'price' or 'fair'")
        if config.customer_reference == "fair" and not hasattr(config.price_model, "reference_prices"):
            raise ValueError("customer_reference='fair' needs a price model with reference_prices()")
        if any(p.liquidity is not None for p in config.products) and not hasattr(config.price_model, "move_price"):
            raise ValueError("products with a liquidity index need a price model with move_price() "
                             "(e.g. ReplayPrices)")
        if config.events is not None and not hasattr(config.price_model, "price_event"):
            raise ValueError("price events need a price model with price_event() "
                             "(e.g. ReplayPrices)")
        if config.interval_checkpoint not in ("before_match", "after_match"):
            raise ValueError("interval_checkpoint must be 'before_match' or 'after_match'")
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
        seeds = config.seeds
        # Rounds 6-9: every stream keyed from the secret session seeds (live sessions);
        # before: Mersenne Twisters on config.seed + n.
        self.price_rng = seeds.rng("price") if seeds else random.Random(config.seed)
        self.customer_rng = seeds.rng("customers") if seeds else random.Random(config.seed + 1)
        self.tie_rng = seeds.rng("ties") if seeds else random.Random(config.seed + 2)
        # Random impact half-lives (only drawn for products with impact_half_life).
        self.impact_rng = seeds.rng("impact") if seeds else random.Random(config.seed + 4)
        self.groups = self.validate_groups(config.groups, self.products)
        # Max-risk limits (Rounds 6-9): never block anything; every fill that leaves a product or
        # group beyond its max_risk is a breach, charged per unit beyond, and a dealer with more than
        # max_breaches breaches in a session is halted.
        self.max_risk_on = (any(p.max_risk is not None for p in config.products)
                            or any(g["max_risk"] is not None for g in self.groups or ()))
        self.breaches, self.halted = {}, {}
        self.price_state, prices = config.price_model.initialise(self.products, self.price_rng)
        self.prices = self.validate_prices(prices)
        self.interval_id = 1
        self.price_version = 1
        # Staleness is measured in clock price moves (ticks and boundaries). Exchange impact also
        # publishes a new price_version, but on the same clock, so other dealers' trades never make
        # a request stale. Without impact, clock and price_version are the same count.
        self.impact_versions = []
        # This session's published price events (rfq.events), drawn from the seed; None = no events.
        self.events = None
        if config.events is not None:
            settlements = getattr(config.price_model, "settlements", {})
            self.events = config.events.draw(list(self.products), settlements, session_rng(config.seed, seeds))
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
        session_config = {"type": "session_config", "products": [product_info(p) for p in config.products],
                          "interval_seconds": config.interval_seconds, "seed": config.seed,
                          "price_ticks_per_interval": config.price_ticks_per_interval,
                          "max_trade_lag_versions": config.max_trade_lag_versions,
                          "final_hedge_seconds": config.final_hedge_seconds}
        if self.events is not None:
            # The audit trail keeps the realised events (organiser only).
            session_config["events"] = copy.deepcopy(self.events)
        if self.groups is not None:
            session_config["groups"] = copy.deepcopy(self.groups)
        self.store.commit([("*", session_config)])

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

    def generate_orders(self, prices, state, interval_id, price_state=None):
        market = {"prices": prices.copy(), "interval_id": interval_id,
                  "products": {k: product_info(p) for k, p in self.products.items()}}
        if self.config.customer_reference == "fair":
            # Rounds 6-9: customers size their hidden limits on impact-free prices.
            market["reference_prices"] = self.config.price_model.reference_prices(
                self.price_state if price_state is None else price_state)
        next_state, orders = self.config.customer_model.generate(interval_id, market, state, self.customer_rng)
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
        # Rounds 6-9 (round_published_prices): during the session, values at the published (tick) prices,
        # so a portfolio never reveals more precision than the market does; settlement stays exact.
        marks = self.public_prices() if self.config.round_published_prices and not self.ended else self.prices
        equity = account["cash"] + sum(q * marks[key] * self.products[key].multiplier
                                         for key, q in account["positions"].items())
        if not math.isfinite(equity):
            raise ValueError("portfolio valuation is non-finite")
        result = {"type": "portfolio", **copy.deepcopy(account), "equity": equity,
                  "pnl": equity - self.config.starting_cash, "interval_id": self.interval_id,
                  "price_version": self.price_version}
        if self.max_risk_on:
            result["breach_count"] = self.breaches.get(name, 0)
            result["halted"] = name in self.halted
        return result

    def number(self, value, label):
        """A positive number from a dealer; with config.max_number (Rounds 6-9), absurd sizes are
        INVALID too (they can only be mistakes, and break exact tick arithmetic)."""
        n = positive(value, label)
        if self.config.max_number is not None and n > self.config.max_number:
            raise Reject("INVALID", f"{label} is too large")
        return n

    def public_price(self, key, value):
        if not self.config.round_published_prices:
            return value
        tick = self.products[key].tick_size
        return round(round(value / tick) * tick, 10)

    def public_prices(self):
        """Prices as published to dealers: rounded to each product's tick when
        config.round_published_prices (Rounds 6-9), else exact."""
        if not self.config.round_published_prices:
            return self.prices.copy()
        return {key: self.public_price(key, value) for key, value in self.prices.items()}

    def market(self):
        result = {"type": "market", "interval_id": self.interval_id,
                  "price_version": self.price_version, "prices": self.public_prices(),
                  "interval_seconds": self.config.interval_seconds, "closes_at": self.closes_at,
                  "closing": self.closing,
                  "active_orders": [o.public() for o in self.orders.values()]}
        if self.events is not None:
            # The published part of every event, past and future, in every market (so a reconnect
            # sees it too). The realised interval and size stay hidden.
            result["events"] = self.public_events()
        if self.groups is not None:
            result["groups"] = copy.deepcopy(self.groups)
        if self.config.round_info is not None:
            result["round"] = dict(self.config.round_info)
        return result

    def price_update(self):
        return {"type": "prices", "interval_id": self.interval_id,
                "price_version": self.price_version, "prices": self.public_prices()}

    def snapshot(self, name):
        return {"type": "snapshot", "session_id": self.store.session_id,
                "products": {k: product_info(p) for k, p in self.products.items()},
                "market": self.market(), "portfolio": self.portfolio(name), "ended": self.ended}

    def withdraw(self, name):
        for quotes in self.quotes.values():
            quotes.pop(name, None)
        return self.store.commit([("*", {"type": "dealer_disconnected", "dealer_id": name})])

    @staticmethod
    def validate_groups(groups, products):
        if groups is None:
            return None
        result, seen = [], set()
        for g in groups:
            g = copy.deepcopy(dict(g))
            gid = g.get("group_id")
            if not isinstance(gid, str) or not gid or gid in seen:
                raise ValueError("every group needs a unique group_id")
            seen.add(gid)
            weights = g.get("weights")
            if (not isinstance(weights, dict) or not weights or set(weights) - set(products)
                    or not all(isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w)
                               for w in weights.values())):
                raise ValueError(f"group {gid}: weights must map known products to finite numbers")
            g.setdefault("measure", "net")
            if g["measure"] not in ("net", "gross"):
                raise ValueError(f"group {gid}: measure must be 'net' or 'gross'")
            for field in ("interval_limit", "limit", "breach_penalty_per_unit", "max_risk", "max_risk_penalty_per_unit"):
                value = g.setdefault(field, None if field in ("interval_limit", "limit", "max_risk") else 0.0)
                if value is not None and not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
                    raise ValueError(f"group {gid}: {field} must be a finite number >= 0 or None")
            result.append(g)
        return result

    def public_events(self):
        return [public_event(e) for e in self.events]

    def group_position(self, group, positions, change=None):
        """The group's position: sum of weight x position (net) or of |weight x position| (gross)."""
        total = 0.0
        for key, w in group["weights"].items():
            q = positions.get(key, 0.0) + (change[1] if change and change[0] == key else 0.0)
            total += abs(w * q) if group["measure"] == "gross" else w * q
        return total

    def group_excess(self, group, value, checkpoint="interval"):
        limit = group["limit"] if checkpoint == "settlement" else (
            group["interval_limit"] if group["interval_limit"] is not None else group["limit"])
        if limit is None or abs(value) - limit <= 1e-9:
            return 0.0
        return abs(value) - limit

    def max_risk_breaches(self, name, product_id):
        """After a fill of product_id: [(product or group ID, position, units beyond, penalty rate)]
        for the product and every group containing it that is now beyond its max_risk."""
        positions = self.accounts[name]["positions"]
        found = []
        p = self.products[product_id]
        if p.max_risk is not None and abs(positions[product_id]) > p.max_risk + 1e-9:
            found.append((product_id, "", positions[product_id], abs(positions[product_id]) - p.max_risk,
                          p.max_risk_penalty_per_unit or 0.0))
        for g in self.groups or ():
            if g["max_risk"] is not None and product_id in g["weights"]:
                value = self.group_position(g, positions)
                if abs(value) > g["max_risk"] + 1e-9:
                    found.append(("", g["group_id"], value, abs(value) - g["max_risk"],
                                  g.get("max_risk_penalty_per_unit") or 0.0))
        return found

    def charge_breaches(self, name, product_id):
        """Max-risk breaches of one fill: one breach per product or group left beyond its cap, each
        charged per unit beyond; past max_breaches the dealer is halted for the session."""
        if not self.max_risk_on:
            return []
        events = []
        account = self.accounts[name]
        for key, group_id, position, units, rate in self.max_risk_breaches(name, product_id):
            self.breaches[name] = self.breaches.get(name, 0) + 1
            charge = units * rate
            account["cash"] -= charge
            account["penalties_paid"] += charge
            events.append((name, {"type": "penalty", "dealer_id": name, "product_id": key, "group_id": group_id,
                                  "position": position, "excess": units, "charge": charge,
                                  "interval_id": self.interval_id, "checkpoint": "max_risk",
                                  "breach_count": self.breaches[name]}))
        events += self.halt_if_needed(name)
        return events

    def halt_if_needed(self, name):
        limit = self.config.max_breaches
        if limit is None or name in self.halted or self.breaches.get(name, 0) <= limit:
            return []
        self.halted[name] = self.interval_id
        for quotes in self.quotes.values():
            quotes.pop(name, None)
        return [(name, {"type": "halted", "dealer_id": name, "interval_id": self.interval_id,
                        "breach_count": self.breaches[name], "max_breaches": limit,
                        "message": f"more than {limit} max-risk breaches: trading halted for the rest of "
                                   f"the session; positions are kept and settle as usual"})]

    def worsens_group_breach(self, name, product_id, signed):
        positions = self.accounts[name]["positions"]
        for g in self.groups or ():
            if product_id in g["weights"]:
                before = self.group_excess(g, self.group_position(g, positions))
                after = self.group_excess(g, self.group_position(g, positions, (product_id, signed)))
                if after > before + 1e-12:
                    return True
        return False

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
        price = self.number(price, "quote price")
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
        # Lag counts clock moves only: impact versions (sorted, in impact_versions) are skipped.
        if type(version) is int:
            lag = (self.price_version - len(self.impact_versions)
                   - (version - bisect.bisect_right(self.impact_versions, version)))
        else:
            lag = -1
        if not 0 <= lag <= self.config.max_trade_lag_versions:
            raise Reject("STALE_PRICE", "request the current price snapshot and resubmit")

    def new_version(self, clock_move=True):
        """A new price_version: a clock move (tick or boundary), or an impact update on the same clock."""
        self.price_version += 1
        if not clock_move:
            self.impact_versions.append(self.price_version)

    def impacted_prices(self, key, side, quantity, factor=None):
        """Exchange impact: the price state after the traded product's price moves by `factor`
        (default e^(+-lots/k)). Permanent, or (impact_half_life) decaying with a random half-life
        drawn per trade. Computed (and validated) before the fill, so a failure changes nothing."""
        p = self.products[key]
        lots = quantity / p.lot_size
        if factor is None:
            factor = math.exp((lots if side == "BUY" else -lots) / p.liquidity)
        if p.impact_half_life is None:
            state, prices = self.config.price_model.move_price(self.price_state, key, factor)
            return state, self.validate_prices(prices), None
        s = self.config.impact_half_life_sigma
        # Lognormal around the published mean: E[half-life] = impact_half_life.
        half_life = p.impact_half_life * math.exp(s * self.impact_rng.gauss(0, 1) - s * s / 2)
        model = self.config.price_model
        if hasattr(model, "reprice"):     # incremental re-pricing (live Rounds 6-9 price model)
            state, prices = model.move_price(self.price_state, key, factor, half_life=half_life, prices=self.prices)
        else:
            state, prices = model.move_price(self.price_state, key, factor, half_life=half_life)
        return state, self.validate_prices(prices), half_life

    def trade(self, name, item, action_id):
        if not isinstance(item, dict):
            raise Reject("INVALID", "trade must be an object")
        key, side = item.get("product_id"), item.get("side")
        if not isinstance(key, str) or key not in self.products or side not in ("BUY", "SELL"):
            raise Reject("INVALID", "unknown product or side")
        p = self.products[key]
        if not p.tradable_against_exchange:
            raise Reject("NOT_TRADABLE", "direct exchange trading disabled")
        quantity = self.number(item.get("quantity"), "quantity")
        if not increment_ok(quantity, p.lot_size):
            raise Reject("BAD_LOT", "quantity violates lot size")
        signed = quantity if side == "BUY" else -quantity
        if name in self.halted:
            raise Reject("TRADING_HALTED", "too many max-risk breaches: trading is halted for this session")
        if self.config.reject_breaching_trades and (self.worsens_breach(name, key, signed)
                                                    or (self.groups and self.worsens_group_breach(name, key, signed))):
            raise Reject("POSITION_LIMIT", "trade would take the position further beyond its limit")
        price = self.prices[key]
        factor = None
        if p.liquidity is not None:
            # Walk the book: lot i fills at price x e^(+-i/k) (within the product's impact cap, when
            # the price model has one); the order fills at their average.
            position = getattr(self.config.price_model, "impact_position", None)
            x0, unimpacted, cap = position(self.price_state, key) if position else (0.0, price, None)
            try:
                price, x_after = walk_the_book(unimpacted, x0, cap, side, quantity / p.lot_size, p.liquidity)
                factor = math.exp(x_after - x0)
                after = unimpacted * math.exp(x_after)
            except OverflowError:
                price = after = math.inf
            if not (math.isfinite(price) and math.isfinite(after) and price > 0 and after > 0):
                raise Reject("INVALID", "trade is too large for the product's liquidity")
        if item.get("limit_price") is not None:
            limit = self.number(item["limit_price"], "limit price")
            if price > limit if side == "BUY" else price < limit:
                raise Reject("LIMIT", "current price is outside the limit price")
        if p.liquidity is None:
            return self.fill(name, key, side, quantity, price, "exchange", action_id=action_id)
        before = self.prices[key]
        state, prices, _ = self.impacted_prices(key, side, quantity, factor)
        fill = self.fill(name, key, side, quantity, price, "exchange", action_id=action_id)
        self.price_state, self.prices, self.impacted = state, prices, True
        # The fill price is the exact average paid; the before/after prices are published ones.
        fill.update(price_before=self.public_price(key, before), price_after=self.public_price(key, self.prices[key]))
        return fill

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
        self.impacted = False
        ack = {"type": "ack", "action_id": action_id, "status": "accepted"}
        try:
            if self.ended:
                raise Reject("ENDED", "session ended")
            kind = msg.get("type")
            if kind in ("quote", "quotes"):
                if type(msg.get("interval_id")) is not int or msg["interval_id"] != self.interval_id:
                    raise Reject("STALE_QUOTE", "quote belongs to another interval")
            if kind in ("quote", "quotes", "trade", "trades") and name in self.halted:
                raise Reject("TRADING_HALTED", "too many max-risk breaches: trading is halted for this session")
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
                    except (Reject, TypeError, ArithmeticError) as exc:
                        errors[oid] = getattr(exc, "code", "INVALID")
                if errors:
                    ack["errors"] = errors
            elif kind == "trade":
                fill = self.trade(name, msg, action_id)
                events.append((name, fill))
                events += self.charge_breaches(name, fill["product_id"])
                events += self.impact_update()
                events.append((name, self.portfolio(name)))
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
                    except (Reject, TypeError, ArithmeticError) as exc:
                        errors[str(index)] = getattr(exc, "code", "INVALID")
                        continue
                    events += self.charge_breaches(name, fill["product_id"])
                    # Fills travel inside the ack: one message per batch, however large.
                    executions.append(fill)
                events += self.impact_update()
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
        except (Reject, TypeError, ArithmeticError) as exc:
            ack.update(status="rejected", code=getattr(exc, "code", "INVALID"), message=str(exc))
        # Account writes, fills, and the deduplication response commit together.
        events.append((name, ack))
        return self.store.commit(events, changed, (name, action_id, msg, ack))

    def impact_update(self):
        """After exchange trades that moved prices: one new price_version (on the same clock) for the
        whole action, broadcast to every dealer at once, like a tick."""
        if not self.impacted:
            return []
        self.impacted = False
        self.new_version(clock_move=False)
        return [("*", self.price_update())]

    def tick(self):
        """Move prices within an interval. Customer matching happens only in advance()."""
        if self.ended:
            return []
        self.price_state, self.prices = self.step_prices()
        self.new_version()
        return self.store.commit([("*", self.price_update())])

    def apply_events(self, state, prices, interval_id):
        """Price events of interval_id, applied to the boundary move that opens it."""
        for e in self.events or ():
            if e["interval"] == interval_id:
                state, prices = self.config.price_model.price_event(
                    state, e["product_id"], 1 + e["pct"] / 100,
                    ticks=self.config.events.convergence_intervals * self.config.price_ticks_per_interval,
                    apportion=self.config.events.apportion)
        return state, self.validate_prices(prices)

    def matches(self, order, references=None):
        eligible = {}
        # Customers judge quotes against the exchange price, or (customer_reference="fair", Rounds
        # 6-9) against the impact-free price, so pushing the exchange does not widen what they accept.
        reference = (references or self.prices)[order.product_id]
        for name, price in self.quotes.get(order.order_id, {}).items():
            buy = order.side == "BUY"
            # A customer BUY makes the dealer sell.
            signed = -order.quantity if buy else order.quantity
            if name in self.halted:
                continue
            if self.config.customer_fills_respect_limits and (
                    self.worsens_breach(name, order.product_id, signed)
                    or (self.groups and self.worsens_group_breach(name, order.product_id, signed))):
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
        counted = set()
        for name, account in self.accounts.items():
            for key, position in account["positions"].items():
                units = self.excess(key, position, checkpoint)
                charge = units * self.products[key].breach_penalty_per_unit
                if units > 0:
                    account["cash"] -= charge
                    account["penalties_paid"] += charge
                    counted.add(name)
                    if self.config.checkpoint_breaches_count:
                        self.breaches[name] = self.breaches.get(name, 0) + 1
                    events.append((name, {"type": "penalty", "dealer_id": name, "product_id": key,
                                          "position": position, "excess": units, "charge": charge,
                                          "interval_id": self.interval_id, "checkpoint": checkpoint}))
            for g in self.groups or ():
                value = self.group_position(g, account["positions"])
                units = self.group_excess(g, value, checkpoint)
                if units > 0:
                    if self.config.checkpoint_breaches_count:
                        self.breaches[name] = self.breaches.get(name, 0) + 1
                        counted.add(name)
                    charge = units * g["breach_penalty_per_unit"]
                    account["cash"] -= charge
                    account["penalties_paid"] += charge
                    events.append((name, {"type": "penalty", "dealer_id": name, "group_id": g["group_id"],
                                          "product_id": "", "position": value, "excess": units,
                                          "charge": charge, "interval_id": self.interval_id,
                                          "checkpoint": checkpoint}))
        if self.config.checkpoint_breaches_count:
            for name in sorted(counted):
                events += self.halt_if_needed(name)
        return events

    def advance(self, final=False):
        """Match the current interval. A final match starts the hedge-only closing window."""
        if self.ended or self.closing:
            return []
        # Validate all future model outputs BEFORE changing current accounts. Prices move once
        # after every match, including the final one, so every fill carries one move of risk.
        next_state, prices = self.step_prices()
        if self.events and not final:
            # An event of interval y lands in the move that opens y: after y - 1's penalty check and
            # matching (which use the current prices), before y's RFQs and market. No extra version.
            next_state, prices = self.apply_events(next_state, prices, self.interval_id + 1)
        if not final:
            customer_state, orders = self.generate_orders(
                prices, copy.deepcopy(self.customer_state), self.interval_id + 1, next_state)
        # The interval checkpoint: before this interval's matching (positions held through the
        # interval), or with interval_checkpoint="after_match" (Rounds 6-9) right after it, so the
        # interval's customer fills count; either way before prices move and the next market.
        after_match = self.config.interval_checkpoint == "after_match"
        check = self.config.penalty_checkpoints == "interval"
        fills = self.apply_penalties() if check and not after_match else []
        results = []
        references = (self.config.price_model.reference_prices(self.price_state)
                      if self.config.customer_reference == "fair" else None)
        for oid, order in self.orders.items():
            eligible = self.matches(order, references)
            winner, best = None, None
            if eligible:
                best = (min if order.side == "BUY" else max)(eligible.values())
                winner = self.tie_rng.choice(sorted(name for name, price in eligible.items() if price == best))
                fills.append((winner, self.fill(winner, order.product_id,
                                                "SELL" if order.side == "BUY" else "BUY",
                                                order.quantity, best, "customer", order_id=oid,
                                                customer_id=order.customer_id)))
                fills += self.charge_breaches(winner, order.product_id)
            results.append({"order_id": oid, "interval_id": self.interval_id, "winner": winner,
                            "price": best, "quantity": order.quantity, "product_id": order.product_id,
                            "status": "filled" if winner else "expired"})
        if check and after_match:
            fills += self.apply_penalties()
        self.quotes = {}
        self.price_state, self.prices = next_state, prices
        self.new_version()
        if final:
            self.closing = True
            self.orders = {}
        else:
            self.customer_state, self.orders = customer_state, orders
            self.interval_id += 1
        # The new market precedes fills, so hedges triggered by a fill see current prices.
        # All RFQ outcomes of a match travel in one message.
        # A dealer halted at this match learns it before the new market, so it is not called again.
        halts = [e for e in fills if e[1]["type"] == "halted"]
        if halts:
            fills = [e for e in fills if e[1]["type"] != "halted"]
        events = halts + [("*", self.market())] + fills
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
