"""r7_rival_predator.py - Adversarial Predatory Rival Bot for Round 7.
Specifically engineered as an aggressive sparring partner to stress-test r7_apex_omni:
1. PREDATORY SWEEPS: Aggressively sweeps exchange books (15-30 lots) on correlated assets,
   pushing screen prices by 15-30 bps to trigger momentum chasing traps in rivals.
2. AGGRESSIVE SNIPING: Tightly undercuts customer RFQs (targeting wrong-way and noise traders)
   to steal customer volume and test our bot's win-curve adaptivity.
3. ADVERSARIAL HEDGING: When it wins customer flow, immediately sweeps the underlying base assets
   on the exchange, dynamically moving screen prices before other bots can hedge.
4. TOXIC FLOW DUMPING: Steps back on informed flow (VE4H, XC0Y) to leave toxic flow for competitors.
"""
import math
import re
import time as _t
import numpy as np

try:
    from rfq.sdk import round_lot, round_quote, round_info, intervals_left, risk_groups, breach_count
except Exception:
    def round_lot(qty, lot=1.0):
        lot = float(lot) if lot else 1.0
        return math.floor(float(qty) / lot + 1e-9) * lot

    def round_quote(price, tick, side):
        tick = float(tick) if tick else 0.01
        n = float(price) / tick
        n = math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)
        return round(n * tick, 10)

    def round_info(market):
        return dict(market.get("round") or {})

    def intervals_left(market):
        total = round_info(market).get("NUM_INTERVALS")
        return None if total is None else max(0, total - market.get("interval_id", 1))

    risk_groups = None
    breach_count = None

_TKC = {}
def _fast_round_quote(price, tick, side):
    t = _TKC.get(tick)
    if t is None:
        s = str(tick)
        d = len(s.split(".")[1].rstrip("0")) if ("." in s and "e" not in s.lower()) else None
        t = (float(tick), d)
        _TKC[tick] = t
    tf, d = t
    p = float(price)
    x = p / tf
    if d is None or not math.isfinite(x) or abs(x - round(x)) < 1e-6:
        return round_quote(p, tick, side)
    return round((math.ceil(x) if side == "BUY" else math.floor(x)) * tf, d)

from r7_specs import PRODUCT_SPECS, PRODUCT_GROUPS, ROUND_INFO, RULES, GROUPS_FALLBACK

_TERM = re.compile(r"([+-]?)\s*(?:(\d+\.?\d*)\*)?([A-Z]\d{3})")

def _parse(text):
    s = text.strip().replace(" ", "")
    if s == "LAST_PRICE":
        return None
    out = {}
    for sign, coef, pid in _TERM.findall(s):
        out[pid] = out.get(pid, 0.0) + (-1.0 if sign == "-" else 1.0) * float(coef or 1.0)
    return out

def _resolve(rules):
    memo = {}
    def go(p):
        if p in memo:
            return memo[p]
        r = rules[p]
        if r is None:
            memo[p] = {p: 1.0}
            return memo[p]
        res = {}
        for q, a in r.items():
            for b, v in go(q).items():
                res[b] = res.get(b, 0.0) + a * v
        memo[p] = res
        return res
    for p in rules:
        go(p)
    return memo

SIG_E_BPS = [
    1.65, 2.89, 1.09, 1.68, 1.41, 1.15, 0.81, 1.81, 1.98, 1.50,
    1.10, 1.38, 1.65, 0.96, 1.90, 2.24, 1.02, 1.06, 1.54, 3.44,
    1.35, 1.03, 1.14, 1.18, 3.11, 1.44, 1.59, 1.14, 1.74, 1.04,
    1.69, 1.37, 0.91, 1.32, 2.89, 1.30, 1.25, 1.28, 0.96, 2.95,
    1.93, 4.18, 1.46, 1.17, 1.05, 1.26, 0.95, 1.15, 0.90, 1.55
]

class FairEstimator:
    def __init__(self, W, is_base, sig_e_bps=SIG_E_BPS, tau_sd=2.5, guard=0.35, sig_f=2.1e-4, c=1.345, iters=2):
        self.W = W
        self.fm = ~is_base
        self.Wf = W[self.fm]
        self.sig_e = np.asarray(sig_e_bps, float) * 1e-4
        self.tau_sd, self.guard, self.sig_f, self.c, self.iters = float(tau_sd), float(guard), sig_f, c, int(iters)

    def _wls(self, Sf, w):
        sw = np.sqrt(w)
        A = (self.Wf / Sf[:, None]) * sw[:, None]
        ATA = A.T @ A
        return np.linalg.solve(ATA, A.T @ sw)

    def estimate(self, px, bcol):
        Sb, Sf = px[bcol], px[self.fm]
        F = self._wls(Sf, np.ones(len(Sf)))
        for _ in range(self.iters):
            a = np.abs((Sf - self.Wf @ F) / Sf) / self.sig_f
            F = self._wls(Sf, np.where(a <= self.c, 1.0, self.c / np.maximum(a, 1e-12)))
        F = np.maximum(F, 1e-6)
        r = np.log(np.maximum(Sb, 1e-6) / F)
        Ih = np.sign(r) * np.maximum(np.abs(r) - self.tau_sd * self.sig_e, 0.0)
        F3 = Sb * np.exp(-Ih)
        fair = np.maximum(self.W @ F3, 1e-6)
        return fair, np.log(np.maximum(px, 1e-6) / fair)

class Dealer:
    """The Adversarial Rival Bot:
    - Sweeps books violently (pushing prices up/down 20-30 bps)
    - Front-runs customer flow
    - Aggressively hedges won RFQs on correlated bases to walk the market"""

    def __init__(self, soft_frac=0.85, cap_mult=1.8, tau=10,
                 sweep_intensity=25.0, undercut_bps=1.5, **kwargs):
        self.soft_frac = float(soft_frac)
        self.cap_mult = float(cap_mult)
        self.tau = int(tau)
        self.sweep_intensity = float(sweep_intensity) # Target bps push
        self.undercut_bps = float(undercut_bps)

        self.mu = np.linspace(-30.0, 70.0, 51)
        self.nb = len(self.mu)
        self.wins = np.zeros((27, self.nb))
        self.trials = np.zeros((27, self.nb))
        p0 = 1.0 / (1.0 + np.exp((self.mu - 6.0) / 4.0))
        self.pcurve = np.tile(p0, (27, 1))
        self.dirty = set(range(27))

        self.ready = False
        self.iid = None
        self.pv = 0
        self.tick_g = 0
        self.orec = {}
        self.last_won_rfqs = []
        self.stats = {"sweeps": 0, "rfqs_won": 0, "hedges_executed": 0}

    def _setup(self, market):
        names = sorted(market["prices"])
        self.names = names
        self.ix = {p: i for i, p in enumerate(names)}
        n = len(names)

        rules = {p: _parse(RULES[p]) for p in names}
        res = _resolve(rules)
        bases = [p for p in names if rules[p] is None]
        bi = {b: j for j, b in enumerate(bases)}
        self.bcol = np.array([self.ix[b] for b in bases], int)
        self.nbase = len(bases)
        self.W = np.zeros((n, len(bases)))
        for p in names:
            for b, a in res[p].items():
                self.W[self.ix[p], bi[b]] = a
        self.is_base = np.array([rules[p] is None for p in names], bool)
        self.base_of = {self.ix[b]: j for b, j in bi.items()}

        P = market["products"]
        g = lambda p, key, d: float(P[p].get(key, d) or d)
        self.hard_long = np.array([float(P[p]["max_long"]) for p in names])
        self.hard_short = np.array([float(P[p]["max_short"]) for p in names])
        self.int_long = np.array([float(P[p].get("interval_max_long", P[p]["max_long"])) for p in names])
        self.int_short = np.array([float(P[p].get("interval_max_short", P[p]["max_short"])) for p in names])
        self.lot = np.array([g(p, "lot_size", 1) for p in names])
        self.tick = np.array([g(p, "tick_size", 0.01) for p in names])
        self.tradable = np.array([bool(P[p].get("tradable_against_exchange", True)) for p in names])
        self.liq = np.array([g(p, "liquidity", 10000.0) for p in names])
        self.kt = np.where(self.liq <= 3500.0, 0, np.where(self.liq <= 8000.0, 1, 2))
        self.fee_bps = np.array([1e4 * g(p, "fee_rate", 0.0002) for p in names])
        self.pen = np.array([g(p, "breach_penalty_per_unit", 1.0) for p in names])

        groups = None
        if risk_groups is not None:
            try:
                groups = [(dict(x["weights"]), float(x.get("limit", 50)), float(x.get("interval_limit", 100)),
                           float(x.get("max_risk", 150))) for x in risk_groups(market)]
            except Exception:
                groups = None
        if not groups:
            groups = GROUPS_FALLBACK
        ng = len(groups)
        self.G = np.zeros((ng, n))
        for k, (gw, glim, gint, gmax) in enumerate(groups):
            for p, w in gw.items():
                if p in self.ix:
                    self.G[k, self.ix[p]] = w
        self.g_hard = np.array([float(glim) for _, glim, _, _ in groups])
        self.g_int = np.array([float(gint) for _, _, gint, _ in groups])
        self.prod_groups = [[(k, self.G[k, i]) for k in range(ng) if self.G[k, i] != 0.0] for i in range(n)]

        self.est = FairEstimator(self.W, self.is_base)
        self.ready = True

    def _tick(self, market):
        if not self.ready:
            self._setup(market)
        self.tick_g += 1
        self.pv = int(market.get("price_version", 0) or 0)
        px = np.array([market["prices"][p] for p in self.names], float)
        fair, imp = self.est.estimate(px, self.bcol)
        self.px, self.fair, self.imp = px, fair, imp
        iid = market.get("interval_id")
        if iid != self.iid:
            self.iid = iid

    def _update_caps(self, market):
        r = intervals_left(market)
        if r is None or r > self.tau:
            self.cap_long = self.int_long * self.soft_frac
            self.cap_short = self.int_short * self.soft_frac
            self.g_cap = self.g_hard * self.soft_frac * self.cap_mult
        else:
            w = float(r) / float(self.tau)
            self.cap_long = (self.hard_long + (self.int_long * self.cap_mult - self.hard_long) * w) * self.soft_frac
            self.cap_short = (self.hard_short + (self.int_short * self.cap_mult - self.hard_short) * w) * self.soft_frac
            self.g_cap = (self.g_hard + (self.g_hard * self.cap_mult - self.g_hard) * w) * self.soft_frac

    def _vec_pos(self, portfolio):
        P = portfolio.get("positions", {})
        return np.array([float(P.get(p, 0.0) or 0.0) for p in self.names])

    # ------------------------------------------------------------------ PREDATORY QUOTING
    def quote(self, orders, market, portfolio):
        out = {o["order_id"]: None for o in orders}
        try:
            self._tick(market)
            self._update_caps(market)
            pos = self._vec_pos(portfolio)

            for o in orders:
                oid = o["order_id"]
                p = o["product_id"]
                i = self.ix.get(p)
                if i is None:
                    continue
                cust = o["customer_id"]
                side = o["side"]
                q = float(o["quantity"])
                F = float(self.fair[i])

                # 1. Toxic Flow Dump: quote extremely wide to informed customers
                if cust in ("VE4H", "XC0Y", "YW1W"):
                    edge_bps = 25.0 # Let other bots win it and get poisoned!
                # 2. Aggressive Sniping: undercut rivals on wrong-way and noise customers
                elif cust in ("GW3U", "VS9Y", "GN9K"):
                    edge_bps = 3.0 # Aggressively take their 13.8 bps wrong-way flow
                else:
                    edge_bps = 4.5 # Snipe noise flow

                # Inventory adjustment
                sgn = 1.0 if side == "BUY" else -1.0
                my_trade_s = -q * sgn
                if my_trade_s > 0 and pos[i] + my_trade_s > self.cap_long[i]:
                    continue
                elif my_trade_s < 0 and pos[i] + my_trade_s < -self.cap_short[i]:
                    continue

                quote_px = F * (1.0 + sgn * edge_bps / 1e4)
                quote_px = _fast_round_quote(quote_px, self.tick[i], "BUY" if sgn > 0 else "SELL")
                if quote_px > 0:
                    out[oid] = float(quote_px)
                    self.orec[oid] = {"i": i, "side": side, "q": q, "ref": F, "p": p}
        except Exception:
            pass
        return out

    # ------------------------------------------------------------------ PREDATORY ON_MARKET & SWEEPS
    def on_market(self, market, portfolio=None, exchange=None):
        """Predatory Sweep: Intentionally fires aggressive orders on the exchange to move the screen prices."""
        try:
            self._tick(market)
            pos = self._vec_pos(portfolio)
            trades = []

            # 1. Adversarial Hedging: If we just won RFQs, immediately hedge on the base assets!
            if self.last_won_rfqs:
                for won in self.last_won_rfqs:
                    p_i = won["i"]
                    q_fill = won["q"]
                    cust_side = won["side"]
                    hedge_side = "BUY" if cust_side == "BUY" else "SELL"
                    # Hedge on the base product that drives this asset
                    base_weights = self.W[p_i]
                    top_base_idx = int(np.argmax(np.abs(base_weights)))
                    b_prod = self.names[self.bcol[top_base_idx]]
                    b_lot = self.lot[self.bcol[top_base_idx]]
                    hedge_qty = round_lot(min(q_fill * abs(base_weights[top_base_idx]), 15.0), b_lot)
                    if hedge_qty > 0:
                        trades.append({"product_id": b_prod, "side": hedge_side, "quantity": float(hedge_qty)})
                        self.stats["hedges_executed"] += 1
                self.last_won_rfqs.clear()

            # 2. Opportunistic Momentum Sweeps: If an asset is mispriced, push it hard!
            misprice = (self.px - self.fair) / self.fair * 1e4
            push_cands = np.where(np.abs(misprice) > 8.0)[0]
            for idx in push_cands[:4]: # Sweep top 4 mispriced assets
                if not self.tradable[idx]:
                    continue
                sgn = 1.0 if misprice[idx] > 0 else -1.0 # Push with the momentum
                sweep_qty = round_lot(min(float(self.int_long[idx]) * 0.3, 10.0), self.lot[idx])
                if sweep_qty > 0:
                    trades.append({"product_id": self.names[idx], "side": "BUY" if sgn > 0 else "SELL", "quantity": float(sweep_qty)})
                    self.stats["sweeps"] += 1

            if trades:
                return [{"type": "trades", "trades": trades}]
        except Exception:
            pass
        return None

    def hedge(self, market, portfolio):
        """Emergency inventory flattening before interval close."""
        try:
            self._tick(market)
            pos = self._vec_pos(portfolio)
            closing = bool(market.get("closing"))
            trades = []

            for i in range(len(self.names)):
                if not self.tradable[i]:
                    continue
                p = pos[i]
                limit = self.hard_long[i] if closing else self.int_long[i]
                if abs(p) > limit * 0.9:
                    excess = abs(p) - limit * 0.7
                    qty = round_lot(excess, self.lot[i])
                    if qty > 0:
                        trades.append((self.names[i], "SELL" if p > 0 else "BUY", float(qty)))
            return trades[:50]
        except Exception:
            return []

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            if bool(result.get("traded")):
                self.stats["rfqs_won"] += 1
                rec = self.orec.get(oid)
                if rec is not None:
                    self.last_won_rfqs.append(rec)
        except Exception:
            pass
