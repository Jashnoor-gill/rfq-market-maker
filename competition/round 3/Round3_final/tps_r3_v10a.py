"""Round 3 dealer (products A, B, C; C settles at A + B) - r3_v10 = r3_v9 with a scale-mixture drift prior.

r3_v10 change (strategies/r3/R3_V10.md): r3_v9's prior on the inherited drift rate a was "0 with prob pi, else
N(0, s_a^2)", with s_a fixed at the history's value; it over-trades when inherited drift is weaker than s_a (iter6:
weak -154, none -57 per session). r3_v10 averages over the drift strength: a ~ sum_c p_c N(0, (c s_a)^2) on
C_GRID = (0, .25, .5, 1, 1.5), p_0 = pi_fresh, the rest (1 - pi_fresh) split evenly. With z = sum g y, S = sum g^2:
z | c ~ N(0, v_c), v_c = sigma^2 S + c^2 s_a^2 S^2, posterior weights w_c ~ p_c N(z; 0, v_c), and
E[a | data] = sum_c w_c z / (S + sigma^2 / (c s_a)^2) (c = 0 contributes 0): the exact posterior mean (MMSE) under the
mixture; r3_v9's prior is the special case C_GRID = (0, 1). `lam_k` scales the order value (lam_o, lam_n) so the
points / PnL trade-off is one parameter. Everything else is r3_v9.

r3_v9 description:
r3_v9 = r3_v7r + inherited-drift estimator.

r3_v9 change (strategies/r3/R3_V9.md): a session can start with drift already running, pushed by RFQs from before
the session that the bot never sees (on the history, that inherited drift explains R2 .61 / .47 of a window's A / B
move; in-session flow .06 / .01). Model per price step: d_t = mu_flow(t) + a g(t) + sigma e_t, g(t) = (20 - floor(t/10))/20
= expected surviving share of drift alive at t = 0 (box H = 210, RFQs interval-aligned; verified on the history).
Prior a ~ N(0, s_a^2) (s_a = RMS inherited drift at a window start on the history). Exact Gaussian posterior mean
    a_hat = sum g y / (sum g^2 + sigma^2 / s_a^2),   y = price change minus the flow drift of that step,
is added to the flow drift: remaining drift M += a_hat * sum_{u >= t} g(u), rate += a_hat g(t). Everything else is r3_v7r.
Live sessions may start fresh (a = 0) or mid-stream; the docs do not say. Prior = mixture: a = 0 with prob pi_fresh, else
N(0, s_a^2). With z = sum g y, S = sum g^2: z ~ N(0, sigma^2 S) (fresh) or N(0, sigma^2 S + s_a^2 S^2) (mid-stream), so the
posterior weight of mid-stream is w = (1-pi) BF / ((1-pi) BF + pi) and the posterior mean of a is w * a_hat (MMSE under
the mixture; the bang-bang overlay is optimal for a linear payoff given that posterior mean). pi_fresh = 0.5.

r3_v7r description (unchanged below; its H is 210, not 180):

Four layers, one valuation (every number below is estimated offline from r3_data.csv / r3_rfqs.csv or from the
Round 2 live results; see strategies/r3/R3_DESIGN.md):

1. Informed-drift signal. Every RFQ of customer c, side s (+1 BUY / -1 SELL) on product p raises the drift of the
   base legs it loads on (A: A; B: B; C: A and B) by kappa_c * sigma_leg * s per tick for H = 180 ticks from the start
   of its interval, whether or not anyone fills it. kappa_c = empirical-Bayes posterior means (history fit, t up to
   5.3 for the pooled informed set). Expected remaining drift of leg X at tick t:
       M_X(t) = sum_active kappa_c sigma_X s_c * min(t_end - t, T - t).
2. Directional overlay. Base-factor exposures x_A = q_A + q_C, x_B = q_B + q_C (A and B settle at their last price, so
   held exposure earns the drift until settlement). Mean-variance target x*_X = M_X / (gamma sigma_X^2 tau), tau = ticks
   left, clipped to +/- overlay_cap; rebalanced only when the target moves by more than `band` units.
3. Gap book on g = C - A - B (AR(1), phi 0.931, innovation sd 0.036). Exact per-unit dynamic programme with states
   {-1, 0, +1}: 25 hold units (may be held into settlement, where the gap is worth 0) and 25 close units (in-session
   tier only, forced flat by the end). Unit switch cost = fee_C + fee_A + fee_B. On the final tradable update C is traded
   alone against its known settlement A + B (cost fee_C).
4. Quoting. For each RFQ choose the edge e (price units, in our favour) on a tick grid maximising
       P(win | e) * [ q e + v_struct + lam_o + lam_n q ref ],
   P(win | e) = P(customer limit >= e) * S_q(e): the first factor is exact (limit offset ~ U(0.05, 0.25)); S_q is the
   survival of the best rival edge for size bucket q, prior = Round 2 live winning edges, updated from every public
   result. v_struct = gap value of the fill (DP) + change in rebalancing fees toward the overlay target. lam_o, lam_n =
   marginal points of an order / of notional in PnL units under the Round 3 LINEAR rank scoring (Round 2 live field).
   RFQs are priced sequentially; each one's expected fill updates the position used for the next (v_hybrid idea).
Engineering: every callback is wrapped (never raises), no file or network I/O, numpy + stdlib + rfq.sdk only,
per-session reset if a runner reuses the object, no-op on_fill / on_market / on_reject / on_session_end.
"""
import math

import numpy as np

try:
    from rfq.sdk import round_lot, round_quote
except ImportError:                     # SDK missing: line-for-line copies of the kit's rfq.sdk
    from decimal import Decimal as _Dec, ROUND_CEILING as _R_CEIL, ROUND_DOWN as _R_DOWN, ROUND_FLOOR as _R_FLOOR

    def round_quote(price, tick_size, customer_side):
        tick = _Dec(str(tick_size))
        rounding = _R_CEIL if customer_side == "BUY" else _R_FLOOR
        return float((_Dec(str(float(price))) / tick).to_integral_value(rounding=rounding) * tick)

    def round_lot(quantity, lot_size):
        lot = _Dec(str(lot_size))
        return float((_Dec(str(float(quantity))) / lot).to_integral_value(rounding=_R_DOWN) * lot)

# ---------------------------------------------------------------- offline estimates (history + R2 live)
KAPPA = {"B7TR": 0.00952, "CN1W": 0.00305, "FK5S": 0.01416, "H3VN": 0.01456, "LW2K": 0.00294, "MR8Y": 0.00442, "QX4M": 0.00201, "SA4L": 0.00037, "TJ6D": 0.0, "VG2P": 0.00958, "YD7H": 0.0, "ZP9C": 0.00295}   # EB x2, negatives -> 0 (CUSTOMER_REPORT.md)
S_A = {"A": 0.0540, "B": 0.0255}                # RMS inherited drift per tick at a window start (history, full kappas)
C_GRID = (0.0, 0.25, 0.5, 1.0, 1.5)              # drift-strength multiples of s_a averaged over (scale mixture)
DRIFT_H = 210                                     # ticks an RFQ's drift lasts (OOS-selected, confirmed t 3.1)
Q_NORM = 5.33                                     # drift is proportional to quantity / mean quantity
SIGMA = {"A": 0.380, "B": 0.202}                  # per-tick sd of the legs
LOAD = {"A": (1.0, 0.0), "B": (0.0, 1.0), "C": (1.0, 1.0)}
GAP_PHI, GAP_SD = 0.931, 0.036
DEF_LIM = {"A": 50, "B": 50, "C": 25}
DEF_FEE = {"A": 0.01, "B": 0.01, "C": 0.02}
TICKS_TOTAL = 123                                 # 12 intervals x 10 + 3 closing updates; last tradable index
# R3 field winning edges (filled RFQs, field srv on dev sessions d3m/d3f, evaluate/r3/collect_edges.py) by size:
# quantiles 5%..95% step 5%. Replaces r3_v9's Round 2 prior (PREREG_iter7.md).
PRIOR_Q = {2: [-0.166, -0.159, -0.155, -0.152, -0.149, -0.147, -0.145, -0.144, -0.143, -0.142, -0.142, -0.141, -0.14, -0.139, -0.138, -0.137, -0.137, -0.136, -0.135],
           4: [-0.141, -0.098, -0.094, -0.09, -0.088, -0.086, -0.084, -0.083, -0.082, -0.081, -0.08, -0.08, -0.079, -0.078, -0.077, -0.076, -0.075, -0.074, -0.073],
           10: [-0.114, -0.091, -0.086, -0.084, -0.081, -0.079, -0.076, -0.071, -0.045, -0.044, -0.043, -0.042, -0.041, -0.04, -0.039, -0.038, -0.037, -0.037, -0.035]}
EDGE_GRID = np.round(np.arange(-0.20, 0.2501, 0.01), 4)


def _bucket(q):
    return 2 if q <= 3 else (4 if q <= 7 else 10)


class _RivalModel:
    """Survival S_q(e) = P(best rival edge > e) per size bucket: prior pseudo-sample (R2 live) + observed winning
    edges of rivals (exact) + our wins (right-censored at our edge, counted as 'rival > e' mass)."""

    def __init__(self, n0):
        self.obs = {b: list(PRIOR_Q[b]) for b in PRIOR_Q}
        self.w = {b: [n0 / len(PRIOR_Q[b])] * len(PRIOR_Q[b]) for b in PRIOR_Q}
        self.cens = {b: [] for b in PRIOR_Q}
        self.cache = {}

    def add_rival(self, q, e):
        b = _bucket(q)
        self.cache.pop(b, None)
        self.obs[b].append(e)
        self.w[b].append(1.0)

    def add_censored(self, q, e):
        self.cens[_bucket(q)].append(e)
        self.cache.pop(_bucket(q), None)

    def survival_at(self, q, eg, tick, tie_share):
        """P(we win against rivals) at true lattice edges eg: rival strictly worse (edge > eg) wins for us, an exact
        tie (same tick) is shared with probability tie_share."""
        b = _bucket(q)
        o, w = np.asarray(self.obs[b]), np.asarray(self.w[b])
        c = np.asarray(self.cens[b]) if self.cens[b] else np.zeros(0)
        tot = w.sum() + len(c)
        h = 0.25 * tick
        gt = (w[None, :] * (o[None, :] > eg[:, None] + h)).sum(1) + (c[None, :] > eg[:, None] + h).sum(1)
        eq = (w[None, :] * (np.abs(o[None, :] - eg[:, None]) <= h)).sum(1) + (np.abs(c[None, :] - eg[:, None]) <= h).sum(1)
        return np.clip((gt + tie_share * eq) / tot, 1e-4, 1.0)

    def survival(self, q):
        b = _bucket(q)
        if b in self.cache:
            return self.cache[b]
        o, w = np.asarray(self.obs[b]), np.asarray(self.w[b])
        c = np.asarray(self.cens[b]) if self.cens[b] else np.zeros(0)
        tot = w.sum() + len(c)
        # P(rival > e): exact observations above e + censored points (rival known > c) for e < c
        s = np.array([(w[o > e].sum() + (c > e).sum()) / tot for e in EDGE_GRID])
        self.cache[b] = np.clip(s, 1e-4, 1.0)
        return self.cache[b]


def _solve_units(T, grid, trans, cost, cost_last, force_flat):
    """Per-unit DP. V[t, s, i]: value of a unit in state s (index 0:-1, 1:0, 2:+1) at tick t, gap grid i, before
    trading at t. Reward of switching s->s' at gap g: -(s'-s) g - c |s'-s|; after T: 0 (settlement at zero gap) or,
    for close units, must be flat."""
    S = np.array([-1.0, 0.0, 1.0])
    n = len(grid)
    V = np.zeros((T + 2, 3, n))
    cont = np.zeros((3, n))                          # E[value at t+1 | state, g_t]
    if force_flat:
        cont[0, :] = cont[2, :] = -1e6               # beyond T a close unit may not be open
    pol = np.zeros((T + 1, 3, n), dtype=np.int8)
    for t in range(T, -1, -1):
        c = cost_last if t == T else cost
        best = np.full((3, n), -1e18)
        for s in range(3):
            for s2 in range(3):
                r = -(S[s2] - S[s]) * grid - c * abs(S[s2] - S[s]) + cont[s2]
                better = r > best[s]
                best[s] = np.where(better, r, best[s])
                pol[t, s] = np.where(better, s2, pol[t, s])
        V[t] = best
        cont = best @ trans.T                        # E over next gap: trans[i, j] = P(g_{t} = j | g_{t-1} = i)
    return V, pol


class Dealer:
    def __init__(self, gamma=0.0, overlay_cap=150.0, band=3.0, lam_o=0.2, lam_n=0.00012, use_overlay=True,
                 use_gap=True, use_quotes=True, kappa_scale=1.0, n0=40.0, min_value=0.0, max_frac_limit=1e9, form="clip", lattice=True, tie_share=0.5,
                 c_overlay=False, inherit=False, s_a=None, pi_fresh=0.5, lam_k=2.0):
        self._kw = dict(gamma=gamma, overlay_cap=overlay_cap, band=band, lam_o=lam_o, lam_n=lam_n,
                        use_overlay=use_overlay, use_gap=use_gap, use_quotes=use_quotes, kappa_scale=kappa_scale,
                        n0=n0, min_value=min_value, max_frac_limit=max_frac_limit, form=form, lattice=lattice,
                        tie_share=tie_share, c_overlay=c_overlay, inherit=inherit, s_a=s_a, pi_fresh=pi_fresh, lam_k=lam_k)
        self.gamma, self.cap, self.band, self.form = float(gamma), float(overlay_cap), float(band), str(form)
        self.lattice, self.tie_share, self.c_overlay = bool(lattice), float(tie_share), bool(c_overlay)
        self.lam_o, self.lam_n = float(lam_o) * float(lam_k), float(lam_n) * float(lam_k)
        self.use_overlay, self.use_gap, self.use_quotes = bool(use_overlay), bool(use_gap), bool(use_quotes)
        self.kscale, self.min_value, self.maxfrac = float(kappa_scale), float(min_value), float(max_frac_limit)
        self.rivals = _RivalModel(float(n0))
        self.v0, self.last_v, self.last_iid, self.closing_v0, self.was_closing = None, None, None, None, False
        self.anchor_iid = None
        self.inherit = bool(inherit)
        self.s_a = dict(S_A if s_a is None else s_a)
        self.pi_fresh = min(1.0, max(0.0, float(pi_fresh)))
        self.inh_sgy, self.inh_sgg, self.inh_t, self.inh_px = {"A": 0.0, "B": 0.0}, {"A": 0.0, "B": 0.0}, None, None
        self.n_int, self.T_end = 12, TICKS_TOTAL
        self.seen, self.signals = set(), []           # (t_start, t_end, dA, dB)
        self.my_quotes = {}                           # order_id -> (edge, q, product)
        self.order_info = {}                          # order_id -> order dict (customer, side, q, product)
        self.ref_at = {}                              # interval -> reference prices at last quote
        self.ov_target = {"A": 0.0, "B": 0.0}
        sd = GAP_SD / math.sqrt(1 - GAP_PHI ** 2)
        self.grid = np.linspace(-5 * sd, 5 * sd, 81)
        d = self.grid[1] - self.grid[0]
        mu = GAP_PHI * self.grid
        z = (self.grid[None, :] - mu[:, None]) / GAP_SD
        tr = np.exp(-0.5 * z * z)
        self.trans = tr / tr.sum(axis=1, keepdims=True)
        fee_gap = DEF_FEE["A"] + DEF_FEE["B"] + DEF_FEE["C"]
        self.Vh, self.Ph = _solve_units(TICKS_TOTAL, self.grid, self.trans, fee_gap, DEF_FEE["C"], False)
        # close units: flat one update before the final tick (one-tick buffer against a missed final update)
        self.Vc, self.Pc = _solve_units(TICKS_TOTAL - 1, self.grid, self.trans, fee_gap, fee_gap, True)
        self._d = d

    # ------------------------------------------------------------ helpers
    def _t(self, market):
        v = int(market.get("price_version") or 0)
        if self.v0 is None:
            self.v0 = v
            # started mid-session (runner restarted): put the clock on the interval grid, TICKS_PER_INTERVAL
            # updates per interval, then re-anchor exactly at the first interval change. A start in interval 1
            # never enters this branch, so the normal path is unchanged.
            try:
                i0 = int(market.get("interval_id") or 1)
            except Exception:
                i0 = 1
            if i0 > 1:
                self.v0, self.anchor_iid = v - 10 * (i0 - 1), i0
        elif self.anchor_iid is not None:
            try:
                i = int(market.get("interval_id") or 0)
            except Exception:
                i = 0
            if i > self.anchor_iid:
                self.v0, self.anchor_iid = v - 10 * (i - 1), None
        try:
            self.n_int = max(self.n_int, int(market.get("interval_id") or 0))
        except Exception:
            pass
        self.T_end = 10 * self.n_int + 3
        return max(0, v - self.v0)

    def _tdp(self, t):
        """Tick index on the DP clock (its terminal is the session's last tradable update)."""
        return max(0, min(TICKS_TOTAL, t - (self.T_end - TICKS_TOTAL)))

    def _session_check(self, market):
        try:
            v, i, c = int(market.get("price_version") or 0), int(market.get("interval_id") or 0), bool(market.get("closing"))
        except Exception:
            return
        if self.last_v is not None and (v < self.last_v or i < (self.last_iid or 0) or (self.was_closing and not c)):
            kw = self._kw
            self.__dict__.clear()
            Dealer.__init__(self, **kw)
        self.last_v, self.last_iid, self.was_closing = v, i, c
        if c and self.closing_v0 is None:
            self.closing_v0 = v

    def _final_tick(self, market):
        if not market.get("closing") or self.closing_v0 is None:
            return False
        return int(market.get("price_version") or 0) - self.closing_v0 >= 3

    @staticmethod
    def _lim(spec, product, closing):
        if closing:
            lg, sh = spec.get("max_long"), spec.get("max_short")
        else:
            lg = spec.get("interval_max_long", spec.get("max_long"))
            sh = spec.get("interval_max_short", spec.get("max_short"))
        d = DEF_LIM[product] * (1 if closing else 2)
        lg = d if lg is None else float(lg)
        sh = d if sh is None else float(sh)
        return min(lg, sh)

    @staticmethod
    def _fee(spec, product):
        f = spec.get("fee_per_unit")
        return DEF_FEE[product] if f is None else float(f)

    def _register(self, orders, iid):
        t0 = max(0, (int(iid) - 1) * 10)
        for o in orders:
            oid = o.get("order_id")
            if oid in self.seen:
                continue
            self.seen.add(oid)
            self.order_info[oid] = o
            k = KAPPA.get(o.get("customer_id"), 0.0) * self.kscale * float(o.get("quantity") or 0) / Q_NORM
            if not k:
                continue
            s = 1.0 if str(o.get("side", "")).upper().strip() == "BUY" else -1.0
            la, lb = LOAD.get(o.get("product_id"), (0.0, 0.0))
            self.signals.append((t0, t0 + DRIFT_H, k * SIGMA["A"] * s * la, k * SIGMA["B"] * s * lb))

    @staticmethod
    def _g(u):
        """Expected surviving share at tick u of the drift alive at tick 0 (H = 210, interval-aligned boxes)."""
        return max(0, 20 - int(u) // 10) / 20.0

    def _gsum(self, t0, t1):
        return sum(self._g(u) for u in range(int(t0), int(t1)))

    def _flow_steps(self, t0, t1):
        """Flow drift of legs (A, B) summed over the steps u = t0 .. t1-1."""
        fa = fb = 0.0
        for s0, s1, da, db in self.signals:
            n = max(0, min(s1, t1) - max(s0, t0))
            fa += da * n
            fb += db * n
        return fa, fb

    def _observe(self, market, t):
        """Update the inherited-drift posterior with the price change since the last seen update."""
        if not self.inherit:
            return
        try:
            px = {X: float(market["prices"][X]) for X in ("A", "B")}
        except Exception:
            return
        if not all(math.isfinite(v) for v in px.values()):
            return
        if self.inh_t is not None and t > self.inh_t:
            k = t - self.inh_t
            G = self._gsum(self.inh_t, t)
            if G > 0:
                fa, fb = self._flow_steps(self.inh_t, t)
                for X, f in (("A", fa), ("B", fb)):
                    y = px[X] - self.inh_px[X] - f
                    self.inh_sgy[X] += G * y / k
                    self.inh_sgg[X] += G * G / k
        if self.inh_t is None or t > self.inh_t:
            self.inh_t, self.inh_px = t, px

    def _a_hat(self, X):
        """Posterior mean of the inherited drift rate under the scale mixture sum_c p_c N(0, (c s_a)^2)."""
        s = self.s_a.get(X, 0.0)
        z, S, v = self.inh_sgy[X], self.inh_sgg[X], SIGMA[X] ** 2
        if not self.inherit or s <= 0 or S <= 0 or self.pi_fresh >= 1:
            return 0.0
        pos = [c for c in C_GRID if c > 0]
        logs, means = [], []
        for c in C_GRID:
            p = self.pi_fresh if c == 0 else (1.0 - self.pi_fresh) / len(pos)
            if p <= 0:
                continue
            vc = v * S + (c * s) ** 2 * S * S
            logs.append(math.log(p) - 0.5 * math.log(vc) - 0.5 * z * z / vc)
            means.append(0.0 if c == 0 else z / (S + v / (c * s) ** 2))
        m = max(logs)
        w = [math.exp(l - m) for l in logs]
        return sum(wi * mi for wi, mi in zip(w, means)) / sum(w)

    def _drift(self, t):
        """(rate_A, rate_B) now, and expected remaining drift (M_A, M_B) to the last tick."""
        ra = rb = ma = mb = 0.0
        if self.inherit:
            aa, ab = self._a_hat("A"), self._a_hat("B")
            G = self._gsum(t, self.T_end)
            ra, rb, ma, mb = aa * self._g(t), ab * self._g(t), aa * G, ab * G
        for t0, t1, da, db in self.signals:
            if t1 <= t:
                continue
            start = max(t, t0)
            left = max(0, min(t1, self.T_end) - start)
            if t0 <= t:
                ra += da
                rb += db
            ma += da * left
            mb += db * left
        return ra, rb, ma, mb

    def _targets(self, t, closing):
        if not self.use_overlay:
            return {"A": 0.0, "B": 0.0}
        _, _, ma, mb = self._drift(t)
        tau = max(1, self.T_end - t)
        out = {}
        for X, m in (("A", ma), ("B", mb)):
            if self.gamma <= 0:
                x = math.copysign(self.cap, m) if abs(m) > DEF_FEE[X] else 0.0
            else:
                x = m / (self.gamma * SIGMA[X] ** 2 * tau)
                if self.form == "tanh":                      # smooth saturation instead of a hard clip
                    x = self.cap * math.tanh(x / self.cap)
            out[X] = max(-self.cap, min(self.cap, x))
        return out

    def _gap_index(self, g):
        return int(round(min(max((g - self.grid[0]) / self._d, 0), len(self.grid) - 1)))

    def _gap_target(self, y, g, t, caps):
        """Optimal C-units y' from current y under the unit DPs (hold units first, then close units)."""
        if not self.use_gap:
            return 0.0
        i = self._gap_index(g)
        hold, close = caps
        tt = self._tdp(t)
        n = abs(int(round(y)))
        sgn = 1 if y > 0 else -1
        target = 0
        for k in range(hold + close):
            P, tk = (self.Ph, tt) if k < hold else (self.Pc, min(tt, TICKS_TOTAL - 1))
            s = (1 if sgn > 0 else -1) if k < n else 0
            s2 = int(P[tk, s + 1, i]) - 1
            target += s2
        return float(target)

    def _unit_value(self, y, g, t, caps):
        """Value of a book of y C-units (continuation, before trading at t)."""
        i = self._gap_index(g)
        hold, close = caps
        tt = self._tdp(t)
        n = abs(int(round(y)))
        s = 1 if y > 0 else -1
        v = 0.0
        for k in range(min(n, hold + close)):
            V, tk = (self.Vh, tt) if k < hold else (self.Vc, min(tt, TICKS_TOTAL - 1))
            v += V[tk, s + 1, i] - V[tk, 1, i]
        return v

    # ------------------------------------------------------------ callbacks
    def quote(self, orders, market, portfolio):
        try:
            self._session_check(market)
            return self._quote(orders, market, portfolio)
        except Exception:
            try:
                return {o["order_id"]: None for o in orders or [] if isinstance(o, dict) and "order_id" in o}
            except Exception:
                return {}

    def _quote(self, orders, market, portfolio):
        t = self._t(market)
        iid = market.get("interval_id") or 1
        self._register(orders, iid)
        self._observe(market, t)
        if not self.use_quotes:
            return {o["order_id"]: None for o in orders}
        prices, prods = market["prices"], market["products"]
        closing = bool(market.get("closing"))
        pos = {p: float((portfolio.get("positions") or {}).get(p, 0.0)) for p in ("A", "B", "C")}
        g = prices["C"] - prices["A"] - prices["B"]
        caps = self._caps(prods)
        tgt = self._targets(t, closing)
        out = {}
        self.ref_at[iid] = dict(prices)
        exp = dict(pos)                                   # expected positions after earlier RFQs of this batch
        for o in sorted(orders, key=lambda o: -float(o.get("quantity") or 0)):
            oid = o.get("order_id")
            p = o.get("product_id")
            side = str(o.get("side", "")).upper().strip()
            q = float(o.get("quantity") or 0)
            if p not in ("A", "B", "C") or side not in ("BUY", "SELL") or q <= 0:
                out[oid] = None
                continue
            d = -q if side == "BUY" else q                # our position change if filled
            spec = prods.get(p, {})
            L = self._lim(spec, p, False)
            if abs(exp[p] + d) > self.maxfrac * L + 1e-9 and abs(exp[p] + d) > abs(exp[p]):
                out[oid] = None
                continue
            v = self._struct_value(p, d, exp, prices, g, t, caps, tgt, prods)
            ref = prices[p]
            tick = spec.get("tick_size", 0.01) or 0.01
            if self.lattice:
                # decide on the tick lattice: the quote that is actually sent and its true edge vs the reference
                prices_k = np.array([round_quote(ref + e if side == "BUY" else ref - e, tick, side) for e in EDGE_GRID])
                eg = (prices_k - ref) if side == "BUY" else (ref - prices_k)
                S = self.rivals.survival_at(q, eg, tick, self.tie_share)
            else:
                prices_k, eg = None, EDGE_GRID
                S = self.rivals.survival(q)
            pc = np.clip((0.25 - eg) / 0.20, 0.0, 1.0)
            pw = pc * S
            val = pw * (q * eg + v + self.lam_o + self.lam_n * q * ref)
            k = int(np.argmax(val))
            if val[k] <= self.min_value:
                out[oid] = None
                continue
            e = float(eg[k])
            price = float(prices_k[k]) if self.lattice else (ref + e if side == "BUY" else ref - e)
            if price <= 0:
                out[oid] = None
                continue
            out[oid] = price if self.lattice else round_quote(price, tick, side)
            self.my_quotes[oid] = (e, q, p)
            pwin = float(pw[k])
            exp[p] += pwin * d
        return out

    def _caps(self, prods):
        lc = self._lim(prods.get("C", {}), "C", True)
        li = self._lim(prods.get("C", {}), "C", False)
        hold = int(min(lc, 25))
        return hold, int(max(0, min(li, 50) - hold))

    def _struct_value(self, p, d, pos, prices, g, t, caps, tgt, prods):
        """Value (PnL units) of receiving d units of p at the reference price, beyond the edge."""
        v = 0.0
        xa, xb, y = pos["A"] + pos["C"], pos["B"] + pos["C"], pos["C"]
        la, lb = LOAD[p]
        fa, fb = self._fee(prods.get("A", {}), "A"), self._fee(prods.get("B", {}), "B")
        # rebalancing fees toward the overlay target (exposure moves by d on each loaded leg)
        if la:
            v += fa * (abs(tgt["A"] - xa) - abs(tgt["A"] - xa - d))
        if lb:
            v += fb * (abs(tgt["B"] - xb) - abs(tgt["B"] - xb - d))
        if p == "C" and self.use_gap:
            # bought d C-units at the reference: a gap trade at g with no C fee; value via the unit DP
            v += -d * g + self._unit_value(y + d, g, t, caps) - self._unit_value(y, g, t, caps)
        elif p == "C":
            v -= abs(d) * self._fee(prods.get("C", {}), "C")
        # one tick of drift before the hedge
        ra, rb, _, _ = self._drift(t)
        v += d * (la * ra + lb * rb)
        return v

    def hedge(self, market, portfolio):
        try:
            self._session_check(market)
            return self._hedge(market, portfolio)
        except Exception:
            return []

    def _hedge(self, market, portfolio):
        t = self._t(market)
        self._observe(market, t)
        prices, prods = market["prices"], market["products"]
        closing = bool(market.get("closing"))
        final = self._final_tick(market)
        pos = {p: float((portfolio.get("positions") or {}).get(p, 0.0)) for p in ("A", "B", "C")}
        g = prices["C"] - prices["A"] - prices["B"]
        caps = self._caps(prods)
        y = pos["C"]
        if final:
            # C trades against its known settlement A + B: keep up to the end limit on the profitable side
            Lc = self._lim(prods.get("C", {}), "C", True)
            fc = self._fee(prods.get("C", {}), "C")
            y2 = (-Lc if g > fc else (Lc if g < -fc else max(-Lc, min(Lc, y)))) if self.use_gap else max(-Lc, min(Lc, y))
            tgt = {"A": pos["A"] + y, "B": pos["B"] + y}      # keep exposures (legs settle at current prices)
            # but the legs must also satisfy their end limits
            new = {"C": y2, "A": pos["A"], "B": pos["B"]}
            for X in ("A", "B"):
                LX = self._lim(prods.get(X, {}), X, True)
                new[X] = max(-LX, min(LX, new[X]))
            return self._orders(pos, new, prods)
        y2 = self._gap_target(y, g, t, caps) if self.use_gap else 0.0
        if abs(g) > 0.8:                                   # structural-break guard (8 stationary sd)
            y2 = y
        tg = self._targets(t, closing)
        for X in ("A", "B"):                               # no-trade band around the overlay target
            cur = pos[X] + pos["C"]
            if abs(tg[X] - cur) <= self.band and (tg[X] == 0 or math.copysign(1, tg[X]) == math.copysign(1, cur or tg[X])):
                tg[X] = cur
        new = {"C": y2, "A": tg["A"] - y2, "B": tg["B"] - y2}
        # project onto the binding limits: during-session limits, end limits from 2 updates into the closing window
        endtier = closing and self.closing_v0 is not None and int(market.get("price_version") or 0) - self.closing_v0 >= 2
        Lc = self._lim(prods.get("C", {}), "C", endtier)
        new["C"] = max(-Lc, min(Lc, new["C"]))
        if self.c_overlay and self.use_overlay:
            # C carries exposure to both legs: pick the C position closest to the gap DP's choice among those that let
            # both legs reach their overlay targets within limits (exposure X = leg X + C)
            LA, LB = self._lim(prods.get("A", {}), "A", endtier), self._lim(prods.get("B", {}), "B", endtier)
            lo = max(tg["A"] - LA, tg["B"] - LB, -Lc)
            hi = min(tg["A"] + LA, tg["B"] + LB, Lc)
            if lo <= hi:
                new["C"] = max(lo, min(hi, new["C"]))
            elif tg["A"] * tg["B"] > 0:
                # infeasible but same direction: as far toward it as C allows
                new["C"] = max(-Lc, min(Lc, math.copysign(min(abs(tg["A"]) - LA, abs(tg["B"]) - LB, Lc), tg["A"])))
        for X in ("A", "B"):
            LX = self._lim(prods.get(X, {}), X, endtier)
            new[X] = max(-LX, min(LX, tg[X] - new["C"]))
        return self._orders(pos, new, prods)

    def _orders(self, pos, new, prods):
        out = []
        for p in ("C", "A", "B"):
            spec = prods.get(p, {})
            if spec.get("tradable_against_exchange") is False:
                continue
            dq = new[p] - pos[p]
            q = round_lot(abs(dq), spec.get("lot_size", 1) or 1)
            if q > 0:
                out.append((p, "BUY" if dq > 0 else "SELL", q))
        return out

    def on_customer_result(self, result):
        try:
            oid = result.get("order_id")
            info = self.order_info.get(oid)
            if not info or result.get("status") != "filled" or result.get("price") is None:
                return
            p, side, q = info.get("product_id"), str(info.get("side", "")).upper(), float(info.get("quantity") or 0)
            ref = (self.ref_at.get(result.get("interval_id")) or {}).get(p)
            if ref is None:
                return
            e = (result["price"] - ref) if side == "BUY" else (ref - result["price"])
            if result.get("traded"):
                self.rivals.add_censored(q, e)
            else:
                self.rivals.add_rival(q, e)
        except Exception:
            pass

    # harness compatibility: no-op callbacks some runners call directly
    def on_fill(self, *a, **k):
        pass

    def on_market(self, *a, **k):
        pass

    def on_market_info(self, *a, **k):
        pass

    def on_reject(self, *a, **k):
        pass

    def on_customer_order(self, *a, **k):
        pass

    def on_session_end(self, *a, **k):
        pass
