import numpy as np

from rfqmm import MarketMaker, Session, make_universe
from rfqmm.fairvalue import FairValue
from rfqmm.informedness import CustomerModel
from rfqmm.market import PriceProcess
from rfqmm.pricing import WinCurve, choose_edge
from rfqmm.risk import Governor, base_hedge, trim_to_limit


def test_fair_value_pulls_derived_towards_formula():
    u = make_universe(6, 10, seed=0)
    pp = PriceProcess(u, np.random.default_rng(0))
    fv = FairValue(u)
    prices = pp.prices
    gap = fv.gap(prices)
    fair = fv.fair(prices)
    assert np.allclose(fair[:u.n_base], prices[:u.n_base])                       # bases: martingale
    assert np.allclose(fair[u.n_base:] - prices[u.n_base:], -(1 - u.gap_phi) * gap)
    assert np.allclose(FairValue(u, use_gap=False).fair(prices), prices)


def test_customer_model_recovers_customer_types():
    mm = MarketMaker("mm")
    ses = Session([mm], seed=3, n_intervals=120, rfq_per_interval=60)
    ses.run()
    true = ses.customers.types
    est = mm.customers.labels()[:len(true)]
    assert (true == est).mean() >= 0.9


def test_customer_model_prior_shrinks_small_samples():
    cm = CustomerModel(2, prior_n=40.0)
    cm.sa[0], cm.sq[0] = 5.0, 1.0           # one lucky observation
    assert abs(cm.slope(0)) < 0.13


def test_win_curve_is_decreasing_in_edge_and_learns():
    w = WinCurve()
    p = w.prob(np.array([0.0, 5.0, 20.0]))
    assert p[0] > p[1] > p[2]
    b0 = w.b
    for _ in range(300):                      # high edges keep losing -> curve steepens / shifts down
        w.update(15.0, False)
    assert w.prob(15.0) < WinCurve().prob(15.0)
    assert w.b != b0


def test_choose_edge_covers_cost_and_responds_to_risk_cost():
    grid = np.arange(-6, 40.5, 0.5)
    w = WinCurve()
    e0, ev0 = choose_edge(w, 0.0, 3.0, 0.0, grid)
    e1, _ = choose_edge(w, 0.0, 3.0, 6.0, grid)      # costly inventory change -> demand more edge
    e2, _ = choose_edge(w, 0.0, 3.0, -6.0, grid)     # reduces risk -> accept less edge
    assert e0 > 3.0 and ev0 > 0
    assert e2 < e0 < e1


def test_governor_blocks_limit_breaching_quotes_but_allows_reducing_ones():
    u = make_universe(5, 10, seed=1)
    g = Governor(u)
    pos = np.zeros(u.n_products)
    p = u.n_base                                # a derived product
    pos[p] = u.limit[p]
    reserved = g.new_interval()
    assert not g.allow(pos, reserved, p, side=-1, qty=1.0)        # customer sells -> we buy more: blocked
    assert g.allow(pos, reserved, p, side=+1, qty=1.0)            # customer buys -> we sell: reduces


def test_base_hedge_zeroes_the_net_base_exposure():
    u = make_universe(6, 12, seed=2)
    pos = np.zeros(u.n_products)
    pos[u.n_base + 0] = 4.0
    pos[u.n_base + 3] = -3.0
    pos[1] = 2.0
    for b, q in base_hedge(u, pos):
        pos[b] += q
    residual = u.exposure_matrix().T @ pos
    assert np.max(np.abs(residual)) <= 0.5 + 1e-9      # only the rounding to whole lots is left


def test_trim_to_limit_only_acts_near_the_limit():
    u = make_universe(4, 6, seed=3)
    pos = np.zeros(u.n_products)
    assert trim_to_limit(u, pos) == []
    p = u.n_base
    pos[p] = u.limit[p]
    trades = trim_to_limit(u, pos)
    assert trades and trades[0][0] == p and trades[0][1] < 0


def test_ablation_flags_change_behaviour_not_the_interface():
    s = Session([MarketMaker("mm", use_governor=False, use_hedge=False)], seed=0, n_intervals=5,
                rfq_per_interval=20).run()
    assert s.accounts["mm"].hedge_notional == 0.0
