import numpy as np

from rfqmm import FixedSpreadDealer, MarketMaker, Session


def _field(seed):
    return [MarketMaker("mm"), FixedSpreadDealer("a", 5.0, seed=seed), FixedSpreadDealer("b", 8.0, hedge=True, seed=seed + 1)]


def test_sessions_are_reproducible():
    r1 = Session(_field(1), seed=1, n_intervals=15, rfq_per_interval=30).run()
    r2 = Session(_field(1), seed=1, n_intervals=15, rfq_per_interval=30).run()
    assert [round(r1.pnl(n), 6) for n in r1.accounts] == [round(r2.pnl(n), 6) for n in r2.accounts]


def test_different_seeds_differ():
    r1 = Session(_field(1), seed=1, n_intervals=15, rfq_per_interval=30).run()
    r2 = Session(_field(2), seed=2, n_intervals=15, rfq_per_interval=30).run()
    assert r1.pnl("mm") != r2.pnl("mm")


def test_duplicate_dealer_names_rejected():
    import pytest
    with pytest.raises(ValueError):
        Session([FixedSpreadDealer("x", 5), FixedSpreadDealer("x", 6)])


def test_accounting_identity():
    """Cash only moves through fills and hedges; PnL = cash + marked positions - fees - penalties."""
    r = Session(_field(3), seed=3, n_intervals=20, rfq_per_interval=40).run()
    for name, a in r.accounts.items():
        assert np.isclose(r.pnl(name), a.cash + a.positions @ r.final_prices - a.fees - a.penalties)
        assert a.fees >= 0 and a.penalties >= 0


def test_every_fill_is_inside_the_customer_limit():
    """A dealer quoting absurdly wide never trades; one quoting at the reference price always can."""
    far = FixedSpreadDealer("far", 500.0, jitter=0.0)
    r = Session([far], seed=0, n_intervals=10, rfq_per_interval=30).run()
    assert r.accounts["far"].fills == 0
    at_ref = FixedSpreadDealer("ref", 0.0, respect_limits=False, jitter=0.0)
    # no informed/dumb customers -> the reference price does not move before matching
    r = Session([at_ref], seed=0, n_intervals=10, rfq_per_interval=30, n_informed=0, n_dumb=0, n_normal=12).run()
    assert r.accounts["ref"].fills == 10 * 30


def test_hedge_trades_cannot_push_a_position_past_its_limit():
    u = Session([MarketMaker("mm")], seed=0).universe
    s = Session([MarketMaker("mm")], seed=0)
    acc = type("A", (), {})()
    from rfqmm.session import DealerAccount
    acc = DealerAccount("x", np.zeros(u.n_products))
    prices = s.price_process.prices
    s._execute_hedge(acc, [(0, 10_000.0)], prices)
    assert acc.positions[0] <= u.limit[0] + 1e-9
    s._execute_hedge(acc, [(0, 10_000.0)], prices)       # already at the limit: rejected
    assert acc.positions[0] <= u.limit[0] + 1e-9
    s._execute_hedge(acc, [(0, -5.0)], prices)           # reducing is always allowed
    assert acc.positions[0] == u.limit[0] - 5.0
