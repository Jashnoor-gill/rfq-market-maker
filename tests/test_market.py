import numpy as np

from rfqmm.market import PriceProcess, make_universe


def test_universe_shapes_and_positive_prices():
    u = make_universe(10, 30, seed=3)
    assert u.W.shape == (30, 10)
    assert u.exposure_matrix().shape == (40, 10)
    p = PriceProcess(u, np.random.default_rng(0)).prices
    assert p.shape == (40,) and np.all(p > 0)


def test_universe_is_deterministic():
    a, b = make_universe(8, 20, seed=5), make_universe(8, 20, seed=5)
    assert np.array_equal(a.W, b.W) and np.array_equal(a.limit, b.limit)


def test_derived_price_is_formula_plus_gap():
    u = make_universe(8, 20, seed=1)
    pp = PriceProcess(u, np.random.default_rng(1))
    prices = pp.prices
    assert np.allclose(prices[u.n_base:], u.formula_price(pp.bases) + pp.gaps)


def test_gap_is_mean_reverting_with_configured_phi():
    u = make_universe(8, 40, seed=2)
    pp = PriceProcess(u, np.random.default_rng(2))
    g = []
    for _ in range(4000):
        pp.step()
        g.append(pp.gaps.copy())
    g = np.array(g)
    # lag-1 autocorrelation of every gap should be close to phi
    ac = np.mean([np.corrcoef(g[:-1, i], g[1:, i])[0, 1] for i in range(g.shape[1])])
    assert abs(ac - u.gap_phi) < 0.03


def test_bases_are_martingales_on_average():
    u = make_universe(8, 10, seed=4)
    pp = PriceProcess(u, np.random.default_rng(4))
    start = pp.bases.copy()
    moves = []
    for _ in range(2000):
        before = pp.bases.copy()
        pp.step()
        moves.append((pp.bases - before) / u.base_sigma_px)
    assert abs(np.mean(moves)) < 0.03
    assert not np.array_equal(start, pp.bases)
