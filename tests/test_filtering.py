import numpy as np

from tailnet.filtering import (
    common_vol_scale,
    ewma_standardise,
    market_residuals,
    remove_pc_factors,
    tail_events,
    two_way_standardise,
)


def test_ewma_uses_only_past_information():
    r = np.random.default_rng(0).standard_normal(500)
    z1, s1 = ewma_standardise(r)
    r2 = r.copy()
    r2[300] = 50.0  # a shock at t=300 must not change sigma at or before t=300
    _, s2 = ewma_standardise(r2)
    assert np.allclose(s1[:301], s2[:301], equal_nan=True)
    assert s2[301] > s1[301]


def test_common_vol_scale_is_one_for_unit_normal():
    E = np.random.default_rng(1).standard_normal((5000, 200))
    assert abs(np.median(common_vol_scale(E)) - 1) < 0.02


def test_two_way_removes_common_volatility_burst():
    rng = np.random.default_rng(2)
    E = rng.standard_normal((1000, 50))
    E[400:420] *= 4.0  # market-wide volatility surprise
    Et, s = two_way_standardise(E)
    assert s[400:420].mean() > 3 and abs(Et[400:420].std() - 1) < 0.15


def test_market_residuals_and_events():
    rng = np.random.default_rng(3)
    zm = rng.standard_normal(2000)
    Z = 0.8 * zm[:, None] + rng.standard_normal((2000, 3))
    E, beta = market_residuals(Z, zm)
    assert np.allclose(beta, 0.8, atol=0.08)
    ev, thr = tail_events(E, 0.05)
    assert np.allclose(ev.mean(0), 0.05, atol=0.002)
    ev2, _ = tail_events(E, thresholds=thr)
    assert (ev2 == ev).all()


def test_remove_pc_factors_kills_a_sector_factor():
    rng = np.random.default_rng(7)
    f = rng.standard_normal(3000)
    E = rng.standard_normal((3000, 8))
    E[:, :4] += 2.0 * f[:, None]
    R, L = remove_pc_factors(E, 1)
    assert L.shape == (8, 1)
    for j in range(4):
        assert abs(np.corrcoef(R[:, j], f)[0, 1]) < 0.05
    R0, _ = remove_pc_factors(E, 0)
    assert np.allclose(R0, E)
