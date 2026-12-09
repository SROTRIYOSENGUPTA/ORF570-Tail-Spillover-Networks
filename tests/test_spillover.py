import numpy as np

from tailnet.spillover import calibrate, permutation_test, spillover_matrix


def _panel(T=6000, N=4, kappa=None, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((T, N))
    ev = E <= np.quantile(E, 0.05, axis=0)
    if kappa is not None:  # plant a tail (variance) spillover 0 -> 1
        for t in range(T - 1):
            if ev[t, 0]:
                E[t + 1, 1] *= kappa
    return ev, E


def test_statistic_near_zero_under_independence():
    ev, E = _panel()
    S = spillover_matrix(ev, E)
    off = ~np.eye(4, dtype=bool)
    assert np.abs(S[off]).max() < 0.25


def test_tail_statistic_sees_variance_spillover_that_mean_misses():
    ev, E = _panel(kappa=3.0)
    S_tail = spillover_matrix(ev, E, kind="tail_w1")
    S_mean = spillover_matrix(ev, E, kind="mean_shift")
    assert S_tail[0, 1] > 1.0
    assert abs(S_mean[0, 1]) < 0.25


def test_permutation_detects_planted_edge_only():
    ev, E = _panel(kappa=3.0, seed=1)
    res = permutation_test(ev, E, n_perm=199)
    off = ~np.eye(4, dtype=bool)
    assert res.p[0, 1] < 1e-3
    others = off.copy()
    others[0, 1] = False
    assert np.nanmin(res.p[others]) > 1e-3


def test_pooled_null_pvalues_roughly_uniform():
    rng = np.random.default_rng(4)
    draws = rng.standard_t(4, size=(300, 20, 20))
    S = rng.standard_t(4, size=(20, 20))
    p = calibrate(S, draws).p
    assert 0.4 < np.mean(p) < 0.6
    assert np.mean(p < 0.05) < 0.1
