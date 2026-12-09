import numpy as np

from tailnet.baselines import diebold_yilmaz, granger_in_risk, linear_granger, total_connectedness
from tailnet.multitest import bh_edges, edge_metrics


def test_linear_granger_finds_planted_lead_lag():
    rng = np.random.default_rng(0)
    T = 4000
    X = rng.standard_normal((T, 3))
    X[1:, 2] += 0.3 * X[:-1, 0]
    t, p = linear_granger(X, X, rng.standard_normal(T))
    assert p[0, 2] < 1e-6 and p[1, 2] > 1e-3


def test_diebold_yilmaz_rows_sum_to_one_and_index_bounds():
    Y = np.random.default_rng(1).standard_normal((2000, 4))
    th = diebold_yilmaz(Y)
    assert np.allclose(th.sum(1), 1)
    assert 0 <= total_connectedness(th) <= 100


def test_granger_in_risk_shape_and_bh():
    ev = np.random.default_rng(2).random((3000, 5)) < 0.05
    Q, p = granger_in_risk(ev, ev)
    assert Q.shape == (5, 5)
    adj = bh_edges(p)
    assert not adj.diagonal().any()
    m = edge_metrics(adj, np.zeros((5, 5), bool))
    assert m["power"] != m["power"] or m["power"] == 0  # NaN when no true edges
