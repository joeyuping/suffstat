import numpy as np
import pytest

from suffstat import Additive, Posterior, Terms, declared_range, diagnose

NAMES = ["a", "b", "c", "d", "e", "f", "g", "h", "k"]


@pytest.fixture
def fitted():
    from conftest import make
    X, y = make("regression", missing=False)
    m = Additive(feature_range=declared_range(X),
                 target_range=declared_range(y), clamp=True).fit(X, y)
    return m, X, y


def test_the_terms_add_up_to_the_prediction(fitted):
    m, X, _ = fitted
    T = Terms(m, X, NAMES)
    v = T.values(X)
    total = (v["intercept"] + sum(v["curves"].values())
             + sum(v["surfaces"].values()))
    raw = m.design_columns(X) @ m.beta_
    assert T.every_column_once
    assert np.abs(total - raw).max() < 1e-9
    assert v["orth"] < 1e-7


def test_a_curve_read_at_a_row_is_its_value_there(fitted):
    m, X, _ = fitted
    T = Terms(m, X, NAMES)
    v, se = T.read(X[:50], ["a"])
    assert np.allclose(v, T.values(X)["curves"]["a"][:50], atol=1e-9)
    assert (se > 0).all()


def test_the_posterior_is_the_ridge_covariance(fitted):
    m, X, _ = fitted
    D = m.design_columns(X)
    M = D.T @ D + np.diag(m.lambda_ * (m.penalty_() + 1e-8) + 1e-8)
    w = np.zeros(m.design_.width)
    w[[1, 3]] = 1.0, -1.0
    P = Posterior(m)
    assert np.isclose(P.var(w), P.s2 * w @ np.linalg.solve(M, w), rtol=1e-6)


def test_the_report_runs_and_checks_itself(fitted):
    m, X, y = fitted
    X = X.copy()
    X[:, 3] = X[:, 0] + 0.02 * X[:, 4]          # two variables, one signal
    m = Additive(feature_range=declared_range(X),
                 target_range=declared_range(y)).fit(X, y)
    rep = diagnose(m, X, y, names=NAMES, clusters=np.arange(len(X)) // 5)
    assert rep.checks["refit"] < 1e-9 and rep.checks["rss"] < 1e-6
    assert ("a", "d") in rep.concurvity["flagged"]
    assert rep.redundancy and "carry the same signal" in rep.text
