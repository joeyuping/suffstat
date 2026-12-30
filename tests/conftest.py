import numpy as np
import pytest


def make(task, n=1500, seed=0, missing=True):
    """Rows with every kind of column, a planted interaction, and gaps."""
    r = np.random.default_rng(seed)
    X = np.column_stack([
        r.normal(size=(n, 4)), r.exponential(size=n),
        r.integers(0, 2, n), r.integers(0, 6, n),
        r.choice([0.0, 1.0, 5.0, 7.3], n), np.full(n, 2.0)])
    f = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * X[:, 6]
    if missing:
        X[r.random(n) < 0.08, 3] = np.nan
    if task == "regression":
        return X, f + r.normal(0, 0.4, n)
    if task == "binary":
        return X, (r.random(n) < 1 / (1 + np.exp(-f))).astype(float)
    return X, np.eye(3)[np.digitize(f + r.normal(0, 0.4, n), [0.0, 1.2])]


@pytest.fixture(params=["regression", "binary", "classes"])
def data(request):
    return make(request.param)


@pytest.fixture
def binary():
    return make("binary")


@pytest.fixture
def regression():
    return make("regression")
