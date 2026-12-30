import numpy as np
import pytest

from suffstat import Declared, Schema, Var, declared_range


def test_sites_that_fit_apart_merge_to_the_pooled_fit(data):
    X, y = data
    s = Schema.from_data(X, declared_range(y))
    a = Declared(s).fit(X[:400], y[:400])
    b = Declared(s).fit(X[400:], y[400:])
    whole = Declared(s).fit(X, y)
    both = a.merge(b)
    assert both.statistic_.tobytes() == whole.statistic_.tobytes()
    assert np.array_equal(both.predict(X), whole.predict(X))
    assert whole.pair_rank_ and whole.passes_ == 1


def test_unlearning_is_the_fit_without_the_rows(data):
    X, y = data
    s = Schema.from_data(X, declared_range(y))
    left = Declared(s).fit(X, y).unlearn(X[:200], y[:200])
    fresh = Declared(s).fit(X[200:], y[200:])
    assert left.statistic_.tobytes() == fresh.statistic_.tobytes()
    assert np.array_equal(left.predict(X), fresh.predict(X))


def test_saving(regression, tmp_path):
    X, y = regression
    m = Declared(Schema.from_data(X, declared_range(y)), clamp=True).fit(X, y)
    whole = Declared.load(m.save(tmp_path / "a.npz"))
    light = Declared.load(m.save(tmp_path / "b.npz", scoring_only=True))
    assert np.array_equal(whole.predict(X), m.predict(X))
    assert np.array_equal(light.predict(X), m.predict(X))


def test_a_value_outside_the_schema_is_refused():
    s = Schema((Var.continuous(0, 1), Var.nominal([0, 1])), (0, 1))
    with pytest.raises(ValueError, match="outside the declared range"):
        Declared(s).fit(np.array([[1.5, 0.0]]), [0.0])
    with pytest.raises(ValueError, match="not a declared level"):
        Declared(s).fit(np.array([[0.5, 2.0]]), [0.0])
    with pytest.raises(ValueError, match="missing"):
        Declared(s).fit(np.array([[np.nan, 0.0]]), [0.0])


def test_a_schema_survives_json(regression):
    s = Schema.from_data(regression[0], (0, 1), pairs=((0, 1), (1, 2)))
    assert Schema.from_json(s.to_json()) == s
