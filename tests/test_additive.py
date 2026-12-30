import numpy as np
import pytest

from suffstat import Additive, Overflow, declared_range
from suffstat.pairs import codes, excess


def model(X, y, **kw):
    return Additive(feature_range=declared_range(X),
                    target_range=declared_range(y), **kw)


def test_row_order_does_not_change_a_byte(data):
    X, y = data
    p = np.random.default_rng(1).permutation(len(X))
    a, b = model(X, y).fit(X, y), model(X, y).fit(X[p], y[p])
    assert a.pairs_ == b.pairs_ and len(a.pairs_) > 0
    assert a.statistic_.tobytes() == b.statistic_.tobytes()
    assert np.array_equal(a.predict(X), b.predict(X))


def test_shards_on_one_design_add_to_the_whole(data):
    X, y = data
    m = model(X, y).fit(X, y)
    parts = [m.statistic_of(X[i::4], y[i::4]) for i in range(4)]
    total = parts[0] + parts[1] + parts[2] + parts[3]
    assert total.tobytes() == m.statistic_.tobytes()


def test_unlearning_undoes_absorbing(data):
    X, y = data
    m = model(X, y).fit(X[:1000], y[:1000])
    back = m.absorb(X[1000:], y[1000:]).unlearn(X[1000:], y[1000:])
    assert back.statistic_.tobytes() == m.statistic_.tobytes()
    assert np.array_equal(back.predict(X), m.predict(X))


@pytest.mark.parametrize("pairs, passes", [("budget", 7), (3, 7), (0, 5)])
def test_the_rows_are_read_a_fixed_number_of_times(regression, pairs, passes):
    X, y = regression
    assert model(X, y, pairs=pairs).fit(X, y).passes_ == passes


def test_the_solution_is_the_ridge_regression_on_its_design(regression):
    X, y = regression
    m = model(X, y, pairs=5).fit(X, y)
    D = m.design_columns(X)
    root = np.sqrt(m.lambda_ * (m.penalty_() + 1e-8) + 1e-8)
    want = np.linalg.lstsq(np.vstack([D, np.diag(root)]),
                           np.r_[m.lattice.y(y), np.zeros(len(root))],
                           rcond=None)[0]
    assert np.allclose(m.beta_, want, atol=1e-7)


def test_saving_keeps_the_predictions_and_the_ability_to_unlearn(data,
                                                                 tmp_path):
    X, y = data
    m = model(X, y).fit(X, y)
    r = Additive.load(m.save(tmp_path / "m.npz"))
    assert np.array_equal(r.predict(X), m.predict(X))
    assert np.array_equal(r.unlearn(X[:99], y[:99]).beta_,
                          m.unlearn(X[:99], y[:99]).beta_)


def test_the_planted_interaction_is_ranked_first_and_helps(regression):
    X, y = regression
    m, mains = model(X, y).fit(X, y), model(X, y, pairs=0).fit(X, y)
    assert m.pairs_[0] == (1, 2)

    def mse(q):
        return np.mean((q.predict(X) - y) ** 2)

    assert mse(m) < 0.6 * mse(mains)


def test_the_permutation_null_is_the_mean_over_permutations():
    r = np.random.default_rng(0)
    X = np.column_stack([r.integers(0, 3, 400), r.integers(0, 4, 400)]) * 1.0
    cd, cells = codes(X, {0: np.array([0.5, 1.5]),
                          1: np.array([0.5, 1.5, 2.5])})
    e = r.normal(size=400)
    got = [excess(cd, cells, r.permutation(e), 2.0 ** 20)[0][0]
           for _ in range(3000)]
    assert abs(np.mean(got)) < 4 * np.std(got) / np.sqrt(len(got))


def test_classes_get_a_posterior():
    from conftest import make
    X, y = make("classes")
    p = model(X, y).fit(X, y).predict(X)
    assert p.shape == y.shape and (p >= 0).all()
    assert np.allclose(p.sum(1), 1.0)


def test_what_cannot_be_exact_is_refused(regression):
    X, y = regression
    with pytest.raises(ValueError, match="declared range"):
        Additive(feature_range=(-1, 1), target_range=(-99, 99)).fit(X, y)
    with pytest.raises(Overflow):
        model(X, y).lattice.check_rows(10 ** 8, 256)
    a, b = model(X, y).fit(X, y), model(X, y).fit(X[:700], y[:700])
    with pytest.raises(ValueError, match="do not add"):
        a.merge(b)
