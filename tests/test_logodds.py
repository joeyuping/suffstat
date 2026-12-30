import numpy as np
import pytest

from suffstat import LogOdds, Schema
from suffstat.logodds import joint_step


@pytest.fixture
def fitted(binary):
    X, y = binary
    s = Schema.from_data(X)
    return X, y, s, [(X[i::4], y[i::4]) for i in range(4)]


@pytest.mark.parametrize("smoothing", ["shared", "term"])
def test_a_federation_is_the_pooled_fit_up_to_rounding(fitted, smoothing):
    X, y, s, sites = fitted
    one = LogOdds(s, smoothing=smoothing).fit(X, y)
    many = LogOdds(s, smoothing=smoothing).federate(sites)
    assert one.pairs_ and many.pairs_ == one.pairs_ and one.passes_ == 4
    assert np.abs(many.eta(X) - one.eta(X)).max() < 1e-8


@pytest.mark.parametrize("smoothing", ["shared", "term"])
def test_row_order_changes_the_fit_by_rounding_only(fitted, smoothing):
    X, y, s, _ = fitted
    one = LogOdds(s, smoothing=smoothing).fit(X, y)
    for seed in range(3):
        p = np.random.default_rng(seed).permutation(len(X))
        other = LogOdds(s, smoothing=smoothing).fit(X[p], y[p])
        assert other.pairs_ == one.pairs_
        assert np.abs(other.eta(X) - one.eta(X)).max() < 1e-8


def test_a_curve_with_two_optima_does_not_depend_on_row_order():
    # here one per-curve lambda has an optimum inside and one at its bound
    from conftest import make
    X, y = make("binary", seed=16)
    s = Schema.from_data(X)
    one = LogOdds(s, smoothing="term").fit(X, y)
    for seed in range(3):
        p = np.random.default_rng(seed).permutation(len(X))
        other = LogOdds(s, smoothing="term").fit(X[p], y[p])
        assert np.abs(other.eta(X) - one.eta(X)).max() < 1e-7


def test_round_one_is_exact_and_a_site_can_leave_it(fitted):
    X, y, s, sites = fitted
    m = LogOdds(s)
    msgs = [m.round1(*q) for q in sites]
    total = sum(msgs[1:], msgs[0])
    assert total.stat.tobytes() == m.round1(X, y).stat.tobytes()
    rest = sum(msgs[2:], msgs[1])
    assert (total - msgs[0]).stat.tobytes() == rest.stat.tobytes()


def test_low_rank_messages_are_close_and_smaller(fitted):
    X, y, s, sites = fitted
    full = LogOdds(s).federate(sites)
    low = LogOdds(s, rank=64).federate(sites)
    assert low.messages_["r4"][0].numbers < full.messages_["r4"][0].numbers
    assert np.corrcoef(low.eta(X), full.eta(X))[0, 1] > 0.99


def test_pairs_switch_off_without_evidence_for_them():
    H = np.diag(np.arange(1.0, 9.0))
    b, lam = joint_step(H, np.zeros(8))
    assert not b.any() and lam == np.inf
    b, lam = joint_step(H, 50.0 * np.ones(8))
    assert np.allclose(b, 50.0 / (np.diag(H) + lam)) and np.isfinite(lam)


def test_scores_are_probabilities_and_survive_saving(fitted, tmp_path):
    X, y, s, _ = fitted
    m = LogOdds(s).fit(X, y)
    p = m.scores(X)
    assert ((p > 0) & (p < 1)).all() and abs(p.mean() - y.mean()) < 0.02
    assert np.array_equal(LogOdds.load(m.save(tmp_path / "m.npz")).scores(X), p)


def test_rounds_must_be_solved_in_order(fitted):
    X, y, s, _ = fitted
    with pytest.raises(RuntimeError, match="round 1"):
        LogOdds(s).round2(X, y)
    with pytest.raises(ValueError, match="binary"):
        LogOdds(s).fit(X, y + 0.5)
