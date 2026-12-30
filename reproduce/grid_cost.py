"""What the grid costs: the data-read model against the same code with every
rounding removed, on ten public datasets.

    python reproduce/grid_cost.py

R2 for the six regression datasets, AUROC for the four binary ones. About a
quarter of an hour.
"""

from __future__ import annotations

import contextlib

import data
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from suffstat import Additive, declared_range, kinds, pairs
from suffstat.basis import WEIGHT_SCALE, LinearBasis
from suffstat.design import Design
from suffstat.lattice import Lattice

#: name, and the OpenML version of a binary task
DATASETS = (("socmob", None), ("abalone", None), ("cpu_act", None),
            ("space_ga", None), ("airfoil_self_noise", None),
            ("Moneyball", None), ("credit-g", 1), ("diabetes", 1),
            ("kc1", 1), ("qsar-biodeg", 1))
#: a scale so fine that rounding to it changes nothing
NO_GRID = 2.0 ** 1000


def tents(self, values):
    """`LinearBasis.transform` without rounding the weights."""
    knots, last = self.knots, self.size - 1
    v = np.clip(np.asarray(values, float), knots[0], knots[last])
    i = np.clip(np.searchsorted(knots, v, side="right") - 1, 0, last - 1)
    span = knots[i + 1] - knots[i]
    t = np.where(span == 0, 0.0,
                 (v - knots[i]) / np.where(span == 0, 1.0, span))
    return (np.column_stack([i, i + 1]),
            np.column_stack([1.0 - t, t]) * WEIGHT_SCALE)


def columns(self, X):
    """`Design.columns` without rounding the product of two weights."""
    D = np.zeros((len(X), self.width))
    D[:, 0] = 1.0
    rows = np.arange(len(X))
    for j in self.used:
        idx, w = self.bases[j].transform(X[:, j])
        for c in range(idx.shape[1]):
            np.add.at(D, (rows, self.offsets[j] + idx[:, c]),
                      w[:, c] / WEIGHT_SCALE)
    axis = {j: a.transform(X[:, j]) for j, a in self.axes.items()}
    for j, k in self.pairs:
        (ij, wj), (ik, wk) = axis[j], axis[k]
        at, mk = self.pair_offsets[(j, k)], self.pair_cells[(j, k)][1]
        for a in range(ij.shape[1]):
            for b in range(ik.shape[1]):
                D[rows, at + ij[:, a] * mk + ik[:, b]] = (
                    (wj[:, a] / WEIGHT_SCALE) * (wk[:, b] / WEIGHT_SCALE))
    return D


@contextlib.contextmanager
def no_rounding():
    """The library with nothing on the data path rounded."""
    cut, ranked = kinds.kinds_and_edges, pairs.rank
    swaps = ((Lattice, "x", lambda self, X: np.asarray(X, float)),
             (Lattice, "y", lambda self, y: np.asarray(y, float)),
             (LinearBasis, "transform", tents),
             (Design, "columns", columns),
             (kinds, "kinds_and_edges",
              lambda X, _scale, bins: cut(X, NO_GRID, bins)),
             (pairs, "rank",
              lambda cd, cells, r, _scale: ranked(cd, cells, r, NO_GRID)))
    was = [getattr(owner, name) for owner, name, _ in swaps]
    try:
        for owner, name, new in swaps:
            setattr(owner, name, new)
        yield
    finally:
        for (owner, name, _), old in zip(swaps, was, strict=True):
            setattr(owner, name, old)


def fit_score(X, y, tr, te, binary):
    mu, sd = X[tr].mean(0), X[tr].std(0)
    Z = (X - mu) / np.where(sd > 1e-9, sd, 1.0)
    a, b = (0.0, 1.0) if binary else (y[tr].mean(), y[tr].std())
    t = (y[tr] - a) / b
    m = Additive(feature_range=declared_range(Z[tr]),
                 target_range=declared_range(t), clamp=not binary)
    p = m.fit(Z[tr], t).predict(Z[te]).ravel()
    return (data.auroc(y[te], p) if binary else r2_score(y[te], p * b + a),
            set(m.pairs_))


def main():
    change, same, fits = [], 0, 0
    for name, version in DATASETS:
        binary = version is not None
        X, y, _ = data.openml(name, version or "active", classes=binary)
        cv = StratifiedKFold if binary else KFold
        scores = []
        for seed in (0, 1, 2):
            for tr, te in cv(5, shuffle=True, random_state=seed).split(X, y):
                on, on_pairs = fit_score(X, y, tr, te, binary)
                with no_rounding():
                    off, off_pairs = fit_score(X, y, tr, te, binary)
                scores.append((on, off))
                same += on_pairs == off_pairs
                fits += 1
        s = np.array(scores)
        change.append((s[:, 0] - s[:, 1]).mean())
        print(f"  {name:<20} on the grid {s[:, 0].mean():.4f}, off it "
              f"{s[:, 1].mean():.4f}, difference {change[-1]:+.5f} (spread "
              f"over folds {s[:, 1].std(ddof=1):.4f})", flush=True)
    print(f"the grid changes the score by {np.mean(change):+.5f} on average, "
          f"{min(change):+.5f} at worst; the same pairs in {same} of {fits} "
          "fits")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
