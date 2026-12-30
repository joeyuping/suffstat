"""Which columns the model has: an intercept, a block per feature, and a
block per selected pair of features.

The layout is the statistic's coordinate system: two statistics add only if
their designs are identical, which `Design.blob` is compared for.
"""

from __future__ import annotations

import numpy as np

from .basis import WEIGHT_SCALE, IndicatorBasis, LinearBasis

__all__ = ["Design", "main_basis", "pair_axis"]


def main_basis(kind, col, knots=None, sentinel=None):
    """The basis of one feature's curve, or `None` for a constant column.

    Binary and nominal columns get one indicator a level, ordinal ones a
    knot a level, continuous ones the knots given. `sentinel` is the
    column's missing level: it becomes a knot of its own below the observed
    values, so missing rows share a column with nobody.
    """
    col = np.asarray(col, dtype=np.float64)
    if kind == "constant":
        return None
    if kind in ("binary", "nominal"):
        return IndicatorBasis(np.unique(col))
    if kind == "ordinal":
        return LinearBasis(np.unique(col))
    if sentinel is not None:
        obs = col[col != float(sentinel)]
        inner = []
        if obs.size:
            lo = float(obs.min())
            inner = ([lo] + [float(k) for k in knots if float(k) > lo]
                     if knots is not None and len(knots) >= 2
                     else [lo, float(obs.max())])
        kn = [float(sentinel)] + sorted(set(inner))
        return LinearBasis(kn) if len(kn) >= 2 else None
    if knots is not None and len(knots) >= 2:
        return LinearBasis(knots)
    lo, hi = float(col.min()), float(col.max())
    return LinearBasis([lo, hi]) if hi > lo else None


def pair_axis(kind, basis, edges, sentinel=None):
    """The basis a feature brings to a pair's surface, or `None`.

    A discrete feature brings its own. A continuous one gets tents on its
    observed extremes and the centres of its quantile bins (`edges`), a
    coarser set than its curve's, plus its missing level.
    """
    if basis is None or isinstance(basis, IndicatorBasis) or kind == "ordinal":
        return basis
    k = basis.knots
    if sentinel is not None and len(k) >= 2:
        head, lo = [float(k[0])], float(k[1])
    else:
        head, lo = [], float(k[0])
    hi = float(k[-1])
    cuts = []
    for e in np.asarray(edges, dtype=np.float64):
        if float(e) > lo and (not cuts or float(e) != cuts[-1]):
            cuts.append(float(e))
    full = [lo] + cuts + [hi]
    centres = [(a + b) / 2 for a, b in zip(full, full[1:])]
    if len(centres) < 2:
        return None
    return LinearBasis(head + sorted({lo, hi, *(c for c in centres
                                                if lo < c < hi)}))


class Design:
    """`bases` maps a feature to its curve's basis; `axes` maps a feature to
    its pair axis; `pairs` lists the selected pairs in rank order."""

    def __init__(self, bases: dict, pairs=(), axes=None):
        self.bases = {int(j): b for j, b in bases.items()}
        self.used = list(self.bases)
        if not self.used:
            raise ValueError("every column is constant: there is no design")
        self.offsets, at = {}, 1             # column 0 is the intercept
        for j in self.used:
            self.offsets[j] = at
            at += self.bases[j].size
        self.mains_width = at
        self.pairs = [(int(j), int(k)) for j, k in pairs]
        self.axes = {j: axes[j] for j in sorted({j for q in self.pairs
                                                 for j in q})}
        self.pair_cells, self.pair_offsets = {}, {}
        for j, k in self.pairs:
            self.pair_cells[(j, k)] = (self.axes[j].size, self.axes[k].size)
            self.pair_offsets[(j, k)] = at
            at += self.axes[j].size * self.axes[k].size
        self.width = at

    def __repr__(self) -> str:
        return (f"Design(width={self.width}, features={len(self.used)}, "
                f"pairs={len(self.pairs)})")

    def blob(self) -> tuple:
        return (tuple((j, b.blob()) for j, b in self.bases.items()),
                tuple(self.pairs),
                tuple((j, a.blob()) for j, a in self.axes.items()))

    def with_pairs(self, pairs, axes):
        """The same curves with pair blocks appended."""
        return Design(self.bases, pairs, axes)

    def columns(self, X):
        """The dense design matrix. Every entry is a multiple of
        `1 / WEIGHT_SCALE`; a pair's entry is the product of its two axes'
        weights rounded back onto that grid in integers."""
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        D = np.zeros((n, self.width), dtype=np.float64)
        D[:, 0] = 1.0
        rows = np.arange(n)
        for j in self.used:
            idx, wts = self.bases[j].transform(X[:, j])
            for c in range(idx.shape[1]):
                np.add.at(D, (rows, self.offsets[j] + idx[:, c]),
                          wts[:, c] / WEIGHT_SCALE)
        half = WEIGHT_SCALE // 2
        axis = {j: a.transform(X[:, j]) for j, a in self.axes.items()}
        for j, k in self.pairs:
            (ij, wj), (ik, wk) = axis[j], axis[k]
            base, mk = self.pair_offsets[(j, k)], self.pair_cells[(j, k)][1]
            for a in range(ij.shape[1]):
                for b in range(ik.shape[1]):
                    w = (wj[:, a] * wk[:, b] + half) // WEIGHT_SCALE
                    D[rows, base + ij[:, a] * mk + ik[:, b]] = w / WEIGHT_SCALE
        return D

    def penalty(self, kappa: float):
        """The penalty's diagonal: 0 on the intercept, 1 on a curve, `kappa`
        on a pair's surface."""
        p = np.ones(self.width, dtype=np.float64)
        p[0] = 0.0
        p[self.mains_width:] = float(kappa)
        return p
