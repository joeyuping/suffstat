"""What a column is, the bins it is counted in, and its missing level."""

from __future__ import annotations

import numpy as np

__all__ = ["MAX_NOMINAL", "MAX_ORDINAL", "GRID", "kind_of", "kinds_and_edges",
           "level_missing", "encode_missing"]

#: an unevenly spaced column with at most this many values is nominal
MAX_NOMINAL = 12
#: an evenly spaced column with at most this many values is ordinal
MAX_ORDINAL = 32
#: bins of the table the knots are chosen from
GRID = 64


def _evenly_spaced(u, tol: float = 1e-6) -> bool:
    if len(u) < 3:
        return False
    d = np.diff(u)
    span = float(u[-1] - u[0])
    return bool(span > 0 and np.all(np.abs(d - d.mean()) <= tol * span))


def kind_of(u) -> str:
    """The kind of a column, from its sorted distinct values."""
    if len(u) < 2:
        return "constant"
    if len(u) == 2:
        return "binary"
    if _evenly_spaced(u) and len(u) <= MAX_ORDINAL:
        return "ordinal"
    return "nominal" if len(u) <= MAX_NOMINAL else "continuous"


def _quantiles(s, qs):
    """`np.quantile` of an already sorted column, bit for bit."""
    n = len(s)
    pos = np.asarray(qs, dtype=np.float64) * (n - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    t = pos - lo
    a, b = s[lo], s[hi]
    d = b - a
    out = a + d * t
    m = t >= 0.5
    out[m] = (b - d * (1 - t))[m]
    return out


def kinds_and_edges(X, scale: float, bins=(GRID,)):
    """`(kinds, {b: {column: edges}})` from one sort per column.

    The kind is read from the values as given and the quantile edges from the
    values on the grid; rounding could turn an evenly spaced column into an
    uneven one.
    """
    X = np.asarray(X, dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("encode missing values first (`level_missing`)")
    qs = {b: np.linspace(0.0, 1.0, int(b) + 1)[1:-1] for b in bins}
    kinds, edges = [], {b: {} for b in bins}
    for j in range(X.shape[1]):
        s = np.sort(X[:, j])
        kinds.append(kind_of(s[np.r_[True, np.diff(s) != 0]] if len(s) else s))
        sq = np.rint(s * float(scale)) / float(scale)
        for b, q in qs.items():
            edges[b][j] = np.unique(_quantiles(sq, q))
    return kinds, edges


def level_missing(X, scale: float):
    """`(X_encoded, plan)`: a column's missing values become a level of their
    own, one grid step below its observed minimum."""
    X = np.array(X, dtype=np.float64, copy=True)
    k = float(scale)
    plan = {}
    for j in np.flatnonzero(np.isnan(X).any(axis=0)):
        v = X[:, j]
        gone = np.isnan(v)
        obs = v[~gone]
        lo = float(np.rint(float(obs.min()) * k) / k) if obs.size else 0.0
        v[gone] = lo - 1.0 / k
        plan[int(j)] = (lo - 1.0 / k, lo)
    return X, plan


def encode_missing(X, plan):
    """Apply `level_missing`'s plan to new rows."""
    if not plan:
        return np.asarray(X, dtype=np.float64)
    X = np.array(X, dtype=np.float64, copy=True)
    for j, (level, lo) in plan.items():
        v = X[:, j]
        gone = np.isnan(v) | (v == level)
        v[~gone] = np.maximum(v[~gone], lo)
        v[gone] = level
    return X
