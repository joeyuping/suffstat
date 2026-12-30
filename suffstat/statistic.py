"""`(A, b, yy, n)`: the sums the model is fitted from, and all it keeps.

With `D` the design matrix, `A = D'D`, `b = D'y`, `yy = y'y`. On the declared
lattice every sum is exact, so:

* any order of the rows gives the same bytes;
* `+` merges two sites: the result is the statistic of the pooled rows;
* `-` unlearns: the result is the statistic of the rows that remain.

A statistic carries a key naming its design and lattice, and refuses to
combine with one built on another.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Statistic", "accumulate"]

#: rows per block; changes memory use and nothing else
BLOCK = 4096


class Statistic:
    def __init__(self, A, b, yy, n, key):
        self.A = np.asarray(A, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)
        self.yy = np.asarray(yy, dtype=np.float64)
        self.n = int(n)
        self.key = key

    @property
    def width(self) -> int:
        return int(self.A.shape[0])

    @property
    def targets(self) -> int:
        return 1 if self.b.ndim == 1 else int(self.b.shape[1])

    def __repr__(self) -> str:
        return (f"Statistic(width={self.width}, targets={self.targets}, "
                f"n={self.n})")

    def _agree(self, other):
        if self.key != other.key or self.b.shape != other.b.shape:
            raise ValueError("these statistics were built on different designs "
                             "or lattices, so they do not add")

    def __add__(self, other):
        self._agree(other)
        return Statistic(self.A + other.A, self.b + other.b,
                         self.yy + other.yy, self.n + other.n, self.key)

    def __sub__(self, other):
        self._agree(other)
        if other.n > self.n:
            raise ValueError(f"cannot unlearn {other.n} rows from {self.n}")
        return Statistic(self.A - other.A, self.b - other.b,
                         self.yy - other.yy, self.n - other.n, self.key)

    def parts(self):
        return self.A, self.b, self.yy, self.n

    def tobytes(self) -> bytes:
        parts = (self.A, self.b, self.yy, np.array([self.n]))
        return b"".join(np.ascontiguousarray(p).tobytes() for p in parts)


def accumulate(design, X, y, key, prior=None) -> Statistic:
    """One pass over the rows. `y` is `(n,)` or `(n, K)`; `K` targets share
    `A`.

    `prior` is the statistic of the same rows on this design's leading
    columns. Only the remaining columns are then summed, and the result is
    the same bytes.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)
    flat = Y.ndim == 1
    Y2 = Y.reshape(-1, 1) if flat else Y
    if len(X) != len(Y2):
        raise ValueError(f"{len(X)} rows against {len(Y2)} targets")
    if len(X) == 0:
        raise ValueError("no rows to accumulate")
    d = design.width
    A, b = np.zeros((d, d)), np.zeros((d, Y2.shape[1]))
    yy = (Y2 * Y2).sum(axis=0)
    w = 0
    if prior is not None:
        w = prior.width
        if w > d or prior.n != len(X) or not np.array_equal(
                np.atleast_1d(prior.yy), yy):
            raise ValueError("`prior` is not of these rows on this design's "
                             "leading columns")
        A[:w, :w] = prior.A
        b[:w] = prior.b.reshape(w, -1)
    for s in range(0, len(X), BLOCK):
        D = design.columns(X[s:s + BLOCK])
        if w:
            new = np.ascontiguousarray(D[:, w:])
            A[w:] += new.T @ D
            b[w:] += new.T @ Y2[s:s + BLOCK]
        else:
            A += D.T @ D
            b += D.T @ Y2[s:s + BLOCK]
    if w:
        A[:w, w:] = A[w:, :w].T
    return (Statistic(A, b[:, 0], float(yy[0]), len(X), key) if flat
            else Statistic(A, b, yy, len(X), key))
