"""The two feature maps: an indicator per level, and overlapping tents.

Every row activates one or two adjacent basis functions with **integer
weights that sum to `WEIGHT_SCALE`**, so every entry of a design matrix is a
multiple of `1 / WEIGHT_SCALE` and at most 1. Products and sums of such
numbers are exact in float64 in any order, which is what makes the statistic
exact. A weight is one correctly rounded division and a round-half-to-even,
so it is the same bits on every IEEE 754 machine.
"""

from __future__ import annotations

import numpy as np

__all__ = ["WEIGHT_BITS", "WEIGHT_SCALE", "IndicatorBasis", "LinearBasis"]

#: weights are integers in `[0, WEIGHT_SCALE]`
WEIGHT_BITS = 8
WEIGHT_SCALE = 1 << WEIGHT_BITS


def _ordered(values):
    out = np.asarray([float(v) for v in values], dtype=np.float64)
    if np.any(np.diff(out) < 0):
        raise ValueError("levels and knots must be non-decreasing")
    return out


class IndicatorBasis:
    """One column per level. A value between two levels joins the lower one,
    so a level first seen at prediction time is accepted."""

    name = "indicator"

    def __init__(self, levels):
        self.levels = _ordered(levels)
        self.size = int(len(self.levels))
        if self.size < 1:
            raise ValueError("an indicator basis needs at least one level")

    def blob(self) -> tuple:
        return ("indicator", tuple(self.levels.tolist()))

    def transform(self, values):
        """`(idx, weights)`, both `(n, 1)`."""
        v = np.asarray(values, dtype=np.float64)
        i = np.searchsorted(self.levels[1:], v, side="right").astype(np.int64)
        return i[:, None], np.full((len(v), 1), WEIGHT_SCALE, dtype=np.int64)


class LinearBasis:
    """Tent functions on explicit knots: a continuous piecewise-linear curve,
    flat beyond the outer knots."""

    name = "linear"

    def __init__(self, knots):
        self.knots = _ordered(knots)
        self.size = int(len(self.knots))
        if self.size < 2:
            raise ValueError("a linear basis needs at least two knots")

    def blob(self) -> tuple:
        return ("linear", tuple(self.knots.tolist()))

    def transform(self, values):
        """`(idx, weights)`, both `(n, 2)`: the two knots a value sits
        between and its integer weight on each."""
        knots, last = self.knots, self.size - 1
        v = np.asarray(values, dtype=np.float64)
        i = np.clip(np.searchsorted(knots, v, side="right") - 1, 0, last - 1)
        lo, hi = knots[i], knots[i + 1]
        span = hi - lo
        t = np.where(span == 0.0, 0.0,
                     (v - lo) / np.where(span == 0.0, 1.0, span))
        upper = np.clip(np.rint(t * WEIGHT_SCALE), 0,
                        WEIGHT_SCALE).astype(np.int64)
        below, above = v <= knots[0], v >= knots[last]
        i = np.where(below, 0, np.where(above, last - 1, i))
        upper = np.where(below, 0, np.where(above, WEIGHT_SCALE, upper))
        return (np.column_stack([i, i + 1]).astype(np.int64),
                np.column_stack([WEIGHT_SCALE - upper, upper]).astype(np.int64))
