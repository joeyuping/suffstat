"""The declared lattice: the grids every site agrees on before it counts.

Floating-point addition depends on the order of the terms; addition of
integer multiples of one power of two does not, as long as the total stays
below `2**53`. Features and target are therefore rounded once onto grids
whose spacing is a power of two derived **from a declared range, never from
the rows**: a grid read off one site's data would be a different grid at the
next site, and their sums would not add.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["FEATURE_BITS", "TARGET_BITS", "LIMIT", "Lattice", "Overflow",
           "scale_for", "quantise", "declared_range"]

#: steps from zero to the largest declared magnitude: `2**FEATURE_BITS` for a
#: feature, `2**TARGET_BITS` for the target
FEATURE_BITS = 16
TARGET_BITS = 18
#: the integers float64 holds exactly
LIMIT = float(1 << 53)


class Overflow(RuntimeError):
    """The sums would leave the range float64 holds exactly."""


def scale_for(declared, bits: int) -> float:
    """Grid steps per unit, a power of two, from a declared `(lo, hi)`."""
    lo, hi = (float(v) for v in declared)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi < lo:
        raise ValueError(f"a declared range must be finite and ordered, got "
                         f"({lo!r}, {hi!r})")
    peak = max(abs(lo), abs(hi)) or 1.0
    return float(2.0 ** (int(bits) - int(math.ceil(math.log2(peak)))))


def quantise(a, scale: float):
    """`a` rounded onto a grid of spacing `1 / scale`."""
    a = np.asarray(a, dtype=np.float64)
    return np.rint(a * float(scale)) / float(scale)


def declared_range(values, pad: float = 1e-3):
    """`(lo, hi)` of the finite values, widened by `pad` of their span.

    For fitting **one** dataset on its own. Sites that will merge must agree
    on ranges that come from the measurement (a sensor's limits, a clinical
    range), not from anybody's rows.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    lo, hi = float(v.min()), float(v.max())
    s = max(hi - lo, 1e-9)
    return lo - pad * s, hi + pad * s


class Lattice:
    """Both grids, and the checks that refuse a fit that could not be exact.

    `feature_range` is one `(lo, hi)` for every column, so put the columns on
    comparable units (standardise them) before declaring it.
    """

    def __init__(self, feature_range, target_range):
        self.feature_range = tuple(float(v) for v in feature_range)
        self.target_range = tuple(float(v) for v in target_range)
        self.x_scale = scale_for(self.feature_range, FEATURE_BITS)
        self.y_scale = scale_for(self.target_range, TARGET_BITS)

    def __repr__(self) -> str:
        return (f"Lattice(feature_range={self.feature_range}, "
                f"target_range={self.target_range})")

    def blob(self) -> tuple:
        return (self.feature_range, self.target_range, FEATURE_BITS,
                TARGET_BITS)

    def x(self, X):
        return quantise(X, self.x_scale)

    def check_x(self, X):
        """`X` unchanged, or an error if a value leaves the declared range.
        Checked when fitting; at prediction such a value is ordinary and the
        curves extrapolate flat."""
        X = np.asarray(X, dtype=np.float64)
        self._inside(X[np.isfinite(X)], self.feature_range, "feature")
        return X

    def y(self, y):
        y = np.asarray(y, dtype=np.float64)
        self._inside(y, self.target_range, "target")
        return quantise(y, self.y_scale)

    @staticmethod
    def _inside(v, declared, what):
        if v.size and (float(v.min()) < declared[0]
                       or float(v.max()) > declared[1]):
            raise ValueError(
                f"a {what} value leaves its declared range {declared}: "
                f"observed [{float(v.min()):.6g}, {float(v.max()):.6g}]")

    def check_rows(self, n: int, weight_scale: float):
        """Refuse before counting if any sum over `n` rows could overflow."""
        px = max(abs(v) for v in self.feature_range) * self.x_scale
        py = max(abs(v) for v in self.target_range) * self.y_scale
        worst = {"sum of y^2": n * py * py, "sum of x^2": n * px * px,
                 "sum of xy": n * px * py, "sum of zy": n * py * weight_scale}
        name = max(worst, key=worst.get)
        if worst[name] > LIMIT:
            raise Overflow(f"{n:,} rows are too many for exact sums: the "
                           f"{name} could reach {worst[name]:.3g}, past "
                           f"{LIMIT:.3g}")
