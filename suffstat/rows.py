"""The rows, handed out only through a method that counts the pass.

A model fitted from sums should read its rows a fixed number of times. Every
traversal goes through `Rows`, so the number is measured and not claimed.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Rows"]


class Rows:
    def __init__(self, a):
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2:
            raise ValueError(f"expected a 2-D matrix, got shape {a.shape}")
        self._a = a
        self.log: list[str] = []

    def __len__(self) -> int:
        return int(self._a.shape[0])

    @property
    def passes(self) -> int:
        return len(self.log)

    def take(self, why: str):
        """The rows, for one traversal."""
        self.log.append(str(why))
        return self._a

    def map(self, fn, why: str):
        """Replace the rows by `fn(rows)` in one traversal. `fn` may return a
        tuple whose first element is the new matrix."""
        self.log.append(str(why))
        out = fn(self._a)
        self._a = np.asarray(out[0] if isinstance(out, tuple) else out,
                             dtype=np.float64)
        return out
