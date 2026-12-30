"""The uncertainty of a fitted `Additive`, from its statistic alone.

The penalised fit is the mean of a Gaussian posterior with covariance
`s2 M^-1`, where `M` is the penalised matrix the coefficients solve and
`s2 = RSS / (n - edf)`. Any curve, surface or contrast of the model is
`w' beta` for some weights `w`, so its standard error is
`sqrt(s2 w' M^-1 w)`, computed exactly.

The intervals are conditional on the selected pairs and smoothing, and they
assume independent rows with equal variance.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import solve as _solve

__all__ = ["Posterior"]

#: how closely `M^-1 b` must reproduce the model's coefficients
REPRODUCE = 1e-6


class Posterior:
    def __init__(self, model):
        beta = np.asarray(model.beta_, dtype=np.float64)
        if beta.ndim != 1:
            raise ValueError("intervals are for a model with one target")
        A, b, yy, n = model.statistic_.parts()
        self.cf = cho_factor(
            _solve.system(A, model.penalty_(), model.lambda_), lower=True,
            overwrite_a=True)
        err = float(np.max(np.abs(cho_solve(self.cf, b) - beta))
                    / max(float(np.max(np.abs(beta))), 1e-300))
        if not err < REPRODUCE:
            raise RuntimeError(f"the statistic does not reproduce the model's "
                               f"coefficients (relative error {err:.1e})")
        self.beta, self.n = beta, float(n)
        self.rss = (float(np.sum(yy)) - 2.0 * float(beta @ b)
                    + float(beta @ (A @ beta)))
        self.edf = float(model.edf_)
        self.s2 = self.rss / max(self.n - self.edf, 1.0)

    def var(self, w) -> float:
        """The variance of `w @ beta`."""
        w = np.asarray(w, dtype=np.float64)
        return float(self.s2 * w @ cho_solve(self.cf, w))

    def se(self, w) -> float:
        return float(np.sqrt(self.var(w)))
