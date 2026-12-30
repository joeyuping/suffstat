"""Three or more classes: one posterior from `K` least-squares scores.

Least squares on a one-hot target fits each class on its own, and an
ordinary class can end up never having the largest score anywhere
(*masking*; Hastie, Tibshirani and Friedman, ESL 4.2). Flexible discriminant
analysis (Hastie, Tibshirani and Buja, 1994) puts linear discriminant
analysis on the scores. Everything it needs is a read of the statistic: with
scores `S = D beta` and one-hot target `Y`,

    Y'S = b' beta        S'S = beta' A beta        class counts = b[0]

so it costs no pass and is re-derived after a merge or an unlearn.
"""

from __future__ import annotations

import numpy as np

__all__ = ["is_onehot", "coupling", "probabilities"]

#: a ridge on the within-class covariance, as a share of its trace
RIDGE = 1e-6


def is_onehot(b, yy, n) -> bool:
    """Is the target one-hot with three or more classes? Read from the sums:
    `sum y = sum y^2` holds only for 0/1 entries."""
    b = np.asarray(b, dtype=np.float64)
    yy = np.atleast_1d(np.asarray(yy, dtype=np.float64))
    if b.ndim != 2 or b.shape[1] < 3 or yy.shape[0] != b.shape[1]:
        return False
    counts = b[0]
    return bool(np.array_equal(counts, yy) and np.all(counts > 0.0)
                and float(counts.sum()) == float(n))


def coupling(A, b, yy, n, beta):
    """`{"mu", "Wi", "logprior"}`, or `None` if the target is not one-hot
    with three or more classes."""
    if not is_onehot(b, yy, n):
        return None
    b = np.asarray(b, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    n_c = b[0]
    K = int(len(n_c))
    mu = (b.T @ beta) / n_c[:, None]
    scat = beta.T @ (np.asarray(A, dtype=np.float64) @ beta)
    W = (scat - (mu.T * n_c) @ mu) / max(float(n_c.sum()) - K, 1.0)
    W = W + RIDGE * np.trace(W) / K * np.eye(K)
    return {"mu": mu, "Wi": np.linalg.pinv(W),
            "logprior": np.log(n_c / n_c.sum())}


def probabilities(cp, S):
    """The class posterior from the scores `S`, `(n, K)`; rows sum to 1."""
    S = np.asarray(S, dtype=np.float64)
    mu, Wi = cp["mu"], cp["Wi"]
    D = (S @ Wi @ mu.T
         - 0.5 * np.einsum("ck,kj,cj->c", mu, Wi, mu) + cp["logprior"])
    E = np.exp(D - D.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)
