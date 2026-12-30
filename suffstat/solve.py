"""The penalised solve and the choice of its strength, read from the sums.

Fitting `(A + lambda P)^-1 b` over a grid of `lambda` needs one
factorisation, not one per grid point: with `L L' = A + P`, the
eigendecomposition of `L^-1 A L^-T` diagonalises both matrices at once. The
residual sum of squares, the effective degrees of freedom and the
log-determinants all follow, so `lambda` is chosen by restricted maximum
likelihood without holding back a row.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

__all__ = ["FLOOR", "LAMBDAS", "solve_tri", "system", "path", "reml"]

#: a small ridge on every column, so a rank-deficient design factorises
FLOOR = 1e-8
#: the grid `lambda` is chosen from
LAMBDAS = tuple(np.geomspace(0.1, 1e4, 12))


def solve_tri(L, B, lower: bool = True):
    return solve_triangular(np.asarray(L, dtype=np.float64),
                            np.asarray(B, dtype=np.float64), lower=lower)


def _shift(A, v):
    out = np.array(A, dtype=np.float64, copy=True)
    out.flat[::out.shape[0] + 1] += v
    return out


def system(A, penalty, lam: float):
    """The matrix whose inverse gives the fit at `lam`: `A + lam P` with the
    floor under both. `penalty` is the diagonal of `P`."""
    M = _shift(A, FLOOR)
    M.flat[::M.shape[0] + 1] += float(lam) * (np.asarray(penalty) + FLOOR)
    return M


def path(A, b, yy, penalty, lambdas=LAMBDAS):
    """`(betas, rss, df, logdet)` along the grid. `b` is `(d,)` or `(d, K)`;
    `rss` and `df` are summed over the targets."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(b, dtype=np.float64)
    flat = B.ndim == 1
    B2 = B.reshape(-1, 1) if flat else B
    yy = np.atleast_1d(np.asarray(yy, dtype=np.float64))
    AF = _shift(A, FLOOR)
    M = AF.copy()
    M.flat[::M.shape[0] + 1] += np.asarray(penalty) + FLOOR
    L = np.linalg.cholesky(M)
    ldL = 2.0 * float(np.log(np.diag(L)).sum())
    T = solve_tri(L, AF, lower=True)
    At = solve_tri(L, T.T, lower=True).T
    d, U = np.linalg.eigh(0.5 * (At + At.T))
    Q = solve_tri(L.T, U, lower=False)
    G, K = Q.T @ B2, B2.shape[1]
    betas, rss, df, ld = [], [], [], []
    for lam in lambdas:
        D = d + lam * (1.0 - d)
        Z = Q @ (G / D[:, None])
        betas.append(Z[:, 0] if flat else Z)
        rss.append(float(yy.sum() - 2.0 * float((B2 * Z).sum())
                         + float((Z * (A @ Z)).sum())))
        df.append(float((d / D).sum()) * K)
        ld.append(ldL + float(np.log(np.abs(D)).sum()))
    return betas, np.array(rss), np.array(df), np.array(ld)


def reml(A, b, yy, n, penalty, lambdas=LAMBDAS):
    """`(index, beta, rss, df)` at the `lambda` with the largest restricted
    likelihood.

    The noise variance is profiled at `n - df(lambda)`, the degrees of
    freedom the penalised fit really spends, which also keeps a fit that
    interpolates the data out of reach.
    """
    betas, rss, df, ld = path(A, b, yy, penalty, lambdas)
    penalty = np.asarray(penalty, dtype=np.float64)
    k = int((penalty > 0.0).sum())
    free = int((penalty <= 0.0).sum())
    K = 1 if np.ndim(b) == 1 else int(np.shape(b)[1])
    nK = float(n) * K
    best, arg = np.inf, len(lambdas) // 2
    for i in range(len(lambdas)):
        den = nK - df[i]
        if not np.isfinite(rss[i]) or rss[i] <= 0.0 or den <= 1e-9:
            continue
        v = ((nK - free * K) * np.log(rss[i] / den) + K * ld[i]
             - k * K * np.log(lambdas[i]))
        if np.isfinite(v) and v < best:
            best, arg = v, i
    return arg, betas[arg], float(rss[arg]), float(df[arg])
