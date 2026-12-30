"""Which pairs of features interact, decided from counts and a residual.

The criterion follows FAST (Lou, Caruana, Gehrke and Hooker, 2013): the sum
of squares a pair's cells explain beyond its two margins,

    SS(j, k) - SS(j) - SS(k),

taken on the **main effects' residual** and compared with its expectation
under a random permutation of that residual. For a fixed centred vector the
expectation has a closed form in the counts alone,

    E[SS] / T = (occupied - (n - occupied) / (n - 1)) / n,

so the ranking uses no random draws and does not depend on the row order.
"""

from __future__ import annotations

import numpy as np

__all__ = ["RANK_BINS", "BLOCK_BINS", "MIN_PAIRS", "column_budget", "codes",
           "excess", "rank"]

#: quantile bins a side of the table a pair is ranked on
RANK_BINS = 8
#: quantile bins behind a continuous feature's pair axis
BLOCK_BINS = 6
#: pairs the column budget never cuts below
MIN_PAIRS = 30
#: elements one batched count may touch, which bounds the memory
BATCH = 1 << 22


def column_budget(n_rows: int) -> int:
    """Columns all the pairs together may add, for `n_rows` rows: about half
    the rows, in three steps."""
    half = int(n_rows) / 2
    return 2000 if half < 3000 else 4000 if half < 8000 else 12000


def codes(X, edges):
    """`({feature: bin of each row}, {feature: bins})`. A value on an edge
    falls below it, so the rare level of a binary column gets its own bin."""
    X = np.asarray(X, dtype=np.float64)
    out = {int(j): np.searchsorted(e, X[:, int(j)], side="left").astype(
        np.int64) for j, e in edges.items()}
    return out, {int(j): len(e) + 1 for j, e in edges.items()}


def _between(idx, r, m: int) -> float:
    """The between-cell sum of squares of `r` over cells `idx`."""
    s = np.bincount(idx, weights=r, minlength=m)
    c = np.bincount(idx, minlength=m).astype(np.float64)
    ok = c > 0
    return float((s[ok] ** 2 / c[ok]).sum())


def _null(occupied: float, n: int) -> float:
    return (occupied - (n - occupied) / (n - 1)) / n if n > 1 else 0.0


def excess(cd, cells, resid, scale: float):
    """`[(excess, (j, k)), ...]` for every pair of features that occupy two
    or more bins.

    Each column of `resid` is centred and then put on the target's grid, so
    the cell sums are exact; several columns (classes) are averaged. The
    tables of one feature against a run of partners are counted together.
    """
    R = np.asarray(resid, dtype=np.float64)
    R = R[:, None] if R.ndim == 1 else R
    n, cols = R.shape[0], []
    for c in range(R.shape[1]):
        r = np.rint((R[:, c] - R[:, c].mean()) * scale) / scale
        tot = float((r ** 2).sum())
        if tot > 0.0:
            cols.append((r, tot))
    feats = sorted(j for j, m in cells.items() if m >= 2 and
                   np.count_nonzero(np.bincount(cd[j], minlength=m)) >= 2)
    if not cols or len(feats) < 2:
        return []
    F, K = len(feats), len(cols)
    M = np.array([cells[j] for j in feats], dtype=np.int64)
    CD = np.ascontiguousarray(np.stack([cd[j] for j in feats]))
    own = [[_between(cd[j], r, cells[j]) for r, _t in cols] for j in feats]
    own_null = [_null(float(np.count_nonzero(np.bincount(cd[j]))), n)
                for j in feats]
    run = max(1, BATCH // max(n, 1))
    tiled = [np.tile(r, min(run, F - 1)) for r, _t in cols]
    out = []
    for a in range(F - 1):
        for lo in range(a + 1, F, run):
            hi = min(F, lo + run)
            mk = M[lo:hi]
            base = np.concatenate(([0], np.cumsum(M[a] * mk)))
            idx = np.multiply.outer(mk, CD[a])
            idx += CD[lo:hi]
            idx += base[:-1, None]
            idx = idx.ravel()
            cnt = np.bincount(idx, minlength=int(base[-1])).astype(np.float64)
            S = [np.bincount(idx, weights=t[:idx.size],
                             minlength=int(base[-1])) for t in tiled]
            for q, b in enumerate(range(lo, hi)):
                cell = slice(int(base[q]), int(base[q + 1]))
                ok = cnt[cell] > 0
                cok = cnt[cell][ok]
                null = _null(float(cok.size), n) - own_null[a] - own_null[b]
                tally = 0.0
                for c, (_r, tot) in enumerate(cols):
                    ss = float((S[c][cell][ok] ** 2 / cok).sum())
                    tally += (ss - own[a][c] - own[b][c]) / tot - null
                out.append((tally / K, (feats[a], feats[b])))
    return out


def rank(cd, cells, resid, scale: float):
    """Every pair, most excess interaction first; ties by feature order."""
    return [f for _s, f in sorted(excess(cd, cells, resid, scale),
                                  key=lambda t: (-t[0], t[1]))]
