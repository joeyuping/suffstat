"""Where a curve bends, chosen from a table of sums and never from the rows.

Each continuous feature is cut into bins, and six sums are kept per bin:
`n, sum x, sum x^2, sum y, sum xy, sum y^2`. The best piecewise-linear fit of
the target with a given number of breaks follows from those sums alone, by
dynamic programming, and each break is charged twice the price the Bayesian
information criterion puts on it. The table is a sum over rows, so it is
exact and mergeable like everything else, and the program's cost does not
grow with the number of rows.
"""

from __future__ import annotations

import numpy as np

__all__ = ["PENALTY", "MAX_KNOTS", "bin_table", "segment", "refine_cuts",
           "knots_for"]

#: how many times the BIC price a break costs
PENALTY = 2.0
#: interior knots a curve may take
MAX_KNOTS = 16


def bin_table(x, y, edges):
    """The six sums per bin, `(bins, 6)`, or `(K, bins, 6)` for `K` targets.
    Bin `k` holds the rows with `edges[k-1] <= x < edges[k]`."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    e = np.asarray(edges, dtype=np.float64)
    code = np.searchsorted(e, x, side="right").astype(np.int64)
    nb = len(e) + 1
    if y.ndim == 2 and y.shape[1] > 1:
        return np.stack([bin_table(x, y[:, k], edges)
                         for k in range(y.shape[1])])
    y = y.ravel()
    out = np.zeros((nb, 6))
    for c, v in enumerate((np.ones_like(x), x, x * x, y, x * y, y * y)):
        out[:, c] = np.bincount(code, weights=v, minlength=nb)
    return out


def _stack(tab):
    """`(K, bins, 6)` from either shape."""
    tab = np.asarray(tab, dtype=np.float64)
    return tab[None] if tab.ndim == 2 else tab


def _span_rss(pres):
    """`(rss, thin)` for every span of bins `[i, j)`: the residual sum of one
    straight line per target, and whether the span holds fewer than two rows."""
    tot = None
    n_span = None
    for pre in pres:
        d = pre[None, :, :] - pre[:, None, :]
        n, Sx, Sxx, Sy, Sxy, Syy = (d[..., c] for c in range(6))
        with np.errstate(divide="ignore", invalid="ignore"):
            den = n * Sxx - Sx * Sx
            b = np.where(np.abs(den) > 1e-12, (n * Sxy - Sx * Sy) / den, 0.0)
            a = (Sy - b * Sx) / n
            r = np.maximum(Syy - a * Sy - b * Sxy, 0.0)
        r = np.where(n < 2, 0.0, r)
        tot = r if tot is None else tot + r
        n_span = n
    return tot, (n_span < 2)


def _fit_line(pre, i, j):
    """`(intercept, slope)` over bins `[i, j)`, from the same six sums."""
    n, Sx, Sxx, Sy, Sxy, _Syy = pre[j] - pre[i]
    if n < 2:
        return None
    den = n * Sxx - Sx * Sx
    if abs(den) < 1e-12:
        return None
    b = (n * Sxy - Sx * Sy) / den
    return (Sy - b * Sx) / n, b


def segment(tab, penalty: float = PENALTY, max_knots: int = MAX_KNOTS):
    """The bins at which the fitted line should break. Several targets share
    one set of breaks, chosen on their summed error."""
    tabs = _stack(tab)
    grid = tabs.shape[1]
    pres = [np.vstack([np.zeros(6), np.cumsum(t, axis=0)]) for t in tabs]
    n_tot = float(pres[0][grid, 0])
    if n_tot < 4 or grid < 3:
        return []
    #: the noise left inside the bins sets the price of a break
    within = 0.0
    for t in tabs:
        for k in range(grid):
            n, _sx, _sxx, sy, _sxy, syy = t[k]
            if n >= 1:
                within += max(syy - sy * sy / n, 0.0)
    unit = within / max(n_tot - grid, 1.0)
    pen = float(penalty) * max(unit, 1e-12) * np.log(max(n_tot, 2.0))
    INF = float("inf")
    cost = np.full((grid + 1, max_knots + 2), INF)
    back = np.zeros((grid + 1, max_knots + 2), dtype=np.int64)
    cost[0, 0] = 0.0
    rss, thin = _span_rss(pres)
    blocked = thin | (np.arange(grid + 1)[:, None] >= np.arange(grid + 1))
    for m in range(1, max_knots + 2):
        prev = cost[:, m - 1]
        for j in range(1, grid + 1):
            v = np.where(blocked[:, j], INF, prev + rss[:, j])
            arg = int(np.argmin(v))
            cost[j, m], back[j, m] = v[arg], arg
    tot = [cost[grid, m] + pen * m for m in range(1, max_knots + 2)]
    m = int(np.argmin(tot)) + 1
    cuts, j = [], grid
    while m > 0:
        i = int(back[j, m])
        cuts.append(i)
        j, m = i, m - 1
    return sorted(q for q in cuts if 0 < q < grid)


def refine_cuts(tab, cuts, edges):
    """Breaks as positions in the feature's units, one per run of adjacent
    cuts.

    Two adjacent cuts bracket a bend between two bin edges; the crossing of
    the lines on either side says where it is. When the lines are parallel,
    or cross far outside the bracket, the bracket's midpoint is used.
    """
    if not len(cuts):
        return []
    tabs = _stack(tab)
    pres = [np.vstack([np.zeros(6), np.cumsum(t, axis=0)]) for t in tabs]
    nb = tabs.shape[1]
    runs: list[list[int]] = []
    for c in cuts:
        if runs and c - runs[-1][-1] == 1:
            runs[-1].append(c)
        else:
            runs.append([c])
    bounds = [0] + [r[0] for r in runs] + [nb]
    out = []
    for k, run in enumerate(runs):
        lo_e = float(edges[run[0] - 1])
        hi_e = float(edges[run[-1] - 1])
        end = bounds[k + 2] if k + 2 < len(bounds) else nb
        span = max(hi_e - lo_e,
                   (float(edges[-1]) - float(edges[0])) / max(nb, 1))
        #: one crossing per target, weighted by how hard it bends
        num = den = 0.0
        for pre in pres:
            left = _fit_line(pre, bounds[k], run[0])
            right = _fit_line(pre, run[-1], end)
            if left is None or right is None:
                continue
            gap = left[1] - right[1]
            if abs(gap) <= 1e-9:
                continue
            x = (right[0] - left[0]) / gap
            if lo_e - span <= x <= hi_e + span:
                num += gap * gap * x
                den += gap * gap
        pick = float(num / den) if den > 0 else None
        out.append(pick if pick is not None else 0.5 * (lo_e + hi_e))
    return out


def knots_for(X, y, kinds, edges, penalty: float = PENALTY,
              max_knots: int = MAX_KNOTS):
    """`{column: [knot, ...]}` for the continuous columns, sorted. The other
    kinds have their levels for knots."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    out: dict[int, list[float]] = {}
    for j in range(X.shape[1]):
        if kinds[j] != "continuous":
            continue
        col = X[:, j]
        e = np.asarray(edges[j], dtype=np.float64)
        if len(e) < 3:
            continue
        tab = bin_table(col, y, e)
        cuts = segment(tab, penalty, max_knots)
        inner = refine_cuts(tab, [q for q in cuts if 0 < q <= len(e)], e)
        lo, hi = float(col.min()), float(col.max())
        inner = sorted(set(float(v) for v in inner))
        kn = [lo] + [v for v in inner if lo < v < hi] + [hi]
        if len(kn) >= 2 and hi > lo:
            out[j] = kn
    return out
