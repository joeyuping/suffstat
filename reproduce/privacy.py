"""What round 1 reveals about patients, and the protocol with that closed.

    python reproduce/privacy.py eicu15|eicu67 [first_fold last_fold]

For every fold: how many training records can be read off each hospital's
round-1 message and off the sum of them, before and after the minimum count;
and the AUROC of the protected protocol, in which every message is a sum, no
column rests on fewer than `MIN` records of it, and a pair cell holding fewer
is withheld. Only counts and scores are printed or kept.
"""

from __future__ import annotations

import dataclasses
import sys
import time

import data
import numpy as np
from federation import protocol, total
from threadpoolctl import threadpool_limits

from suffstat import LogOdds, Var
from suffstat.declared import Design

MIN = 10


# ------------------------------------------------------------- the attack
def legal(Z, design):
    """Which rows could be records: weights in [0, 1] on the 2^-8 grid, each
    variable's summing to one."""
    ok = (Z[:, 0] == 1) & (Z >= 0).all(1) & (Z <= 1).all(1)
    ok &= (Z * 256 == np.rint(Z * 256)).all(1)
    for o, m in zip(design.moff, design.msize):
        ok &= Z[:, o:o + m].sum(1) == 1
    return ok


def attack(A, b, design):
    """`(rows, outcomes)` read off `A = Z'Z` and `b = Z'y` alone.

    A column active in one record only has `A[c, c] == A[c, 0] ** 2`, and
    `A[c] / A[c, 0]` is then the record. The difference of two columns
    isolates a record the same way when one holds the other's records and one
    more. What is found is subtracted and the search repeats."""
    A, b = A.copy(), b.astype(float).copy()
    rows, ys = [], []
    while A[0, 0] > 0:
        a0, d = A[0], np.diag(A)
        hit = np.flatnonzero((a0 > 0) & (d == a0 ** 2))
        if len(hit):
            Z, Y = A[hit] / a0[hit][:, None], b[hit] / a0[hit]
        else:
            T = a0[:, None] - a0[None]
            i, j = np.nonzero((T > 0)
                              & (d[:, None] + d[None] - 2 * A == T ** 2))
            if not len(i):
                break
            i, j = i[:4000], j[:4000]
            Z = (A[i] - A[j]) / T[i, j][:, None]
            Y = (b[i] - b[j]) / T[i, j]
        ok = legal(Z, design) & ((Y == 0) | (Y == 1))
        if not ok.any():
            break
        found = np.unique(np.column_stack([Z[ok], Y[ok]]), axis=0)
        for k, v in enumerate(found):
            z, y = v[:-1], v[-1]
            # two hits can be one record seen twice
            if k and not (np.diag(A) - z ** 2 >= 0).all():
                continue
            if A[0, 0] < 1:
                break
            A -= np.outer(z, z)
            b -= z * y
            rows.append(z)
            ys.append(y)
    return np.array(rows), np.array(ys)


def recovered(design, X, y):
    """How many records the attack reads off one message. Every row it
    returns is checked to be one of them."""
    D = design.mains(X).tocsr()
    rows, ys = attack((D.T @ D).toarray(), np.asarray(D.T @ y).ravel(),
                      design)
    left = {}
    for r, v in zip(D.toarray(), y):
        key = (r.tobytes(), float(v))
        left[key] = left.get(key, 0) + 1
    for r, v in zip(rows, ys):
        key = ((r + 0.0).tobytes(), float(v))
        if not left.get(key):
            raise AssertionError("a recovered row is not a record")
        left[key] -= 1
    return len(rows)


# ------------------------------------------------------ the minimum count
def support(knots, x):
    """Records in which each tent is active."""
    basis = Var.continuous(knots[0], knots[-1], knots=knots).main_basis()
    idx, w = basis.transform(x)
    out = np.zeros(len(knots), int)
    for c in range(idx.shape[1]):
        np.add.at(out, idx[w[:, c] > 0, c], 1)
    return out


def coarsen(schema, X, rows, least=MIN):
    """The schema and values under a minimum count over `rows`: a knot whose
    tent is active in fewer records is dropped (an end knot's neighbour
    instead), a rarer level joins the commonest, and a variable with no two
    columns left is constant. It reads summed counts only."""
    X, out = np.array(X, dtype=float), []
    for j, v in enumerate(schema.vars):
        x = X[rows, j]
        if v.kind == "nominal":
            levels = np.array(v.levels)
            n = np.array([(x == u).sum() for u in levels])
            common = float(levels[int(np.argmax(n))])
            X[np.isin(X[:, j], levels[n < least]), j] = common
            out.append(Var.nominal([float(u) for u in levels[n >= least]]
                                   or [common]))
            continue
        knots = list(v.knots)
        while len(knots) > 2 and support(knots, x).min() < least:
            k = int(np.argmin(support(knots, x)))
            knots.pop(min(max(k, 1), len(knots) - 2))
        if support(knots, x).min() < least:
            X[:, j] = 0.0
            out.append(Var.nominal([0.0]))
        else:
            out.append(Var.continuous(knots[0], knots[-1], knots=knots))
    return dataclasses.replace(schema, vars=tuple(out)), X


def protected(declared, schema, sites, least=MIN):
    """The four rounds with every message a sum: round 4 whole, and pair
    cells of fewer than `least` records withheld."""
    m = LogOdds(schema, rank=None, smoothing="shared")
    grids = LogOdds(declared, smoothing="shared").grids_
    for j, (old, new) in enumerate(zip(declared.vars, schema.vars)):
        if old.kind == "ordinal" and new.kind == "continuous":
            m.grids_[j] = grids[j]          # its cuts stay between its levels
    m.solve1(total(m.round1(X, y) for X, y in sites))
    m.solve2(total(m.round2(X, y) for X, y in sites))
    r3 = total(m.round3(X, y) for X, y in sites)
    T = r3.T.copy()
    rare = T[2] < least
    T[:2, rare] = 0.0
    m.solve3(dataclasses.replace(r3, T=T))
    r4 = total(m.round4(X, y) for X, y in sites)
    at = {q: i for i, q in enumerate(m.candidates_)}
    gone = np.concatenate([rare[m.cand_off_[at[q]]:m.cand_off_[at[q] + 1]]
                           for q in m.pairs_])
    H = r4.H.copy()
    H[gone] = 0.0
    H[:, gone] = 0.0
    return m.solve4(dataclasses.replace(r4, H=H))


# --------------------------------------------------------------- one fold
def one_fold(fold):
    tr, te, y = fold.tr, fold.te, fold.y_tr
    schema, X = coarsen(fold.schema, fold.X, tr)
    where = [fold.site_tr == s for s in fold.sites]
    out = {}
    for tag, s, V in (("declared", fold.schema, fold.X),
                      ("minimum", schema, X)):
        d = Design(dataclasses.replace(s, pairs="none"))
        out[f"{tag}_sum"] = recovered(d, V[tr], y)
        out[f"{tag}_site"] = np.array([recovered(d, V[tr[w]], y[w]) / w.sum()
                                       for w in where])
    usual = protocol(fold.schema, [(fold.X[tr[w]], y[w]) for w in where])
    safe = protected(fold.schema, schema, [(X[tr[w]], y[w]) for w in where])
    out["auroc"] = data.auroc(fold.y_te, usual.eta(fold.X[te]))
    out["auroc_protected"] = data.auroc(fold.y_te, safe.eta(X[te]))
    return out


def main(name, first=0, last=14):
    fed, got = data.federation(name), []
    for k in range(int(first), int(last) + 1):
        t0 = time.time()
        r = one_fold(fed.fold(k))
        got.append(r)
        print(f"{name} fold {k}: from the sum {r['declared_sum']} records, "
              f"{r['minimum_sum']} under the minimum count; AUROC "
              f"{r['auroc']:.4f}, protected {r['auroc_protected']:.4f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
    for tag in ("declared", "minimum"):
        s = np.concatenate([r[f"{tag}_site"] for r in got])
        print(f"{tag}: one hospital's message gives up a median "
              f"{100 * np.median(s):.0f}% of its records, at most "
              f"{100 * s.max():.0f}%")
    d = [r["auroc_protected"] - r["auroc"] for r in got]
    print(f"protected minus usual: {np.mean(d):+.4f} AUROC a fold")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    with threadpool_limits(1):
        main(*sys.argv[1:])
