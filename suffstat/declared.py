"""`Declared`: a model whose every column is fixed before any row is read.

`Additive` reads its design from the rows, so two sites that fit apart build
different columns and their sums do not add. Here a `Schema` declares each
variable's kind, range or levels, knots and whether it may be missing, and
the target's range. Nothing is read from the rows, so

    fit(A).merge(fit(B))      ==  fit(A and B)       byte for byte
    fit(all).unlearn(rows)    ==  fit(all but rows)  byte for byte

against a fit from scratch, with nothing agreed but the schema. The rows are
read once.

**What the statistic holds.** The main-effect sums `(A, b, yy, n)` and, for
every candidate pair `q` with cells `u` (the product of its two axes), its
own block `sum u u'`, its cross-products with the main design `sum u z'` and
its target sums `sum u y`. That is what a pair needs to be scored and fitted
on the main effects' residual. The cross-products between pairs are not
held, because they would make the statistic grow with the square of all the
candidate cells; so **each selected pair is fitted against the main effects
alone, and not against the other pairs**. The merge and unlearn identities
are exact regardless.

**Smoothing** is a second-difference penalty along a continuous or ordinal
variable (a P-spline; Eilers and Marx, 1996), its strength chosen by REML.

A target with three or more classes returns its `K` least-squares scores.
For a binary target on the log-odds scale, and for a federation whose pairs
do not fit in a statistic of this size, see `LogOdds`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .basis import WEIGHT_SCALE, IndicatorBasis, LinearBasis
from .kinds import kind_of
from .lattice import LIMIT, TARGET_BITS, Overflow, scale_for
from .pairs import MIN_PAIRS, column_budget
from .rows import Rows
from .solve import FLOOR, LAMBDAS, solve_tri

__all__ = ["Var", "Schema", "Declared", "KNOTS", "PAIR_KNOTS",
           "CROSS_BUDGET"]

#: evenly spaced knots a continuous main effect gets by default
KNOTS = 16
#: evenly spaced knots a continuous (or long ordinal) pair axis gets
PAIR_KNOTS = 4
#: a nominal axis with more levels than this is not paired
PAIR_LEVELS_MAX = 12
#: numbers the pairs' cross-products with the main design may hold. When every
#: pair would pass it, a seeded subset of them is declared.
CROSS_BUDGET = 10_000_000
#: a small ridge under the difference penalty, so a block's constant (which
#: duplicates the intercept) and its linear trend are identified
EPS = 1e-3
#: rows per block; changes memory use and nothing else
BLOCK = 2048
HALF = WEIGHT_SCALE // 2


# ------------------------------------------------------------------ the schema

@dataclass(frozen=True)
class Var:
    """One variable as declared: what it is and where its values may lie.

    `kind` is `"continuous"` (a range and knots), `"ordinal"` (ordered
    levels, smoothed along their order) or `"nominal"` (unordered levels,
    each its own column). A binary variable is nominal with two levels.
    """
    kind: str
    lo: float = 0.0
    hi: float = 1.0
    levels: tuple = ()
    knots: tuple = ()
    pair_knots: int = PAIR_KNOTS
    missing: bool = False
    pair_at: tuple = ()

    @staticmethod
    def continuous(lo, hi, knots=KNOTS, pair_knots=PAIR_KNOTS, missing=False):
        """`knots` and `pair_knots` are each a count, evenly spaced over
        `[lo, hi]`, or explicit positions from a reference: a published
        distribution or an earlier cohort, not the rows being fitted."""
        lo, hi = float(lo), float(hi)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            raise ValueError(f"a declared range must be finite and ordered: "
                             f"({lo}, {hi})")
        if isinstance(knots, (int, np.integer)):
            kn = tuple(float(v) for v in np.linspace(lo, hi, int(knots)))
        else:
            kn = tuple(float(v) for v in knots)
            if kn[0] != lo or kn[-1] != hi or any(
                    a >= b for a, b in zip(kn, kn[1:])):
                raise ValueError("explicit knots must rise strictly from lo "
                                 "to hi")
        if isinstance(pair_knots, (int, np.integer)):
            pk, pat = int(pair_knots), ()
        else:
            pat = tuple(float(v) for v in pair_knots)
            pk = len(pat)
            if pat[0] != lo or pat[-1] != hi or any(
                    a >= b for a, b in zip(pat, pat[1:])):
                raise ValueError("explicit pair knots must rise strictly "
                                 "from lo to hi")
        return Var("continuous", lo, hi, (), kn, pk, bool(missing), pat)

    @staticmethod
    def ordinal(levels, pair_knots=PAIR_KNOTS, missing=False):
        """Ordered levels, smoothed along their order."""
        lv = tuple(sorted(float(v) for v in levels))
        return Var("ordinal", lv[0], lv[-1], lv, lv, int(pair_knots),
                   bool(missing))

    @staticmethod
    def nominal(levels, missing=False):
        """Unordered levels, a column each."""
        lv = tuple(sorted(float(v) for v in levels))
        return Var("nominal", lv[0], lv[-1], lv, (), 0, bool(missing))

    def main_basis(self):
        if self.kind == "nominal":
            return IndicatorBasis(self.levels)
        return LinearBasis(self.knots)

    def axis_basis(self):
        """The pair axis, or `None` for a nominal too wide to pair."""
        if self.kind == "nominal":
            return (IndicatorBasis(self.levels)
                    if 2 <= len(self.levels) <= PAIR_LEVELS_MAX else None)
        if self.kind == "ordinal" and len(self.levels) <= self.pair_knots:
            return LinearBasis(self.levels)
        if self.pair_at:
            return LinearBasis(self.pair_at)
        return LinearBasis(np.linspace(self.lo, self.hi, self.pair_knots))

    def penalty(self, size):
        """The main block's penalty: second differences along an order (a
        P-spline), a ridge across unordered levels; `EPS` under both."""
        S = np.eye(size) * EPS
        k = size - int(self.missing)
        if self.kind == "nominal" or k < 3:
            S[:k, :k] += np.eye(k)
        else:
            D2 = np.diff(np.eye(k), n=2, axis=0)
            S[:k, :k] += D2.T @ D2
        return S

    def check(self, v):
        """Refuse a value the declaration does not allow."""
        bad = np.isnan(v)
        if bad.any() and not self.missing:
            raise ValueError("a missing value in a variable declared "
                             "missing=False")
        w = v[~bad]
        if not w.size:
            return
        if self.kind == "continuous":
            if float(w.min()) < self.lo or float(w.max()) > self.hi:
                raise ValueError(f"a value outside the declared range "
                                 f"[{self.lo}, {self.hi}]: observed "
                                 f"[{float(w.min())}, {float(w.max())}]")
        elif not np.isin(w, np.asarray(self.levels)).all():
            raise ValueError("a value that is not a declared level")

    def blob(self):
        return (self.kind, self.lo, self.hi, self.levels, self.knots,
                self.pair_knots, self.missing, self.pair_at)


@dataclass(frozen=True)
class Schema:
    """Every variable, the target's range, and which pairs are candidates.

    `pairs` is `"all"` (every pair of pairable variables, subsampled by
    `seed` only if they would pass `CROSS_BUDGET`), `"none"`, or an explicit
    tuple of `(j, k)`.
    """
    vars: tuple
    target_range: tuple
    pairs: object = "all"
    seed: int = 0
    budget: int = CROSS_BUDGET

    def blob(self):
        return (tuple(v.blob() for v in self.vars),
                tuple(float(t) for t in self.target_range),
                self.pairs if isinstance(self.pairs, str)
                else tuple(tuple(int(a) for a in q) for q in self.pairs),
                int(self.seed), int(self.budget))

    def to_json(self):
        return json.dumps({"vars": [v.__dict__ for v in self.vars],
                           "target_range": list(self.target_range),
                           "pairs": self.pairs if isinstance(self.pairs, str)
                           else [list(q) for q in self.pairs],
                           "seed": self.seed, "budget": self.budget})

    @classmethod
    def from_data(cls, X, target_range=(0.0, 1.0), *, pairs="all",
                  knots=KNOTS, max_levels=24, pad=1e-3):
        """A schema read from one dataset, for fitting it on its own.

        A column with at most 12 distinct values that are not evenly spaced
        is nominal, an evenly spaced one with at most `max_levels` ordinal,
        and any other continuous over its observed range widened by `pad` of
        its span. Every variable is allowed to be missing at prediction only
        if it is missing here. **Sites that will merge must share a schema
        written from the measurement, not one of these.**
        """
        X = np.asarray(X, dtype=np.float64)
        out = []
        for j in range(X.shape[1]):
            gone = np.isnan(X[:, j])
            u = np.unique(X[~gone, j])
            miss = bool(gone.any())
            kind = kind_of(u)
            if kind in ("constant", "binary", "nominal"):
                out.append(Var.nominal(u if len(u) else (0.0,), missing=miss))
            elif kind == "ordinal" and len(u) <= max_levels:
                out.append(Var.ordinal(u, missing=miss))
            else:
                s = pad * float(u[-1] - u[0])
                out.append(Var.continuous(u[0] - s, u[-1] + s, knots=knots,
                                          missing=miss))
        return cls(tuple(out), tuple(float(t) for t in target_range), pairs)

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        vs = tuple(Var(**{**v, "levels": tuple(v["levels"]),
                          "knots": tuple(v["knots"]),
                          "pair_at": tuple(v.get("pair_at", ()))})
                   for v in d["vars"])
        pairs = d["pairs"] if isinstance(d["pairs"], str) else tuple(
            tuple(q) for q in d["pairs"])
        return cls(vs, tuple(d["target_range"]), pairs, d["seed"],
                   d["budget"])


# ------------------------------------------------------------------ the design

def _block(basis, missing, v):
    """`(idx, wts)` for one variable's values, the missing cell last."""
    v = np.asarray(v, dtype=np.float64)
    nan = np.isnan(v)
    idx, wts = basis.transform(np.where(nan, basis.knots[0]
                                        if hasattr(basis, "knots")
                                        else basis.levels[0], v))
    if missing and nan.any():
        idx = idx.copy()
        wts = wts.copy()
        idx[nan] = basis.size
        wts[nan] = 0
        wts[nan, 0] = WEIGHT_SCALE
    return idx, wts


class Design:
    """The main design and every candidate pair's cells, from the schema."""

    def __init__(self, schema: Schema):
        self.schema = schema
        V = schema.vars
        self.main = [v.main_basis() for v in V]
        self.msize = [b.size + int(v.missing) for b, v in zip(self.main, V)]
        self.moff = np.concatenate([[1], 1 + np.cumsum(self.msize)])[:-1]
        self.width = int(1 + sum(self.msize))
        self.axes = [v.axis_basis() for v in V]
        self.asize = [None if a is None else a.size + int(v.missing)
                      for a, v in zip(self.axes, V)]
        self.pairs = self._candidates()
        self.cells = [self.asize[j] * self.asize[k] for j, k in self.pairs]
        self.poff = np.concatenate([[0], np.cumsum(self.cells)]).astype(
            np.int64)
        self.pwidth = int(self.poff[-1])

    def _candidates(self):
        s = self.schema
        ok = [j for j, a in enumerate(self.asize) if a is not None]
        if s.pairs == "none":
            return []
        if s.pairs == "all":
            allp = [(a, b) for i, a in enumerate(ok) for b in ok[i + 1:]]
        else:
            allp = [tuple(int(x) for x in q) for q in s.pairs]
        cost = [self.asize[j] * self.asize[k] * self.width for j, k in allp]
        if sum(cost) <= s.budget:
            return allp
        order = np.random.default_rng(s.seed).permutation(len(allp))
        keep, used = [], 0
        for i in order:
            if used + cost[i] > s.budget:
                continue
            keep.append(allp[i])
            used += cost[i]
        return sorted(keep)

    def blob(self):
        return (self.schema.blob(), self.width, tuple(self.pairs))

    def mains(self, X):
        """`(n, width)` CSR: the intercept and every main block."""
        n = len(X)
        rows, cols, vals = [np.arange(n)], [np.zeros(n, np.int64)], [
            np.ones(n)]
        for j, (b, v) in enumerate(zip(self.main, self.schema.vars)):
            idx, wts = _block(b, v.missing, X[:, j])
            for c in range(idx.shape[1]):
                rows.append(np.arange(n))
                cols.append(self.moff[j] + idx[:, c])
                vals.append(wts[:, c] / WEIGHT_SCALE)
        return sp.csr_matrix((np.concatenate(vals),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n, self.width))

    def _axes(self, X):
        out = {}
        for j, (a, v) in enumerate(zip(self.axes, self.schema.vars)):
            if a is not None:
                out[j] = _block(a, v.missing, X[:, j])
        return out

    def pair_cells(self, X, which=None):
        """`(n, pwidth)` CSR of every candidate pair's cells (or `which`),
        and the per-pair `(cell, weight)` arrays the own blocks are summed
        from. A cell's weight is the product of its two axis weights rounded
        back onto the weight grid in integers."""
        n = len(X)
        ax = self._axes(X)
        which = range(len(self.pairs)) if which is None else which
        rows, cols, vals, per = [], [], [], []
        for q in which:
            j, k = self.pairs[q]
            (iA, wA), (iC, wC) = ax[j], ax[k]
            sc = self.asize[k]
            cc, ww = [], []
            for a in range(iA.shape[1]):
                for c in range(iC.shape[1]):
                    w = (wA[:, a] * wC[:, c] + HALF) // WEIGHT_SCALE
                    cc.append(iA[:, a] * sc + iC[:, c])
                    ww.append(w)
            cc, ww = np.stack(cc, 1), np.stack(ww, 1)
            per.append((cc, ww))
            for t in range(cc.shape[1]):
                live = ww[:, t] > 0
                rows.append(np.flatnonzero(live))
                cols.append(self.poff[q] + cc[live, t])
                vals.append(ww[live, t] / WEIGHT_SCALE)
        if not rows:
            return sp.csr_matrix((n, self.pwidth)), per
        U = sp.csr_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, self.pwidth))
        return U, per

    def main_penalty(self):
        S = np.zeros((self.width, self.width))
        for j, v in enumerate(self.schema.vars):
            o, m = int(self.moff[j]), int(self.msize[j])
            S[o:o + m, o:o + m] = v.penalty(m)
        return S


# --------------------------------------------------------------- the statistic

class Statistic:
    """Everything the model keeps: the main statistic and every candidate
    pair's `(P_q, C_q, B_q)`. Merge is `+`, unlearn is `-`."""

    PARTS = ("A", "b", "yy", "P", "C", "B")

    def __init__(self, key, A, b, yy, n, P, C, B):
        self.key, self.n = key, int(n)
        self.A, self.b, self.yy = A, b, yy
        self.P, self.C, self.B = P, C, B

    @classmethod
    def zeros(cls, key, design, K):
        return cls(key, np.zeros((design.width, design.width)),
                   np.zeros((design.width, K)), np.zeros(K), 0,
                   np.zeros(int(sum(c * c for c in design.cells))),
                   np.zeros((design.pwidth, design.width)),
                   np.zeros((design.pwidth, K)))

    def _agree(self, other):
        if self.key != other.key:
            raise ValueError("these statistics were built under different "
                             "schemas, so their columns mean different things")

    def __add__(self, o):
        self._agree(o)
        return Statistic(self.key, *(getattr(self, p) + getattr(o, p)
                                     for p in ("A", "b", "yy")),
                         self.n + o.n,
                         *(getattr(self, p) + getattr(o, p)
                           for p in ("P", "C", "B")))

    def __sub__(self, o):
        self._agree(o)
        if o.n > self.n:
            raise ValueError(f"cannot unlearn {o.n} rows from {self.n}")
        return Statistic(self.key, *(getattr(self, p) - getattr(o, p)
                                     for p in ("A", "b", "yy")),
                         self.n - o.n,
                         *(getattr(self, p) - getattr(o, p)
                           for p in ("P", "C", "B")))

    def tobytes(self) -> bytes:
        return b"".join(np.ascontiguousarray(getattr(self, p)).tobytes()
                        for p in self.PARTS) + str(self.n).encode()

    def nonzeros(self) -> int:
        """Numbers a site has to send if the zeros are left out."""
        return int(sum(np.count_nonzero(getattr(self, p))
                       for p in self.PARTS))


def accumulate(design, X, Y, key, block=BLOCK, out=None):
    """One pass: every part of the statistic from `X` and quantised `Y`."""
    K = Y.shape[1]
    st = out if out is not None else Statistic.zeros(key, design, K)
    psq = np.concatenate([[0], np.cumsum([c * c for c in design.cells])])
    for s in range(0, len(X), block):
        Xb, Yb = X[s:s + block], Y[s:s + block]
        D = design.mains(Xb)
        st.A += (D.T @ D).toarray()
        st.b += D.T @ Yb
        st.yy += (Yb * Yb).sum(axis=0)
        st.n += len(Xb)
        if design.pairs:
            U, per = design.pair_cells(Xb)
            st.C += (U.T @ D).toarray()
            st.B += U.T @ Yb
            for q, (cc, ww) in enumerate(per):
                c = design.cells[q]
                f = (cc[:, :, None] * c + cc[:, None, :]).ravel()
                w = (ww[:, :, None] * ww[:, None, :]).ravel() / float(
                    WEIGHT_SCALE * WEIGHT_SCALE)
                st.P[psq[q]:psq[q + 1]] += np.bincount(f, weights=w,
                                                       minlength=c * c)
    return st


# ------------------------------------------------------------------- the solve

def path(A, b, yy, n, S, lambdas=LAMBDAS, floor=FLOOR):
    """`solve.path` for a full penalty matrix `S`; also returns its rank."""
    A = np.asarray(A, float)
    dim = A.shape[0]
    B2 = np.asarray(b, float).reshape(dim, -1)
    yy = np.atleast_1d(np.asarray(yy, float))
    AF = A + floor * np.eye(dim)
    M = AF + S + floor * np.eye(dim)
    L = np.linalg.cholesky(M)
    ldL = 2.0 * float(np.log(np.diag(L)).sum())
    T = solve_tri(L, AF, lower=True)
    At = solve_tri(L, T.T, lower=True).T
    d, U = np.linalg.eigh(0.5 * (At + At.T))
    Q = solve_tri(L.T, U, lower=False)
    G = Q.T @ B2
    K = B2.shape[1]
    ev = np.linalg.eigvalsh(0.5 * (S + S.T))
    k = int((ev > 1e-12 * max(float(ev.max()), 1.0)).sum())
    betas, rss, df, ld = [], [], [], []
    for lam in lambdas:
        Dg = d + lam * (1.0 - d)
        Z = Q @ (G / Dg[:, None])
        betas.append(Z)
        rss.append(float(yy.sum() - 2.0 * (B2 * Z).sum()
                         + (Z * (A @ Z)).sum()))
        df.append(float((d / Dg).sum()) * K)
        ld.append(ldL + float(np.log(np.abs(Dg)).sum()))
    return betas, np.array(rss), np.array(df), np.array(ld), k


def reml(A, b, yy, n, S, lambdas=LAMBDAS):
    """`solve.reml` for a full penalty matrix `S`: `(index, beta, rss, df)`."""
    betas, rss, df, ld, k = path(A, b, yy, n, S, lambdas)
    dim = np.asarray(A).shape[0]
    K = np.asarray(b).reshape(dim, -1).shape[1]
    nK, Mf = float(n) * K, dim - k
    best, arg = np.inf, len(lambdas) // 2
    for i in range(len(lambdas)):
        den = nK - df[i]
        if rss[i] <= 0.0 or den <= 1e-9:
            continue
        v = ((nK - Mf * K) * np.log(rss[i] / den) + K * ld[i]
             - k * K * np.log(lambdas[i]))
        if np.isfinite(v) and v < best:
            best, arg = v, i
    return arg, betas[arg], float(rss[arg]), float(df[arg])


# ------------------------------------------------------------------ the model

class Declared:
    """An additive model on a declared design.

    Parameters
    ----------
    schema : Schema
    pairs : bool
        `False` fits the main effects only, from the same statistic.
    clamp : bool
        Bound predictions to the declared target range (regression).
    lambdas : sequence of float
        The grid every smoothing strength is chosen from.

    Attributes set by `fit`: `statistic_`, `beta_m_` (main effects),
    `pair_rank_` (the selected candidates, best first), `pair_beta_`,
    `df_` (effective parameters), `lambda_index_`, `passes_`.
    """

    def __init__(self, schema: Schema, *, pairs: bool = True,
                 clamp: bool = False, lambdas=LAMBDAS):
        self.schema = schema
        self.design = Design(schema)
        self.use_pairs = bool(pairs)
        self.clamp = bool(clamp)
        self.lambdas = tuple(float(v) for v in lambdas)
        self.y_scale = scale_for(schema.target_range, TARGET_BITS)

    def _y(self, y):
        Y = np.asarray(y, dtype=np.float64)
        Y = Y[:, None] if Y.ndim == 1 else Y
        lo, hi = self.schema.target_range
        if Y.size and (float(Y.min()) < lo or float(Y.max()) > hi):
            raise ValueError(f"the target leaves its declared range "
                             f"[{lo}, {hi}]")
        return np.rint(Y * self.y_scale) / self.y_scale

    def _check(self, n):
        peak = max(abs(float(t)) for t in self.schema.target_range)
        p = peak * self.y_scale
        if n * p * p > LIMIT or n * p * WEIGHT_SCALE > LIMIT:
            raise Overflow(f"{n:,} rows would leave float64's exact range "
                           f"on this target lattice")

    def _key(self):
        return (self.design.blob(), self.y_scale)

    # -- fit, merge, unlearn
    def statistic_of(self, X, y):
        """The statistic of some rows: what a site sends."""
        X = np.asarray(X, dtype=np.float64)
        for j, v in enumerate(self.schema.vars):
            v.check(X[:, j])
        Y = self._y(y)
        self._check(len(X))
        return accumulate(self.design, X, Y, self._key())

    def fit(self, X, y):
        rows = Rows(X)
        self.statistic_ = self.statistic_of(rows.take("sum the statistic"), y)
        self.passes_ = rows.passes
        return self._solve()

    def with_statistic(self, statistic):
        """This schema's model, solved from a statistic built on it."""
        if statistic.key != self._key():
            raise ValueError("the statistic was built under another schema")
        out = Declared(self.schema, pairs=self.use_pairs, clamp=self.clamp,
                       lambdas=self.lambdas)
        out.statistic_, out.passes_ = statistic, 0
        return out._solve()

    def merge(self, other):
        """The model of both sites' rows."""
        return self.with_statistic(self.statistic_ + other.statistic_)

    def unlearn(self, X, y):
        """The model of the rows that remain when these are removed."""
        return self.with_statistic(self.statistic_ - self.statistic_of(X, y))

    # -- every decision, read from the statistic
    def _solve(self):
        st, D = self.statistic_, self.design
        A, b, yy, n = st.A, st.b, st.yy, st.n
        i, beta_m, rss_m, df_m = reml(A, b, yy, n, D.main_penalty(),
                                      self.lambdas)
        self.lambda_index_, self.beta_m_ = int(i), beta_m
        self.pair_beta_, self.pair_rank_, self.pair_lambda_ = {}, [], {}
        df_p = 0.0
        if self.use_pairs and D.pairs and n > 2:
            psq = np.concatenate([[0], np.cumsum([c * c for c in D.cells])])
            R = st.B - st.C @ beta_m             # each cell's residual sum
            T = rss_m
            z = []
            for q, c in enumerate(D.cells):
                Pq = st.P[psq[q]:psq[q + 1]].reshape(c, c)
                rq = R[D.poff[q]:D.poff[q + 1]]
                mq = st.C[D.poff[q]:D.poff[q + 1], 0]
                tr = float(np.trace(Pq))
                if tr <= 0.0:
                    z.append(0.0)
                    continue
                G = np.linalg.pinv(Pq + 1e-9 * tr / c * np.eye(c))
                ss = float((rq * (G @ rq)).sum())
                null = T / (n - 1.0) * (float(np.trace(G @ Pq))
                                        - float(mq @ G @ mq) / n)
                z.append(ss / null if null > 0 else 0.0)
            z = np.asarray(z)
            order = [int(q) for q in np.argsort(-z, kind="stable")
                     if z[q] > 1.0]
            cap = max(MIN_PAIRS, column_budget(n) // max(
                int(np.median(D.cells)), 1))
            self.pair_rank_ = order[:cap]
            for q in self.pair_rank_:
                c = D.cells[q]
                Pq = st.P[psq[q]:psq[q + 1]].reshape(c, c)
                rq = R[D.poff[q]:D.poff[q + 1]]
                iq, bq, _rss, dfq = reml(Pq, rq, T, n, np.eye(c),
                                          self.lambdas)
                self.pair_beta_[q] = bq
                self.pair_lambda_[q] = float(self.lambdas[iq])
                df_p += dfq
        self.df_ = df_m + df_p
        return self

    # -- prediction
    def scores(self, X):
        """The fitted function: `(n,)`, or `(n, K)` for `K` targets."""
        X = np.asarray(X, dtype=np.float64)
        out = np.asarray(self.design.mains(X) @ self.beta_m_)
        if self.pair_beta_:
            which = sorted(self.pair_beta_)
            U, _ = self.design.pair_cells(X, which)
            beta_p = np.zeros((self.design.pwidth, out.shape[1]))
            for q in which:
                beta_p[self.design.poff[q]:self.design.poff[q + 1]] = \
                    self.pair_beta_[q]
            out = out + np.asarray(U @ beta_p)
        if self.clamp:
            out = np.clip(out, *self.schema.target_range)
        return out[:, 0] if out.shape[1] == 1 else out

    predict = scores

    # -- saving
    def save(self, path, scoring_only: bool = False):
        """Write the model to an `.npz` file. With `scoring_only` the file
        holds the coefficients and not the statistic, so what is loaded
        predicts and cannot merge or unlearn."""
        st = self.statistic_
        arrs = {"beta_m": self.beta_m_}
        for q, bq in self.pair_beta_.items():
            arrs[f"pair_{q}"] = bq
        if not scoring_only:
            arrs.update(A=st.A, b=st.b, yy=st.yy, P=st.P, C=st.C, B=st.B,
                        n=np.array([st.n]))
        meta = json.dumps({"schema": self.schema.to_json(),
                           "pairs": self.use_pairs, "clamp": self.clamp,
                           "lambdas": self.lambdas,
                           "scoring_only": scoring_only})
        with open(path, "wb") as fh:
            np.savez_compressed(fh, meta=np.array(meta), **arrs)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        meta = json.loads(str(z["meta"]))
        m = cls(Schema.from_json(meta["schema"]), pairs=meta["pairs"],
                clamp=meta["clamp"], lambdas=meta["lambdas"])
        if meta["scoring_only"]:
            m.beta_m_ = z["beta_m"]
            m.pair_beta_ = {int(k[5:]): v for k, v in z.items()
                            if k.startswith("pair_")}
            return m
        m.statistic_ = Statistic(m._key(), z["A"], z["b"], z["yy"],
                                 int(z["n"][0]), z["P"], z["C"], z["B"])
        return m._solve()
