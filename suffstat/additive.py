"""`Additive`: a model fitted on one site, whose design is read from its rows.

    from suffstat import Additive, declared_range
    m = Additive(feature_range=declared_range(X),
                 target_range=declared_range(y), clamp=True).fit(X, y)
    m.predict(X_new)

One curve per feature plus surfaces for the selected pairs of features,
fitted from the sums `(A, b, yy, n)`. A fit reads its rows seven times (five
without pairs): it plans the missing levels, sorts each column once, puts
the features on their grid, sums the table the knots are chosen from, sums
the main-effect statistic, scores every pair on the main effects' residual,
and sums the pair blocks. `fit` counts the passes and fails if the number is
not that.

**Target.** `(n,)` for regression or a 0/1 target; `(n, K)` one-hot for
`K >= 3` classes, whose scores `predict` turns into a class posterior
(`couple`). For a binary target on the log-odds scale see `LogOdds`.

**Merging.** The knots, bins and pairs come from the rows, so two models
fitted apart have different designs and do not add. One site fits, and the
others `absorb` their rows into its design; `unlearn` removes rows from it.
Both are exact for that design. For sites that fit independently and still
merge exactly, use `Declared`.
"""

from __future__ import annotations

import json

import numpy as np

from . import couple as _couple
from . import kinds as _kinds
from . import knots as _knots
from . import pairs as _pairs
from . import solve as _solve
from .basis import WEIGHT_SCALE, IndicatorBasis, LinearBasis
from .design import Design, main_basis, pair_axis
from .lattice import Lattice
from .rows import Rows
from .statistic import Statistic, accumulate

__all__ = ["Additive"]


class Additive:
    """An additive model with pair surfaces, fitted from sums.

    Parameters
    ----------
    feature_range, target_range : (lo, hi)
        The declared ranges, which fix the grids the sums are exact on. One
        range covers every feature, so standardise the features first.
    pairs : "budget", int
        `"budget"` ranks every pair and keeps the best while their columns
        fit `pairs.column_budget(n)` (never fewer than `pairs.MIN_PAIRS`).
        An integer keeps that many; `0` fits the curves only.
    kappa : float
        How much harder a pair's surface is shrunk than a curve.
    max_knots : int
        Interior knots a curve may take.
    clamp : bool
        Bound predictions to `target_range`. Use it for regression, not for
        a 0/1 target: clipping its scores would tie them.
    lambdas : sequence of float
        The grid the smoothing strength is chosen from, by REML.

    Attributes set by `fit`
    -----------------------
    statistic_, design_, beta_, lambda_, edf_ : the sums, the columns, the
        coefficients, the chosen strength and the effective parameters
    kinds_, knots_, missing_ : what was read about each column
    pairs_ : the selected pairs, best first
    passes_ : traversals of the rows
    """

    def __init__(self, *, feature_range, target_range, pairs="budget",
                 kappa: float = 10.0, max_knots: int = _knots.MAX_KNOTS,
                 clamp: bool = False, lambdas=_solve.LAMBDAS):
        if isinstance(pairs, str):
            if pairs != "budget":
                raise ValueError('pairs must be "budget" or a count')
        elif int(pairs) < 0:
            raise ValueError('pairs must be "budget" or a count')
        if not float(kappa) > 0:
            raise ValueError("kappa must be positive")
        self.lattice = Lattice(feature_range, target_range)
        self.pairs = pairs if isinstance(pairs, str) else int(pairs)
        self.kappa = float(kappa)
        self.max_knots = int(max_knots)
        self.clamp = bool(clamp)
        self.lambdas = tuple(float(v) for v in lambdas)

    # ------------------------------------------------------------- fitting
    def fit(self, X, y):
        rows = Rows(X)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if len(y) != len(rows):
            raise ValueError(f"{len(rows)} rows against {len(y)} targets")
        lat = self.lattice
        lat.check_rows(len(rows), WEIGHT_SCALE)
        yq = lat.y(y)
        _X, self.missing_ = rows.map(
            lambda A: _kinds.level_missing(lat.check_x(A), lat.x_scale),
            "plan and encode the missing levels")
        self.kinds_, edges = _kinds.kinds_and_edges(
            rows.take("type the columns and cut their bins"), lat.x_scale,
            (_kinds.GRID, _pairs.RANK_BINS, _pairs.BLOCK_BINS))
        Xq = rows.map(lat.x, "put the features on their grid")
        self.knots_ = _knots.knots_for(
            rows.take("sum the knot tables"), yq, self.kinds_,
            edges[_kinds.GRID], max_knots=self.max_knots)
        bases = {j: main_basis(k, Xq[:, j], self.knots_.get(j),
                               self._sentinel(j))
                 for j, k in enumerate(self.kinds_)}
        self.design_ = Design({j: b for j, b in bases.items()
                               if b is not None})
        self.statistic_ = accumulate(
            self.design_, rows.take("sum the main-effect statistic"), yq,
            self._key())
        self._solve()
        want = 5
        if self.pairs:
            chosen, axes = self._choose_pairs(
                rows.take("score the pairs on the residual"), yq, edges)
            want = 6
            if chosen:
                self.design_ = self.design_.with_pairs(chosen, axes)
                self.statistic_ = accumulate(
                    self.design_, rows.take("sum the pair blocks"), yq,
                    self._key(), prior=self.statistic_)
                self._solve()
                want = 7
        self.passes_ = rows.passes
        if self.passes_ != want:
            raise AssertionError(f"expected {want} passes over the rows, took "
                                 f"{self.passes_}: {rows.log}")
        return self

    def _sentinel(self, j):
        return self.missing_[j][0] if j in self.missing_ else None

    def _choose_pairs(self, Xq, yq, edges):
        axes = {j: pair_axis(self.kinds_[j], b, edges[_pairs.BLOCK_BINS][j],
                             self._sentinel(j))
                for j, b in self.design_.bases.items()}
        axes = {j: a for j, a in axes.items() if a is not None and a.size >= 2}
        cd, cells = _pairs.codes(Xq, {j: edges[_pairs.RANK_BINS][j]
                                      for j in axes})
        resid = yq - self.design_.columns(Xq) @ self.beta_
        ranked = _pairs.rank(cd, cells, resid, self.lattice.y_scale)
        if self.pairs != "budget":
            return ranked[:self.pairs], axes
        room, used, keep = _pairs.column_budget(len(yq)), 0, 0
        for j, k in ranked:
            used += axes[j].size * axes[k].size
            if keep >= _pairs.MIN_PAIRS and used > room:
                break
            keep += 1
        return ranked[:keep], axes

    @property
    def pairs_(self):
        return list(self.design_.pairs)

    def penalty_(self):
        """The penalty's diagonal, one entry a column."""
        return self.design_.penalty(self.kappa)

    def _solve(self):
        A, b, yy, n = self.statistic_.parts()
        i, self.beta_, _rss, self.edf_ = _solve.reml(
            A, b, yy, n, self.penalty_(), self.lambdas)
        self.lambda_index_, self.lambda_ = int(i), self.lambdas[i]
        self._couple()
        return self

    def _couple(self):
        A, b, yy, n = self.statistic_.parts()
        self.coupling_ = _couple.coupling(A, b, yy, n, self.beta_)

    # ---------------------------------------------------------- predicting
    def encode(self, X):
        """New rows on the model's grid, with its missing levels."""
        self._fitted()
        return _kinds.encode_missing(self.lattice.x(X), self.missing_)

    def scores(self, X):
        """The fitted function: `(n,)`, or `(n, K)` for `K` targets."""
        out = self.design_columns(X) @ self.beta_
        return np.clip(out, *self.lattice.target_range) if self.clamp else out

    def design_columns(self, X):
        return self.design_.columns(self.encode(X))

    def predict(self, X):
        """`scores`, or the class posterior for a one-hot target."""
        out = self.scores(X)
        return (out if self.coupling_ is None
                else _couple.probabilities(self.coupling_, out))

    def _fitted(self):
        if not hasattr(self, "beta_"):
            raise AttributeError("not fitted yet: call fit(X, y) first")

    # ------------------------------------------------- adding and removing
    def _key(self):
        return (self.lattice.blob(), self.design_.blob(),
                tuple(sorted(self.missing_.items())))

    def statistic_of(self, X, y) -> Statistic:
        """The statistic of other rows on **this** model's design. This is
        what another site sends to be added."""
        self._fitted()
        return accumulate(self.design_, self.encode(X), self.lattice.y(y),
                          self._key())

    def with_statistic(self, statistic):
        """This model's design, solved from another statistic on it."""
        if statistic.key != self._key():
            raise ValueError("the statistic was built on another design")
        out = self._like()
        out.statistic_ = statistic
        return out._solve()

    def merge(self, other):
        """The model of both statistics; the designs must be the same."""
        return self.with_statistic(self.statistic_ + other.statistic_)

    def absorb(self, X, y):
        """The model with these rows added."""
        return self.with_statistic(self.statistic_ + self.statistic_of(X, y))

    def unlearn(self, X, y):
        """The model with these rows removed, as if never counted. The
        design, which was read with them, stays."""
        return self.with_statistic(self.statistic_ - self.statistic_of(X, y))

    def _like(self):
        out = Additive(feature_range=self.lattice.feature_range,
                       target_range=self.lattice.target_range,
                       pairs=self.pairs, kappa=self.kappa,
                       max_knots=self.max_knots, clamp=self.clamp,
                       lambdas=self.lambdas)
        out.missing_, out.kinds_ = dict(self.missing_), list(self.kinds_)
        out.knots_, out.design_ = dict(self.knots_), self.design_
        out.passes_ = 0
        return out

    # -------------------------------------------------------------- saving
    def save(self, path):
        """Write the model with its statistic to an `.npz` file, so what is
        loaded can still merge and unlearn."""
        self._fitted()
        pack = {j: b.blob() for j, b in self.design_.bases.items()}
        axes = {j: a.blob() for j, a in self.design_.axes.items()}
        meta = dict(format=1, model="Additive",
                    feature_range=self.lattice.feature_range,
                    target_range=self.lattice.target_range, pairs=self.pairs,
                    kappa=self.kappa, max_knots=self.max_knots,
                    clamp=self.clamp, lambdas=self.lambdas, kinds=self.kinds_,
                    missing={str(j): v for j, v in self.missing_.items()},
                    knots={str(j): v for j, v in self.knots_.items()},
                    bases={str(j): v for j, v in pack.items()},
                    axes={str(j): v for j, v in axes.items()},
                    chosen=self.pairs_, lambda_index=self.lambda_index_,
                    edf=self.edf_)
        st = self.statistic_
        with open(path, "wb") as fh:
            np.savez_compressed(fh, meta=np.array(json.dumps(meta)), A=st.A,
                                b=st.b, yy=st.yy, n=np.array(st.n),
                                beta=self.beta_)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        m = json.loads(str(z["meta"]))
        if m.get("model") != "Additive":
            raise ValueError("not a saved Additive model")
        out = cls(**{k: m[k] for k in ("feature_range", "target_range",
                                       "pairs", "kappa", "max_knots", "clamp",
                                       "lambdas")})

        def basis(rec):
            return (IndicatorBasis if rec[0] == "indicator"
                    else LinearBasis)(rec[1])

        out.kinds_ = list(m["kinds"])
        out.missing_ = {int(j): tuple(v) for j, v in m["missing"].items()}
        out.knots_ = {int(j): list(v) for j, v in m["knots"].items()}
        out.design_ = Design({int(j): basis(v) for j, v in m["bases"].items()},
                             [tuple(q) for q in m["chosen"]],
                             {int(j): basis(v) for j, v in m["axes"].items()})
        out.statistic_ = Statistic(z["A"], z["b"], z["yy"], int(z["n"]),
                                   out._key())
        out.beta_, out.edf_ = z["beta"], float(m["edf"])
        out.lambda_index_ = int(m["lambda_index"])
        out.lambda_ = out.lambdas[out.lambda_index_]
        out.passes_ = 0
        out._couple()
        return out

    def __repr__(self) -> str:
        if not hasattr(self, "beta_"):
            return f"Additive(unfitted, {self.lattice!r})"
        return (f"Additive({len(self.design_.used)} curves, "
                f"{len(self.pairs_)} pairs, n={self.statistic_.n}, "
                f"lambda={self.lambda_:.3g})")
