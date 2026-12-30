"""The paper's models as TabArena runs them: one fit at the defaults.

`LeastSquaresModel` is the declared design with its pairs fitted together,
for any task; `MainEffectsModel` is the same without pairs; `LogOddsModel` is
the federation's model on one site, for binary tasks. The first half needs
only `suffstat`; the wrappers at the end need `autogluon` and `tabarena`.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from suffstat import Declared, LogOdds, Schema, Var
from suffstat.kinds import kind_of
from suffstat.solve import FLOOR

KNOTS, PAIR_KNOTS = 16, 4
#: an ordinal pair axis keeps every level up to this many
PAIR_LEVELS = 24
#: the main design is at most this wide; continuous knots are thinned to fit
MAX_WIDTH = 4000
#: a category keeps its 63 most frequent levels and pools the rest
MAX_LEVELS = 64
CLIP = 1e-3


# -------------------------------------------------------------- the schema
def variable(col, nominal, knots):
    """A column's kind, read from the training rows."""
    gone = np.isnan(col)
    missing, u = bool(gone.any()), np.unique(col[~gone])
    if not len(u):
        return Var.nominal((0.0,), missing=True)
    kind = kind_of(u)
    if nominal or kind in ("constant", "binary", "nominal"):
        return Var.nominal(u, missing=missing)
    if kind == "ordinal":
        return Var.ordinal(u, missing=missing, pair_knots=max(
            PAIR_KNOTS, min(len(u), PAIR_LEVELS)))
    return Var.continuous(u[0], u[-1], knots=knots, pair_knots=PAIR_KNOTS,
                          missing=missing)


def schema(X, target_range, nominal=(), pairs="all"):
    def build(knots):
        return [variable(X[:, j], j in nominal, knots)
                for j in range(X.shape[1])]

    def width(v):
        return v.main_basis().size + int(v.missing)
    out = build(KNOTS)
    if 1 + sum(map(width, out)) > MAX_WIDTH:
        cont = [v for v in out if v.kind == "continuous"]
        rest = 1 + sum(width(v) for v in out if v.kind != "continuous")
        if cont:
            room = MAX_WIDTH - rest - sum(v.missing for v in cont)
            out = build(max(2, min(KNOTS, room // len(cont))))
    return Schema(tuple(out), target_range, pairs=pairs)


# -------------------------------------------------------------- the models
class LeastSquares:
    """The declared design. Its selected pairs are refitted together on the
    main effects' residual, each at its own smoothing."""

    def __init__(self, regression, nominal=(), pairs=True):
        self.regression, self.nominal, self.pairs = regression, nominal, pairs

    def fit(self, X, Y):
        span = ((float(Y.min()), float(Y.max())) if self.regression
                else (0.0, 1.0))
        m = self.model = Declared(
            schema(X, span, self.nominal, "all" if self.pairs else "none"),
            pairs=self.pairs, clamp=self.regression).fit(X, Y)
        D, self.chosen, self.beta = m.design, sorted(m.pair_beta_), None
        if self.chosen:
            self.cols = np.concatenate([np.arange(D.poff[q], D.poff[q + 1])
                                        for q in self.chosen])
            U = D.pair_cells(X, self.chosen)[0][:, self.cols]
            r = (U.T @ m._y(Y)
                 - (U.T @ D.mains(X)).toarray() @ m.beta_m_)
            lam = np.concatenate([np.full(D.cells[q], m.pair_lambda_[q])
                                  for q in self.chosen])
            self.beta = np.linalg.solve(
                (U.T @ U).toarray() + np.diag(lam * (1.0 + FLOOR) + FLOOR), r)
        self.log = {
            "pairs": len(self.chosen),
            "statistic": sum(np.size(getattr(m.statistic_, p))
                             for p in m.statistic_.PARTS),
            "scoring": np.size(m.beta_m_) + (
                0 if self.beta is None else np.size(self.beta))}
        #: only what prediction needs is kept
        m.statistic_ = None
        return self

    def scores(self, X):
        m = self.model
        out = np.asarray(m.design.mains(X) @ m.beta_m_)
        if self.chosen:
            U = m.design.pair_cells(X, self.chosen)[0][:, self.cols]
            out = out + np.asarray(U @ self.beta)
        if self.regression:
            out = np.clip(out, *m.schema.target_range)
        return out[:, 0] if out.shape[1] == 1 else out


class OneSite:
    """The federation's log-odds model, its four rounds on one site."""

    def __init__(self, nominal=()):
        self.nominal = nominal

    def fit(self, X, y):
        m = self.model = LogOdds(schema(X, (0.0, 1.0), self.nominal, "none"),
                                 smoothing="shared").fit(X, y)
        self.log = {"pairs": len(m.pairs_),
                    "off": not np.isfinite(m.lambda_pairs_)}
        return self

    def scores(self, X):
        return self.model.eta(X)


# ------------------------------------------------------ TabArena's wrappers
try:
    import pandas as pd
    from autogluon.core.models import AbstractModel
    from autogluon.core.utils.utils import normalize_binary_probas
except ImportError:
    AbstractModel = object


class LeastSquaresModel(AbstractModel):
    ag_key, ag_name = "SuffStatLS", "SuffStatLeastSquares"
    _pairs = True

    def _preprocess(self, X, is_train=False, **kwargs):
        X = super()._preprocess(X, **kwargs)
        if is_train:
            self._levels = {}
            for c in X.columns:
                if isinstance(X[c].dtype, pd.CategoricalDtype):
                    n = X[c].value_counts(dropna=True)
                    lv = list(n[n > 0].index)
                    pooled = len(lv) > MAX_LEVELS
                    keep = lv[:MAX_LEVELS - 1] if pooled else lv
                    self._levels[c] = ({v: float(i) for i, v in enumerate(
                        sorted(keep, key=str))}, pooled)
            self._nominal = [j for j, c in enumerate(X.columns)
                             if c in self._levels]
        cols = []
        for c in X.columns:
            if c not in self._levels:
                cols.append(pd.to_numeric(X[c], errors="coerce")
                            .to_numpy(np.float64))
                continue
            code, pooled = self._levels[c]
            #: a level not seen in training: the pooled one, or missing
            other = float(len(code)) if pooled else np.nan
            cols.append(np.array([np.nan if pd.isna(v) else code.get(v, other)
                                  for v in X[c].astype(object)], np.float64))
        return np.column_stack(cols) if cols else np.zeros((len(X), 0))

    def _estimator(self):
        return LeastSquares(self.problem_type == "regression", self._nominal,
                            self._pairs)

    def _fit(self, X, y, X_val=None, y_val=None, **kwargs):
        #: nothing is tuned on the validation rows, so they are fitted too
        if X_val is not None:
            X = pd.concat([X, X_val], ignore_index=True)
            y = pd.concat([y, y_val], ignore_index=True)
        X, y = self.preprocess(X, is_train=True), np.asarray(y)
        if self.problem_type == "multiclass":
            y = np.eye(self.num_classes)[y.astype(int)]
        t0 = time.perf_counter()
        self.model = self._estimator().fit(X, y.astype(float))
        path = os.environ.get("SUFFSTAT_FIT_LOG")
        if path:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "model": self.ag_key, "path": str(self.path),
                    "raw": len(X) * (X.shape[1] + 1),
                    "seconds": time.perf_counter() - t0,
                    **{k: int(v) for k, v in self.model.log.items()}}) + "\n")

    def _predict_proba(self, X, **kwargs):
        s = np.asarray(self.model.scores(self.preprocess(X)), float)
        if self.problem_type == "binary":
            return normalize_binary_probas(s, CLIP)
        if self.problem_type == "multiclass":
            s = np.clip(s, CLIP, None)
            return s / s.sum(axis=1, keepdims=True)
        return s

    def _set_default_params(self):
        pass

    def _get_default_auxiliary_params(self):
        out = super()._get_default_auxiliary_params()
        out.update({"valid_raw_types": ["int", "float", "category"]})
        return out

    @classmethod
    def supported_problem_types(cls):
        return ["binary", "multiclass", "regression"]

    @classmethod
    def config_generator(cls):
        from tabarena.utils.config_utils import ConfigGenerator
        return ConfigGenerator(model_cls=cls, manual_configs=[{}],
                               search_space={})


class MainEffectsModel(LeastSquaresModel):
    ag_key, ag_name = "SuffStatMain", "SuffStatMainEffects"
    _pairs = False


class LogOddsModel(LeastSquaresModel):
    ag_key, ag_name = "SuffStatLO", "SuffStatLogOdds"

    def _estimator(self):
        return OneSite(self._nominal)

    @classmethod
    def supported_problem_types(cls):
        return ["binary"]
