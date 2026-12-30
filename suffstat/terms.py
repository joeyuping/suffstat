"""A fitted `Additive` as the sum of its own terms: the intercept, one curve
per variable and one surface per pair of variables.

* **Variables, not columns.** One-hot columns named `variable=level` are read
  as one variable, so a categorical variable has one curve.
* **Purification** (Lengerich et al., 2020). How a surface and its two
  curves share what depends on one variable alone is the penalty's choice.
  Each surface's values over the rows are projected by least squares onto
  every function of either variable alone that the design can represent, and
  the projection moves into the two curves. This changes no prediction.

Every curve, surface and contrast stays `w' beta` for weights `w` built
here, so its standard error follows exactly from the model's posterior.

    T = Terms(model, X, names)
    v, se = T.read(rows, ["age"])                 # a curve at some rows
    v, se = T.read(rows, [("age", "sex")])        # a surface
    T.values(X)                                   # every term on every row
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve

from .basis import WEIGHT_SCALE

__all__ = ["Terms", "group_of"]

#: rows per block when a pass is made
CHUNK = 2000


def group_of(name: str) -> str:
    """The variable a column belongs to: `season=winter` -> `season`."""
    return str(name).split("=")[0]


def _dense(idx, wts, size):
    n = idx.shape[0]
    M = np.zeros((n, size))
    rows = np.arange(n)
    for c in range(idx.shape[1]):
        np.add.at(M, (rows, idx[:, c]), wts[:, c] / WEIGHT_SCALE)
    return M


class Terms:
    """The purified curves and surfaces of a fitted `Additive`.

    `X` is the matrix the model was fitted on, or a sample standing for it:
    the purification is least squares over these rows. `names` are the
    column names; a column named `var=level` joins variable `var`.

    `beta`, `posterior` and `keep` are for reading a refit on some of the
    columns (`report.refit`).
    """

    def __init__(self, model, X, names=None, *, beta=None, posterior=None,
                 keep=None):
        model._fitted()
        self.m = model
        D = self.D = model.design_
        self.d = int(D.width)
        p = np.asarray(X).shape[1]
        self.names = (list(names) if names is not None
                      else [f"x{j}" for j in range(p)])
        if len(self.names) != p:
            raise ValueError(f"{len(self.names)} names for {p} columns")
        self.groups = sorted({group_of(n) for n in self.names})
        self.members = {g: [j for j, n in enumerate(self.names)
                            if group_of(n) == g] for g in self.groups}
        self.axis = {}
        for (a, c) in D.pairs:
            ma, mc = D.pair_cells[(a, c)]
            self.axis[a], self.axis[c] = ma, mc
        self.sel_main = {g: np.zeros(self.d, bool) for g in self.groups}
        for j in range(p):
            if j in D.offsets:
                at, w = D.offsets[j], int(D.bases[j].size)
                self.sel_main[group_of(self.names[j])][at:at + w] = True
        self.sel_pair = {}
        for (a, c) in D.pairs:
            ga, gc = group_of(self.names[a]), group_of(self.names[c])
            ma, mc = D.pair_cells[(a, c)]
            off = D.pair_offsets[(a, c)]
            if ga == gc:
                self.sel_main[ga][off:off + ma * mc] = True
                continue
            k = tuple(sorted((ga, gc)))
            self.sel_pair.setdefault(k, np.zeros(self.d, bool))
            self.sel_pair[k][off:off + ma * mc] = True
        cover = (sum(s.astype(int) for s in self.sel_main.values())
                 + sum(s.astype(int) for s in self.sel_pair.values()))
        cover[0] += 1
        #: every column in exactly one term: the intercept, a curve or a
        #: surface. The reconstruction is exact only if this holds.
        self.every_column_once = bool(np.all(cover == 1))
        self.set_beta(beta, posterior, keep)
        self._project(np.asarray(X, dtype=np.float64))

    # ------------------------------------------------------------- beta
    def set_beta(self, beta=None, posterior=None, keep=None):
        """Read another coefficient vector on the same design."""
        if beta is None:
            beta, keep = self.m.beta_, None
        self.beta = np.asarray(beta, dtype=np.float64)
        if posterior is None and keep is None:
            if getattr(self, "_own", None) is None:
                from .posterior import Posterior
                self._own = Posterior(self.m)
            posterior = self._own
        self.post = posterior
        self.keep = None if keep is None else np.asarray(keep)
        return self

    # ------------------------------------------------------- functions
    def F(self, g, Xe):
        """Every function of variable `g` alone the design represents."""
        D, parts = self.D, []
        for j in self.members[g]:
            if j in D.offsets:
                idx, w = D.bases[j].transform(Xe[:, j])
                parts.append(_dense(idx, w, int(D.bases[j].size)))
            if j in self.axis:
                idx, w = D.axes[j].transform(Xe[:, j])
                parts.append(_dense(idx, w, self.axis[j]))
        if not parts:
            return np.zeros((len(Xe), 0))
        return np.hstack(parts)

    def FK(self, k, Xe):
        return np.hstack([np.ones((len(Xe), 1)), self.F(k[0], Xe),
                          self.F(k[1], Xe)])

    def _project(self, X):
        """One pass: the least-squares maps from each surface's columns to
        the functions of either variable alone."""
        m, D = self.m, self.D
        S = {k: 0.0 for k in self.sel_pair}
        R = {k: 0.0 for k in self.sel_pair}
        dsum = np.zeros(self.d)
        fsum = {g: 0.0 for g in self.groups}
        for i in range(0, len(X), CHUNK):
            Xe = m.encode(X[i:i + CHUNK])
            Dm = D.columns(Xe)
            dsum += Dm.sum(0)
            Fg = {g: self.F(g, Xe) for g in self.groups}
            for g in self.groups:
                fsum[g] = fsum[g] + Fg[g].sum(0)
            for k, sel in self.sel_pair.items():
                Fk = np.hstack([np.ones((len(Xe), 1)), Fg[k[0]], Fg[k[1]]])
                S[k] = S[k] + Fk.T @ Fk
                R[k] = R[k] + Fk.T @ Dm[:, sel]
        n = len(X)
        self.n = n
        self.dmean = dsum / n
        self.fmean = {g: v / n for g, v in fsum.items()}
        self.C, self.rows = {}, {}
        z = np.zeros((1, len(self.names)))
        for k in self.sel_pair:
            self.C[k] = np.linalg.pinv(S[k], rcond=1e-11, hermitian=True) @ R[k]
            na = self.F(k[0], z).shape[1]
            nb = self.F(k[1], z).shape[1]
            self.rows[k] = {k[0]: slice(1, 1 + na),
                            k[1]: slice(1 + na, 1 + na + nb)}
        self.wbar = {g: self._curve_raw_mean(g) for g in self.groups}

    # ------------------------------------------------- weights over beta
    def _curve_raw_mean(self, g):
        w = np.where(self.sel_main[g], self.dmean, 0.0)
        for k, sel in self.sel_pair.items():
            if g in k:
                w[sel] += self.fmean[g] @ self.C[k][self.rows[k][g]]
        return w

    def W_curve(self, g, Xe, Dx):
        """`(rows, d)`: curve `g` at each row is `W @ beta`."""
        W = np.zeros((len(Xe), self.d))
        sel = self.sel_main[g]
        W[:, sel] = Dx[:, sel]
        Fg = self.F(g, Xe)
        for k, s in self.sel_pair.items():
            if g in k:
                W[:, s] += Fg @ self.C[k][self.rows[k][g]]
        return W - self.wbar[g]

    def W_surface(self, k, Xe, Dx):
        """`(rows, d)`: surface `k` (a sorted pair of variables) at each row."""
        sel = self.sel_pair[k]
        W = np.zeros((len(Xe), self.d))
        W[:, sel] = Dx[:, sel] - self.FK(k, Xe) @ self.C[k]
        return W

    def W_intercept(self):
        w = np.zeros(self.d)
        w[0] = 1.0
        for k, sel in self.sel_pair.items():
            w[sel] += self.C[k][0]
        for g in self.groups:
            w += self.wbar[g]
        return w

    def weights(self, X, terms):
        """`(rows, d)` for the sum of `terms` (variable names or sorted
        variable pairs) at the rows of `X`."""
        Xe = self.m.encode(np.asarray(X, dtype=np.float64))
        Dx = self.D.columns(Xe)
        W = np.zeros((len(Xe), self.d))
        for t in terms:
            W += (self.W_curve(t, Xe, Dx) if isinstance(t, str)
                  else self.W_surface(tuple(sorted(t)), Xe, Dx))
        return W

    def value_se(self, W):
        """`W @ beta` and its standard errors."""
        W = np.atleast_2d(W)
        v = W @ self.beta
        Wk = W if self.keep is None else W[:, self.keep]
        sol = cho_solve(self.post.cf, Wk.T)
        se = np.sqrt(np.maximum(self.post.s2 * np.sum(Wk.T * sol, 0), 0.0))
        return v, se

    def read(self, X, terms):
        """`(values, standard errors)` of the sum of `terms` at the rows of
        `X`. A term is a variable's name or a pair of names."""
        return self.value_se(self.weights(X, terms))

    # ------------------------------------------------------- on the rows
    def values(self, X, extra=None):
        """Every term on the rows of `X`, in one pass: `dict(intercept,
        curves, surfaces, total, orth)`. `extra(i, Xe, Dm, total)` is called
        on each block, for a caller that needs more from the same pass."""
        X = np.asarray(X, dtype=np.float64)
        m, D, beta = self.m, self.D, self.beta
        a = {k: self.C[k] @ beta[sel] for k, sel in self.sel_pair.items()}
        cb = {g: float(self.wbar[g] @ beta) for g in self.groups}
        b0 = float(self.W_intercept() @ beta)
        n = len(X)
        curves = {g: np.zeros(n) for g in self.groups}
        coups = {k: np.zeros(n) for k in self.sel_pair}
        dbeta = np.zeros(n)
        num = {k: 0.0 for k in self.sel_pair}
        nf = {k: 0.0 for k in self.sel_pair}
        for i in range(0, n, CHUNK):
            sl = slice(i, i + CHUNK)
            Xe = m.encode(X[sl])
            Dm = D.columns(Xe)
            dbeta[sl] = Dm @ beta
            Fg = {g: self.F(g, Xe) for g in self.groups}
            for g in self.groups:
                s = self.sel_main[g]
                curves[g][sl] = Dm[:, s] @ beta[s]
            for k, sel in self.sel_pair.items():
                for g in k:
                    curves[g][sl] += Fg[g] @ a[k][self.rows[k][g]]
                Fk = np.hstack([np.ones((len(Xe), 1)), Fg[k[0]], Fg[k[1]]])
                c = Dm[:, sel] @ beta[sel] - Fk @ a[k]
                coups[k][sl] = c
                num[k] = num[k] + Fk.T @ c
                nf[k] = nf[k] + np.sum(Fk ** 2, 0)
            if extra is not None:
                extra(i, Xe, Dm, dbeta[sl])
        for g in self.groups:
            curves[g] -= cb[g]
        #: how orthogonal each surface is to the functions it was projected
        #: off, as the largest cosine. A surface that is all rounding noise
        #: counts as zero.
        orth = 0.0
        tot = float(np.linalg.norm(dbeta))
        for k in self.sel_pair:
            cn = float(np.linalg.norm(coups[k]))
            if cn > 1e-9 * tot:
                ok = nf[k] > 0
                orth = max(orth, float(np.max(np.abs(num[k][ok])
                                              / (np.sqrt(nf[k][ok]) * cn))))
        return dict(intercept=b0, curves=curves, surfaces=coups,
                    total=dbeta, orth=orth)
