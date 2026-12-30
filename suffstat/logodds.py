"""`LogOdds`: a binary target on the log-odds scale, on one site or many.

The declared design's least-squares main effects are carried to the log-odds
scale by one Newton step. Pairs of variables are then ranked from tables of
gradient and curvature and fitted together by one more Newton step. The
model is built in four rounds: each is a message every site computes from
its own rows and what was broadcast before it, and a solve at a coordinator
that sees only the sum of the messages.

    m = LogOdds(schema).fit(X, y)                    # one site
    m = LogOdds(schema, rank=64).federate(sites)     # [(X1, y1), (X2, y2), ...]
    m.scores(X_new)                                  # P(y = 1)

    round 1  site: the declared main statistic `(A, b, yy, n)` (pairs
             "none") and each variable's counts on its declared grid.
             coordinator: the least-squares mains by REML -- exactly
             `Declared(schema, pairs=False)` -- and each pair axis's cuts.
    round 2  site: the Newton statistic at `eta0 = logit(clip(D beta_ls))`:
             `F = D'WD`, `h = D'(W eta0 + y - mu)` and the sums UBRE needs.
             coordinator: `beta_1 = (F + lam S)^-1 h` for every `lam`, the
             one with the least UBRE on the quadratic deviance about `eta0`.
    round 3  site: for every candidate pair, the `(G, H, N)` table of its
             cells at the offset `A = D beta_1`: sums of `y - mu`,
             `mu (1 - mu)` and counts. coordinator: ranks the pairs by the
             curvature-weighted FAST score, admits them in rank order while
             their cells fit `min(pairs.column_budget(n), w_max)`.
    round 4  site: the admitted cells' `H_s = U_s' W_s U_s`, whole or as its
             `rank` leading eigenpairs. coordinator: the summed `H` (its
             diagonal replaced by the exact one from round 3 when the
             messages are low rank), `g` from round 3, one ridge Newton step
             `b = (H + lam I)^-1 g`, `lam` by the Laplace evidence at
             `b = 0`; no positive evidence on the grid switches the pairs off.

**Smoothing.** `smoothing="term"` gives every variable its own strength,
maximising the Laplace approximation to the marginal likelihood on round 2's
sums (no new message). `smoothing="shared"` uses one strength for all of
them, chosen by UBRE; it is the model the paper reports.

**What is exact.** Round 1 is on the declared lattice, so its sums add bit
for bit in any order and across any sharding. Rounds 2 and 3 evaluate a
logistic function; their messages are still sums, equal to the pooled ones
up to the order of floating-point addition. Round 4 is a sum with
`rank=None` and an approximation with a rank. Two Newton steps are not the
converged logistic fit.

**Removing a site.** Every message supports `-`. Subtracting a site's
round-1 message is exact. Subtracting its later ones leaves a model whose
linearisation points and pair selection still include the site; removing it
exactly takes the four rounds again.
"""

from __future__ import annotations

import dataclasses
import json
from itertools import combinations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize

from .declared import EPS, Declared, Schema
from .pairs import column_budget
from .rows import Rows
from .solve import LAMBDAS

__all__ = ["LogOdds", "Round1", "Round2", "Round3", "Round4", "fast_score",
           "joint_step", "sig", "logit"]

#: the declared grid a continuous axis's cuts snap to
FINE = 64
#: cuts at the 1/8 .. 7/8 quantiles, so at most eight bins an axis
OCTILES = 8
#: the least-squares prediction is clipped to [CLIP, 1 - CLIP] before logit
CLIP = 1e-3
#: the ridge grid of the joint pair step
GRID = np.geomspace(1e-2, 1e6, 33)
#: pair cells at most (the joint step factors a dense W x W matrix)
W_MAX = 4000
#: candidate pairs at most; above it a seeded subset of this many
CAND_MAX = 200_000
#: a FAST quadrant needs this many rows and this much curvature
MIN_LEAF = 4
MIN_HESS = 1e-4
#: the range of a per-curve lambda (`smoothing="term"`)
TERM_LAMBDA = (1e-4, 1e8)
#: the points at which one curve's whole range is scanned (`_profile`), and
#: how often the curves are gone through
PROFILE_POINTS, PROFILE_SWEEPS = 277, 20
#: Newton steps that finish what L-BFGS-B leaves (`_polish`)
POLISH_STEPS = 8


def sig(eta):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(eta, dtype=np.float64)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), CLIP, 1.0 - CLIP)
    return np.log(p / (1.0 - p))


def deviance(y, mu):
    mu = np.clip(mu, 1e-12, 1.0 - 1e-12)
    return -2.0 * float(np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))


def fast_score(table, mj, mk, min_leaf=MIN_LEAF, min_hess=MIN_HESS):
    """The curvature-weighted FAST score of one pair from its `(G, H, N)`
    table: the best split into four quadrants, one cut on each axis, scored
    `sum_q G_q^2 / H_q - G^2 / H`; quadrants with fewer than `min_leaf` rows
    or less than `min_hess` curvature are not cuts. 0 when no cut is."""
    quads = []
    for t in table:
        C = np.asarray(t, dtype=np.float64).reshape(mj, mk).cumsum(0).cumsum(1)
        ll = C[:-1, :-1]
        lr = C[:-1, -1:] - ll
        ul = C[-1:, :-1] - ll
        ur = C[-1, -1] - ll - lr - ul
        quads.append(((ll, lr, ul, ur), C[-1, -1]))
    (gq, gt), (hq, ht), (nq, _nt) = quads
    if gq[0].size == 0:
        return 0.0
    ok = np.ones_like(gq[0], dtype=bool)
    for q in range(4):
        ok &= (nq[q] >= min_leaf) & (hq[q] >= min_hess)
    if not ok.any():
        return 0.0
    gain = sum(gq[q] ** 2 / np.where(hq[q] > 0, hq[q], 1.0) for q in range(4))
    return float(gain[ok].max() - gt ** 2 / ht)


def joint_step(H, g, grid=GRID):
    """`(b, lam)`: one ridge Newton step from `b = 0`, `lam` maximising the
    Laplace approximation to the evidence at `b = 0` over `grid`. When no
    `lam` makes it positive, `b = 0` and `lam = inf`: the pairs are off."""
    e, V = eigh(H)
    e = np.clip(e, 0.0, None)
    z = V.T @ g
    ev = [float(0.5 * np.sum(z ** 2 / (e + lam))
                - 0.5 * np.sum(np.log1p(e / lam))) for lam in grid]
    i = int(np.argmax(ev))
    if ev[i] <= 0:
        return np.zeros(len(g)), float("inf")
    lam = float(grid[i])
    return V @ (z / (e + lam)), lam


# ------------------------------------------------------- per-curve lambdas
def _term_blocks(design, schema, lam_shared):
    """`(blocks, P0, ridge)`: each variable's `(offset, size, S_j, eig)`,
    `S_j` its declared penalty without the `EPS` ridge; `P0` the ridge at
    the shared lambda's scale."""
    w = int(design.width)
    P0 = np.zeros((w, w))
    blocks = []
    for j, v in enumerate(schema.vars):
        o, m = int(design.moff[j]), int(design.msize[j])
        Sj = v.penalty(m) - EPS * np.eye(m)
        blocks.append((o, m, Sj, np.clip(np.linalg.eigvalsh(Sj), 0.0, None)))
        P0[o:o + m, o:o + m] = lam_shared * EPS * np.eye(m)
    return blocks, P0, lam_shared * EPS


def _term_P(blocks, P0, lam):
    P = P0.copy()
    for (o, m, Sj, _e), l in zip(blocks, lam):
        P[o:o + m, o:o + m] += l * Sj
    return P


def term_laml(F, h, blocks, P0, ridge, rho):
    """`(value, gradient in rho, beta)`: minus twice the Laplace approximate
    marginal likelihood (up to a constant) of the penalised step `beta =
    (F + P)^-1 h` on a quadratic with curvature `F`, `P` the per-curve
    penalty at `lambda = exp(rho)`."""
    lam = np.exp(np.asarray(rho, dtype=np.float64))
    w = F.shape[0]
    M = F + _term_P(blocks, P0, lam) + 1e-12 * np.eye(w)
    cf = cho_factor(M, lower=True)
    b = cho_solve(cf, h)
    Mi = cho_solve(cf, np.eye(w))
    g = np.zeros(len(blocks))
    logdetP = 0.0
    for k, ((o, m, Sj, e), l) in enumerate(zip(blocks, lam)):
        bk = b[o:o + m]
        logdetP += float(np.sum(np.log(l * e + ridge)))
        g[k] = l * (float(bk @ Sj @ bk)
                    + float(np.sum(Mi[o:o + m, o:o + m] * Sj))
                    - float(np.sum(e / (l * e + ridge))))
    val = (-float(h @ b) + 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
           - logdetP)
    return val, g, b


def term_lambdas(F, h, blocks, P0, ridge, lam_start):
    """The per-curve lambdas maximising the marginal likelihood over
    `TERM_LAMBDA`: `(lam, beta, iterations)`.

    L-BFGS-B over `log lambda`, from `lam_start` for all, finds the region.
    A curve the data barely support can have two optima there, one inside
    and one at the upper bound, or a slope too gentle to follow, so where
    the search stops can depend on the rounding of the sums. Each curve is
    therefore moved to the best point of its whole range given the others
    (`_profile`), and all are settled together (`_polish`), until no curve
    moves."""
    lo, hi = np.log(TERM_LAMBDA[0]), np.log(TERM_LAMBDA[1])

    def fg(r):
        return term_laml(F, h, blocks, P0, ridge, r)[:2]

    res = minimize(fg, np.full(len(blocks), np.log(lam_start)), jac=True,
                   method="L-BFGS-B", bounds=[(lo, hi)] * len(blocks),
                   options=dict(maxiter=1000, gtol=1e-8, ftol=1e-13))
    rho = _polish(fg, np.clip(res.x, lo, hi), lo, hi)
    grid = np.linspace(lo, hi, PROFILE_POINTS)
    for _ in range(PROFILE_SWEEPS):
        moved = False
        for k in range(len(blocks)):
            at = _profile(F, h, blocks, P0, ridge, rho, k, lo)
            v = at(grid)
            i = int(np.argmin(v))
            if v[i] < at(rho[k:k + 1])[0] - 1e-9:
                rho[k], moved = grid[i], True
        if not moved:
            break
        rho = _polish(fg, rho, lo, hi)
    b = term_laml(F, h, blocks, P0, ridge, rho)[2]
    return np.exp(rho), b, int(res.nit)


def _profile(F, h, blocks, P0, ridge, rho, k, lo):
    """The value of `term_laml` as a function of curve `k`'s log lambda, the
    others held at `rho`, up to a constant. With the other coefficients
    eliminated the curve's block and its penalty are diagonalised together,
    so every further point costs one sum over the curve's levels."""
    o, m, Sj, e = blocks[k]
    lam = np.exp(rho)
    lam[k] = base = np.exp(lo)
    M = F + _term_P(blocks, P0, lam) + 1e-12 * np.eye(F.shape[0])
    cf = cho_factor(M, lower=True)
    own = np.eye(F.shape[0])[:, o:o + m]
    B = cho_solve(cf, own)[o:o + m]             # the inverse of the block
    d, U = np.linalg.eigh(0.5 * (B + B.T))
    R = U * np.sqrt(np.clip(d, 0.0, None))      # B = R R'
    d, U = np.linalg.eigh(R.T @ Sj @ R)
    d = np.clip(d, 0.0, None)
    b = cho_solve(cf, h)[o:o + m]
    z = U.T @ np.linalg.lstsq(R, b, rcond=None)[0]

    def at(r):
        x = np.exp(np.asarray(r))[:, None]
        t = 1.0 + (x - base) * d
        return (np.log(t) - z ** 2 / t - np.log(x * e + ridge)).sum(axis=1)
    return at


def _kkt(rho, g, lo, hi):
    """The largest gradient component not pinned by a bound."""
    r = np.abs(g)
    r[(rho >= hi - 1e-9) & (g < 0)] = 0.0
    r[(rho <= lo + 1e-9) & (g > 0)] = 0.0
    return float(r.max()) if len(r) else 0.0


def _polish(fg, rho, lo, hi, steps=POLISH_STEPS, tol=1e-9):
    """Newton steps on the coordinates off the bounds, the Hessian from
    central differences of the analytic gradient, so the optimum is found
    to rounding rather than to L-BFGS-B's stopping rule: two shardings of
    the same rows then give lambdas that differ by rounding, not by where
    the line search stopped. A step is kept when it shrinks the gradient
    (`_kkt`), halved otherwise: the value itself carries log-determinants
    of an ill-conditioned matrix and is good to about 1e-7, too coarse to
    judge a step this small by."""
    _v, g = fg(rho)
    for _ in range(steps):
        # a lambda whose gradient still points at a bound goes there if
        # that leaves the rest no worse: along such a flat descent the
        # optimum is the bound (one sharding's L-BFGS-B reaches it, another
        # stops short)
        for i in np.flatnonzero((rho > lo + 1e-6) & (rho < hi - 1e-6)):
            if abs(g[i]) < 1e-4 and g[i] != 0:
                new = rho.copy()
                new[i] = hi if g[i] < 0 else lo
                _nv, ng = fg(new)
                if (np.sign(ng[i]) == np.sign(g[i])
                        and _kkt(new, ng, lo, hi) <= _kkt(rho, g, lo, hi)):
                    rho, g = new, ng
        free = (rho > lo + 1e-6) & (rho < hi - 1e-6)
        k0 = _kkt(rho, g, lo, hi)
        if not free.any() or k0 < tol:
            break
        idx = np.flatnonzero(free)
        Hm = np.zeros((len(idx), len(idx)))
        for a, i in enumerate(idx):
            e = np.zeros_like(rho)
            e[i] = 1e-4
            Hm[a] = (fg(rho + e)[1][idx] - fg(rho - e)[1][idx]) / 2e-4
        Hm = 0.5 * (Hm + Hm.T)
        ev, U = np.linalg.eigh(Hm)
        #: a direction the value barely bends along gets no step: Newton
        #: would throw it far and hold every other coordinate back
        live = np.abs(ev) > 1e-6 * max(float(np.abs(ev).max()), 1e-300)
        step = U[:, live] @ ((U[:, live].T @ g[idx]) / np.abs(ev[live]))
        t, moved = 1.0, False
        for _h in range(20):
            new = rho.copy()
            new[idx] = np.clip(rho[idx] - t * step, lo, hi)
            _nv, ng = fg(new)
            if _kkt(new, ng, lo, hi) < k0:
                rho, g, moved = new, ng, True
                break
            t *= 0.5
        if not moved:
            break
    return rho


# ------------------------------------------------------------------ messages

class _Sum:
    """A site message: arrays that add across sites and subtract when one
    leaves. `numbers` is what a site would send."""

    FIELDS: tuple = ()

    def _agree(self, o):
        if type(self) is not type(o) or self.key != o.key:
            raise ValueError("these messages were built for different "
                             "rounds or broadcasts, so they do not add")

    def _combine(self, o, op):
        self._agree(o)
        return dataclasses.replace(self, **{f: op(getattr(self, f),
                                                  getattr(o, f))
                                            for f in self.FIELDS})

    def __add__(self, o):
        return self._combine(o, lambda a, b: a + b)

    def __radd__(self, o):
        return self if o == 0 else self.__add__(o)

    def __sub__(self, o):
        return self._combine(o, lambda a, b: a - b)


@dataclasses.dataclass(frozen=True, eq=False)
class Round1(_Sum):
    """The declared main statistic and each variable's grid counts."""
    key: object
    stat: object
    counts: tuple

    def _combine(self, o, op):
        self._agree(o)
        return Round1(self.key, op(self.stat, o.stat),
                      tuple(op(a, b) for a, b in zip(self.counts, o.counts)))

    @property
    def numbers(self):
        w = self.stat.A.shape[0]
        return w * (w + 1) // 2 + w + 2 + sum(len(c) for c in self.counts)


@dataclasses.dataclass(frozen=True, eq=False)
class Round2(_Sum):
    """The Newton statistic at the broadcast `eta0`, with UBRE's sums."""
    key: object
    F: np.ndarray
    h: np.ndarray
    g: np.ndarray
    Dw: np.ndarray
    r_eta: float
    eWe: float
    dev: float
    n: int
    FIELDS = ("F", "h", "g", "Dw", "r_eta", "eWe", "dev", "n")

    @property
    def numbers(self):
        w = self.F.shape[0]
        return w * (w + 1) // 2 + 3 * w + 4


@dataclasses.dataclass(frozen=True, eq=False)
class Round3(_Sum):
    """`(3, cells)`: every candidate pair's `G`, `H`, `N`, concatenated."""
    key: object
    T: np.ndarray
    FIELDS = ("T",)

    @property
    def numbers(self):
        return int(self.T.size)


@dataclasses.dataclass(frozen=True, eq=False)
class Round4(_Sum):
    """The admitted cells' curvature: `H_s` whole, or its `rank` leading
    eigenpairs expanded (`rank` is `None` for whole)."""
    key: object
    H: np.ndarray
    rank: object
    FIELDS = ("H",)

    @property
    def numbers(self):
        w = self.H.shape[0]
        return w * (w + 1) // 2 if self.rank is None else self.rank * (w + 1)


# ------------------------------------------------------------------ the model

class LogOdds:
    """An additive log-odds model with pairs. Targets in `{0, 1}`.

    Parameters
    ----------
    schema : Schema
        The declared design. Its own `pairs` setting is not used: every pair
        of variables whose axes have two or more bins is a candidate (a
        seeded subset of `cand_max` when there are more).
    pairs : bool
        `False` stops after round 2, at the main effects.
    rank : int or None
        Eigenpairs a site sends in round 4; `None` sends its whole matrix.
    smoothing : "term" or "shared"
        One smoothing strength a variable, or one for all of them.
    w_max : int
        The most pair cells admitted.

    Attributes set by the solves: `beta_ls_` and `beta_` (main effects on
    the probability and the log-odds scale), `pairs_` (admitted, best
    first), `b_` (their cells' coefficients, `None` when the pairs are off),
    `lambda_pairs_`, `cuts_`, `passes_`.
    """

    def __init__(self, schema: Schema, *, pairs: bool = True, rank=None,
                 w_max: int = W_MAX, cand_max: int = CAND_MAX,
                 seed: int = 0, lambdas=LAMBDAS, smoothing: str = "term"):
        if smoothing not in ("shared", "term"):
            raise ValueError("smoothing is 'shared' or 'term'")
        self.schema = schema
        self.smoothing = smoothing
        self.lam_term_ = None
        self.use_pairs = bool(pairs)
        self.rank = None if rank is None else int(rank)
        self.w_max = int(w_max)
        self.cand_max = int(cand_max)
        self.seed = int(seed)
        self.lambdas = tuple(float(v) for v in lambdas)
        #: round 1 is `Declared` on the main design alone, target on [0, 1]
        mains = dataclasses.replace(schema, pairs="none",
                                    target_range=(0.0, 1.0))
        self.mains_ = Declared(mains, pairs=False, lambdas=self.lambdas)
        self.design = self.mains_.design
        self.grids_ = [self._grid(v) for v in schema.vars]
        self.stage_ = 0

    # -- the declared grid each variable's counts are taken on
    @staticmethod
    def _grid(var):
        if var.kind == "continuous" and var.hi > var.lo:
            return var.lo + (var.hi - var.lo) * np.arange(1, FINE) / FINE
        lv = np.asarray(var.levels, dtype=np.float64)
        return np.unique(lv)[1:] if len(lv) else np.zeros(0)

    def _need(self, stage, what):
        if self.stage_ < stage:
            raise RuntimeError(f"{what} needs the broadcast of round "
                               f"{stage}; solve the rounds in order")

    @staticmethod
    def _target(y):
        y = np.asarray(y, dtype=np.float64).ravel()
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("LogOdds fits a binary target in {0, 1}")
        return y

    # -- round 1
    def round1(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        st = self.mains_.statistic_of(X, self._target(y))
        counts = []
        for j, bd in enumerate(self.grids_):
            x = X[:, j]
            x = x[~np.isnan(x)]
            counts.append(np.bincount(np.searchsorted(bd, x, side="right"),
                                      minlength=len(bd) + 1).astype(np.int64))
        return Round1(("r1", self.mains_._key()), st, tuple(counts))

    def solve1(self, m: Round1):
        self.mains_.statistic_ = m.stat
        self.mains_._solve()
        self.beta_ls_ = self.mains_.beta_m_
        self.lambda_ls_ = float(self.lambdas[self.mains_.lambda_index_])
        self.n_ = int(m.stat.n)
        cuts = []
        for bd, cnt in zip(self.grids_, m.counts):
            if len(bd) == 0 or cnt.sum() == 0:
                cuts.append(np.zeros(0))
                continue
            Fb = np.cumsum(cnt)[:-1] / cnt.sum()
            ok = (Fb > 0) & (Fb < 1)
            ch = []
            if ok.any():
                for q in np.arange(1, OCTILES) / OCTILES:
                    ch.append(bd[int(np.argmin(np.where(ok, np.abs(Fb - q),
                                                         np.inf)))])
            cuts.append(np.unique(ch))
        self.cuts_ = cuts
        self.missing_ = [bool(v.missing) for v in self.schema.vars]
        self.cells_ = [len(e) + 1 + int(mi)
                       for e, mi in zip(cuts, self.missing_)]
        live = [j for j, c in enumerate(self.cells_) if c >= 2]
        cands = list(combinations(live, 2))
        if len(cands) > self.cand_max:
            rng = np.random.default_rng(self.seed)
            pick = np.sort(rng.choice(len(cands), self.cand_max,
                                      replace=False))
            cands = [cands[i] for i in pick]
        self.candidates_ = cands
        self.cand_off_ = np.concatenate(
            [[0], np.cumsum([self.cells_[j] * self.cells_[k]
                             for j, k in cands])]).astype(np.int64)
        self.stage_ = 1
        return self

    # -- round 2
    def _eta0(self, D):
        return logit(np.asarray(D @ self.beta_ls_).ravel())

    def round2(self, X, y):
        self._need(1, "round 2")
        y = self._target(y)
        D = self.design.mains(np.asarray(X, dtype=np.float64)).tocsc()
        eta0 = self._eta0(D)
        mu0 = sig(eta0)
        W0 = mu0 * (1.0 - mu0)
        r = y - mu0
        return Round2(("r2", self.beta_ls_.tobytes()),
                      (D.T @ sp.diags(W0) @ D).toarray(),
                      D.T @ (W0 * eta0 + r), D.T @ r, D.T @ (W0 * eta0),
                      float(r @ eta0), float(eta0 @ (W0 * eta0)),
                      deviance(y, mu0), int(len(y)))

    def solve2(self, m: Round2):
        self._need(1, "solve 2")
        S = self.design.main_penalty()
        n, w = m.n, m.F.shape[0]
        best = (np.inf, None, None)
        for i, lam in enumerate(self.lambdas):
            H = m.F + lam * S + 1e-12 * np.eye(w)
            b = np.linalg.solve(H, m.h)
            r_d = float(m.g @ b) - m.r_eta
            quad = float(b @ m.F @ b) - 2.0 * float(m.Dw @ b) + m.eWe
            dev = m.dev - 2.0 * r_d + quad
            df = float(np.trace(np.linalg.solve(H, m.F)))
            ubre = dev / n + 2.0 * df / n - 1.0
            if ubre < best[0]:
                best = (ubre, i, b)
        self.lambda_index_, self.beta_ = int(best[1]), best[2]
        self.lam_term_ = None
        if self.smoothing == "term":
            lam = float(self.lambdas[self.lambda_index_])
            blocks, P0, ridge = _term_blocks(self.design, self.schema, lam)
            self.lam_term_, self.beta_, self.term_iters_ = term_lambdas(
                m.F, m.h, blocks, P0, ridge, lam)
        self.pairs_, self.b_, self.lambda_pairs_ = [], None, float("inf")
        self.stage_ = 2
        return self

    def main_P(self):
        """The fitted penalty on the main design: `lambda S` (shared) or
        each variable's `lambda_j S_j + lambda EPS I` (term)."""
        self._need(2, "the main penalty")
        lam = float(self.lambdas[self.lambda_index_])
        if self.lam_term_ is None:
            return lam * self.design.main_penalty()
        blocks, P0, _r = _term_blocks(self.design, self.schema, lam)
        return _term_P(blocks, P0, self.lam_term_)

    # -- the pair cells
    def _codes(self, X, js):
        out = {}
        for j in js:
            col = X[:, j]
            c = np.searchsorted(self.cuts_[j], np.nan_to_num(col, nan=-np.inf),
                                side="right")
            if self.missing_[j]:
                c = np.where(np.isnan(col), len(self.cuts_[j]) + 1, c)
            out[j] = np.minimum(c, self.cells_[j] - 1).astype(np.int64)
        return out

    def _offset(self, X):
        return np.asarray(self.design.mains(X) @ self.beta_).ravel()

    def pair_design(self, X, pairs=None):
        """`(n, W)` CSR of the cells of `pairs` (default: the admitted ones),
        in their admitted order."""
        self._need(1, "the pair cells")
        X = np.asarray(X, dtype=np.float64)
        pairs = self.pairs_ if pairs is None else pairs
        js = sorted({j for q in pairs for j in q})
        cd = self._codes(X, js)
        n = len(X)
        mats = []
        for j, k in pairs:
            idx = cd[j] * self.cells_[k] + cd[k]
            m = self.cells_[j] * self.cells_[k]
            mats.append(sp.csr_matrix((np.ones(n), (np.arange(n), idx)),
                                      shape=(n, m)))
        if not mats:
            return sp.csr_matrix((n, 0))
        return sp.hstack(mats).tocsr()

    # -- round 3
    def round3(self, X, y):
        self._need(2, "round 3")
        X = np.asarray(X, dtype=np.float64)
        y = self._target(y)
        p = sig(self._offset(X))
        w = p * (1.0 - p)
        r = y - p
        js = sorted({j for q in self.candidates_ for j in q})
        cd = self._codes(X, js)
        T = np.zeros((3, int(self.cand_off_[-1])))
        for i, (j, k) in enumerate(self.candidates_):
            m = self.cells_[j] * self.cells_[k]
            idx = cd[j] * self.cells_[k] + cd[k]
            o = self.cand_off_[i]
            T[0, o:o + m] = np.bincount(idx, r, m)
            T[1, o:o + m] = np.bincount(idx, w, m)
            T[2, o:o + m] = np.bincount(idx, None, m)
        return Round3(("r3", self.beta_.tobytes()), T)

    def solve3(self, m: Round3, reselect: bool = True):
        """Rank and admit; `reselect=False` keeps the admitted pairs and only
        refreshes `g` and the exact diagonal (a site's frozen departure)."""
        self._need(2, "solve 3")
        T = m.T
        if reselect:
            sc = []
            for i, (j, k) in enumerate(self.candidates_):
                o, e = self.cand_off_[i], self.cand_off_[i + 1]
                sc.append((fast_score(T[:, o:e], self.cells_[j],
                                      self.cells_[k]), (j, k)))
            self.ranking_ = [f for _s, f in
                             sorted(sc, key=lambda t: (-t[0], t[1]))]
            self.scores_ = {f: s for s, f in sc}
            self.budget_ = min(column_budget(self.n_), self.w_max)
            used, sel = 0, []
            for j, k in self.ranking_:
                c = self.cells_[j] * self.cells_[k]
                if used + c > self.budget_:
                    break
                used += c
                sel.append((j, k))
            self.pairs_ = sel if self.use_pairs else []
        ix = {q: i for i, q in enumerate(self.candidates_)}
        sl = [slice(self.cand_off_[ix[q]], self.cand_off_[ix[q] + 1])
              for q in self.pairs_]
        self.g_ = (np.concatenate([T[0, s] for s in sl]) if sl
                   else np.zeros(0))
        self.hdiag_ = (np.concatenate([T[1, s] for s in sl]) if sl
                       else np.zeros(0))
        self.width_ = int(len(self.g_))
        self.stage_ = 3
        return self

    # -- round 4
    def round4(self, X, y):
        self._need(3, "round 4")
        X = np.asarray(X, dtype=np.float64)
        self._target(y)
        U = self.pair_design(X)
        p = sig(self._offset(X))
        w = p * (1.0 - p)
        rank, (n, width) = self.rank, U.shape
        if rank is None or rank >= width:
            H = (U.multiply(w[:, None])).T.dot(U).toarray()
        else:
            #: `H = M'M` and `M M'` share their leading eigenpairs, so the
            #: smaller of the two is decomposed: a site has often fewer rows
            #: than there are cells
            M = U.multiply(np.sqrt(w)[:, None]).tocsr()
            small = n < width
            G = (M @ M.T if small else M.T @ M).toarray()
            e, V = eigh(G, subset_by_index=(max(len(G) - rank, 0),
                                            len(G) - 1))
            L = M.T @ V if small else V * np.sqrt(np.clip(e, 0.0, None))
            H = L @ L.T
        return Round4(("r4", self.beta_.tobytes(), tuple(self.pairs_)), H,
                      rank)

    def solve4(self, m: Round4):
        self._need(3, "solve 4")
        if not self.pairs_:
            self.b_, self.lambda_pairs_ = None, float("inf")
            self.stage_ = 4
            return self
        H = m.H.copy()
        if m.rank is not None:
            #: the sum of low-rank parts, its diagonal the exact one
            H[np.diag_indices_from(H)] = self.hdiag_
        self.b_, self.lambda_pairs_ = joint_step(H, self.g_)
        if not np.isfinite(self.lambda_pairs_):
            self.b_ = None
        self.stage_ = 4
        return self

    # -- one site, or many
    def fit(self, X, y):
        """The four rounds on one site's rows; four passes (two without
        pairs), counted."""
        rows = Rows(np.asarray(X, dtype=np.float64))
        y = self._target(y)
        self.solve1(self.round1(rows.take("round 1: main statistic, grid "
                                          "counts"), y))
        self.solve2(self.round2(rows.take("round 2: Newton statistic"), y))
        if self.use_pairs:
            self.solve3(self.round3(rows.take("round 3: pair tables"), y))
            self.solve4(self.round4(rows.take("round 4: pair curvature"), y))
        self.passes_ = rows.passes
        want = 4 if self.use_pairs else 2
        if self.passes_ != want:
            raise RuntimeError(f"declared {want} passes, took {self.passes_}")
        return self

    def federate(self, sites, keep: bool = True):
        """The four rounds over `sites`, a list of `(X, y)`: each round's
        messages summed, then solved. Returns `self`; the last messages of
        every round are kept in `messages_` for a site's departure.
        `keep=False` adds each message to the running sum as it arrives and
        keeps none, which saves memory when there are many sites: round 4 is
        a dense matrix a site. The fit is the same."""
        msgs = {}
        steps = [("r1", self.round1, self.solve1),
                 ("r2", self.round2, self.solve2)]
        if self.use_pairs:
            steps += [("r3", self.round3, self.solve3),
                      ("r4", self.round4, self.solve4)]
        for name, rnd, solve in steps:
            if keep:
                per = [rnd(X, y) for X, y in sites]
                msgs[name] = per
                solve(sum(per[1:], per[0]))
                continue
            tot = None
            for X, y in sites:
                m = rnd(X, y)
                tot = m if tot is None else tot + m
            solve(tot)
        self.messages_ = msgs if keep else None
        return self

    # -- prediction
    def eta(self, X):
        """The log-odds."""
        self._need(2, "prediction")
        X = np.asarray(X, dtype=np.float64)
        out = self._offset(X)
        if self.b_ is not None and self.pairs_:
            out = out + self.pair_design(X) @ self.b_
        return out

    def scores(self, X):
        """`P(y = 1)`."""
        return sig(self.eta(X))

    predict = scores

    # -- saving
    def save(self, path):
        """Write what prediction needs to an `.npz` file. It does not merge:
        what adds across sites is the round messages."""
        self._need(2, "save")
        meta = {"schema": self.schema.to_json(), "pairs": self.use_pairs,
                "rank": self.rank, "w_max": self.w_max,
                "cand_max": self.cand_max, "seed": self.seed,
                "lambdas": self.lambdas, "stage": self.stage_,
                "missing": self.missing_, "cells": self.cells_,
                "admitted": [list(q) for q in self.pairs_],
                "lambda_pairs": self.lambda_pairs_,
                "smoothing": self.smoothing,
                "lambda_index": int(self.lambda_index_)}
        arrs = {"beta": self.beta_, "beta_ls": self.beta_ls_}
        if self.lam_term_ is not None:
            arrs["lam_term"] = np.asarray(self.lam_term_)
        for j, e in enumerate(self.cuts_):
            arrs[f"cut_{j}"] = e
        if self.b_ is not None:
            arrs["b"] = self.b_
        with open(path, "wb") as fh:
            np.savez_compressed(fh, meta=np.array(json.dumps(meta)), **arrs)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        meta = json.loads(str(z["meta"]))
        m = cls(Schema.from_json(meta["schema"]), pairs=meta["pairs"],
                rank=meta["rank"], w_max=meta["w_max"],
                cand_max=meta["cand_max"], seed=meta["seed"],
                lambdas=meta["lambdas"],
                smoothing=meta["smoothing"])
        m.beta_, m.beta_ls_ = z["beta"], z["beta_ls"]
        m.lambda_index_ = int(meta["lambda_index"])
        m.lam_term_ = z["lam_term"] if "lam_term" in z else None
        m.cuts_ = [z[f"cut_{j}"] for j in range(len(m.schema.vars))]
        m.missing_ = list(meta["missing"])
        m.cells_ = list(meta["cells"])
        m.pairs_ = [tuple(q) for q in meta["admitted"]]
        m.b_ = z["b"] if "b" in z else None
        m.lambda_pairs_ = float(meta["lambda_pairs"])
        m.stage_ = int(meta["stage"])
        return m
