"""What a fit says about the data: a diagnostic report for an `Additive`.

    rep = diagnose(model, X, y, names=names)
    print(rep.text)            # markdown
    rep.redundancy             # the numbers behind a section

* **facts**: rows, columns, repeated rows, the fit, and point masses (a
  value holding many of a variable's rows with nothing near it).
* **terms**: how strongly each curve and surface moves the prediction.
* **concurvity**: how far one variable's functions can be reproduced by
  another's, or by all the others together.
* **redundancy**: for each strongly concurved pair, the model refitted
  without each member and compared by cross-validation on fold statistics.
* **trends**: the raw gap in the target between a variable's 10th and 90th
  percentile beside its own curve's change, split exactly into every term's
  share, which shows a trend that reverses or inflates.
* **support**: where a curve's band widens because the data is thin.
* **robustness**: the intervals recomputed by the sandwich, for unequal
  variance and, given `clusters`, for rows that belong together.

Everything is a read of the statistic or one of four more passes over the
rows. Cross-validation keeps the design chosen on all rows, so its scores
are mildly optimistic, equally for every candidate. The model must have one
target. The findings are prompts for the data's owner, not conclusions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import solve as _solve
from .terms import Terms

__all__ = ["Report", "diagnose", "refit", "concurvity"]

#: a pair this concurved is compared by refitting without each member
THRESHOLD = 0.9
#: at most this many pairs are refitted (each costs `2 * folds + 2` solves)
MAX_PAIRS = 3
FOLDS = 5
#: a value holding at least this share of a variable's rows ...
MASS_SHARE = 0.05
#: ... with the next distinct value this many median spacings away
MASS_GAP = 5.0
#: a band this many times wider at an end than at the median is thin there
THIN = 3.0
#: a raw gap this many times its own curve's change is an inflation
INFLATE = 2.0


@dataclass
class Report:
    """Every section's numbers, and `text`, the whole report as markdown."""

    facts: dict = field(default_factory=dict)
    terms: dict = field(default_factory=dict)
    concurvity: dict = field(default_factory=dict)
    redundancy: list = field(default_factory=list)
    trends: list = field(default_factory=list)
    support: list = field(default_factory=list)
    robustness: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    passes: int = 0
    text: str = ""

    def __str__(self) -> str:                               # pragma: no cover
        return self.text


# ------------------------------------------------------------------ refit
@dataclass
class Fit:
    """A refit on the columns `keep`: `beta` embedded at full width (zeros
    off `keep`), and the posterior of the kept system (`cf`, `s2`)."""

    beta: np.ndarray
    keep: np.ndarray
    cf: tuple
    s2: float
    lam: float
    index: int
    rss: float
    edf: float


def refit(model, keep=None, stat=None, posterior: bool = True) -> Fit:
    """The model refitted on the columns `keep` of a statistic (default: its
    own), with its own penalty and a strength chosen anew. Reads no row."""
    st = stat if stat is not None else model.statistic_
    A, b, yy, n = st.parts()
    if b.ndim != 1:
        raise NotImplementedError("the report reads one target")
    d = A.shape[0]
    keep = np.arange(d) if keep is None else np.asarray(sorted(set(keep)))
    if keep[0] != 0:
        raise ValueError("the intercept (column 0) must be kept")
    Ak, bk = A[np.ix_(keep, keep)], b[keep]
    w = model.penalty_()[keep]
    i, z, rss, edf = _solve.reml(Ak, bk, yy, n, w, model.lambdas)
    lam = float(model.lambdas[i])
    beta = np.zeros(d)
    beta[keep] = z
    cf, s2 = None, float("nan")
    if posterior:
        cf = cho_factor(_solve.system(Ak, w, lam), lower=True,
                        overwrite_a=True)
        s2 = rss / max(float(n) - edf, 1.0)
    return Fit(beta=beta, keep=keep, cf=cf, s2=s2, lam=lam, index=int(i),
               rss=rss, edf=edf)


def _held_out(fit, st):
    """Mean squared error of `fit`'s linear predictor on statistic `st`."""
    A, b, yy, n = st.parts()
    z = fit.beta[fit.keep]
    k = fit.keep
    A = np.asarray(A)
    sse = (float(np.sum(yy)) - 2.0 * float(z @ np.asarray(b)[k])
           + float(z @ (A[np.ix_(k, k)] @ z)))
    return sse / float(n)


# ------------------------------------------------------------- concurvity
def _whiten(S, rel=1e-10):
    ev, U = np.linalg.eigh(0.5 * (S + S.T))
    ok = ev > rel * max(float(ev.max()), 1e-300)
    return U[:, ok] / np.sqrt(ev[ok])


def concurvity(T, A):
    """`(pairs, rest)` read off `A`: for each pair of variables, the
    largest squared canonical correlation between their centred main-effect
    spans; for each variable, the same against every column that does not
    involve it (other variables' curves and the surfaces between them)."""
    A = np.asarray(A, dtype=np.float64)
    n = float(A[0, 0])
    mvec = A[0] / n
    S = A / n - np.outer(mvec, mvec)
    cols = {g: np.flatnonzero(T.sel_main[g]) for g in T.groups}
    cols = {g: c for g, c in cols.items() if c.size}
    Wh = {g: _whiten(S[np.ix_(c, c)]) for g, c in cols.items()}
    Wh = {g: w for g, w in Wh.items() if w.shape[1]}
    gs = sorted(Wh)
    pairs = {}
    for i, g in enumerate(gs):
        for h in gs[i + 1:]:
            M = Wh[g].T @ S[np.ix_(cols[g], cols[h])] @ Wh[h]
            pairs[(g, h)] = float(np.linalg.svd(M, compute_uv=False)[0] ** 2)
    rest = {}
    for g in gs:
        touch = T.sel_main[g].copy()
        for k, sel in T.sel_pair.items():
            if g in k:
                touch |= sel
        o = np.flatnonzero(~touch)
        o = o[o != 0]
        Soo = S[np.ix_(o, o)]
        eps = 1e-9 * float(np.trace(Soo)) / max(len(o), 1)
        Soo.flat[::len(o) + 1] += eps
        Sog = S[np.ix_(o, cols[g])] @ Wh[g]
        try:
            cfo = cho_factor(Soo, lower=True, overwrite_a=True)
            Q = Sog.T @ cho_solve(cfo, Sog)
            rest[g] = float(min(np.linalg.eigvalsh(0.5 * (Q + Q.T)).max(), 1.0))
        except np.linalg.LinAlgError:
            rest[g] = float("nan")
    return pairs, rest


# --------------------------------------------------------------- helpers
class _Units:
    """Model units <-> the user's units, for display only."""

    def __init__(self, names, x_scale, y_scale):
        p = len(names)
        if x_scale is None:
            self.mu, self.sd = np.zeros(p), np.ones(p)
        else:
            self.mu = np.asarray(x_scale[0], dtype=np.float64)
            self.sd = np.asarray(x_scale[1], dtype=np.float64)
        self.ym, self.ys = (0.0, 1.0) if y_scale is None else (
            float(y_scale[0]), float(y_scale[1]))

    def x(self, j, z):
        return np.asarray(z) * self.sd[j] + self.mu[j]


def _numeric(T, X, g):
    """The column of `g` if it is one numeric column with >= 5 values."""
    mem = T.members[g]
    if len(mem) == 1 and T.names[mem[0]] == g:
        j = mem[0]
        if len(np.unique(X[:, j])) >= 5:
            return j
    return None


def _rows_at(T, X0, settings):
    out = np.tile(np.asarray(X0, dtype=np.float64), (len(settings), 1))
    for r, s in enumerate(settings):
        for g, v in s.items():
            mem = T.members[g]
            if len(mem) == 1 and T.names[mem[0]] == g:
                out[r, mem[0]] = v
            else:
                for j in mem:
                    out[r, j] = 1.0 if T.names[j] == f"{g}={v}" else 0.0
    return out


def _curve(T, X, X0, g, U, npts=25):
    """`dict(x, v, se, kind)` -- curve `g` over its range or its levels."""
    j = _numeric(T, X, g)
    if j is not None:
        grid = np.linspace(*np.percentile(X[:, j], [1, 99]), npts)
        st = [{g: x} for x in grid]
        xs, kind = U.x(j, grid).tolist(), "numeric"
    else:
        mem = T.members[g]
        if len(mem) == 1 and T.names[mem[0]] == g:
            lv = np.unique(X[:, mem[0]])
            st = [{g: v} for v in lv]
            xs, kind = U.x(mem[0], lv).tolist(), "levels"
        else:
            lv = [T.names[j][len(g) + 1:] for j in mem]
            st = [{g: v} for v in lv]
            xs, kind = lv, "levels"
    v, se = T.read(_rows_at(T, X0, st), [g])
    return dict(x=xs, v=(U.ys * v).tolist(), se=(U.ys * se).tolist(),
                kind=kind)


def _bin_gap(x, comp, lo, hi, a, b, nb):
    """Interpolated bin-mean gap `b - a` of each column of `comp`."""
    e = np.linspace(lo, hi, nb + 1)
    k = np.clip(np.searchsorted(e, x, side="right") - 1, 0, nb - 1)
    inr = (x >= lo) & (x <= hi)
    cx, cm = [], []
    for i in range(nb):
        s = inr & (k == i)
        if s.sum() >= 5:
            cx.append(float(x[s].mean()))
            cm.append(comp[s].mean(0))
    cm = np.array(cm)
    if len(cx) < 2:
        return np.full(comp.shape[1], np.nan)
    eye = np.eye(len(cx))
    wa = np.array([np.interp(a, cx, r) for r in eye])
    wb = np.array([np.interp(b, cx, r) for r in eye])
    return (wb - wa) @ cm


def _point_masses(x):
    u, c = np.unique(x[np.isfinite(x)], return_counts=True)
    if len(u) < 5:
        return []
    sp = float(np.median(np.diff(u)))
    out = []
    for i in np.flatnonzero(c >= MASS_SHARE * c.sum()):
        gaps = []
        if i > 0:
            gaps.append(u[i] - u[i - 1])
        if i < len(u) - 1:
            gaps.append(u[i + 1] - u[i])
        g = max(gaps)
        if sp > 0 and g >= MASS_GAP * sp:
            above = i < len(u) - 1 and u[i + 1] - u[i] == g
            nb = u[i + 1] if above else u[i - 1]
            out.append(dict(value=float(u[i]), share=float(c[i] / c.sum()),
                            neighbour=float(nb), gap_spacings=g / sp,
                            index=int(i)))
    return out


# --------------------------------------------------------------- diagnose
def diagnose(model, X, y, *, names=None, x_scale=None, y_scale=None,
             clusters=None, folds: int = FOLDS, seed: int = 0,
             threshold: float = THRESHOLD, max_pairs: int = MAX_PAIRS,
             bins: int = 15, span=(10.0, 90.0)) -> Report:
    """The report for a fitted `Additive` on the rows it was fitted on.

    `X`, `y` are in the model's own units; `x_scale=(mu, sd)` and
    `y_scale=(mean, sd)` only convert what is printed. `clusters`, one label
    per row (a day, a site, a patient), adds the clustered sandwich.
    `folds=0` skips the cross-validated comparison (the refits and curves
    alone are still reported).

    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, p = X.shape
    names = list(names) if names is not None else [f"x{j}" for j in range(p)]
    U = _Units(names, x_scale, y_scale)
    rep = Report()
    passes = 0

    # ------------------------------------------------ pass 1: projections
    T = Terms(model, X, names)
    passes += 1
    post = T.post
    A, b, yy, nst = model.statistic_.parts()
    yq = model.lattice.y(y)
    X0 = np.median(X, axis=0)

    # own-curve contrasts, defined before pass 2 so the sandwich's sums
    # are taken in the same pass
    numeric = {g: _numeric(T, X, g) for g in T.groups}
    numeric = {g: j for g, j in numeric.items() if j is not None}
    qa, qb = span
    con = {}
    for g, j in numeric.items():
        za, zb = np.percentile(X[:, j], [qa, qb])
        W = T.weights(_rows_at(T, X0, [{g: za}, {g: zb}]), [g])
        con[g] = dict(w=W[1] - W[0], za=float(za), zb=float(zb))
    cg = list(con)
    Wc = np.array([con[g]["w"] for g in cg]) if cg else np.zeros((0, T.d))
    Uc = cho_solve(post.cf, Wc.T) if cg else np.zeros((T.d, 0))
    hc = np.zeros(len(cg))
    cl_lab = None
    if clusters is not None:
        cl_lab, cl_idx = np.unique(np.asarray(clusters), return_inverse=True)
        cl = np.zeros((len(cl_lab), len(cg)))

    def extra(i, Xe, Dm, db):
        r = yq[i:i + len(db)] - db
        s = (Dm * r[:, None]) @ Uc
        hc[:] += np.sum(s ** 2, 0)
        if cl_lab is not None:
            np.add.at(cl, cl_idx[i:i + len(db)], s)

    # ---------------------------------------- pass 2: terms on every row
    tv = T.values(X, extra)
    passes += 1
    db = tv["total"]
    lo_t, hi_t = model.lattice.target_range
    score = np.clip(db, lo_t, hi_t) if model.clamp else db
    recon = (tv["intercept"] + sum(tv["curves"].values())
             + sum(tv["surfaces"].values()))
    r_sys = yq - db

    # ------------------------------------------------------------ checks
    full = refit(model)
    rel = float(np.max(np.abs(full.beta - model.beta_))
                / max(float(np.max(np.abs(model.beta_))), 1e-300))
    rss_rel = abs(float(r_sys @ r_sys) - post.rss) / max(post.rss, 1e-300)
    rep.checks = dict(
        every_column_once=T.every_column_once,
        reconstruction=U.ys * float(np.max(np.abs(recon - db))),
        orthogonality=tv["orth"], refit=rel, rss=rss_rel)

    # ------------------------------------------------------------- facts
    tss = float(np.sum(yy)) - float(b[0]) ** 2 / float(nst)
    r2 = 1.0 - post.rss / tss if tss > 0 else float("nan")
    _, inv, cnt = np.unique(X, axis=0, return_inverse=True,
                            return_counts=True)
    passes += 1
    inv = np.asarray(inv).ravel()
    dup = cnt[inv] > 1
    agree = float("nan")
    if dup.any():
        order = np.argsort(inv, kind="stable")
        gi, yo = inv[order], yq[order]
        st_ = np.flatnonzero(np.r_[True, gi[1:] != gi[:-1]])
        en_ = np.r_[st_[1:], len(gi)]
        agree = float(np.mean([np.all(yo[s:e] == yo[s])
                               for s, e in zip(st_, en_) if e - s > 1]))
    masses = {}
    for g, j in numeric.items():
        pm = _point_masses(X[:, j])
        for m_ in pm:
            at = X[:, j] == m_["value"]
            m_["value"] = float(U.x(j, m_["value"]))
            m_["neighbour"] = float(U.x(j, m_["neighbour"]))
            m_["mean_residual"] = U.ys * float(np.mean(r_sys[at]))
        if pm:
            masses[g] = pm
    rep.facts = dict(
        rows=n, columns=p, variables=len(T.groups),
        twin_share=float(dup.mean()), twin_agree=agree,
        r2_in_sample=r2, lam=float(model.lambda_),
        lambda_index=int(model.lambda_index_), edf=float(post.edf),
        pairs=len(model.design_.pairs), width=int(T.d),
        clamped_share=float(np.mean((db < lo_t) | (db > hi_t)))
        if model.clamp else 0.0,
        point_masses=masses, resid_mean_all=U.ys * float(np.mean(r_sys)))

    # ------------------------------------------------------------- terms
    vtot = float(np.var(db))
    sdc = {g: U.ys * float(np.std(v)) for g, v in tv["curves"].items()}
    sdk = {k: U.ys * float(np.std(v)) for k, v in tv["surfaces"].items()}
    rep.terms = dict(
        curves=sorted(sdc.items(), key=lambda t: -t[1]),
        surfaces=sorted(sdk.items(), key=lambda t: -t[1])[:10],
        share_curves=float(np.var(sum(tv["curves"].values()))) / vtot,
        share_surfaces=(float(np.var(sum(tv["surfaces"].values()))) / vtot
                         if tv["surfaces"] else 0.0))

    # -------------------------------------------------------- concurvity
    cpairs, crest = concurvity(T, A)
    top = sorted(cpairs.items(), key=lambda t: -t[1])
    rep.concurvity = dict(pairs=top[:10], rest=crest,
                          flagged=[k for k, v in top if v >= threshold])

    # -------------------------------------------- pass 3: fold statistics
    fstats = []
    if folds and folds > 1:
        part = np.random.default_rng(seed).permutation(n) % folds
        for k in range(folds):
            s = part == k
            fstats.append(model.statistic_of(X[s], y[s]))
        passes += 1
        Asum = sum(np.asarray(f.parts()[0]) for f in fstats)
        rep.checks["folds_sum"] = float(np.max(np.abs(Asum - np.asarray(A))))

    def cv_errors(keep):
        out = []
        for st_k in fstats:
            f = refit(model, keep, model.statistic_ - st_k, posterior=False)
            out.append(_held_out(f, st_k))
        return np.array(out)

    def without(g):
        touch = T.sel_main[g].copy()
        for k, sel in T.sel_pair.items():
            if g in k:
                touch |= sel
        return np.flatnonzero(~touch)

    cv_full = cv_errors(None) if fstats else None
    for (ga, gb) in rep.concurvity["flagged"][:max_pairs]:
        item = dict(pair=(ga, gb), rho2=cpairs[(ga, gb)],
                    rest={ga: crest.get(ga), gb: crest.get(gb)})
        fits = {f"without {gb}": (without(gb), ga),
                f"without {ga}": (without(ga), gb)}
        item["curves"] = {
            ga: dict(joint=_curve(T, X, X0, ga, U)),
            gb: dict(joint=_curve(T, X, X0, gb, U))}
        item["contrast"] = {}
        for g in (ga, gb):
            if g in con:
                v, se = T.value_se(con[g]["w"])
                item["contrast"][g] = dict(joint=(U.ys * float(v[0]),
                                                  U.ys * float(se[0])))
        item["in_sample"] = {"joint": dict(rss=full.rss * U.ys ** 2,
                                           edf=full.edf)}
        for lab, (keep, g_left) in fits.items():
            f = refit(model, keep)
            Ts = T.set_beta(f.beta, f, f.keep)
            item["curves"][g_left]["alone"] = _curve(Ts, X, X0, g_left, U)
            if g_left in con:
                v, se = Ts.value_se(con[g_left]["w"])
                item["contrast"][g_left]["alone"] = (U.ys * float(v[0]),
                                                     U.ys * float(se[0]))
            item["in_sample"][lab] = dict(rss=f.rss * U.ys ** 2, edf=f.edf)
            T.set_beta()
            if fstats:
                e = cv_errors(keep)
                dlt = e - cv_full
                item.setdefault("cv", {})[lab] = dict(
                    mse=U.ys ** 2 * float(e.mean()),
                    delta=U.ys ** 2 * float(dlt.mean()),
                    delta_se=U.ys ** 2 * float(dlt.std(ddof=1)
                                               / np.sqrt(len(dlt))),
                    folds=(U.ys ** 2 * e).tolist())
        if fstats:
            item["cv"]["joint"] = dict(mse=U.ys ** 2 * float(cv_full.mean()),
                                       folds=(U.ys ** 2 * cv_full).tolist())
            ea = np.array(item["cv"][f"without {ga}"]["folds"])
            eb = np.array(item["cv"][f"without {gb}"]["folds"])
            dd = ea - eb
            #: the error keeping only `gb` minus the error keeping only
            #: `ga`: positive means `ga` alone predicts better
            item["cv"]["a_advantage"] = dict(
                delta=float(dd.mean()),
                se=float(dd.std(ddof=1) / np.sqrt(len(dd))))
        rep.redundancy.append(item)

    # ------------------------------------------------- trends and support
    comp_names = ([f"curve {g}" for g in T.groups] + ["surfaces", "clamp",
                                                     "residual"])
    comp = np.column_stack(
        [U.ys * tv["curves"][g] for g in T.groups]
        + [U.ys * (sum(tv["surfaces"].values()) if tv["surfaces"]
                   else np.zeros(n)),
           U.ys * (score - db), U.ys * (yq - score)])
    for g, j in numeric.items():
        x = X[:, j]
        lo, hi = np.percentile(x, [1, 99])
        za, zb = con[g]["za"], con[g]["zb"]
        parts = _bin_gap(x, comp, lo, hi, za, zb, bins)
        crude = float(np.nansum(parts))
        v, se = T.value_se(con[g]["w"])
        own, ose = U.ys * float(v[0]), U.ys * float(se[0])
        sp = dict(zip(comp_names, parts.tolist()))
        others = sorted(((c, s) for c, s in sp.items()
                         if c != f"curve {g}"), key=lambda t: -abs(t[1]))
        kind = "consistent"
        if abs(own) > 1.96 * ose and np.sign(crude) != np.sign(own):
            kind = "reversal"
        elif abs(crude) > INFLATE * abs(own) and np.sign(crude) == np.sign(own):
            kind = "inflation"
        elif abs(own) > INFLATE * abs(crude) and abs(own) > 1.96 * ose:
            kind = "masking"
        rep.trends.append(dict(
            variable=g, a=float(U.x(j, za)), b=float(U.x(j, zb)),
            crude=crude, own=own, own_se=ose, kind=kind, parts=sp,
            top=others[:3]))
        cv_ = _curve(T, X, X0, g, U)
        se_ = np.array(cv_["se"])
        mid = float(np.median(se_))
        rep.support.append(dict(
            variable=g, half_width_p1=1.96 * float(se_[0]),
            half_width_p50=1.96 * mid, half_width_p99=1.96 * float(se_[-1]),
            thin=bool(max(se_[0], se_[-1]) > THIN * mid)))

    # -------------------------------------------------------- robustness
    if cg:
        bayes = np.sqrt(post.s2 * np.sum(Wc.T * Uc, 0))
        rob = {}
        for i, g in enumerate(cg):
            row = dict(printed=U.ys * float(bayes[i]),
                       hc=U.ys * float(np.sqrt(hc[i])))
            if cl_lab is not None:
                row["cluster"] = U.ys * float(np.sqrt(np.sum(cl[:, i] ** 2)))
            rob[g] = row
        key = "cluster" if cl_lab is not None else "hc"
        ratios = [r[key] / r["printed"] for r in rob.values()]
        rep.robustness = dict(by_variable=rob, against=key,
                              median=float(np.median(ratios)),
                              low=float(np.min(ratios)),
                              high=float(np.max(ratios)),
                              clusters=None if cl_lab is None
                              else int(len(cl_lab)))

    rep.passes = passes
    rep.text = _render(rep, folds)
    return rep


# ----------------------------------------------------------------- render
def _f(v, nd=1):
    return "nan" if v is None or not np.isfinite(v) else f"{v:+.{nd}f}"


def _render(rep, folds) -> str:
    nl = "\n"
    f, c = rep.facts, rep.checks
    out = ["# Diagnostic report", "",
           f"**{f['rows']:,} rows, {f['columns']} columns, {f['variables']} "
           f"variables; in-sample R2 {f['r2_in_sample']:.3f}.** Penalty "
           f"lambda {f['lam']:.3g} (grid index {f['lambda_index']}), "
           f"{f['edf']:.0f} effective parameters of {f['width']} columns, "
           f"{f['pairs']} pair blocks.", ""]
    if f["clamped_share"]:
        out.append(f"The clamp to the target's range touches "
                   f"{f['clamped_share']:.1%} of rows.")
    if f["twin_share"] >= 0.01:
        out.append(f"{f['twin_share']:.1%} of rows have an identical feature "
                   f"twin; {f['twin_agree']:.0%} of twin groups agree on the "
                   f"target.")
    for g, pm in f["point_masses"].items():
        for m_ in pm:
            out.append(
                f"*Point mass:* `{g}` = {m_['value']:.4g} holds "
                f"{m_['share']:.1%} of rows and the nearest other value is "
                f"{m_['neighbour']:.4g} ({m_['gap_spacings']:.0f} typical "
                f"spacings away); mean residual there {_f(m_['mean_residual'])}"
                f" against {_f(f['resid_mean_all'])} overall. Worth checking "
                f"what such a reading records.")
    out += ["", "## The terms", "",
            f"The prediction is the intercept plus {len(rep.terms['curves'])} "
            f"curves and the surfaces between variables; the terms reproduce "
            f"it to {c['reconstruction']:.1e} (target units), every surface "
            f"purified (orthogonality {c['orthogonality']:.1e}). The curves "
            f"carry {rep.terms['share_curves']:.0%} of the prediction's "
            f"variance, the surfaces {rep.terms['share_surfaces']:.0%}.", "",
            "Curves by sd over the rows: " + ", ".join(
                f"{g} {v:.3g}" for g, v in rep.terms["curves"][:12]) + "."]
    if rep.terms["surfaces"]:
        out.append("Strongest surfaces: " + ", ".join(
            f"{a} x {b} {v:.3g}" for (a, b), v in rep.terms["surfaces"][:6])
            + ".")
    out += ["", "## Variables that carry the same signal", ""]
    cc = rep.concurvity
    out.append("Largest squared canonical correlation between two variables' "
               "functions: " + ", ".join(
                   f"{a}~{b} {v:.2f}" for (a, b), v in cc["pairs"][:6]) + ".")
    tight = sorted(((g, v) for g, v in cc["rest"].items() if v >= 0.9),
                   key=lambda t: -t[1])
    if tight:
        out.append("Reproducible from all the other variables together: "
                   + ", ".join(f"{g} {v:.3f}" for g, v in tight)
                   + ". At 1.000 a variable is a function of the others and "
                   "its curve is not identified apart from theirs.")
    for it in rep.redundancy:
        a, b_ = it["pair"]
        out += ["", f"### {a} and {b_} (rho^2 {it['rho2']:.3f})", ""]
        for g in (a, b_):
            ct = it["contrast"].get(g)
            if ct and "alone" in ct:
                other = b_ if g == a else a
                out.append(
                    f"- `{g}`'s curve, 10th to 90th percentile: "
                    f"{_f(ct['joint'][0])} +- {1.96 * ct['joint'][1]:.1f} "
                    f"beside `{other}`; {_f(ct['alone'][0])} +- "
                    f"{1.96 * ct['alone'][1]:.1f} with `{other}` removed.")
        if "cv" in it:
            cv = it["cv"]
            out.append(
                f"- {folds}-fold cross-validated squared error: joint "
                f"{cv['joint']['mse']:.4g}; without `{b_}` "
                f"{_f(cv[f'without {b_}']['delta'], 3)} +- "
                f"{1.96 * cv[f'without {b_}']['delta_se']:.3f}; without "
                f"`{a}` {_f(cv[f'without {a}']['delta'], 3)} +- "
                f"{1.96 * cv[f'without {a}']['delta_se']:.3f} (change "
                f"against joint, 95%).")
            k = cv["a_advantage"]
            if abs(k["delta"]) > 1.96 * k["se"]:
                better = a if k["delta"] > 0 else b_
                out.append(f"- Alone, `{better}` predicts better "
                           f"(difference {abs(k['delta']):.4g} +- "
                           f"{1.96 * k['se']:.3g}).")
            else:
                out.append(f"- Alone, neither predicts measurably better "
                           f"(difference {k['delta']:+.4g} +- "
                           f"{1.96 * k['se']:.3g}): keep the one that is "
                           f"easier to measure or to explain, or collect rows "
                           f"where the two differ.")
    out += ["", "## Raw trends against the model's curves", ""]
    for t in rep.trends:
        tops = ", ".join(f"{cname} {_f(v)}" for cname, v in t["top"])
        line = (f"- `{t['variable']}` {t['a']:.4g} -> {t['b']:.4g}: raw "
                f"{_f(t['crude'])}, its own curve {_f(t['own'])} +- "
                f"{1.96 * t['own_se']:.1f}; most of the rest: {tops}.")
        if t["kind"] != "consistent":
            line += f" **{t['kind'].capitalize()}.**"
        out.append(line)
    thin = [s for s in rep.support if s["thin"]]
    if thin:
        out += ["", "## Thin support", ""]
        for s in thin:
            out.append(f"- `{s['variable']}`: 95% half-width "
                       f"{s['half_width_p1']:.3g} / {s['half_width_p50']:.3g}"
                       f" / {s['half_width_p99']:.3g} at the 1st / 50th / "
                       f"99th percentile.")
    if rep.robustness:
        r = rep.robustness
        what = (f"clustered over {r['clusters']} clusters" if r["clusters"]
                else "for unequal variance (no clusters given)")
        out += ["", "## How far the bands hold", "",
                f"The posterior bands assume independent, equally variable "
                f"rows. Recomputed {what}, the own-curve intervals above are "
                f"{r['low']:.2f}x to {r['high']:.2f}x the printed ones "
                f"(median {r['median']:.2f})."]
    out += ["", f"*Read from the statistic plus {rep.passes} passes over the "
            f"rows. Checks: refit reproduces the model to {c['refit']:.1e}; "
            f"residual sum to {c['rss']:.1e}"
            + (f"; fold statistics sum to the whole to {c['folds_sum']:.1e}"
               if "folds_sum" in c else "") + ".*"]
    return nl.join(out)
