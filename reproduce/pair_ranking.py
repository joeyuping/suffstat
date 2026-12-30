"""Table 2: which way of ranking pairs finds the ones that help.

    python reproduce/pair_ranking.py [first_fold last_fold]
    python reproduce/pair_ranking.py table

eICU's 15 largest hospitals, their rows pooled on one site. The log-odds
main effects are held as an offset. Each ranking gives the same number of
pairs, the pairs get the same cells and one shared ridge chosen by REML, so
only the set of pairs differs between the arms. Needs `interpret`.
"""

from __future__ import annotations

import sys
import time
from itertools import combinations

import data
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import wilcoxon

from suffstat import Additive, LogOdds, declared_range
from suffstat import pairs as rule
from suffstat.kinds import kinds_and_edges
from suffstat.logodds import GRID, OCTILES, fast_score, sig

ROWS = (("excess", "excess"),
        ("excess_weighted", "excess, weighted by curvature"),
        ("cut", "best 2x2 cut (FAST)"),
        ("cut_weighted", "best cut, weighted (the protocol's)"),
        ("ebm", "EBM's own choice"))


# ------------------------------------------------------------- the rankings
def tables_of(Z, r):
    """What the data-read design ranks pairs on, for the target `r`: each
    column's bins, and the residual its main effects leave, centred and on
    the target's grid."""
    m = Additive(feature_range=declared_range(Z),
                 target_range=declared_range(r), pairs=0).fit(Z, r)
    Zq = m.encode(Z)
    edges = kinds_and_edges(Z, m.lattice.x_scale, (rule.RANK_BINS,))[1]
    codes, bins = rule.codes(Zq, edges[rule.RANK_BINS])
    left = m.lattice.y(r) - m.design_columns(Z) @ m.beta_
    scale = m.lattice.y_scale
    left = np.rint((left - left.mean()) * scale) / scale
    live = [j for j in sorted(bins) if len(np.unique(codes[j])) >= 2]
    return codes, bins, left, live


def excess(codes, bins, r, h, live):
    """The sum of squares `G^2 / H` a pair's cells explain beyond its two
    margins, less its expectation under a random permutation; `h = 1` is the
    library's own criterion."""
    n, tot = len(r), float((r ** 2).sum()) / float(h.mean())

    def explained(idx, m):
        g, w = np.bincount(idx, r, m), np.bincount(idx, h, m)
        used = np.bincount(idx, minlength=m) > 0
        occupied = int(used.sum())
        return (float((g[used] ** 2 / w[used]).sum()),
                (occupied - (n - occupied) / (n - 1)) / n)
    own = {j: explained(codes[j], bins[j]) for j in live}
    out = []
    for j, k in combinations(live, 2):
        ss, null = explained(codes[j] * bins[k] + codes[k],
                             bins[j] * bins[k])
        out.append(((ss - own[j][0] - own[k][0]) / tot
                    - (null - own[j][1] - own[k][1]), (j, k)))
    return out


def cut(codes, bins, r, h, live):
    """The best single cut of each axis into four quadrants (FAST)."""
    out = []
    for j, k in combinations(live, 2):
        idx, m = codes[j] * bins[k] + codes[k], bins[j] * bins[k]
        t = [np.bincount(idx, w, m).astype(float) for w in (r, h, None)]
        out.append((fast_score(t, bins[j], bins[k]), (j, k)))
    return out


def best_first(scored):
    return [f for _s, f in sorted(scored, key=lambda t: (-t[0], t[1]))]


def ebm(names, **kw):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(feature_names=names,
                                         random_state=0, **kw)


def ebm_pairs(model, names):
    """The pairs EBM fitted, most important first."""
    terms = sorted(zip(model.term_names_, model.term_importances()),
                   key=lambda t: -t[1])
    return [tuple(sorted(names.index(v) for v in t.split(" & ")))
            for t, _ in terms if " & " in t]


# ------------------------------------------------------ fitting a given set
def cells(X, tr, rows, pairs):
    """Indicator columns of the pairs' octile cells, cut on `tr`."""
    qs = np.linspace(0, 1, OCTILES + 1)[1:-1]
    code, m = {}, {}
    for j in sorted({j for q in pairs for j in q}):
        e = np.unique(np.quantile(X[tr, j], qs))
        code[j], m[j] = np.searchsorted(e, X[rows, j], side="right"), \
            len(e) + 1
    n = np.arange(len(rows))
    return sp.hstack([sp.csr_matrix(
        (np.ones(len(rows)), (n, code[j] * m[k] + code[k])),
        shape=(len(rows), m[j] * m[k])) for j, k in pairs]).tocsr()


def loglik(y, eta):
    return float(np.sum(y * eta - np.logaddexp(0, eta)))


def penalised(D, y, offset, lam, b):
    """The converged logistic fit of `D` beside the offset, and its Laplace
    evidence against no pairs at all."""
    w = np.arange(D.shape[1])

    def system(b):
        mu = sig(offset + D @ b)
        H = (D * (mu * (1 - mu))[:, None]).T @ D
        H[w, w] += lam
        return mu, cho_factor(H)

    def value(b):
        return loglik(y, offset + D @ b) - 0.5 * lam * b @ b
    for _ in range(60):
        mu, H = system(b)
        step = cho_solve(H, D.T @ (y - mu) - lam * b)
        old, t = value(b), 1.0
        for _half in range(30):
            new = b + t * step
            if value(new) >= old - 1e-12:
                break
            t *= 0.5
        b = new
        if np.max(np.abs(t * step)) < 1e-8:
            break
    _mu, H = system(b)
    logdet = 2 * np.sum(np.log(np.diag(H[0])))
    return b, (value(b) + 0.5 * len(b) * np.log(lam) - 0.5 * logdet
               - loglik(y, offset))


def shared_ridge(D, y, offset):
    """One ridge for every cell: every fourth point of the grid from the
    strong end, then the neighbours of the best. Zero when no ridge has
    positive evidence."""
    D, fits = D.toarray(), {}

    def fit(i):
        near = min(fits, key=lambda j: abs(j - i)) if fits else None
        start = np.zeros(D.shape[1]) if near is None else fits[near][0]
        fits[i] = penalised(D, y, offset, GRID[i], start)

    def best():
        return max(fits, key=lambda i: fits[i][1])
    for i in range(len(GRID) - 1, -1, -4):
        fit(i)
    if fits[best()][1] > 0:
        at = best()
        for i in range(max(0, at - 3), min(len(GRID), at + 4)):
            if i not in fits:
                fit(i)
    b, evidence = fits[best()]
    return b if evidence > 0 else np.zeros(D.shape[1])


# ---------------------------------------------------------------- one fold
def one_fold(fold):
    X, Z, tr, te = fold.X, fold.Z, fold.tr, fold.te
    y, yt, names = fold.y_tr, fold.y_te, fold.fed.names
    mains = LogOdds(fold.schema, pairs=False, smoothing="shared").fit(X[tr],
                                                                      y)
    offset, offset_te = mains.eta(X[tr]), mains.eta(X[te])
    base = data.auroc(yt, offset_te)

    def gain(pairs):
        b = shared_ridge(cells(X, tr, tr, pairs), y, offset)
        return data.auroc(yt, offset_te + cells(X, tr, te, pairs) @ b) - base

    #: the pairs the data-read design admits on the least-squares residual
    #: set the count that every other ranking has to match
    ls = y - mains.mains_.scores(X[tr]).ravel()
    own = [tuple(sorted(q)) for q in data.data_read(Z[tr], ls).pairs_]
    K = len(own)

    p = sig(offset)
    codes, bins, r, live = tables_of(Z[tr], y - p)
    h = p * (1 - p)
    one = np.ones(len(h))
    chosen = {"excess": best_first(excess(codes, bins, r, one, live)),
              "excess_weighted": best_first(excess(codes, bins, r, h, live)),
              "cut": best_first(cut(codes, bins, r, one, live)),
              "cut_weighted": best_first(cut(codes, bins, r, h, live))}

    S = fold.standardised()
    boosted = {}
    for tag, kw in (("mains", dict(interactions=0)),
                    ("pairs", dict(max_interaction_bins=OCTILES))):
        m = ebm(names, **kw).fit(S[tr], y, init_score=offset)
        boosted[tag] = data.auroc(yt, m.predict_proba(
            S[te], init_score=offset_te)[:, 1])
    all_ebm = ebm_pairs(m, names)
    chosen["ebm"] = all_ebm

    out = {a: gain(v[:K]) for a, v in chosen.items()}
    out.update(base=base, count=K, ebm_count=len(all_ebm),
               ebm_all=gain(all_ebm), data_read=gain(own),
               ebm_itself=boosted["pairs"] - boosted["mains"])
    return out


def table():
    runs = [np.load(data.saved("eicu15", "pairs", k)) for k in range(15)]
    v = {a: np.array([float(r[a]) for r in runs]) for a in runs[0].files}
    print("Table 2: AUROC gained over the log-odds main effects "
          f"({v['base'].mean():.4f})\n")
    for a, label in ROWS:
        print(f"  {label:<38} {v[a].mean():+.4f}  "
              f"{int((v[a] > 0).sum())}/15")
    print(f"\n  all of EBM's pairs (median {np.median(v['ebm_count']):.0f}) "
          f"in our cells {v['ebm_all'].mean():+.4f}; in EBM itself "
          f"{v['ebm_itself'].mean():+.4f}")
    print(f"  the data-read design's own pairs (median "
          f"{np.median(v['count']):.0f}) {v['data_read'].mean():+.4f}")

    def p(a, b, side):
        return wilcoxon(v[a] - v[b], alternative=side).pvalue
    print("  one-sided p: curvature helps "
          f"{p('excess_weighted', 'excess', 'greater'):.3f}, one cut beats "
          "the whole table "
          f"{p('cut_weighted', 'excess_weighted', 'greater'):.3f}")
    print(f"  the protocol's ranking against EBM's "
          f"{(v['cut_weighted'] - v['ebm']).mean():+.4f}, p "
          f"{p('cut_weighted', 'ebm', 'two-sided'):.2f}")


def main(first=0, last=14):
    fed = data.federation("eicu15")
    for k in range(int(first), int(last) + 1):
        if data.saved("eicu15", "pairs", k).exists():
            continue
        t0 = time.time()
        out = one_fold(fed.fold(k))
        data.save("eicu15", "pairs", k, **out)
        print(f"fold {k}: " + "  ".join(f"{a} {out[a]:+.4f}"
                                        for a, _ in ROWS)
              + f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    else:
        main(*sys.argv[1:])
