"""Table 1: the four-round protocol, and the references it is read against.

    python reproduce/federation.py heart|eicu15|eicu67 [first_fold last_fold]

Writes one file a fold to `reproduce/results/`; a fold already there is
skipped, so an interrupted run resumes. `tables.py` prints the table's rows
for our own models; the other methods in it are not run here.
"""

from __future__ import annotations

import copy
import dataclasses
import sys
import time

import data
import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from suffstat import Declared, LogOdds
from suffstat.logodds import sig
from suffstat.solve import LAMBDAS

RANK = 64


def total(messages):
    """Their sum, one at a time: a round-4 message is a dense matrix, and 67
    of them do not fit in memory."""
    out = None
    for m in messages:
        out = m if out is None else out + m
    return out


# ------------------------------------------------------------ the protocol
def protocol(schema, sites):
    return LogOdds(schema, rank=RANK, smoothing="shared").federate(sites,
                                                                  keep=False)


def whole_round4(model, sites):
    """The same model with every site's full matrix in round 4."""
    m = copy.copy(model)
    m.rank = None
    return m.solve4(total(m.round4(X, y) for X, y in sites))


def without_a_round(model, others):
    """A site leaves and nobody computes anything: its messages are
    subtracted, so what is left is the sum of the `others`' messages, each as
    it was sent, and the admitted pairs are kept. Not the refit: those
    messages were taken at points that included the leaver."""
    m, pairs = copy.copy(model), model.pairs_
    m.solve2(total(model.round2(X, y) for X, y in others))
    m.pairs_ = pairs
    m.solve3(total(model.round3(X, y) for X, y in others), reselect=False)
    return m.solve4(total(model.round4(X, y) for X, y in others))


def leave(fold, model, sites):
    """The largest hospital leaves: AUROC on the other hospitals' test rows,
    and how far the subtraction is from rerunning all four rounds."""
    sizes = [len(y) for _X, y in sites]
    i = int(np.argmax(sizes))
    others = sites[:i] + sites[i + 1:]
    kept = without_a_round(model, others)
    rerun = protocol(fold.schema, others)
    other = fold.site_te != fold.sites[i]
    X, y = fold.X[fold.te[other]], fold.y_te[other]
    full, kept_eta, rerun_eta = model.eta(X), kept.eta(X), rerun.eta(X)
    return {"leave_auroc": np.array([data.auroc(y, v) for v in
                                     (full, kept_eta, rerun_eta)]),
            "leave_share": (np.mean(np.abs(kept_eta - rerun_eta))
                            / np.mean(np.abs(full - rerun_eta))),
            "leave_overlap": (len(set(model.pairs_) & set(rerun.pairs_))
                              / len(model.pairs_))}


# ---------------------------------------------------------- the references
def averaged(models, counts, Z):
    """The sites' predictions averaged by their number of rows."""
    w = np.asarray(counts, float) / np.sum(counts)
    return sum(wi * m.predict(Z).ravel() for wi, m in zip(w, models))


def converged_logistic(design, X, y):
    """The logistic main effects of the same design, iterated to
    convergence on the pooled rows, the smoothing chosen by UBRE."""
    D, S = design.mains(X).tocsc(), design.main_penalty()
    n, w = D.shape
    ridge = 1e-12 * np.eye(w)

    def value(b, lam):
        eta = D @ b
        return (float(np.sum(y * eta - np.logaddexp(0.0, eta)))
                - 0.5 * lam * b @ S @ b)

    def curvature(b):
        mu = sig(D @ b)
        W = np.clip(mu * (1.0 - mu), 1e-10, None)
        return mu, (D.T @ sp.diags(W) @ D).toarray()

    b = np.zeros(w)
    b[0] = np.log(y.mean() / (1.0 - y.mean()))
    best = (np.inf, None)
    for lam in reversed(LAMBDAS):
        f = value(b, lam)
        for _ in range(100):
            mu, H = curvature(b)
            step = np.linalg.solve(H + lam * S + ridge,
                                   D.T @ (y - mu) - lam * (S @ b))
            t = 1.0
            for _half in range(40):
                new = value(b + t * step, lam)
                if new >= f - 1e-12 * abs(f):
                    break
                t *= 0.5
            b, f = b + t * step, new
            if np.max(np.abs(t * step)) < 1e-10:
                break
        mu, H = curvature(b)
        df = np.trace(np.linalg.solve(H + lam * S + ridge, H))
        mu = np.clip(mu, 1e-12, 1.0 - 1e-12)
        dev = -2.0 * np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu))
        if dev / n + 2.0 * df / n < best[0]:
            best = (dev / n + 2.0 * df / n, b.copy())
    return best[1]


def after_the_step(model, X, y):
    """The step that made the log-odds main effects, repeated at the same
    smoothing until it stops moving: the converged fit it is compared with."""
    D, S = model.design.mains(X).tocsc(), model.main_P()
    b = model.beta_
    for _ in range(40):
        eta = D @ b
        mu = sig(eta)
        W = mu * (1.0 - mu)
        new = np.linalg.solve((D.T @ sp.diags(W) @ D).toarray() + S
                              + 1e-12 * np.eye(D.shape[1]),
                              D.T @ (W * eta + y - mu))
        moved = float(np.max(np.abs(D @ (new - b))))
        b = new
        if moved < 1e-8:
            break
    return b


# ---------------------------------------------------------------- one fold
def one_fold(fold):
    """Held-out predictions of every arm: probabilities for the
    least-squares models, log-odds for the log-odds ones."""
    X, Z, tr, te, y = fold.X, fold.Z, fold.tr, fold.te, fold.y_tr
    where = [fold.site_tr == s for s in fold.sites]
    sites = [(X[tr[w]], y[w]) for w in where]
    counts = [int(w.sum()) for w in where]
    out = {}

    model = protocol(fold.schema, sites)
    mains = model.mains_                       # round 1's model
    out["round1"] = mains.scores(X[te]).ravel()
    out["round2"] = np.asarray(model.design.mains(X[te]) @ model.beta_)
    out["protocol"] = model.eta(X[te])
    out["whole_round4"] = whole_round4(model, sites).eta(X[te])
    out["converged"] = np.asarray(
        model.design.mains(X[te]) @ after_the_step(model, X[tr], y))

    pooled = data.data_read(Z[tr], y)
    out["pooled_data_read"] = pooled.predict(Z[te]).ravel()
    alone = [data.data_read(Z[tr[w]], y[w]) for w in where]
    out["local"] = np.zeros(len(te))
    for s, m in zip(fold.sites, alone):
        at = fold.site_te == s
        if at.any():
            out["local"][at] = m.predict(Z[te[at]]).ravel()
    out["local_averaged"] = averaged(alone, counts, Z[te])
    resid = y - mains.scores(X[tr]).ravel()
    extra = [data.data_read(Z[tr[w]], resid[w]) for w in where]
    out["mains_plus_averaged"] = out["round1"] + averaged(extra, counts,
                                                          Z[te])
    w = model.design.width
    info = {"pairs": len(model.pairs_), "cells": model.width_,
            "budget": model.budget_, "lambda_pairs": model.lambda_pairs_,
            #: numbers a site sends each round; the integer grid counts of
            #: round 1 are not in the paper's sizes
            "numbers": np.array([w * (w + 1) // 2 + w + 2,
                                 model.round2(*sites[0]).numbers,
                                 model.round3(*sites[0]).numbers,
                                 model.round4(*sites[0]).numbers]),
            "width": w,
            "averaged_width": np.array([len(m.beta_) for m in extra])}
    if fold.fed.name != "heart":
        out["pooled_logistic"] = np.asarray(
            model.design.mains(X[te])
            @ converged_logistic(model.design, X[tr], y))
        info.update(leave(fold, model, sites))
    return out, info


def exact_departures(fed_name="eicu67"):
    """Every hospital leaves round 1 in turn on the first fold: is the
    subtraction the refit, bit for bit, and what does each take?"""
    fold = data.federation(fed_name).fold(0)
    X, y = fold.X[fold.tr], fold.y_tr
    schema = dataclasses.replace(fold.schema, pairs="none")
    whole = Declared(schema, pairs=False).fit(X, y)
    same, secs = [], []
    for s in fold.sites:
        gone = fold.site_tr == s
        t0 = time.perf_counter()
        left = whole.unlearn(X[gone], y[gone])
        t1 = time.perf_counter()
        refit = Declared(schema, pairs=False).fit(X[~gone], y[~gone])
        secs.append((t1 - t0, time.perf_counter() - t1))
        same.append(np.array_equal(left.beta_m_, refit.beta_m_)
                    and left.statistic_.tobytes()
                    == refit.statistic_.tobytes())
    a, b = np.median(secs, 0)
    print(f"{sum(same)} of {len(same)} departures equal the refit bit for "
          f"bit; median {a:.3f} s to subtract, {b:.3f} s to refit")


def main(name, first=0, last=14):
    if name == "departures":
        return exact_departures()
    fed = data.federation(name)
    for k in range(int(first), int(last) + 1):
        if data.saved(name, "arms", k).exists():
            continue
        t0 = time.time()
        fold = fed.fold(k)
        out, info = one_fold(fold)
        data.save(name, "arms", k, te=fold.te, **out,
                  **{f"info_{a}": v for a, v in info.items()})
        if name == "heart":
            #: the log-odds arms as probabilities, for the 0.5 threshold
            got = {a: data.flamby_accuracy(
                fold.y_te, sig(v) if a in LOG_ODDS else v, fold.site_te)
                for a, v in out.items()}
        else:
            got = {a: data.auroc(fold.y_te, v) for a, v in out.items()}
        print(f"{name} fold {k}: " + "  ".join(
            f"{a} {got[a]:.4f}" for a in ("round1", "round2", "protocol",
                                          "pooled_data_read"))
            + f"  pairs {info['pairs']}  ({time.time() - t0:.0f} s)",
            flush=True)


#: arms saved on the log-odds scale
LOG_ODDS = ("round2", "protocol", "whole_round4", "converged",
            "pooled_logistic")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    #: one thread: the solves are small, and the last digits of a BLAS solve
    #: depend on the thread count
    with threadpool_limits(1):
        main(*sys.argv[1:])
