"""Print Table 1 and the numbers the text reads from the same runs.

    python reproduce/tables.py

Uses whatever `federation.py` and `networks.py` have finished; a federation
with fewer than 15 folds is left out.
"""

from __future__ import annotations

import data
import numpy as np
from federation import LOG_ODDS
from scipy.stats import wilcoxon

from suffstat.logodds import sig

#: label, rounds, the arm in the saved files
ROWS = (("not federated", None, None),
        ("data-read model, pooled rows", "--", "pooled_data_read"),
        ("logistic main effects, pooled rows", "--", "pooled_logistic"),
        ("XGBoost, pooled rows", "--", "xgboost"),
        ("each hospital alone", "0", "local"),
        ("the protocol", None, None),
        ("round 1: least-squares main effects", "1", "round1"),
        ("rounds 1-2: log-odds main effects", "2", "round2"),
        ("rounds 1-4: with pairs", "4", "protocol"),
        ("alternatives", None, None),
        ("local models averaged by count", "1", "local_averaged"),
        ("main effects + averaged site models", "2", "mains_plus_averaged"),
        ("FedAvg, declared ranges", "15", "fedavg"),
        ("FedPer, declared ranges", "15", "fedper"),
        ("FENDA-FL, declared ranges", "15", "fenda"),
        ("FENDA-FL, per-hospital scaling", "15", "fenda_site_scaled"),
        ("FedLap-Cov, declared ranges", "20", "fedlap_cov"))
#: Table 1 as printed: Fed-Heart accuracy, eICU-15 and eICU-67 AUROC
PAPER = {"pooled_data_read": (.8087, .8449, .8509),
         "pooled_logistic": (None, .8494, .8551),
         "xgboost": (None, .8286, .8365), "local": (.8364, .7993, .7698),
         "round1": (.8285, .8475, .8503), "round2": (.8257, .8515, .8559),
         "protocol": (.8257, .8566, .8591),
         "local_averaged": (.7901, .8461, .8381),
         "mains_plus_averaged": (.8325, .8484, .8503),
         "fedavg": (.7827, .8217, .8175), "fedper": (.8314, .8083, .7962),
         "fenda": (.8265, .7823, .7411),
         "fenda_site_scaled": (.8344, .7699, .7358),
         "fedlap_cov": (.7921, None, None)}


def runs(name):
    """`(federation, [fold's arrays])`, or `None` when a fold is missing."""
    out = []
    for k in range(15):
        r = {}
        for part in ("arms", "networks"):
            p = data.saved(name, part, k)
            if p.exists():
                r.update(np.load(p))
        if "protocol" not in r:
            return None
        out.append(r)
    both = [set(r) for r in out]
    arms = set.intersection(*both)
    return data.federation(name), [{a: r[a] for a in arms} for r in out]


def rows_of(v):
    """Predictions as `(runs, rows)`; a method trained once has one run."""
    return np.atleast_2d(v)


def by_fold(fed, folds, arm, score):
    """One score a fold; a method trained several times is scored run by
    run, then averaged."""
    return np.array([np.mean([score(fed.y[r["te"]], p, fed.site[r["te"]])
                              for p in rows_of(r[arm])]) for r in folds])


def out_of_fold(fed, folds, arm):
    """`[repeat]` of `(runs, rows)`: every row's held-out prediction."""
    out = []
    for i in range(0, 15, 5):
        full = np.full((len(rows_of(folds[i][arm])), len(fed.y)), np.nan)
        for r in folds[i:i + 5]:
            full[:, r["te"]] = rows_of(r[arm])
        out.append(full)
    return out


def mean_auroc(y, P):
    return float(np.mean([data.auroc(y, p) for p in P]))


def overall(fed, folds, arm):
    return np.mean([mean_auroc(fed.y, P)
                    for P in out_of_fold(fed, folds, arm)])


def by_hospital(fed, folds, arm):
    """AUROC of every hospital in every repeat."""
    return np.array([mean_auroc(fed.y[fed.site == s], P[:, fed.site == s])
                     for P in out_of_fold(fed, folds, arm)
                     for s in np.unique(fed.site)
                     if len(np.unique(fed.y[fed.site == s])) == 2])


def compare(label, a, b, side="two-sided"):
    d = a - b
    p = wilcoxon(d, alternative=side).pvalue if np.any(d) else 1.0
    print(f"  {label:<46} {d.mean():+.4f}  ahead {int((d > 0).sum())} of "
          f"{len(d)}  p {p:.2g}")


def column(name, folds, fed, arm):
    if arm not in folds[0]:
        return None
    if name != "heart":
        return overall(fed, folds, arm)
    return accuracy(fed, folds, arm).mean()


def accuracy(fed, folds, arm):
    to = sig if arm in LOG_ODDS else np.asarray
    return by_fold(fed, folds, arm,
                   lambda y, p, s: data.flamby_accuracy(y, to(p), s))


def table(got):
    print("Table 1 (here / in the paper)")
    print(f"{'':<38}{'rounds':>7}" + "".join(f"{n:>18}" for n in
                                             data.FEDERATIONS))
    for label, rounds, arm in ROWS:
        if arm is None:
            print(f" {label}")
            continue
        cells = ""
        for i, name in enumerate(data.FEDERATIONS):
            v = got.get(name) and column(name, got[name][1], got[name][0],
                                         arm)
            here = "-" if v is None else f"{v:.4f}"
            want = PAPER[arm][i]
            cells += f"{here + ' / ' + (f'{want:.4f}' if want else '-'):>18}"
        print(f"  {label:<36}{rounds:>7}{cells}")


def heart_text(fed, folds):
    print("\nFed-Heart")
    off = sum(not np.isfinite(r["info_lambda_pairs"]) for r in folds)
    print(f"  the pairs are switched off on {off} of 15 folds")
    a = accuracy(fed, folds, "protocol")
    for arm in ("mains_plus_averaged", "fenda", "fedper",
                "fenda_site_scaled", "fedavg", "fedlap_cov"):
        if arm in folds[0]:
            compare(f"accuracy against {arm}", a, accuracy(fed, folds, arm))

    def auc(y, p, _s):
        return data.auroc(y, p)
    print("  AUROC a fold: " + ", ".join(
        f"{arm} {by_fold(fed, folds, arm, auc).mean():.4f}"
        for arm in ("protocol", "round1")))


def eicu_text(name, fed, folds):
    print(f"\n{name}")

    def auc(arm):
        return by_fold(fed, folds, arm, lambda y, p, _s: data.auroc(y, p))
    print(" AUROC a fold")
    compare("round 2 over round 1", auc("round2"), auc("round1"))
    compare("the pairs over round 2, one-sided", auc("protocol"),
            auc("round2"), "greater")
    compare("rank 64 replaced by whole matrices", auc("whole_round4"),
            auc("protocol"))
    if "ebm" in folds[0]:
        compare("the protocol against EBM", auc("protocol"), auc("ebm"))
        compare("the protocol against EBM's main effects", auc("protocol"),
                auc("ebm_main"))
    print(" AUROC a hospital and repeat")
    ours = by_hospital(fed, folds, "protocol")
    for arm in ("mains_plus_averaged", "fenda", "fedper", "fedavg"):
        if arm in folds[0]:
            compare(f"the protocol against {arm}", ours,
                    by_hospital(fed, folds, arm))

    def info(k, f=np.median):
        return f([r[f"info_{k}"] for r in folds])
    print(f" pairs admitted {info('pairs'):.0f}, cells {info('cells'):.0f} "
          f"of {info('budget'):.0f} (medians)")
    lv = np.array([r["info_leave_auroc"] for r in folds])
    print(" the largest hospital leaves: AUROC of the subtraction minus the "
          f"rerun {np.mean(lv[:, 1] - lv[:, 2]):+.4f};\n   it stays a median "
          f"{100 * info('leave_share'):.0f}% (at most "
          f"{100 * info('leave_share', np.max):.0f}%) as far from the rerun "
          f"as the model\n   that still includes it; the rerun keeps a "
          f"median {100 * info('leave_overlap'):.0f}% of the pairs")


def main():
    got = {n: r for n in data.FEDERATIONS if (r := runs(n))}
    table(got)
    if "heart" in got:
        heart_text(*got["heart"])
    for n in ("eicu15", "eicu67"):
        if n in got:
            eicu_text(n, *got[n])


if __name__ == "__main__":
    main()
