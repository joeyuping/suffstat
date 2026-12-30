"""Table 3: TabArena-Lite, the first outer split of 51 datasets.

    python reproduce/tabarena_lite.py run      (hours; downloads the datasets
                                                and the published results)
    python reproduce/tabarena_lite.py table [results_per_split.csv]

Needs `tabarena` with AutoGluon, from https://github.com/autogluon/tabarena.
Every published result is TabArena's own; only our three models are fitted.
TabArena keeps adding and revising results, so a rival's row can move.
"""

from __future__ import annotations

import json
import os
import sys

import data
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = data.RESULTS / "tabarena"
LOG = OUT / "fits.jsonl"
PREFIX = "[ours] "
LEAST_SQUARES, MAINS, LOG_ODDS = (f"{PREFIX}{k} (default)" for k in (
    "SuffStatLS", "SuffStatMain", "SuffStatLO"))
FAMILIES = ("binary", "multiclass", "regression")
RIVALS = (("EBM (default)", "EBM default"),
          ("EBM (tuned + ensemble)", "EBM tuned + ensembled"),
          ("CAT (default)", "CatBoost default"),
          ("TA-APLR (default)", "APLR default"),
          ("LR (default)", "logistic/linear default"),
          (MAINS, "ours, main effects only"),
          (LEAST_SQUARES, "ours, least squares"))


def run():
    import tabarena_models as models
    from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
    from tabarena.contexts import TabArenaContext
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["SUFFSTAT_FIT_LOG"] = str(LOG)
    context = TabArenaContext()

    def fit(classes, tag, **build):
        jobs = TabArenaV0pt1ExperimentBundle(models=[
            (c.config_generator(), 0) for c in classes]).build_experiments()
        context.build_and_run_jobs(jobs, expname=str(OUT / tag),
                                   subset="lite", new_result_prefix=PREFIX,
                                   debug_mode=True, **build)
    fit([models.LeastSquaresModel, models.MainEffectsModel], "all")
    context.compare(output_dir=OUT / "eval", plot=False)
    r = pd.read_csv(OUT / "eval" / "results_per_split.csv")
    binary = sorted(r[(r.problem_type == "binary") & (r.fold == 0)
                      & (r.method == LEAST_SQUARES)].dataset.unique())
    fit([models.LogOddsModel], "binary",
        build_kwargs={"dataset_names": binary})
    context.compare(output_dir=OUT / "eval", plot=False)
    table()


def table(path=OUT / "eval" / "results_per_split.csv"):
    r = pd.read_csv(path)
    r = r[r.fold == 0]
    family = r.drop_duplicates("dataset").set_index("dataset").problem_type
    imputed = r.get("imputed", pd.Series(False, r.index)).fillna(False)
    error = r[~imputed.astype(bool)].pivot_table(
        index="dataset", columns="method", values="metric_error")
    ours = error[LEAST_SQUARES].where(family != "binary", error[LOG_ODDS])
    print("Table 3: our error relative to each rival's (positive: ours is "
          "worse)\n")
    for method, label in RIVALS:
        line = f"  {label:<26}"
        for f in FAMILIES:
            if method == LEAST_SQUARES and f != "binary":
                continue
            rival = error[method][family == f].dropna()
            d = (ours[rival.index] - rival) / rival
            if d.isna().any():
                raise SystemExit("no result of ours on "
                                 f"{list(d.index[d.isna()])}")
            line += (f" {f} ({len(d)}) {100 * d.median():+6.1f}%  wins "
                     f"{int((d < 0).sum()):2d}  p "
                     f"{wilcoxon(d).pvalue:.2g} ;")
        print(line)
    ebm = error["EBM (default)"]
    d = (ours - ebm) / ebm
    print(f"\n  within 3% of EBM's error or below it on "
          f"{int((d <= 0.03).sum())} of {len(d)}; more than twice it on "
          f"{', '.join(d.index[d > 1])}")
    print(error.loc[["APSFailure", "churn"],
                    [LEAST_SQUARES, LOG_ODDS, "EBM (default)"]].round(3)
          .to_string())
    if LOG.exists():
        costs()


def costs():
    """Time and size of every fit; TabArena's warm-up fits are left out."""
    fits = pd.DataFrame(json.loads(s) for s in LOG.read_text().splitlines())
    fits = fits[~fits.path.str.contains("warmup")]
    for key, label in (("SuffStatLS", "least squares"),
                       ("SuffStatLO", "log-odds")):
        f = fits[fits.model == key]
        print(f"\n  {label}: {len(f)} fits, median {f.seconds.median():.2f} s,"
              f" at most {f.seconds.max():.0f} s; median {f.pairs.median():.0f}"
              " pairs")
        if key == "SuffStatLO":
            print(f"    pairs switched off in {int(f.off.sum())}")
            continue
        for part in ("scoring", "statistic"):
            share = f[part] / f.raw
            print(f"    {part}: median {f[part].median():.0f} numbers, "
                  f"{share.median():.3g} times the raw data, at most "
                  f"{share.max():.3g}")
    m = fits[fits.model == "SuffStatMain"]
    share = m.statistic / m.raw
    print(f"    the main effects' statistic: median {share.median():.2f} "
          f"times, at most {np.max(share):.1f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:2] == ["table"]:
        table(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
