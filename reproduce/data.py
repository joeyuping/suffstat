"""The paper's datasets, folds and scores.

Nothing is shipped here. Fed-Heart-Disease and Bike Sharing are downloaded
on first use. eICU has to be obtained from PhysioNet
(https://physionet.org/content/eicu-crd/2.0/, credentialed access); point
`EICU_DIR` at the folder that holds these three files:

    patient.csv.gz  apacheApsVar.csv.gz  hospital.csv.gz

Files are kept in `reproduce/data/`, or in the folder `SUFFSTAT_DATA` names.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from suffstat import Additive, Schema, Var, declared_range
from suffstat.kinds import kind_of

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SUFFSTAT_DATA", HERE / "data"))
RESULTS = Path(os.environ.get("SUFFSTAT_RESULTS", HERE / "results"))

FEDERATIONS = ("heart", "eicu15", "eicu67")
#: eICU is read as a sample of this many stays
SAMPLE = 20_000
#: a hospital joins the federation with at least this many sampled stays
MIN_STAYS = {"eicu15": 300, "eicu67": 100}


# ------------------------------------------------------- Fed-Heart-Disease
HEART_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
             "heart-disease/processed.{}.data")
HEART_FILES = {"cleveland": "2d91a8ff69cfd9616aa47b59d6f843db",
               "hungarian": "22e96bee155b5973568101c93b3705f6",
               "switzerland": "9a87f7577310b3917730d06ba9349e20",
               "va": "4249d03ca7711e84f4444768c9426170"}
HEART_COLUMNS = {0: "age", 1: "sex", 3: "trestbps", 4: "chol", 5: "fbs",
                 7: "thalach", 8: "exang", 9: "oldpeak"}
#: clinical limits, declared before any row is read
HEART_RANGES = {"age": (18, 100), "trestbps": (0, 250), "chol": (0, 700),
                "thalach": (40, 250), "oldpeak": (-3, 7)}


def _heart():
    """FLamby's Fed-Heart-Disease: its four centres, its columns, and its
    rule of dropping every patient with a missing value."""
    parts, labels, centres = [], [], []
    for c, (name, md5) in enumerate(HEART_FILES.items()):
        path = DATA / "heart_disease" / f"processed.{name}.data"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(HEART_URL.format(name), path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise ValueError(f"{path} is not the file FLamby uses")
        d = pd.read_csv(path, header=None).replace("?", np.nan)
        d = d.drop(columns=[10, 11, 12]).dropna().apply(pd.to_numeric)
        parts.append(d.iloc[:, :-1])
        labels.append((d.iloc[:, -1] > 0).to_numpy(float))
        centres.append(np.full(len(d), c))
    X = pd.get_dummies(pd.concat(parts, ignore_index=True), columns=[2, 6],
                       drop_first=True)
    names = [HEART_COLUMNS[c] if c in HEART_COLUMNS else
             str(c).replace("2_", "cp=", 1) if str(c).startswith("2_") else
             str(c).replace("6_", "restecg=", 1) for c in X.columns]
    return (X.to_numpy(float), np.concatenate(labels),
            np.concatenate(centres), names)


# -------------------------------------------------------------------- eICU
#: APACHE's physiology from the first day; -1 is eICU's code for missing
APS = ["intubated", "vent", "dialysis", "eyes", "motor", "verbal", "meds",
       "urine", "wbc", "temperature", "respiratoryrate", "sodium",
       "heartrate", "meanbp", "ph", "hematocrit", "creatinine", "albumin",
       "pao2", "pco2", "bun", "glucose", "bilirubin", "fio2"]


def eicu_stays(folder):
    """One row a stay with APACHE variables, a known age and a known
    outcome, ordered by stay."""
    folder = Path(folder)
    pat = pd.read_csv(folder / "patient.csv.gz", usecols=[
        "patientunitstayid", "gender", "age", "hospitalid",
        "hospitaldischargestatus"], dtype={"age": str})
    pat = pat.dropna(subset=["hospitaldischargestatus", "age"])
    aps = pd.read_csv(folder / "apacheApsVar.csv.gz",
                      usecols=["patientunitstayid"] + APS)
    hos = pd.read_csv(folder / "hospital.csv.gz")
    d = (pat.merge(aps, on="patientunitstayid")
         .merge(hos, on="hospitalid", how="left")
         .sort_values("patientunitstayid", ignore_index=True))
    out = pd.DataFrame({
        "hospitalid": d["hospitalid"],
        "mortality": (d["hospitaldischargestatus"] == "Expired").astype(float),
        "is_male": (d["gender"] == "Male").astype(float),
        #: ages above 89 are recorded as "> 89"
        "age": pd.to_numeric(d["age"].replace("> 89", "90")),
        "numbedscategory": d["numbedscategory"],
        "teachingstatus": (d["teachingstatus"].astype(str).str.lower()
                           .str[0] == "t").astype(float),
        "region": d["region"]})
    for c in APS:
        out[c] = d[c].astype(float).where(d[c] != -1)
    return out


def eicu_matrix(d):
    """`(X, y, hospital, names)`: a categorical column one-hot, a missing
    value at the median with an indicator beside it when over 1% are
    missing. All 56 columns are built on every stay, then sampled."""
    cols, names = [], []
    for c in d.columns:
        if c in ("hospitalid", "mortality"):
            continue
        if not pd.api.types.is_numeric_dtype(d[c]):
            for level in sorted(d[c].dropna().unique()):
                cols.append((d[c] == level).to_numpy(float))
                names.append(f"{c}={level}")
            continue
        v = d[c].to_numpy(float)
        gone = np.isnan(v)
        if gone.any():
            v = np.where(gone, np.nanmedian(v), v)
            if gone.mean() > 0.01:
                cols.append(gone.astype(float))
                names.append(f"{c}_missing")
        cols.append(v)
        names.append(c)
    X, y = np.column_stack(cols), d["mortality"].to_numpy(float)
    h = d["hospitalid"].to_numpy()
    if len(y) > SAMPLE:
        k = np.random.default_rng(0).choice(len(y), SAMPLE, replace=False)
        X, y, h = X[k], y[k], h[k]
    return X, y, h, names


def _eicu():
    path = DATA / "eicu.npz"
    if not path.exists():
        folder = os.environ.get("EICU_DIR")
        if not folder:
            raise SystemExit("set EICU_DIR to your copy of eICU-CRD 2.0 (see "
                             "reproduce/README.md)")
        X, y, h, names = eicu_matrix(eicu_stays(folder))
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=X, y=y, hospital=h, names=names)
    d = np.load(path)
    return d["X"], d["y"], d["hospital"], [str(n) for n in d["names"]]


# ------------------------------------------------------------------ OpenML
def openml(name, version="active", classes=False):
    """`(X, y, names)` of a public dataset: a categorical column one-hot, its
    columns named `variable=level`; `classes` codes the target 0, 1, ..."""
    path = DATA / f"openml_{name}.npz"
    if not path.exists():
        from sklearn.datasets import fetch_openml
        d = fetch_openml(name, version=version, as_frame=True, parser="auto")
        cols, names = [], []
        for c in d.data.columns:
            s = d.data[c]
            if s.dtype.kind in "ifb":
                cols.append(s.to_numpy(float)[:, None])
                names.append(str(c))
                continue
            one = pd.get_dummies(s, dummy_na=not classes)
            cols.append(one.to_numpy(float))
            names += [f"{c}=NA" if pd.isna(v) else f"{c}={v}"
                      for v in one.columns]
        X = np.hstack(cols)
        y = (pd.Categorical(d.target).codes.astype(float) if classes
             else pd.to_numeric(d.target.astype(str), errors="coerce")
             .to_numpy(float))
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=X[ok], y=y[ok], names=names)
    d = np.load(path)
    return d["X"], d["y"], [str(n) for n in d["names"]]


def bike():
    X, y, names = openml("Bike_Sharing_Demand", 2)
    if len(y) != 17379:
        raise ValueError(f"expected 17,379 hours, got {len(y):,}")
    return X, y, names


# ------------------------------------------------------------- federations
@dataclass
class Federation:
    """The rows of every site, `site[i]` the site of row `i`."""
    name: str
    X: np.ndarray
    y: np.ndarray
    site: np.ndarray
    names: list

    def folds(self):
        """`(training rows, test rows)` for 5 folds x 3 repeats, of the
        pooled rows."""
        out = []
        for seed in (0, 1, 2):
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            out += list(cv.split(self.X, self.y))
        return out

    def fold(self, k):
        return Fold(self, *self.folds()[k])


def federation(name):
    if name == "heart":
        return Federation(name, *_heart())
    X, y, h, names = _eicu()
    ids, n = np.unique(h, return_counts=True)
    keep = np.isin(h, ids[n >= MIN_STAYS[name]])
    site = np.unique(h[keep], return_inverse=True)[1]
    return Federation(name, X[keep], y[keep], site, names)


class Fold:
    """One split under declared ranges.

    `X` holds the values clipped to their range, `Z` the same scaled to
    [-1, 1] by the range, `schema` the declared design. Fed-Heart's ranges
    are clinical limits. eICU publishes none, so there they are emulated
    from the fold's training rows. The levels of a discrete variable are its
    code book.
    """

    def __init__(self, fed, tr, te):
        self.fed, self.tr, self.te = fed, tr, te
        X, y = fed.X, fed.y
        kinds = [kind_of(np.unique(X[:, j])) for j in range(X.shape[1])]
        lo, hi = X.min(0), X.max(0)
        cont = np.array([k == "continuous" for k in kinds])
        if fed.name == "heart":
            for j, n in enumerate(fed.names):
                if n in HEART_RANGES:
                    (lo[j], hi[j]), cont[j] = HEART_RANGES[n], True
        else:
            lo[cont], hi[cont] = X[tr][:, cont].min(0), X[tr][:, cont].max(0)
        self.X = np.where(cont, np.clip(X, lo, hi), X)
        self.Z = (2.0 * (self.X - lo) / np.where(hi > lo, hi - lo, 1.0)) - 1.0
        out = []
        for j, kind in enumerate(kinds):
            if cont[j] and hi[j] > lo[j]:
                out.append(Var.continuous(lo[j], hi[j]))
            else:
                levels = np.unique(self.X[:, j])
                out.append(Var.ordinal(levels) if kind == "ordinal"
                           else Var.nominal(levels))
        self.schema = Schema(tuple(out), (0.0, 1.0))
        self.y_tr, self.y_te = y[tr], y[te]
        self.site_tr, self.site_te = fed.site[tr], fed.site[te]
        self.sites = np.unique(self.site_tr)

    def standardised(self):
        """Columns at the training rows' mean 0 and variance 1."""
        X, tr = self.fed.X, self.tr
        sd = X[tr].std(0)
        return (X - X[tr].mean(0)) / np.where(sd > 1e-9, sd, 1.0)

    def standardised_by_site(self):
        """Each site's columns at its own training rows' mean and spread."""
        X, Z = self.fed.X, np.empty_like(self.fed.X)
        for s in self.sites:
            t = self.tr[self.site_tr == s]
            Z[self.fed.site == s] = (
                (X[self.fed.site == s] - X[t].mean(0))
                / (X[t].std(0, ddof=1) + 1e-9))
        return Z


def data_read(Z, y):
    """The data-read model of one site, its ranges read from its rows."""
    return Additive(feature_range=declared_range(Z),
                    target_range=declared_range(y)).fit(Z, y)


# ------------------------------------------------------------------ scores
def auroc(y, p):
    return float(roc_auc_score(y, p))


def flamby_accuracy(y, p, site):
    """FLamby's metric: accuracy at 0.5, averaged over the sites."""
    return float(np.mean([np.mean((p[site == s] > 0.5) == (y[site == s] == 1))
                          for s in np.unique(site)]))


# --------------------------------------------------------- saved predictions
def saved(fed, part, k):
    return RESULTS / fed / f"{part}_{k:02d}.npz"


def save(fed, part, k, **arrays):
    """Held-out predictions of one fold. They are per patient, so keep
    `reproduce/results/` to yourself; it is ignored by git."""
    path = saved(fed, part, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
