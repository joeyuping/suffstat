# Reproducing the paper

These scripts rebuild what *Fit by Counting: Interpretable and Federated
Additive Models from Sufficient Statistics* reports **about its own models**,
from the public library. The methods it is compared with are not run here:
their settings are in the paper. There are no data and no results.

```bash
pip install -e ".[reproduce]"
```

| In the paper | Command | Time |
|---|---|---|
| Table 1, our models | `federation.py heart`, `eicu15`, `eicu67` | 2 min, 40 min, 90 min |
| Table 1 printed, and the federation text | `tables.py` | 1 min |
| What the messages reveal | `privacy.py eicu15`, `eicu67` | 1 min, 10 min |
| A hospital leaves round 1 | `federation.py departures` | 1 min |
| Table 2, our rankings | `pair_ranking.py`, then `pair_ranking.py table` | 75 min |
| Table 3 and the costs of a fit | `tabarena_lite.py run` | hours |
| What a round costs | `message_sizes.py sizes`, `message_sizes.py compressed eicu15`, `eicu67` | 4 min, 15 min |
| Figure 1 and the readings of Bike Sharing | `bike.py` | 5 min |
| What the lattice costs | `grid_cost.py` | 15 min |

Run each as `python reproduce/<command>`. Times are for a laptop with 4 cores
and 8 GB. `federation.py` and `pair_ranking.py` save every fold and resume
where they stopped.

## Data

- **Fed-Heart-Disease, Bike Sharing** and the ten datasets of `grid_cost.py`
  are downloaded on first use, from UCI and OpenML.
- **eICU** needs credentialed access through
  [PhysioNet](https://physionet.org/content/eicu-crd/2.0/). Put
  `patient.csv.gz`, `apacheApsVar.csv.gz` and `hospital.csv.gz` in one folder
  and name it:

  ```bash
  export EICU_DIR=/path/to/eicu-crd/2.0
  ```

- **TabArena** downloads its own datasets and published results. Install it
  from [its repository](https://github.com/autogluon/tabarena).

Everything is kept in `reproduce/data/` and `reproduce/results/`, which git
ignores. The saved predictions are one number a patient: under eICU's data use
agreement they stay with you.

## How close to expect

- **Our models** repeat the paper's predictions to the last printed digit.
- **TabArena** publishes the other methods' scores, which Table 3 reads, and
  revises them, so those rows can move.

## Not covered

Every method that is not ours: the federated networks, EBM, XGBoost and
FedLap-Cov. The text also quotes a few numbers from side experiments that these
scripts do not run: the fresh folds of the converged fit; the per-hospital
intercept, the extra columns and the differentially private runs on Fed-Heart;
the comparison in which each pair had its own smoothing; the size of the full
pair statistic and the fit of pairs one at a time; and TabArena's Elo, which its
own `compare` prints.
