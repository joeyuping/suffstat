# Reproducing the paper

These scripts rebuild the tables, the figure and the measured numbers of
*Fit by Counting: Interpretable and Federated Additive Models from Sufficient
Statistics* from the public library. They contain no data and no results.

```bash
pip install -e ".[reproduce]"
```

| In the paper | Command | Time |
|---|---|---|
| Table 1, the protocol and its references | `federation.py heart`, `eicu15`, `eicu67` | 2 min, 40 min, 90 min |
| Table 1, the federated rivals | `networks.py heart`, `eicu15`, `eicu67` | 6 min, 5 min, 40 min |
| Table 1 printed, and the federation text | `tables.py` | 1 min |
| A hospital leaves round 1 | `federation.py departures` | 1 min |
| Table 2 | `pair_ranking.py`, then `pair_ranking.py table` | 75 min |
| Table 3 and the costs of a fit | `tabarena_lite.py run` | hours |
| What a round costs | `message_sizes.py sizes`, `message_sizes.py compressed eicu15`, `eicu67` | 4 min, 15 min |
| Figure 1 and the readings of Bike Sharing | `bike.py` | 5 min |
| What the lattice costs | `grid_cost.py` | 15 min |

Run each as `python reproduce/<command>`. Times are for a laptop with 4 cores
and 8 GB. `federation.py`, `networks.py` and `pair_ranking.py` save every fold
and resume where they stopped.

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
- **The networks** are trained in 32-bit arithmetic, so another machine or
  PyTorch version can move single predictions and the fourth decimal of a
  score. `tables.py` prints each score beside the paper's.
- **TabArena** revises its published results, so a rival's row in Table 3 can
  move.

## Not covered

The text also quotes a few numbers from side experiments that these scripts do
not run: the per-hospital intercept, the extra columns and the differentially
private runs on Fed-Heart; the check against the rivals' published scores on
FLamby's own split; the comparison in which each pair had its own smoothing;
the size of the full pair statistic and the fit of pairs one at a time; and
TabArena's Elo, which its own `compare` prints.
