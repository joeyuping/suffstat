# suffstat

Additive models with pair interactions, fitted from **exact sufficient
statistics**. A model is one curve per variable plus surfaces for selected
pairs, and it is fitted from sums over the rows and nothing else. On a
declared grid of numbers those sums are exact, which gives three properties
that a model fitted by iterating over the data does not have:

- **Reproducible.** The same rows in any order give the same sums, bit for bit.
- **Mergeable.** Two sites' sums add to the sums of the pooled rows.
- **Unlearnable.** Subtracting a record's sums leaves those of the rest.

The curves and surfaces of a fitted `Additive` can be read one by one, each with
an interval computed from the same sums.

This is the library behind *Fit by Counting: Interpretable and Federated
Additive Models from Sufficient Statistics* (Y. P. Chang and S.-N. Yu).

## Install

```bash
pip install git+https://github.com/joeyuping/suffstat
```

Python 3.11 or later, with NumPy and SciPy.

## Which model

| | Use it for | Where the columns come from |
|---|---|---|
| `Additive` | one dataset; regression, or classification by least squares | read from the rows |
| `Declared` | sites that fit apart and merge exactly | declared in a `Schema` |
| `LogOdds` | a binary target on the log-odds scale, on one site or federated in four rounds | declared in a `Schema` |

## One dataset

```python
import numpy as np
from suffstat import Additive, Terms, declared_range, diagnose

rng = np.random.default_rng(0)
X = rng.normal(size=(5000, 4))
y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 0.3, 5000)

model = Additive(feature_range=declared_range(X),
                 target_range=declared_range(y), clamp=True).fit(X, y)
model.pairs_[0]                            # (1, 2): the interaction, ranked first

terms = Terms(model, X, ["a", "b", "c", "d"])
value, se = terms.read(X[:5], ["a"])       # the curve of `a` at five rows
value, se = terms.read(X[:5], [("b", "c")])

print(diagnose(model, X, y, names=["a", "b", "c", "d"]).text)

smaller = model.unlearn(X[:100], y[:100])  # as if never counted
```

One `feature_range` covers every column, so standardise the columns first
when their units differ. Missing values (`nan`) are allowed and get a level
of their own.

## Sites that merge

Every column is fixed by the schema before any row is read, so nothing has
to be exchanged first.

```python
from suffstat import Declared, Schema, Var

schema = Schema(
    vars=(Var.continuous(0, 120, missing=True),     # age, years
          Var.continuous(20, 250),                  # heart rate
          Var.nominal([0, 1])),                     # sex
    target_range=(0, 1))

a = Declared(schema).fit(X_a, y_a)                  # at hospital A
b = Declared(schema).fit(X_b, y_b)                  # at hospital B
both = a.merge(b)                                   # the fit on the pooled rows, exactly
```

Write the ranges from the measurement: a sensor's limits or a clinical range.
`Schema.from_data` reads them from one dataset, for use on that dataset alone.

## A federation

```python
from suffstat import LogOdds

model = LogOdds(schema, rank=64, smoothing="shared")
model.federate([(X_a, y_a), (X_b, y_b)])
risk = model.scores(X_new)                          # P(y = 1)
```

`federate` simulates the protocol in one process. In a deployment each site
runs `round1` to `round4` on its own rows and sends the message it returns;
the coordinator adds the messages and runs `solve1` to `solve4`.
`smoothing="shared"` is the model the paper reports; the default, `"term"`,
gives every variable its own smoothing strength.

## What is and is not exact

- The sums of `Additive` and `Declared`, and round 1 of `LogOdds`, are exact.
- `Additive` reads its knots and pairs from the rows. Merging and unlearning
  are exact **for that design**, which is not re-chosen.
- Rounds 2 and 3 of `LogOdds` are sums, equal to the pooled ones up to
  floating-point rounding. Round 4 with a `rank` is an approximation.
- Solving for the coefficients uses BLAS, so they can differ in the last
  digits between machines or thread counts even when the sums are identical.
- `Terms`, `Posterior` and `diagnose` read an `Additive` with one target. They do
  not read `Declared` or `LogOdds` models.
- **Sums are not anonymous.** A column active in one record gives that record
  and its outcome away. Sum the messages under secure aggregation and keep a
  minimum count behind every column; `reproduce/privacy.py` shows both the
  attack and the remedy.

## Reproducing the paper

[`reproduce/`](reproduce/README.md) holds the scripts behind what the paper
reports about these models; the methods it compares them with are not
included. They download the public datasets; eICU has to be
obtained from PhysioNet. No data is shipped.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

MIT
