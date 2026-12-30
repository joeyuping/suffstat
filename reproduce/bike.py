"""Figure 1 and the readings of Bike Sharing in the text.

    python reproduce/bike.py

One data-read model of every hour. Prints each reading and writes
`reproduce/results/bike_terms.pdf`. About three minutes and 3 GB.
"""

from __future__ import annotations

import data
import numpy as np
from scipy.linalg import cho_solve
from threadpoolctl import threadpool_limits

from suffstat import Additive, Terms, declared_range, diagnose
from suffstat.terms import group_of

Z95 = 1.96


class Reading:
    """The fitted model in the data's units: hours, degrees, rentals."""

    def __init__(self, X, y, names):
        self.X, self.y, self.names = X, y, names
        self.mu, sd = X.mean(0), X.std(0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        self.y_mean, self.unit = float(y.mean()), float(y.std())
        self.Z = (X - self.mu) / self.sd
        self.t = (y - self.y_mean) / self.unit
        self.model = Additive(feature_range=declared_range(self.Z),
                              target_range=declared_range(self.t),
                              clamp=True).fit(self.Z, self.t)
        self.terms = Terms(self.model, self.Z, names)
        self.typical = np.median(X, axis=0)

    def column(self, g):
        return self.X[:, self.names.index(g)]

    def rows(self, settings):
        """A typical hour with some variables set, as `{variable: value}`."""
        out = np.tile(self.typical, (len(settings), 1))
        for r, s in enumerate(settings):
            for g, v in s.items():
                for j, n in enumerate(self.names):
                    if n == g:
                        out[r, j] = v
                    elif group_of(n) == g:
                        out[r, j] = float(n == f"{g}={v}")
        return (out - self.mu) / self.sd

    def weights(self, settings, terms):
        return self.terms.weights(self.rows(settings), terms)

    def value(self, w):
        """`(value, 95% half-width)` in rentals of the weights `w`."""
        v, se = self.terms.value_se(w)
        return self.unit * v, Z95 * self.unit * se

    def contrast(self, w):
        v, half = self.value(w)
        return float(v[0]), float(half[0])

    def read(self, settings, terms):
        return self.value(self.weights(settings, terms))

    def change(self, g, a, b):
        """The weights of curve `g` at `b` minus at `a`."""
        W = self.weights([{g: a}, {g: b}], [g])
        return W[1] - W[0]


def show(label, value, half=None):
    print(f"  {label:<52} {value:+8.1f}" + (f" +- {half:.1f}"
                                            if half is not None else ""))


# --------------------------------------------------------------- the panels
HW, HY, HD = ("hour", "workingday"), ("hour", "year"), ("hour", "weekday")
HOURS = np.arange(24.0)


def bins(x, lo, hi, n=15):
    """The bin of each row between `lo` and `hi` (-1 outside), and the bins
    with five rows or more."""
    e = np.linspace(lo, hi, n + 1)
    k = np.clip(np.searchsorted(e, x, side="right") - 1, 0, n - 1)
    k = np.where((x >= lo) & (x <= hi), k, -1)
    return k, [i for i in range(n) if (k == i).sum() >= 5]


def gap(x, v, a, b):
    """The mean of `v` near `x = b` minus near `x = a`, read from bins over
    the 1st to 99th percentile of `x`."""
    k, keep = bins(x, *np.percentile(x, [1, 99]))
    at = [x[k == i].mean() for i in keep]
    m = [v[k == i].mean() for i in keep]
    return float(np.interp(b, at, m) - np.interp(a, at, m))


def panels(R):
    p = {"hour": R.read([{"hour": h} for h in HOURS], ["hour"])[0]}
    for v in ("True", "False"):
        p["work", v] = R.read([{"hour": h, "workingday": v} for h in HOURS],
                              ["hour", "workingday", HW])
    for v in (0.0, 1.0):
        p["year", v] = R.read([{"hour": h, "year": v} for h in HOURS],
                              ["hour", "year", HY])
    p["surface"] = R.read([{"hour": h, "weekday": d} for h in HOURS
                           for d in range(7)], [HD])[0].reshape(24, 7)
    count = np.zeros((24, 7), int)
    np.add.at(count, (R.column("hour").astype(int),
                      R.column("weekday").astype(int)), 1)
    p["count"] = count
    for g in ("temp", "feel_temp", "humidity", "windspeed"):
        x = R.column(g)
        lo, hi = np.percentile(x, [1, 99])
        grid = np.linspace(lo, hi, 60)
        k, keep = bins(x, lo, hi)
        p[g] = (grid, *R.read([{g: v} for v in grid], [g]),
                [x[k == i].mean() for i in keep],
                [R.y[k == i].mean() - R.y_mean for i in keep])
    return p


def draw(p, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    teal, orange, grey = "#1b7f79", "#d9822b", "#8a8a8a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.6))

    def band(ax, x, v, half, color, label, ls="-"):
        ax.fill_between(x, v - half, v + half, color=color, alpha=0.2, lw=0)
        ax.plot(x, v, color=color, lw=1.6, ls=ls, label=label)

    def finish(ax, title, xlabel, legend=None):
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(xlabel)
        if legend:
            ax.legend(fontsize=6.5, frameon=False, loc=legend)
            ax.axhline(0, color="black", lw=0.5, zorder=0)
        ax.tick_params(labelsize=7)
        if xlabel == "hour of the day":
            ax.set_xticks([0, 6, 12, 18, 23])

    ax = axes[0, 0]
    band(ax, HOURS, *p["work", "True"], teal, "working day")
    band(ax, HOURS, *p["work", "False"], orange, "weekend or holiday")
    ax.plot(HOURS, p["hour"], color=grey, lw=1.0, ls="--",
            label="hour curve alone")
    ax.set_ylabel("effect on rentals an hour")
    finish(ax, "(a) hour, by working day", "hour of the day", "upper left")

    ax = axes[0, 1]
    band(ax, HOURS, *p["year", 1.0], teal, "second year")
    band(ax, HOURS, *p["year", 0.0], orange, "first year")
    finish(ax, "(b) hour, by year", "hour of the day", "upper left")

    ax = axes[0, 2]
    order = [1, 2, 3, 4, 5, 6, 0]                  # Monday first
    v = np.ma.masked_where(p["count"] < 5, p["surface"])
    lim = float(np.abs(v).max())
    ax.set_facecolor("#e6e6e6")
    im = ax.pcolormesh(HOURS, np.arange(7), v.T[order], cmap="RdBu_r",
                       vmin=-lim, vmax=lim, shading="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("rentals an hour", fontsize=6.5)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_ylabel("day of the week")
    finish(ax, "(c) hour × day: the surface alone", "hour of the day")

    ax = axes[1, 0]
    band(ax, *p["temp"][:3], teal, "temperature")
    band(ax, *p["feel_temp"][:3], orange, "felt temperature", "--")
    ax.set_ylabel("effect on rentals an hour")
    finish(ax, "(d) temperature and felt temperature", "°C", "upper left")
    for ax, g, k, title, xlabel, legend in (
            (axes[1, 1], "humidity", 100, "(e) humidity", "humidity (%)",
             "lower left"),
            (axes[1, 2], "windspeed", 1, "(f) wind speed",
             "wind speed (as recorded)", "lower right")):
        x, v, half, ox, oy = p[g]
        ax.scatter(np.array(ox) * k, oy, s=9, color=grey, zorder=3,
                   label="observed mean")
        band(ax, x * k, v, half, teal, "the model's curve")
        finish(ax, title, xlabel, legend)
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------- the readings
def days(R):
    """The day of every hour: a new one starts where the hour does not rise
    or the weekday changes."""
    h, d = R.column("hour"), R.column("weekday")
    return np.cumsum(np.r_[False, (h[1:] <= h[:-1]) | (d[1:] != d[:-1])])


def clustered(R, W, day):
    """Each contrast's interval clustered by day, over its printed one."""
    m, post = R.model, R.terms.post
    U = cho_solve(post.cf, W.T)
    sums = np.zeros((day.max() + 1, len(W)))
    for i in range(0, len(day), 2000):
        s = slice(i, i + 2000)
        D = m.design_columns(R.Z[s])
        r = m.lattice.y(R.t[s]) - D @ m.beta_
        np.add.at(sums, day[s], (D * r[:, None]) @ U)
    return np.sqrt((sums ** 2).sum(0) / (post.s2 * np.sum(W.T * U, 0)))


def main():
    X, y, names = data.bike()
    R = Reading(X, y, names)
    m, T = R.model, R.terms
    v = T.values(R.Z)
    parts = {**{f"curve {g}": c for g, c in v["curves"].items()},
             "surfaces": sum(v["surfaces"].values())}
    lo, hi = m.lattice.target_range
    total = v["total"]
    rebuilt = v["intercept"] + sum(parts.values())
    print(f"{len(y):,} hours, {len(m.design_.offsets)} curves and "
          f"{len(m.pairs_)} pair surfaces; by variable, {len(v['curves'])} "
          f"curves and {len(v['surfaces'])} surfaces")
    print(f"  the terms rebuild the model to "
          f"{R.unit * np.abs(rebuilt - total).max():.0e} rentals; the clamp "
          f"applies to {int(np.sum((total < lo) | (total > hi))):,} hours")
    print("  variance of the prediction: curves "
          f"{np.var(sum(v['curves'].values())) / np.var(total):.0%}, "
          f"surfaces {np.var(parts['surfaces']) / np.var(total):.0%}")
    p = panels(R)
    draw(p, data.RESULTS / "bike_terms.pdf")

    print("\nReading the terms (rentals an hour, 95% half-width)")
    W = R.weights([{"hour": 8.0, "workingday": w} for w in ("True", "False")],
                  ["workingday", HW])
    working = W[0] - W[1]
    for w, name in (("True", "working day"), ("False", "other day")):
        line = p["work", w][0]
        am, pm = 5 + np.argmax(line[5:12]), 12 + np.argmax(line[12:21])
        print(f"  {name}: highest at {am} h before noon and {pm} h after")
    show("working day against other, 8 h", *R.contrast(working))
    rise = p["year", 1.0][0] - p["year", 0.0][0]
    for h in (3, 8, 17):
        show(f"second year against first, {h} h", rise[h])
    W = R.weights([{"hour": h, "year": a} for h in (17.0, 3.0)
                   for a in (1.0, 0.0)], [HY])
    growth = (W[0] - W[1]) - (W[2] - W[3])
    show("  17 h minus 3 h", *R.contrast(growth))
    W = R.weights([{"hour": 18.0, "weekday": float(d)} for d in range(7)],
                  [HD])
    friday = W[5]
    show("Friday at 18 h, surface alone", *R.contrast(friday))
    a = R.value(W[1:5])[0]
    print(f"    Monday to Thursday {a.min():+.0f} to {a.max():+.0f}")

    curves = {}
    for g, a, b in (("windspeed", 0.0, 30.0), ("humidity", 0.3, 0.9),
                    ("temp", 10.0, 30.0), ("temp", 30.0, 35.0),
                    ("feel_temp", 10.0, 30.0)):
        w = curves[g, a] = R.change(g, a, b)
        show(f"curve of {g}, {a:g} to {b:g}", *R.contrast(w))
    half = R.read([{"temp": t} for t in (20.0, 35.0)], ["temp"])[1]
    print(f"  temperature's half-width: {half[0]:.0f} at 20, {half[1]:.0f} "
          "at 35 degrees")
    eight = np.array([*curves.values(), working, growth, friday])
    ratio = clustered(R, eight, days(R))
    print(f"  clustered by day these eight intervals are {ratio.min():.2f} "
          f"to {ratio.max():.2f} times as wide (median "
          f"{np.median(ratio):.2f})")

    print("\nObserved gaps, split over the terms")
    score = np.clip(total, lo, hi)
    parts["clamp"] = score - total
    parts["residual"] = R.t - score
    for g, a, b in (("windspeed", 0.0, 30.0), ("humidity", 0.3, 0.9)):
        x = R.column(g)
        show(f"observed, {g} {a:g} to {b:g}", gap(x, y, a, b))
        got = {k: R.unit * gap(x, u, a, b) for k, u in parts.items()}
        print("    " + ", ".join(
            f"{k} {got[k]:+.0f}" for k in sorted(got, key=lambda k:
                                                 -abs(got[k]))[:6]))

    print("\nTemperature against felt temperature")
    rep = diagnose(m, R.Z, R.t, names=names, x_scale=(R.mu, R.sd),
                   y_scale=(R.y_mean, R.unit), max_pairs=1)
    item = rep.redundancy[0]
    cv, joint = item["cv"], item["cv"]["joint"]["mse"]
    adv = cv["a_advantage"]
    print(f"  {item['pair']}: squared canonical correlation "
          f"{item['rho2']:.2f}")
    show("held-out squared error, temp minus felt alone", adv["delta"],
         Z95 * adv["se"])
    for k in ("without feel_temp", "without temp"):
        print(f"  {k}: the error rises by {cv[k]['delta'] / joint:.1%}")
    keep = [j for j, n in enumerate(names) if n != "temp"]
    alone = Reading(X[:, keep], y, [names[j] for j in keep])
    show("felt temperature refitted without temp, 10 to 30",
         *alone.contrast(alone.change("feel_temp", 10.0, 30.0)))

    print("\nThe data")
    t, wind, hum = (R.column(c) for c in ("temp", "windspeed", "humidity"))
    night = R.column("hour") < 6
    print(f"  {int((t > 32).sum()):,} hours above 32 degrees, "
          f"{int((t > 35).sum())} above 35")
    print(f"  wind is 0 in {np.mean(wind == 0):.1%} of hours, else at least "
          f"{wind[wind > 0].min():.1f}; at night {night[wind == 0].mean():.0%}"
          f" of those hours, {night[wind > 0].mean():.0%} of the others")
    calm = y[wind == 0].mean() - y[(wind > 0) & (wind <= 10)].mean()
    show("calm hours against wind up to 10", calm)
    dry, resid = hum == 0, y - (R.y_mean + R.unit * score)
    print(f"  humidity is 0 in {int(dry.sum())} hours; mean residual there "
          f"{resid[dry].mean():+.1f}, over all hours {resid.mean():+.1f}")
    #: the year moved on every hour as it was, the rest held
    jy, both = names.index("year"), []
    for a in (0.0, 1.0):
        Zy = R.Z.copy()
        Zy[:, jy] = (a - R.mu[jy]) / R.sd[jy]
        both.append(sum(m.design_columns(Zy[i:i + 2000]).sum(0)
                        for i in range(0, len(y), 2000)) / len(y))
    show("the second year over all hours", *R.contrast(both[1] - both[0]))
    yr = R.column("year")
    print(f"    observed {y[yr == 0].mean():.0f} and {y[yr == 1].mean():.0f}")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
