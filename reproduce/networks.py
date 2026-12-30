"""Table 1's federated rivals, trained here: FedAvg, FedPer, FENDA-FL and, on
Fed-Heart, FedLap-Cov.

    python reproduce/networks.py heart|eicu15|eicu67 [first_fold last_fold]

The networks follow the published Fed-Heart recipe of FL4Health: 15 rounds
of 100 local AdamW steps on batches of 4, the learning rate chosen by
validation loss, the best round kept, 5 runs. FedLap-Cov follows its paper's
equations: 20 rounds, a linear model, the local epochs, learning rate and
prior precision chosen on a validation split, 3 seeds.

Every (learning rate, run, hospital) is one entry of a batched tensor, so
they train together. Needs PyTorch.
"""

from __future__ import annotations

import sys
import time

import data
import numpy as np
import torch
import torch.nn.functional as fn

LEARNING_RATES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
RUNS, ROUNDS, STEPS, BATCH = 5, 15, 100, 4
WEIGHT_DECAY, DROPOUT, VALIDATION = 0.01, 0.3, 0.2
#: the layers each method averages; the others stay at the hospital
SHARED = {"fedavg": ("W", "b"), "fedper": ("W1", "b1"),
          "fenda": ("Wg", "bg")}
#: the first fold's seed; fold `k` uses `SEED + k`
SEED = {"heart": 981, "eicu15": 986, "eicu67": 986}

LAP_ROUNDS, LAP_SEEDS = 20, 3
LAP_EPOCHS = (1, 5, 10)
LAP_CONFIGS = [(lr, d) for lr in (1e-3, 1e-2)
               for d in (100.0, 10.0, 1.0, 0.1, 0.01)]


def shapes(kind, p):
    return {"fedavg": {"W": (p, 1)},
            "fedper": {"W1": (p, 10), "W2": (10, 1)},
            "fenda": {"Wl": (p, 5), "Wg": (p, 5), "Wh": (10, 1)}}[kind]


def validation_splits(site, tr, rng):
    """`[run][site] -> (fitting rows, validation rows)`."""
    out = []
    for _ in range(RUNS):
        row = []
        for s in range(site.max() + 1):
            t = rng.permutation(tr[site[tr] == s])
            v = int(VALIDATION * len(t))
            row.append((np.sort(t[v:]), np.sort(t[:v])))
        out.append(row)
    return out


def batches(sets, length, rng):
    """Each set's rows in random order, repeated to `length`."""
    return torch.from_numpy(np.stack([
        np.concatenate([rng.permutation(t)
                        for _ in range(-(-length // len(t)))])[:length]
        for t in sets]))


def membership(sets, n):
    M = np.zeros((len(sets), n), np.float32)
    for e, t in enumerate(sets):
        M[e, t] = 1.0
    return torch.from_numpy(M)


def initial(kind, p, groups, K, g):
    """`torch.nn.Linear`'s initial weights, a shared layer the same at every
    site."""
    out = {}
    for name, (a, b) in shapes(kind, p).items():
        bias, shared = "b" + name[1:], name in SHARED[kind]
        n = groups if shared else groups * K
        bound = 1.0 / np.sqrt(a)
        W = (torch.rand(n, a, b, generator=g) * 2 - 1) * bound
        c = (torch.rand(n, 1, b, generator=g) * 2 - 1) * bound
        if shared:
            W, c = W.repeat_interleave(K, 0), c.repeat_interleave(K, 0)
        out[name], out[bias] = W.contiguous(), c.contiguous()
    return out


def forward(kind, w, x, train):
    if kind == "fedavg":
        z = x @ w["W"] + w["b"]
    elif kind == "fedper":
        h = torch.relu(x @ w["W1"] + w["b1"])
        z = fn.dropout(h, DROPOUT, train) @ w["W2"] + w["b2"]
    else:
        h = torch.cat([torch.relu(x @ w["Wl"] + w["bl"]),
                       torch.relu(x @ w["Wg"] + w["bg"])], -1)
        z = fn.dropout(h, DROPOUT, train) @ w["Wh"] + w["bh"]
    return torch.sigmoid(z[..., 0])


def train_network(kind, Z, y, site, splits, seed):
    """`(runs, rows)`: every row's probability, from its own hospital's
    model (FedPer, FENDA-FL) or the global one (FedAvg)."""
    n, p = Z.shape
    L, K = len(LEARNING_RATES), len(splits[0])
    groups = L * RUNS
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    pairs = [s for _ in range(L) for run in splits for s in run]
    fit_rows, val_rows = [a for a, _ in pairs], membership(
        [b for _, b in pairs], n)
    n_fit = torch.tensor([len(t) for t in fit_rows], dtype=torch.float32)
    n_val = val_rows.sum(1)
    share = n_fit.view(groups, K) / n_fit.view(groups, K).sum(1, keepdim=True)
    rates = torch.tensor([lr for lr in LEARNING_RATES
                          for _ in range(RUNS * K)], dtype=torch.float32)
    order = batches(fit_rows, ROUNDS * STEPS * BATCH, rng)
    Zt = torch.tensor(Z, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = {k: v.requires_grad_(True)
         for k, v in initial(kind, p, groups, K, g).items()}
    m1 = {k: torch.zeros_like(v) for k, v in w.items()}
    m2 = {k: torch.zeros_like(v) for k, v in w.items()}
    everywhere = Zt.expand(groups * K, n, p)
    truth = yt.expand(groups * K, n)
    #: FedPer and FENDA-FL keep each hospital's best round, FedAvg the best
    #: round of the global model
    units = groups if kind == "fedavg" else groups * K
    best = torch.full((units,), float("inf"))
    kept = torch.zeros(units, n)
    t = 0
    for r in range(ROUNDS):
        for s in range(STEPS):
            a = (r * STEPS + s) * BATCH
            idx = order[:, a:a + BATCH]
            loss = fn.binary_cross_entropy(
                forward(kind, w, Zt[idx], True), yt[idx],
                reduction="none").mean(1).sum()
            grads = torch.autograd.grad(loss, list(w.values()))
            t += 1
            with torch.no_grad():
                for (k, v), gr in zip(w.items(), grads):
                    lr = rates.view(-1, *([1] * (v.dim() - 1)))
                    v.mul_(1 - lr * WEIGHT_DECAY)
                    m1[k].mul_(0.9).add_(gr, alpha=0.1)
                    m2[k].mul_(0.999).addcmul_(gr, gr, value=0.001)
                    a1 = m1[k] / (1 - 0.9 ** t)
                    a2 = m2[k] / (1 - 0.999 ** t)
                    v.sub_(lr * a1 / (a2.sqrt() + 1e-8))
        with torch.no_grad():
            for k in SHARED[kind]:
                v = w[k]
                q = v.view(groups, K, *v.shape[1:])
                c = share.view(groups, K, *([1] * (v.dim() - 1)))
                v.copy_((q * c).sum(1, keepdim=True).expand_as(q)
                        .reshape(v.shape))
            prob = forward(kind, w, everywhere, False)
            ce = fn.binary_cross_entropy(prob, truth, reduction="none")
            val = (ce * val_rows).sum(1) / n_val
            if kind == "fedavg":
                val = ((val * n_val).view(groups, K).sum(1)
                       / n_val.view(groups, K).sum(1))
                prob = prob.view(groups, K, n)[:, 0]
            better = val < best
            best[better], kept[better] = val[better], prob[better]
    if kind == "fedavg":
        lr = int(torch.argmin(best.view(L, RUNS).mean(1)))
        return kept.view(L, RUNS, n)[lr].numpy().astype(float)
    nv = n_val.view(L, RUNS, K)
    lr = int(torch.argmin(((best.view(L, RUNS, K) * nv).sum(-1)
                           / nv.sum(-1)).mean(1)))
    return (kept.view(L, RUNS, K, n)[lr].numpy().astype(float)
            [:, site, np.arange(n)])


# ------------------------------------------------------------- FedLap-Cov
def train_lap(cov, Z, y, sets, configs, epochs, record, rng):
    """FedLap (`cov=False`) or FedLap-Cov for every (config, seed, site) at
    once. `sets[seed][site]` are fitting rows. `{round: (config x seed,
    rows)}` probabilities of the global model at the rounds in `record`."""
    S, K, n, p = len(sets), len(sets[0]), len(y), Z.shape[1]
    G = len(configs) * S
    Zt = torch.tensor(Z, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    rows = [t for _ in configs for run in sets for t in run]
    n_fit = torch.tensor([len(t) for t in rows], dtype=torch.float32)
    member = membership(rows, n)

    def spread(i, times):
        return torch.tensor([c[i] for c in configs for _ in range(times)],
                            dtype=torch.float32)[:, None]
    lr, prior, prior_g = spread(0, S * K), spread(1, S * K), spread(1, S)
    of_all = n_fit.view(G, K).sum(1).repeat_interleave(K)
    rho = (torch.ones(G * K, 1) / K if cov else (n_fit / of_all)[:, None])
    steps = epochs * torch.ceil(n_fit / BATCH).long()
    most = int(steps.max())
    v, V = torch.zeros(G * K, p), torch.zeros(G * K, p)
    wg, Sg = torch.zeros(G, p), prior_g.expand(G, p).clone()
    out = {}
    for r in range(1, LAP_ROUNDS + 1):
        w0, S0 = wg.repeat_interleave(K, 0), Sg.repeat_interleave(K, 0)
        w = w0.clone().requires_grad_(True)
        m1, m2 = torch.zeros(G * K, p), torch.zeros(G * K, p)
        order = batches(rows, most * BATCH, rng)
        for s in range(most):
            on = (s < steps).float()[:, None]
            idx = order[:, s * BATCH:(s + 1) * BATCH]
            ce = fn.binary_cross_entropy_with_logits(
                (Zt[idx] * w[:, None, :]).sum(-1), yt[idx],
                reduction="none").mean(1)
            if cov:
                reg = ((v * w).sum(1) - 0.5 * (V * w * w).sum(1)
                       + 0.5 * (S0 * (w - w0) ** 2).sum(1))
            else:
                reg = (prior[:, 0] * (v * w).sum(1)
                       + 0.5 * prior[:, 0] * ((w - w0) ** 2).sum(1))
            gr, = torch.autograd.grad((ce + reg / n_fit).sum(), [w])
            with torch.no_grad():
                m1.mul_(0.9).add_(gr, alpha=0.1)
                m2.mul_(0.999).addcmul_(gr, gr, value=0.001)
                a1 = m1 / (1 - 0.9 ** (s + 1))
                a2 = m2 / (1 - 0.999 ** (s + 1))
                w.sub_(on * lr * a1 / (a2.sqrt() + 1e-8))
        with torch.no_grad():
            if cov:
                pr = torch.sigmoid(w @ Zt.T)
                H = (member * pr * (1 - pr)) @ (Zt ** 2)
                v = v + rho * ((H - V + S0) * w - S0 * w0)
                V = (1 - rho) * V + rho * H
                Sg = prior_g + V.view(G, K, p).sum(1)
                wg = v.view(G, K, p).sum(1) / Sg
            else:
                v = v + rho * (w - w0)
                wg = v.view(G, K, p).sum(1)
            if r in record:
                out[r] = torch.sigmoid(wg @ Zt.T).numpy().astype(float)
    return out


def validation_loss(prob, y, run):
    """Cross-entropy on the validation rows of every site."""
    v = np.concatenate([b for _, b in run])
    q = np.clip(prob[v], 1e-7, 1 - 1e-7)
    return -np.mean(y[v] * np.log(q) + (1 - y[v]) * np.log(1 - q))


def fedlap(cov, Z, y, site, tr, splits, rng):
    """`(9, rows)`: the last 3 rounds of 3 seeds, refitted on every training
    row with the configuration the validation rows chose."""
    Z = np.column_stack([Z, np.ones(len(Z))])
    fit = [[a for a, _ in run] for run in splits[:LAP_SEEDS]]
    loss = {}
    for ep in LAP_EPOCHS:
        prob = train_lap(cov, Z, y, fit, LAP_CONFIGS, ep, {LAP_ROUNDS},
                         rng)[LAP_ROUNDS]
        for c, config in enumerate(LAP_CONFIGS):
            loss[ep, config] = np.mean([
                validation_loss(prob[c * LAP_SEEDS + s], y, splits[s])
                for s in range(LAP_SEEDS)])
    ep, config = min(loss, key=loss.get)
    full = [tr[site[tr] == s] for s in range(site.max() + 1)]
    last = train_lap(cov, Z, y, [full] * LAP_SEEDS, [config], ep,
                     set(range(LAP_ROUNDS - 2, LAP_ROUNDS + 1)), rng)
    return np.concatenate([last[r] for r in sorted(last)])


# ---------------------------------------------------------------- one fold
def one_fold(fold, seed):
    """Held-out probabilities, one row a run."""
    y, site, tr, te = fold.fed.y, fold.fed.site, fold.tr, fold.te
    rng = np.random.default_rng(seed)
    splits = validation_splits(site, tr, rng)
    out = {k: train_network(k, fold.Z, y, site, splits, seed)[:, te]
           for k in ("fedavg", "fedper", "fenda")}
    out["fenda_site_scaled"] = train_network(
        "fenda", fold.standardised_by_site(), y, site, splits, seed)[:, te]
    if fold.fed.name == "heart":
        #: the paper ran FedLap first, and the two share a random stream
        out["fedlap"] = fedlap(False, fold.Z, y, site, tr, splits,
                               rng)[:, te]
        out["fedlap_cov"] = fedlap(True, fold.Z, y, site, tr, splits,
                                   rng)[:, te]
    return out


def main(name, first=0, last=14):
    torch.set_num_threads(2)
    fed = data.federation(name)
    for k in range(int(first), int(last) + 1):
        if data.saved(name, "networks", k).exists():
            continue
        t0 = time.time()
        fold = fed.fold(k)
        out = one_fold(fold, SEED[name] + k)
        data.save(name, "networks", k, te=fold.te, **out)
        print(f"{name} fold {k}: " + "  ".join(
            f"{a} {np.mean([score(fold, m) for m in v]):.4f}"
            for a, v in out.items()) + f"  ({time.time() - t0:.0f} s)",
            flush=True)


def score(fold, p):
    return (data.flamby_accuracy(fold.y_te, p, fold.site_te)
            if fold.fed.name == "heart" else data.auroc(fold.y_te, p))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
