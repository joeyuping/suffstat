"""What a round costs: the size of every message, as sent and compressed.

    python reproduce/message_sizes.py sizes          (after federation.py)
    python reproduce/message_sizes.py compressed eicu15|eicu67

`compressed` builds rounds 1 and 2 of every hospital on every fold, leaves
out the entries the schema already implies, codes the rest losslessly and
decodes the matrices again. Round 2 is taken with each row's weight and
working value rounded once to a multiple of 2^-16, which makes its sum
exact too.
"""

from __future__ import annotations

import bz2
import lzma
import sys
import zlib

import data
import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from suffstat import Declared, LogOdds
from suffstat.basis import WEIGHT_SCALE
from suffstat.logodds import logit, sig
from suffstat.solve import LAMBDAS

#: bytes a number in rounds 1 to 4: float64, float32, float16, float16
PRECISION = np.array([8, 4, 2, 2])
#: round 2's rows are rounded to a multiple of 1 / Q
Q = 2.0 ** 16


# --------------------------------------------------------- which entries go
class Layout:
    """The entries of a main-effect matrix `D'WD` that the schema does not
    already imply. Every variable's columns sum to one, so its last column
    follows from the others and the intercept; columns of one variable that
    are not neighbours never meet; and a diagonal entry follows from its row.
    """

    def __init__(self, design):
        self.width = w = design.width
        self.blocks = []
        for j, v in enumerate(design.schema.vars):
            o, m = int(design.moff[j]), int(design.msize[j])
            tents = 0 if v.kind == "nominal" else design.main[j].size
            self.blocks.append((o, m, tents))
        self.last = np.array([o + m - 1 for o, m, _ in self.blocks])
        self.kept = np.ones(w, bool)
        self.kept[self.last] = False
        block = np.full(w, -1)
        for j, (o, m, _) in enumerate(self.blocks):
            block[o:o + m] = j
        self.block = block
        c = np.flatnonzero(self.kept[1:]) + 1
        a, b = np.triu_indices(len(c), 1)
        far = block[c[a]] != block[c[b]]
        self.cross = c[a[far]], c[b[far]]
        t = np.array([o + i for o, _m, k in self.blocks
                      for i in range(max(k - 1, 0))], int)
        self.beside = t, t + 1

    def encode(self, M):
        return np.concatenate([M[0, self.kept], M[self.cross],
                               M[self.beside]])

    def decode(self, v):
        M = np.zeros((self.width, self.width), np.int64)
        a = int(self.kept.sum())
        b = a + len(self.cross[0])
        M[0, self.kept] = v[:a]
        M[self.cross], M[self.beside] = v[a:b], v[b:]
        for o, m, _ in self.blocks:
            M[0, o + m - 1] = M[0, 0] - M[0, o:o + m - 1].sum()
        M = np.triu(M) + np.triu(M, 1).T

        def fill(o, m, j, cols):
            r = o + m - 1
            M[r, cols] = M[0, cols] - M[o:r][:, cols].sum(0)
        for j, (o, m, _) in enumerate(self.blocks):
            cols = np.flatnonzero((self.block != j) & self.kept)
            cols = cols[cols > 0]
            fill(o, m, j, cols)
            M[cols, o + m - 1] = M[o + m - 1, cols]
        for j, (o, m, _) in enumerate(self.blocks):
            fill(o, m, j, self.last[self.last != o + m - 1])
        for o, m, k in self.blocks:
            for i in range(o, o + m):
                near = 0
                if i - o < k:
                    near += M[i - 1, i] if i > o else 0
                    near += M[i, i + 1] if i - o < k - 1 else 0
                M[i, i] = M[0, i] - near
        M[:, 0] = M[0]
        return M


# --------------------------------------------------------- lossless coding
def smallest(buf):
    return min(len(zlib.compress(buf, 9)), len(bz2.compress(buf, 9)),
               len(lzma.compress(buf, preset=9)))


def varint(v):
    """Zigzag, seven bits a byte, the high bit set on all but the last."""
    v = v.astype(np.int64)
    z = ((v << 1) ^ (v >> 63)).astype(np.uint64)
    out = []
    size = np.ones(len(z), int)
    for g in range(1, 10):
        size[z >> np.uint64(7 * g) > 0 if 7 * g < 64
             else np.zeros(len(z), bool)] = g + 1
    at = np.concatenate([[0], np.cumsum(size)[:-1]])
    out = np.zeros(int(size.sum()), np.uint8)
    for g in range(int(size.max())):
        m = size > g
        byte = ((z[m] >> np.uint64(7 * g)) & np.uint64(127)).astype(np.uint8)
        out[at[m] + g] = byte | np.where(g < size[m] - 1, 128, 0).astype(
            np.uint8)
    return out.tobytes()


def unvarint(buf):
    b = np.frombuffer(buf, np.uint8).astype(np.uint64)
    ends = np.flatnonzero(b < 128)
    start = np.concatenate([[0], ends[:-1] + 1])
    who = np.repeat(np.arange(len(ends)), ends - start + 1)
    part = (b & np.uint64(127)) << (
        np.uint64(7) * (np.arange(len(b)) - start[who]).astype(np.uint64))
    z = np.zeros(len(ends), np.uint64)
    np.bitwise_or.at(z, who, part)
    return (z >> np.uint64(1)).astype(np.int64) ^ -(
        z & np.uint64(1)).astype(np.int64)


def planes(v, dtype):
    """All first bytes, then all second bytes, and so on."""
    a = v.astype(dtype)
    return a.view(np.uint8).reshape(len(a), -1).T.tobytes()


def coded(v, dtype):
    """Bytes of an integer vector under the best of three layouts and three
    compressors."""
    assert np.array_equal(v.astype(dtype), v)
    assert np.array_equal(unvarint(varint(v)), v)
    return min(smallest(b) for b in (v.astype(dtype).tobytes(), varint(v),
                                     planes(v, dtype)))


def integers(M, scale):
    out = np.asarray(M) * scale
    assert np.array_equal(out, np.rint(out)) and np.abs(out).max() < 2.0 ** 53
    return out.astype(np.int64)


# --------------------------------------------------------------- the rounds
def round2(D, y, eta0, exact):
    """Both sides of the Newton step at `eta0`."""
    mu = sig(eta0)
    w = mu * (1 - mu)
    u = w * eta0 + y - mu
    if exact:
        w, u = np.rint(w * Q) / Q, np.rint(u * Q) / Q
    return (D.T @ sp.diags(w) @ D).toarray(), np.asarray(D.T @ u).ravel()


def newton(F, h, S):
    """The step whose smoothing has the least UBRE; the terms that do not
    depend on the smoothing are left out, so `F` and `h` are enough."""
    best = (np.inf, None)
    for lam in LAMBDAS:
        H = F + lam * S + 1e-12 * np.eye(len(h))
        b = np.linalg.solve(H, h)
        v = b @ F @ b - 2 * h @ b + 2 * np.trace(np.linalg.solve(H, F))
        if v < best[0]:
            best = (v, b)
    return best[1]


def compressed(name):
    fed = data.federation(name)
    size, moved = {"1": [], "2": [], "2, float32": []}, []
    for k in range(15):
        fold = fed.fold(k)
        m = LogOdds(fold.schema, pairs=False, smoothing="shared")
        X, y = fold.X[fold.tr], fold.y_tr
        m.fit(X, y)
        layout, S = Layout(m.design), m.design.main_penalty()
        D = m.design.mains(X).tocsr()
        eta0 = logit(D @ m.beta_ls_.ravel())
        tri = np.triu_indices(m.design.width)
        total = {e: [0.0, 0.0] for e in (False, True)}
        for s in fold.sites:
            at = np.flatnonzero(fold.site_tr == s)
            st = Declared(m.mains_.schema, pairs=False).statistic_of(X[at],
                                                                     y[at])
            A = integers(st.A, WEIGHT_SCALE ** 2)
            v = layout.encode(A)
            assert np.array_equal(layout.decode(v), A)
            #: the target's sums are sent beside it, with yy and n
            size["1"].append(coded(v, np.int32) + 16
                             + smallest(np.asarray(st.b).tobytes()))
            for exact in (False, True):
                F, h = round2(D[at], y[at], eta0[at], exact)
                total[exact][0] += F
                total[exact][1] += h
                if not exact:
                    size["2, float32"].append(smallest(np.concatenate(
                        [F[tri], h]).astype(np.float32).tobytes()))
                    continue
                Fi = integers(F, WEIGHT_SCALE ** 2 * Q)
                v = layout.encode(Fi)
                assert np.array_equal(layout.decode(v), Fi)
                size["2"].append(coded(np.concatenate(
                    [v, integers(h, WEIGHT_SCALE * Q)]), np.int64))
        #: the sum over the sites is the pooled one, bit for bit
        F, h = round2(D, y, eta0, True)
        assert np.array_equal(total[True][0], F)
        assert np.array_equal(total[True][1], h)
        Dte = m.design.mains(fold.X[fold.te])
        a, b = (data.auroc(fold.y_te, Dte @ newton(*total[e], S))
                for e in (False, True))
        moved.append(abs(a - b))
        print(f"  {name} fold {k}: " + ", ".join(
            f"round {r} {np.median(v) / 1e3:.0f} KB"
            for r, v in size.items()), flush=True)
    print(f"{name}: median KB a hospital, compressed: " + ", ".join(
        f"round {r} {np.median(v) / 1e3:.1f}" for r, v in size.items())
        + f"; the rounding moves round 2's AUROC by at most {max(moved):.0e}")


def sizes():
    for name in data.FEDERATIONS:
        path = data.saved(name, "arms", 0)
        if not path.exists():
            continue
        r = np.load(path)
        n, w, cells = r["info_numbers"], int(r["info_width"]), \
            int(r["info_cells"])
        up = n * PRECISION
        down = 8 * (2 * w + cells + int(r["info_pairs"]))
        print(f"{name}: KB up by round "
              + ", ".join(f"{v / 1e3:.0f}" for v in up)
              + f"; {up.sum() / 1e6:.2f} MB up, {down / 1e3:.0f} KB down")
        p = data.federation(name).X.shape[1]
        #: main effects + averaged site models: round 1's statistic, its
        #: coefficients back, the site model's coefficients
        alt = 8 * (n[0] + w + r["info_averaged_width"])
        nets = {"FedAvg": p + 1, "FENDA-FL": 5 * p + 5, "FedPer": 10 * p + 10}
        print(f"  the averaged alternative {np.median(alt) / 1e3:.0f} KB; "
              + ", ".join(f"{a} {8 * 15 * v / 1e3:.1f} KB"
                          for a, v in nets.items()))


if __name__ == "__main__":
    with threadpool_limits(1):
        if sys.argv[1:] == ["sizes"]:
            sizes()
        elif len(sys.argv) == 3 and sys.argv[1] == "compressed":
            compressed(sys.argv[2])
        else:
            raise SystemExit(__doc__)
