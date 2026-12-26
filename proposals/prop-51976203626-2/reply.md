```hypothesis
Family: label-stack2 — a heterogeneous two-model stack exported as one weights file.
Base 1: the proven one-hot table-linear softmax model (fast, ~60 ns/item). Base 2: a depth-4
histogram gradient-boosted tree ensemble on the card's binned bytes (stronger than label-gbdt's
settings since bins are dense and splits are vectorised histogram scans). A logistic-regression
stacker over the two class-1 logits is fit on 5-fold out-of-fold predictions inside train.py
(deterministic, no extra data), so inference is: table-linear logit + sum of tree walks + bias.
Why it should win: gbdt alone gets 0.8664 and linear alone 0.8524 with large complementary
failure sets (dev oracle 0.9473), so a learned logit combination should land near or above
0.868–0.872 at ~2–4k Ir/item (14 table lookups + ~250 shallow tree walks), beating the
0.8664/7570 front point. Failure signature: if OOF stacking accuracy on the tuning half does
not exceed the better base by >=0.3 pt, the combination adds nothing and the family fails.
```

```python
"""Heterogeneous stack family (label-stack2) for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed seeds, single process)
Base 1: one-hot table-linear softmax (per-byte lookup tables). Base 2: depth-4 histogram
gradient-boosted trees on dense bins of each byte column. Stacking weights (w_lin, w_gb, bias)
are logistic-regression (IRLS) coefficients fit on 5-fold out-of-fold logits of both bases;
all inside train.py. weights.bin layout (little-endian):
int32 magic 0x47535431, d, n_trees, C(=2); int32 R[d][256] (byte -> dense bin);
per tree: int32 n_nodes, then n_nodes x {int32 feat, int32 thr, int32 left, int32 right,
float32 leaf_value (already lr-scaled)}; float32 T[d][256][C], b[C], meta[3]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
EPOCHS_OOF, EPOCHS_FULL = 25, 50
NTREES, DEPTH, ETA, LAMB, MIN_CHILD, FOLDS = 250, 4, 0.1, 1.0, 20, 5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_linear(Z, y, rng, epochs):
    n, k = Z.shape
    W = np.zeros((k, 2), np.float32); b = np.zeros(2, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            for p, (m, v), gr in ((W, (mW, vW), gW), (b, (mb, vb), gb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def linear_logit(Z, W, b):
    S = Z @ W + b
    return (S[:, 1] - S[:, 0]).astype(np.float64)


def build_tree(B, g, h, rows, sizes):
    nodes = []

    def build(rows, dep):
        G = g[rows].sum(); H = h[rows].sum()
        me = len(nodes); nodes.append([-1, 0, -1, -1, -G / (H + LAMB)])
        if dep == DEPTH or len(rows) < 2 * MIN_CHILD:
            return me
        base = G * G / (H + LAMB)
        best, bf, bt = 1e-9, -1, -1
        for j in range(B.shape[1]):
            sj = sizes[j]
            bj = B[rows, j]
            gl = np.cumsum(np.bincount(bj, weights=g, minlength=sj)[:sj])
            hl = np.cumsum(np.bincount(bj, weights=h, minlength=sj)[:sj])
            cl = np.cumsum(np.bincount(bj, minlength=sj)[:sj]).astype(np.float64)
            glL, hlL, clL = gl[:-1], hl[:-1], cl[:-1]
            glR, hlR = gl[-1] - glL, hl[-1] - hlL
            gain = glL * glL / (hlL + LAMB) + glR * glR / (hlR + LAMB) - base
            gain = np.where((clL >= MIN_CHILD) & (cl[-1] - clL >= MIN_CHILD), gain, -1.0)
            k = int(np.argmax(gain))
            if gain[k] > best:
                best, bf, bt = float(gain[k]), j, k
        if bf < 0:
            return me
        mask = B[rows, bf] <= bt
        nodes[me][0] = bf; nodes[me][1] = bt
        nodes[me][2] = build(rows[mask], dep + 1)
        nodes[me][3] = build(rows[~mask], dep + 1)
        return me

    build(np.asarray(rows, dtype=np.int64), 0)
    return nodes


def gbdt_apply(trees, B):
    F = np.zeros(len(B))
    for tr in trees:
        arr = tuple(np.array([n[i] for n in tr]) for i in range(5))
        node = np.zeros(len(B), dtype=np.int64)
        while True:
            f = arr[0][node]
            r = np.nonzero(f >= 0)[0]
            if len(r) == 0:
                break
            go = B[r, arr[0][node[r]]] <= arr[1][node[r]]
            node[r] = np.where(go, arr[2][node[r]], arr[3][node[r]])
        F += arr[4][node] * ETA
    return F


def grow(B, y, F0, rows, sizes, ntrees):
    trees = []
    F = np.full(len(y), F0)
    for _ in range(ntrees):
        p = sigmoid(F)
        g = p - y; h = p * (1 - p)
        tr = build_tree(B, g, h, rows, sizes)
        trees.append(tr)
        F[rows] += gbdt_apply([tr], B[rows])
    return trees


def fit_meta(Xm, y):
    X = np.column_stack([Xm, np.ones(len(y))])
    beta = np.zeros(3)
    for _ in range(25):
        p = sigmoid(X @ beta)
        w = np.clip(p * (1 - p), 1e-6, None)
        Hm = X.T @ (X * w[:, None]) + 1e-6 * np.eye(3)
        beta = beta + np.linalg.solve(Hm, X.T @ (y - p))
    return beta


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    if card["classes"] != 2:
        raise SystemExit("label-stack2 is binary only")
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)

    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    R = np.zeros((256, d), np.int32)
    B = np.zeros((n, d), np.int64)
    sizes = []
    for j in range(d):
        u = np.unique(X[:, j])
        R[u, j] = np.arange(len(u))
        B[:, j] = np.searchsorted(u, X[:, j])
        sizes.append(len(u))

    pos = y.mean()
    F0 = math.log(pos / (1 - pos))
    idx = np.arange(n)
    fold = idx % FOLDS

    zlin = np.zeros(n); zgb = np.zeros(n)
    for f in range(FOLDS):
        tr = fold != f; te = ~tr
        rng = np.random.default_rng(SEED * 100 + f)
        W, b = fit_linear(Z[tr], y[tr], rng, EPOCHS_OOF)
        zlin[te] = linear_logit(Z[te], W, b)
        trees = grow(B, y, F0, idx[tr], sizes, NTREES)
        zgb[te] = gbdt_apply(trees, B[te]) + F0

    wlin, wgb, bias = fit_meta(np.column_stack([zlin, zgb]), y)

    rng = np.random.default_rng(SEED + 1)
    W, b = fit_linear(Z, y, rng, EPOCHS_FULL)
    trees = grow(B, y, F0, idx, sizes, NTREES)
    bias = bias + wgb * F0  # fold F0 into the stacked bias

    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]

    out = struct.pack("<4i", 0x47535431, d, len(trees), 2)
    out += np.ascontiguousarray(R.T.astype(np.int32)).astype("<i4").tobytes()
    for tr in trees:
        out += struct.pack("<i", len(tr))
        for nd in tr:
            out += struct.pack("<iiiif", nd[0], nd[1], nd[2], nd[3], nd[4] * ETA)
    out += np.stack(T).astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += np.array([wlin, wgb, bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Heterogeneous stack (table-linear + gradient-boosted trees): ./infer weights.bin in.rec N
 * Score = w_lin * (z1 - z0) + w_gb * (sum of tree leaves) + bias; class 1 iff score > 0.
 * Weights format (see train.py): int32 magic 0x47535431, d, n_trees, C(=2); int32 R[d][256];
 * per tree int32 n_nodes then n_nodes x {i32 feat, i32 thr, i32 left, i32 right, f32 value};
 * float32 T[d][256][C], b[C], meta[3]. First max wins on ties; here binary, so score sign. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd0, hd1, hd2, hd3;
    memcpy(&hd0, wb, 4); memcpy(&hd1, wb + 4, 4);
    memcpy(&hd2, wb + 8, 4); memcpy(&hd3, wb + 12, 4);
    if (hd0 != 0x47535431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    long d = hd1, ntrees = hd2, C = hd3;
    if (d < 1 || d > 1024 || C != 2 || ntrees < 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (16 + 4L * d * 256 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *R = (const int32_t *)(wb + 16);
    long p = 16 + 4L * d * 256;
    long *toff = malloc(sizeof(long) * (ntrees ? ntrees : 1));
    for (long t = 0; t < ntrees; t++) {
        if (p + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, wb + p, 4);
        if (nn < 1 || p + 4 + 20L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        toff[t] = p + 4; p += 4 + 20L * nn;
    }
    if (nw != p + 4L * d * 256 * C + 4L * C + 12) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(wb + p);
    const float *bb = T + d * 256 * C;
    const float *meta = bb + C;
    const float wlin = meta[0], wgb = meta[1], bias = meta[2];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int bins[1024];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long j = 0; j < d; j++) bins[j] = R[j * 256 + xi[j]];
        float z0 = bb[0], z1 = bb[1];
        for (long j = 0; j < d; j++) {
            const float *t = T + (j * 256 + xi[j]) * C;
            z0 += t[0]; z1 += t[1];
        }
        double F = 0.0;
        for (long t = 0; t < ntrees; t++) {
            const unsigned char *nd = wb + toff[t];
            long node = 0;
            for (;;) {
                int32_t f, thr, l, r; float v;
                memcpy(&f, nd + 20L * node, 4);
                memcpy(&thr, nd + 20L * node + 4, 4);
                if (f < 0) { memcpy(&v, nd + 20L * node + 16, 4); F += v; break; }
                memcpy(&l, nd + 20L * node + 8, 4);
                memcpy(&r, nd + 20L * node + 12, 4);
                node = bins[f] <= thr ? l : r;
            }
        }
        double score = (double)wlin * (double)(z1 - z0) + (double)wgb * F + (double)bias;
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```