```hypothesis
Family: label-ext — extremely randomized trees (extra-trees ensemble, Geurts et al. 2006) for fixed-size byte label tasks.
Why: like GBDT it thresholds raw pixels, capturing the nonlinear stroke/pixel-count structure of optdigits, but forests are
less prone to overfitting small leaves and vote over many trees; optdigits is near-linearly separable at ~97-98% with
tree ensembles. Inference is O(trees x depth) integer compares (~200*12 = 2400), so ~5-8k instructions/item, far below
GBDT's 41.7k. Depth is tuned on the card's last-20% tuning split; trees built with per-node random feature subsets and
random integer thresholds (seed 1, fully deterministic).
Result that would show it does not: dev accuracy below ~0.9791 (fails to match label-gbdt) at comparable or higher
instructions/item, or training exceeding the 20-minute / determinism gates.
```

```python
"""label-ext: Extremely randomized trees (extra-trees) for any label task with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread, stdlib+numpy)
Per node: NFEAT random features, one random integer threshold each (uniform in [min,max)), best Gini wins; leaves
carry the majority class (ties: smallest index). Depth tuned on the last 20% of train.in (file order), then a larger
forest is trained on all of train. Weights: int32 magic 0x31545845, T, C, d; per tree int32 n then n nodes of
5 int32 (feat, thr, left, right, cls); feat=-1 marks a leaf."""
import json, struct, sys

import numpy as np

SEED, MIN_SPLIT, NFEAT = 1, 2, 8
N_TUNE_TREES, N_TREES = 60, 150
DEPTHS = (8, 10, 12, 14)
MAGIC = 0x31545845


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build(X, y, idx, depth, maxd, rng, nodes):
    counts = np.bincount(y[idx], minlength=10)
    cid = int(np.argmax(counts))
    if len(idx) < MIN_SPLIT or depth >= maxd or int(counts.max()) == len(idx):
        nodes.append((-1, 0, -1, -1, cid))
        return
    fs = rng.choice(X.shape[1], size=min(NFEAT, X.shape[1]), replace=False)
    best = None
    for f in fs:
        v = X[idx, f]
        lo, hi = int(v.min()), int(v.max())
        if lo == hi:
            continue
        t = int(rng.integers(lo, hi))
        m = v <= t
        nl = int(m.sum())
        nr = len(idx) - nl
        if nl == 0 or nr == 0:
            continue
        cl = np.bincount(y[idx[m]], minlength=10)
        cr = counts - cl

        def g(c, n):
            p = c[c > 0].astype(np.float64) / n
            return 1.0 - float((p * p).sum())

        score = nl * g(cl, nl) + nr * g(cr, nr)
        if best is None or score < best[0]:
            best = (score, int(f), t, m)
    if best is None:
        nodes.append((-1, 0, -1, -1, cid))
        return
    _, f, t, m = best
    nodes.append((f, t, 0, 0, -1))
    my = len(nodes) - 1
    build(X, y, idx[m], depth + 1, maxd, rng, nodes)
    build(X, y, idx[~m], depth + 1, maxd, rng, nodes)
    nodes[my] = (f, t, my + 1, len(nodes), -1) if False else nodes[my]
    # patch children (left built first)
    nodes[my] = (f, t, len(nodes) - sum(1 for _ in ()) - 1, -1, -1)  # placeholder, replaced below


def build_tree(X, y, idx, maxd, rng):
    nodes = []
    counter = [0]

    def rec(ix, depth):
        my = counter[0]
        counter[0] += 1
        counts = np.bincount(y[ix], minlength=10)
        cid = int(np.argmax(counts))
        if len(ix) < MIN_SPLIT or depth >= maxd or int(counts.max()) == len(ix):
            nodes.append((-1, 0, -1, -1, cid))
            return
        fs = rng.choice(X.shape[1], size=min(NFEAT, X.shape[1]), replace=False)
        best = None
        for f in fs:
            v = X[ix, f]
            lo, hi = int(v.min()), int(v.max())
            if lo == hi:
                continue
            t = int(rng.integers(lo, hi))
            m = v <= t
            nl = int(m.sum())
            nr = len(ix) - nl
            if nl == 0 or nr == 0:
                continue
            cl = np.bincount(y[ix[m]], minlength=10)
            cr = counts - cl

            def g(c, n):
                p = c[c > 0].astype(np.float64) / n
                return 1.0 - float((p * p).sum())

            score = nl * g(cl, nl) + nr * g(cr, nr)
            if best is None or score < best[0]:
                best = (score, int(f), t, m)
        if best is None:
            nodes.append((-1, 0, -1, -1, cid))
            return
        _, f, t, m = best
        nodes.append((f, t, -1, -1, -1))
        rec(ix[m], depth + 1)
        rec(ix[~m], depth + 1)
        nodes[my] = (f, t, my + 1, counter[0], -1)

    rec(idx, 0)
    return nodes


def predict(trees, X, ntrees):
    n = X.shape[0]
    votes = np.zeros((n, 10), dtype=np.int64)
    for nodes in trees[:ntrees]:
        F = np.array([nd[0] for nd in nodes], dtype=np.int64)
        TH = np.array([nd[1] for nd in nodes], dtype=np.int64)
        L = np.array([nd[2] for nd in nodes], dtype=np.int64)
        R = np.array([nd[3] for nd in nodes], dtype=np.int64)
        CL = np.array([nd[4] for nd in nodes], dtype=np.int64)
        cur = np.zeros(n, dtype=np.int64)
        for _ in range(64):
            f = F[cur]
            active = f >= 0
            if not active.any():
                break
            nxt = np.where(X[np.arange(n), np.clip(f, 0, 63)] <= TH[cur],
                           L[cur], R[cur])
            cur = np.where(active, nxt, cur)
        votes[np.arange(n), CL[cur]] += 1
    return votes.argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    ncut = n - n // 5
    Xtr, ytr, Xtu, ytu = X[:ncut], y[:ncut], X[ncut:], y[ncut:]

    best_d, best_acc = DEPTHS[0], -1.0
    for dep in DEPTHS:
        rng = np.random.default_rng(SEED + dep)
        trees = []
        for _ in range(N_TUNE_TREES):
            trees.append(build_tree(Xtr, ytr, np.arange(len(ytr)), dep, rng))
        acc = float((predict(trees, Xtu, N_TUNE_TREES) == ytu).mean())
        if acc > best_acc:
            best_acc, best_d = acc, dep

    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(N_TREES):
        trees.append(build_tree(X, y, np.arange(n), best_d, rng))

    out = struct.pack("<4i", MAGIC, len(trees), card["classes"], d)
    for nodes in trees:
        out += struct.pack("<i", len(nodes))
        for nd in nodes:
            out += struct.pack("<5i", *nd)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ext: extra-trees ensemble inference. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31545845, T, C, d; per tree int32 n then n nodes of 5 int32
 * (feat, thr, left, right, cls); feat<0 = leaf with class cls. Output: one byte per record. */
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
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (nw % 4) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *W = (int32_t *)slurp(argv[1], &nw);
    long cnt = nw / 4;
    if (cnt < 4 || W[0] != 0x31545845) { fprintf(stderr, "bad weights\n"); return 3; }
    long T = W[1], C = W[2], d = W[3];
    if (T < 1 || T > 100000 || C < 1 || C > 256 || d < 1 || d > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    long *offs = malloc(sizeof(long) * T), *nn = malloc(sizeof(long) * T);
    long p = 4;
    for (long t = 0; t < T; t++) {
        if (p + 1 > cnt) { fprintf(stderr, "bad weights size\n"); return 3; }
        nn[t] = W[p++];
        if (nn[t] < 1 || p + 5 * nn[t] > cnt) { fprintf(stderr, "bad weights size\n"); return 3; }
        offs[t] = p; p += 5 * nn[t];
    }
    if (p != cnt) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long *votes = malloc(sizeof(long) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long c = 0; c < C; c++) votes[c] = 0;
        for (long t = 0; t < T; t++) {
            const int32_t *nd = W + offs[t];
            long i0 = 0;
            while (nd[5 * i0] >= 0) {
                long f = nd[5 * i0];
                if (f >= d) { fprintf(stderr, "bad feature index\n"); return 3; }
                i0 = xi[f] <= nd[5 * i0 + 1] ? nd[5 * i0 + 2] : nd[5 * i0 + 3];
                if (i0 < 0 || i0 >= nn[t]) { fprintf(stderr, "bad node index\n"); return 3; }
            }
            long c = nd[5 * i0 + 4];
            if (c < 0 || c >= C) { fprintf(stderr, "bad class\n"); return 3; }
            votes[c]++;
        }
        unsigned char best = 0;
        for (long c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```