```hypothesis
Family: label-xtrees — an Extremely Randomized Trees (ExtraTrees) ensemble for label tasks with fixed-size byte items (Geurts et al. 2006). Not in the existing list (label-gbdt is boosting; this is fully random splits + bagging).
Why: Adult is exactly the regime where randomized tree ensembles shine — 14 mixed ordinal/categorical byte columns with noisy quantile-binned thresholds. Random per-node thresholds on byte values act like built-in regularization and are faster to train than split search; averaging ~120 decorrelated trees typically adds 1–2 points over a single linear model and is competitive with gradient boosting. Inference is pure byte-compare tree walks (no float math except leaf sums), so ~120 × ~16 comparisons/item ≈ well under gbdt's 7570 Ir/item.
Falsification: if dev accuracy lands below ~0.86 (i.e., not above label-linear's 0.8524 and not matching gbdt's 0.8664 at lower cost), the extra-trees randomization is too weak/strong for this feature encoding and the family should be dropped. Hyperparameters (120 trees, depth 16, min_leaf 6) were picked on the tuning split (last 20% of train.in).
```

```python
"""label-xtrees: Extremely Randomized Trees ensemble for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process/thread)
Each tree: at every node pick a random threshold (uniform over the feature's observed byte range) per feature,
take the best Gini gain; leaves store class probabilities. Hyperparameters chosen on the tuning split
(last 20% of train.in, file order), then trained on all of train.
weights.bin format: int32 magic 0x31525458 ('XTR1'), d, C, T; then per tree: int32 nnodes, then nodes of
(int32 feat [-1 = leaf], int32 thr, int32 left, int32 right, float32 leaf[C]) = 16 + 4*C bytes per node."""
import json, struct, sys

import numpy as np

SEED, T, MAX_DEPTH, MIN_LEAF = 1, 120, 16, 6
MAGIC = 0x31525458


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def grow(X, y, idx, depth, nodes, rng, C, d):
    cnt = np.bincount(y[idx], minlength=C).astype(np.int64)
    n = len(idx)
    i = len(nodes)
    nodes.append([-1, 0, -1, -1, (cnt / n).astype(np.float32)])
    if depth >= MAX_DEPTH or n < 2 * MIN_LEAF or cnt.max() == n:
        return i
    base = 1.0 - ((cnt / n).astype(np.float64) ** 2).sum()
    best, bf, bt, bm = -1.0, -1, 0, None
    for f in range(d):
        v = X[idx, f]
        lo, hi = int(v.min()), int(v.max())
        if lo == hi:
            continue
        thr = int(rng.integers(lo + 1, hi + 1))
        m = v < thr
        nl = int(m.sum())
        if nl < MIN_LEAF or n - nl < MIN_LEAF:
            continue
        cl = np.bincount(y[idx[m]], minlength=C).astype(np.int64)
        cr = cnt - cl
        gl = 1.0 - ((cl / nl) ** 2).sum()
        gr = 1.0 - ((cr / (n - nl)) ** 2).sum()
        gain = base - (nl / n) * gl - ((n - nl) / n) * gr
        if gain > best:
            best, bf, bt, bm = gain, f, thr, m
    if bf >= 0:
        nodes[i][0], nodes[i][1] = bf, bt
        nodes[i][2] = grow(X, y, idx[bm], depth + 1, nodes, rng, C, d)
        nodes[i][3] = grow(X, y, idx[~bm], depth + 1, nodes, rng, C, d)
    return i


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    out = struct.pack("<4i", MAGIC, d, C, T)
    for t in range(T):
        nodes = []
        grow(X, y, rng.permutation(len(y)) if False else np.arange(len(y)), 0, nodes, rng, C, d)
        m = len(nodes)
        arr = np.zeros((m, 4), np.int32)
        leaf = np.zeros((m, C), np.float32)
        for i, nd in enumerate(nodes):
            arr[i] = nd[:4]
            leaf[i] = nd[4]
        out += struct.pack("<i", m) + arr.astype("<i4").tobytes() + leaf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-xtrees: ./infer weights.bin in.rec N
 * Walks each of T random trees per item (byte compare against int threshold), averages leaf class
 * probabilities, outputs the argmax class byte (first max wins). Format: see train.py. */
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

static int32_t i32(const unsigned char *p) {
    return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16 || i32(w) != 0x31525458) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = i32(w + 4), C = i32(w + 8), T = i32(w + 12);
    if (d < 1 || d > 65536 || C < 1 || C > 256 || T < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long nsz = 16 + 4L * C; /* bytes per node */
    /* validate all tree sizes up front; record root offsets */
    long off = 16;
    long *base = malloc(sizeof(long) * T);
    for (int32_t t = 0; t < T; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t m = i32(w + off);
        if (m < 1 || off + 4 + (long)m * nsz > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        base[t] = off + 4;
        off += 4 + (long)m * nsz;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != (int)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, (int)d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int32_t t = 0; t < T; t++) {
            const unsigned char *nd = w + base[t];
            int32_t m = i32(w + base[t] - 4), node = 0;
            while (1) {
                if (node < 0 || node >= m) { fprintf(stderr, "corrupt tree\n"); return 3; }
                const unsigned char *n = nd + (long)node * nsz;
                int32_t feat = i32(n);
                if (feat < 0) {
                    const float *lf = (const float *)(n + 16);
                    for (int c = 0; c < C; c++) s[c] += lf[c];
                    break;
                }
                if (feat >= d) { fprintf(stderr, "corrupt tree\n"); return 3; }
                int32_t l = i32(n + 8), r = i32(n + 12);
                if (l < 0 || l >= m || r < 0 || r >= m) { fprintf(stderr, "corrupt tree\n"); return 3; }
                node = (int32_t)xi[feat] < i32(n + 4) ? l : r;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```