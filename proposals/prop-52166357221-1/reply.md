```hypothesis
Family: label-forest — a bagged random forest of axis-aligned trees on the 64 raw pixel bytes (fixed seed,
deterministic), serialized as a flat node array per tree.
Why: optdigits is nearly separable by axis-aligned thresholds on pixel intensities; averaging many decorrelated
trees (random feature subsets per split, bootstrap) usually beats a single gradient-boosted model on small
noisy data and is very fast at inference: ~12 branch tests per tree, one 10-float add per tree, 100 trees ≈
a few thousand instructions per item — cheaper than label-gbdt's 41743 Ir/item, with accuracy expected
~0.98 (matching or beating 0.9791).
Falsified if: dev accuracy < 0.9791, or accuracy matches but Ir/item exceeds label-gbdt's. A sanity check:
a single stumped forest (5 trees, depth 4) should land near 0.90; if far below, the split search is broken.
```
```python
"""label-forest: bagged random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights format: int32 magic 0x52464D31, d, C, nTrees; per tree: int32 nNodes; then nodes:
int32 feat (-1 = leaf), int32 left, int32 right, float32 thresh, float32 post[C] (leaf class posterior)."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x52464D31
SEED, N_TREES, MAX_DEPTH, MIN_LEAF = 1, 100, 12, 3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def best_split(X, y, idx, feats, C):
    m = len(idx)
    ys = y[idx]
    total = np.bincount(ys, minlength=C).astype(np.float64)
    base = 1.0 - (total ** 2).sum() / (m * m)
    best, bf, bt = 1e-12, -1, 0.0  # require a real gini drop
    for f in feats:
        v = X[idx, f]
        o = np.argsort(v, kind="stable")
        vs, yo = v[o], ys[o]
        Y = np.zeros((m, C))
        Y[np.arange(m), yo] = 1.0
        cs = np.cumsum(Y, axis=0)
        tot = cs[-1]
        cuts = np.nonzero(vs[:-1] < vs[1:])[0]
        if len(cuts) == 0:
            continue
        L = cs[cuts]
        nL = (cuts + 1).astype(np.float64)
        R = tot - L
        nR = m - nL
        g = 1.0 - (L ** 2).sum(1) / (nL * nL) - (R ** 2).sum(1) / (nR * nR)
        i = int(np.argmin(g))
        if g[i] < base - best:
            best, bf, bt = base - g[i], f, (vs[cuts[i]] + vs[cuts[i] + 1]) / 2.0
    return bf, bt


def grow(X, y, idx, C, depth, rng):
    ys = y[idx]
    counts = np.bincount(ys, minlength=C).astype(np.float64)
    if depth >= MAX_DEPTH or len(idx) < 2 * MIN_LEAF or (counts > 0).sum() == 1:
        return [-1, -1, -1, 0.0, counts / counts.sum()]
    nf = max(1, int(math.sqrt(X.shape[1])))
    feats = rng.choice(X.shape[1], nf, replace=False)
    f, t = best_split(X, y, idx, feats, C)
    if f < 0:
        return [-1, -1, -1, 0.0, counts / counts.sum()]
    mask = X[idx, f] <= t
    left = grow(X, y, idx[mask], C, depth + 1, rng)
    right = grow(X, y, idx[~mask], C, depth + 1, rng)
    return [f, t, left, right]


def flatten(tree, nodes):
    feat, t, left, right = tree[0], tree[1], tree[2], tree[3]
    if feat < 0:
        nodes.append([-1, -1, -1, 0.0, tree[4]])
        return
    my = len(nodes)
    nodes.append([feat, 0, 0, t, None])
    nodes[my][1] = len(nodes)
    flatten(left, nodes)
    nodes[my][2] = len(nodes)
    flatten(right, nodes)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    out = struct.pack("<4i", MAGIC, d, C, N_TREES)
    for b in range(N_TREES):
        idx = rng.integers(0, n, n)
        nodes = []
        flatten(grow(X, y, idx, C, 0, rng), nodes)
        out += struct.pack("<i", len(nodes))
        for feat, l, r, t, post in nodes:
            out += struct.pack("<3i f", feat, l, r, t)
            out += (post.astype(np.float32) if post is not None else np.zeros(C, np.float32)).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-forest: ./infer weights.bin in.rec N — random-forest vote over byte records.
 * Format: see train.py. Output: one byte per record, the argmax class (first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], T = hd[3];
    if (d < 1 || C < 1 || C > 256 || T < 1) { fprintf(stderr, "bad header\n"); return 3; }
    /* validate total size: walk tree node counts */
    long need = 16;
    const unsigned char *w = (const unsigned char *)hd;
    for (int t = 0; t < T; t++) {
        if (need + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, w + need, 4);
        if (nn < 1) { fprintf(stderr, "bad tree\n"); return 3; }
        need += 4 + (long)nn * (16 + 4L * C);
    }
    if (need != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    const unsigned char *wbase = w;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) score[c] = 0.0f;
        const unsigned char *tw = wbase + 16;
        for (int t = 0; t < T; t++) {
            int32_t nn; memcpy(&nn, tw, 4);
            const unsigned char *nodes = tw + 4;
            int32_t node = 0;
            while (1) {
                const unsigned char *nd = nodes + (long)node * (16 + 4L * C);
                int32_t feat; memcpy(&feat, nd, 4);
                if (feat < 0) {
                    const float *post = (const float *)(nd + 16);
                    for (int c = 0; c < C; c++) score[c] += post[c];
                    break;
                }
                int32_t l, r; float th;
                memcpy(&l, nd + 4, 4); memcpy(&r, nd + 8, 4); memcpy(&th, nd + 12, 4);
                node = (xi[feat] <= th) ? l : r;
                if (node < 0 || node >= nn) { fprintf(stderr, "bad node\n"); return 3; }
            }
            tw = nodes + (long)nn * (16 + 4L * C);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        unsigned char h[5] = {1, 0, 0, 0, best};
        fwrite(h, 1, 5, stdout);
    }
    return 0;
}
```