```hypothesis
Family: label-forest — a bagged random forest of axis-aligned decision trees (Breiman 2001), a different family from label-gbdt (no boosting, no shrinkage; majority vote over independently bootstrapped trees).
Why it should do well: optdigits is 64 ordinal pixel counts, ideal for cheap threshold splits; forests are near state-of-the-art on optdigits (~0.97-0.98 dev) and inference is a fixed sequence of integer compares and jumps, so I expect ~0.975+ accuracy at roughly 10-20k instructions/item — matching label-mlp16's 0.977 at a similar or lower cost and approaching label-gbdt's 0.979 at much lower cost than boosting ensembles.
Determinism: fixed seed, fixed feature subsample per node (first-wins tie-breaks), byte-identical weights across runs.
What would show it does not: if dev accuracy falls below label-linear (0.9613) or cost exceeds label-gbdt's 41743 Ir/item, the family adds nothing over existing tree/linear models and should be dropped.
```
```python
"""Random forest family for label tasks with fixed-size byte items (label-forest).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
NTREES bagged trees, per-node random feature subsample, gini splits on integer thresholds.
Weights: int32 magic 0x52464931, d, C, ntrees, then ntrees node counts, then nodes:
each node is 4 int32 {feat, thr, left, right}; leaf: feat=-1, thr=class, left=right=-1."""
import json, struct, sys

import numpy as np

NTREES, MAXD, FSUB, SEED = 250, 20, 8, 1
MAGIC = 0x52464931


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, idx, depth, nodes, rng, d, C):
    n = len(idx)
    yc = y[idx]
    cnt = np.bincount(yc, minlength=C)
    if depth >= MAXD or cnt.max() == n or n < 2:
        nodes.append([-1, int(cnt.argmax()), -1, -1])
        return
    best = None
    feats = np.sort(rng.choice(d, min(FSUB, d), replace=False))
    for f in feats:
        v = X[idx, f]
        order = np.argsort(v, kind="stable")
        sv = v[order]
        diff = np.nonzero(sv[1:] != sv[:-1])[0]
        if len(diff) == 0:
            continue
        Ys = np.zeros((n, C), dtype=np.int64)
        Ys[np.arange(n), yc[order]] = 1
        cum = np.cumsum(Ys, axis=0)
        b = diff + 1
        cl = cum[b - 1]
        nl = b.astype(np.int64)
        nr = n - nl
        cr = cnt - cl
        gl = 1.0 - (cl.astype(np.float64) ** 2).sum(1) / (nl.astype(np.float64) ** 2)
        gr = 1.0 - (cr.astype(np.float64) ** 2).sum(1) / (nr.astype(np.float64) ** 2)
        g = (gl * nl + gr * nr) / n
        i = int(np.argmin(g))
        if best is None or g[i] < best[0]:
            best = (float(g[i]), int(f), int(sv[b[i] - 1]))
    if best is None:
        nodes.append([-1, int(cnt.argmax()), -1, -1])
        return
    _, f, thr = best
    mask = X[idx, f] <= thr
    if mask.all() or (~mask).all():
        nodes.append([-1, int(cnt.argmax()), -1, -1])
        return
    nodes.append([f, thr, -1, -1])
    pi = len(nodes) - 1
    build_tree(X, y, idx[mask], depth + 1, nodes, rng, d, C)
    li = pi + 1
    ri = len(nodes)
    build_tree(X, y, idx[~mask], depth + 1, nodes, rng, d, C)
    nodes[pi][2] = li
    nodes[pi][3] = ri


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)
    n = len(X)
    counts, all_nodes = [], []
    for _ in range(NTREES):
        boot = rng.integers(0, n, n)
        nodes = []
        build_tree(X, y, boot, 0, nodes, rng, d, C)
        counts.append(len(nodes))
        all_nodes.extend(nodes)
    out = struct.pack("<4i", MAGIC, d, C, NTREES)
    out += struct.pack("<%di" % NTREES, *counts)
    out += struct.pack("<%di" % (4 * len(all_nodes)),
                       *[v for nd in all_nodes for v in nd])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Random forest for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority-vote argmax class (first max wins).
 * Format: int32 magic 0x52464931, d, C, ntrees; ntrees node counts; then per node 4 int32
 * {feat, thr, left, right} (leaf: feat=-1, thr=class). Tree t's root is the cumulative offset. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x52464931

typedef struct { int32_t f, t, l, r; } node_t;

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], C = hd[2], nt = hd[3];
    if (d < 1 || C < 1 || C > 256 || nt < 1 || nt > 65536) { fprintf(stderr, "bad weights\n"); return 3; }
    long total = 0;
    if (nw < 16 + 4L * nt) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *cnts = hd + 4;
    for (int32_t t = 0; t < nt; t++) {
        if (cnts[t] < 1) { fprintf(stderr, "bad weights size\n"); return 3; }
        total += cnts[t];
    }
    if (nw != 16 + 4L * nt + 16L * total) { fprintf(stderr, "bad weights size\n"); return 3; }
    const node_t *nodes = (const node_t *)(cnts + nt);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = malloc(sizeof(int) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int) * C);
        long base = 0;
        for (int32_t t = 0; t < nt; t++) {
            long idx = base;
            while (nodes[idx].f >= 0)
                idx = (xi[nodes[idx].f] <= (unsigned)nodes[idx].t) ? nodes[idx].l : nodes[idx].r;
            votes[nodes[idx].t]++;
            base += cnts[t];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```