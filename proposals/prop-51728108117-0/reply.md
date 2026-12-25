```hypothesis
Family: label-forest — a bagged random forest of axis-aligned CART trees (Breiman 2001), trained with
extra-trees-style random thresholds. This is a different family from label-gbdt: no boosting, no gradient
bookkeeping; variance reduction by bootstrap + feature subsampling over per-pixel splits, which suits optdigits
(64 ordinal 0..16 features, ~2.9k samples, pixels near-uncorrelated noise tolerance). Inference is a fixed
traversal summing leaf class distributions — expected ~30–40k Ir/item, similar to gbdt but with better
calibrated per-class votes from probability averaging; accuracy on UCI optdigits for RF is typically
0.97–0.98, i.e. matching label-gbdt (0.9791) at comparable or lower cost. Deterministic via fixed seed,
bootstrap sampled from a seeded generator. Result showing it fails: dev accuracy below ~0.96 (no better than
label-linear/wisard tier) or Ir/item clearly above label-gbdt's 41743 without an accuracy gain.
```
```python
"""label-forest: bagged random forest (extra-trees thresholds) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single process)
Bootstrap-aggregated axis-aligned CART trees; per node, MTRY random features, NTHR random thresholds,
gini chosen. Leaves store the class distribution; inference averages distributions over trees.
Weights format: int32 magic 0x52464531, ntree, C, d; then per tree: int32 nnodes, then
int32 feat[nn], float32 thr[nn], int32 left[nn], int32 right[nn], float32 dist[nn][C] (feat<0 = leaf)."""
import json, struct, sys

import numpy as np

NTREE, SEED, MTRY, NTHR, MINLEAF, MAXDEPTH = 150, 7, 8, 8, 2, 16
MAGIC = 0x52464531


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)

    nodes = []

    def build(rows, depth):
        yc = y[rows]
        cnt = np.bincount(yc, minlength=C).astype(np.float64)
        dist = (cnt / len(rows)).astype(np.float32)
        idx = len(nodes)
        nodes.append([-1, 0.0, -1, -1, dist])
        if depth >= MAXDEPTH or len(rows) < 2 * MINLEAF or cnt.max() == len(rows):
            return
        best, bestg = None, 1e18
        feats = rng.choice(d, MTRY, replace=False)
        for f in feats:
            v = X[rows, f].astype(np.float64)
            lo, hi = v.min(), v.max()
            if lo == hi:
                continue
            thrs = lo + (hi - lo) * (rng.random(NTHR) * 0.9 + 0.05)
            for t in thrs:
                m = v <= t
                nl = int(m.sum())
                nr = len(rows) - nl
                if nl < MINLEAF or nr < MINLEAF:
                    continue
                cl = np.bincount(yc[m], minlength=C).astype(np.float64)
                cr = cnt - cl
                gl = 1.0 - ((cl / nl) ** 2).sum()
                gr = 1.0 - ((cr / nr) ** 2).sum()
                g = (nl * gl + nr * gr) / len(rows)
                if g < bestg:
                    bestg, best = g, (f, float(t), m)
        if best is None:
            return
        f, t, m = best
        li = build(rows[m], depth + 1)
        ri = build(rows[~m], depth + 1)
        nodes[idx][0], nodes[idx][1], nodes[idx][2], nodes[idx][3] = f, t, li, ri

    trees = []
    for _ in range(NTREE):
        boot = rng.integers(0, n, n)
        nodes.clear()
        build(boot, 0)
        trees.append([list(x) for x in nodes])

    out = struct.pack("<4i", MAGIC, NTREE, C, d)
    for tr in trees:
        nn = len(tr)
        feat = np.array([x[0] for x in tr], dtype=np.int32)
        thr = np.array([x[1] for x in tr], dtype=np.float32)
        left = np.array([x[2] for x in tr], dtype=np.int32)
        right = np.array([x[3] for x in tr], dtype=np.int32)
        dist = np.stack([x[4] for x in tr]).astype("<f4")
        out += struct.pack("<i", nn)
        out += feat.tobytes() + thr.tobytes() + left.tobytes() + right.tobytes() + dist.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-forest: bagged random forest inference. ./infer weights.bin in.rec N
 * Averages leaf class distributions over trees; outputs one byte per record, the argmax class (first max wins).
 * Format: int32 magic 0x52464531, ntree, C, d; per tree: int32 nnodes, int32 feat[nn], float32 thr[nn],
 * int32 left[nn], int32 right[nn], float32 dist[nn][C]. feat<0 marks a leaf. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, ntree, C, d;
    memcpy(&magic, w, 4); memcpy(&ntree, w + 4, 4); memcpy(&C, w + 8, 4); memcpy(&d, w + 12, 4);
    if (magic != 0x52464531 || ntree < 1 || ntree > 4096 || C < 1 || C > 256 || d < 1 || d > 4096) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    typedef struct { int32_t *feat, *left, *right; float *thr, *dist; int32_t nn; } Tree;
    Tree *tr = malloc(sizeof(Tree) * (size_t)ntree);
    if (!tr) { fprintf(stderr, "oom\n"); return 3; }
    long off = 16;
    for (int32_t t = 0; t < ntree; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, w + off, 4); off += 4;
        if (nn < 1 || nn > (1 << 24) || nn * (16L + 4L * C) > nw - off) {
            fprintf(stderr, "bad weights size\n"); return 3;
        }
        tr[t].nn = nn;
        tr[t].feat = (int32_t *)(w + off); off += 4L * nn;
        tr[t].thr = (float *)(w + off); off += 4L * nn;
        tr[t].left = (int32_t *)(w + off); off += 4L * nn;
        tr[t].right = (int32_t *)(w + off); off += 4L * nn;
        tr[t].dist = (float *)(w + off); off += 4L * nn * C;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int32_t t = 0; t < ntree; t++) {
            int32_t node = 0;
            while (tr[t].feat[node] >= 0) {
                float v = (float)xi[tr[t].feat[node]];
                node = v <= tr[t].thr[node] ? tr[t].left[node] : tr[t].right[node];
                if (node < 0 || node >= tr[t].nn) { fprintf(stderr, "bad tree\n"); return 3; }
            }
            const float *p = tr[t].dist + (long)node * C;
            for (int c = 0; c < C; c++) s[c] += p[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```