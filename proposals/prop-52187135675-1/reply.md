```hypothesis
Family: label-rf — a random forest (bagged decision trees with per-node random feature
subsets), a different training algorithm from label-gbdt (boosting: sequential residual
fitting; RF: parallel bootstrap averaging), exported as flat node arrays.
Why here: optdigits is 64 ordinal features with 2867 train items; axis-aligned ensembles
are near the ceiling (gbdt 0.9791) and bagging + feature subsampling gives decorrelated
trees, so the vote should land in the same 0.975-0.98 band. Inference is one array-indexed
walk per tree (~depth 12 hops, no float math), so ~32 trees should match label-mlp16
(0.9770 @ 8686 Ir) at well under 6k instructions/item and be far below label-gbdt's 41743.
Settings are fixed a priori (no tuning), seed 1, single thread, numpy only, deterministic.
Falsified if: dev accuracy < 0.97 (ensemble averaging fails on this small set) or
Ir/item >= label-mlp16's 8686 (walk cost too high) — then RF is dominated on this task.
```
```python
"""Random forest family for label tasks with fixed-size byte items (label-rf).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Bootstrap-aggregated classification trees: per node a random feature subset, best gini
split on integer thresholds (left = value <= thr), depth-limited, majority-vote leaves.
Exported: int32 magic 0x52464C31 ("RFL1"), nTrees; per tree: nnodes int32, then int32
arrays feat (-1 = leaf), thr, left, right, cls (argmax class at leaf)."""
import json, struct, sys

import numpy as np

NTREES, MAXDEPTH, MTRY, MINLEAF, SEED = 32, 12, 8, 3, 1
MAGIC = 0x52464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, idx, rng, d, C):
    feat, thr, left, right, cls = [], [], [], [], []

    def rec(ii, depth):
        my = len(feat)
        feat.append(-1); thr.append(0); left.append(-1); right.append(-1); cls.append(0)
        cnt = np.bincount(y[ii], minlength=C)
        n = len(ii)
        if depth >= MAXDEPTH or n < 2 * MINLEAF or cnt.max() == n:
            cls[my] = int(np.argmax(cnt))
            return
        parent_gini = 1.0 - ((cnt / n) ** 2).sum()
        best = (parent_gini, -1, -1)
        for f in rng.choice(d, MTRY, replace=False):
            v = X[ii, f]
            mat = np.zeros((17, C))
            np.add.at(mat, (v, y[ii]), 1.0)
            cl = np.cumsum(mat, axis=0)[:16]
            cr = cnt - cl
            nl = cl.sum(1); nr = n - nl
            ok = (nl >= MINLEAF) & (nr >= MINLEAF)
            gl = 1.0 - (cl ** 2 / np.maximum(nl, 1)[:, None]).sum(1)
            gr = 1.0 - (cr ** 2 / np.maximum(nr, 1)[:, None]).sum(1)
            g = (nl * gl + nr * gr) / n
            g[~ok] = np.inf
            j = int(np.argmin(g))
            if g[j] < best[0]:
                best = (g[j], int(f), j)
        g0, f, t = best
        if f < 0:
            cls[my] = int(np.argmax(cnt))
            return
        m = X[ii, f] <= t
        feat[my] = f; thr[my] = t
        left[my] = rec(ii[m], depth + 1)
        right[my] = rec(ii[~m], depth + 1)

    rec(idx, 0)
    return feat, thr, left, right, cls


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    out = struct.pack("<2i", MAGIC, NTREES)
    for _ in range(NTREES):
        idx = rng.integers(0, n, n)
        f, t, l, r, c = build_tree(X, y, idx, rng, d, C)
        nn = len(f)
        out += struct.pack("<i", nn)
        out += np.array(f, "<i4").tobytes() + np.array(t, "<i4").tobytes()
        out += np.array(l, "<i4").tobytes() + np.array(r, "<i4").tobytes()
        out += np.array(c, "<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Random forest (label-rf): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority-voted class
 * (first max wins on ties). Format: int32 magic 0x52464C31, nTrees; per tree:
 * int32 nnodes, int32 feat[], thr[], left[], right[], cls[] (feat<0 = leaf). */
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

typedef struct { int32_t *feat, *thr, *lf, *rt, *cls; int32_t nn; } Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *w = (int32_t *)slurp(argv[1], &nw);
    if (nw < 8 || w[0] != 0x52464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nt = w[1];
    if (nt < 1 || nt > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    Tree *ts = malloc(sizeof(Tree) * (size_t)nt);
    long off = 2;
    for (int t = 0; t < nt; t++) {
        if (off + 1 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn = w[off++];
        if (nn < 1 || off + 5L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        ts[t].nn = nn; ts[t].feat = w + off; off += nn;
        ts[t].thr = w + off; off += nn;
        ts[t].lf = w + off; off += nn;
        ts[t].rt = w + off; off += nn;
        ts[t].cls = w + off; off += nn;
        for (int32_t i = 0; i < nn; i++)
            if (ts[t].feat[i] < -1 || ts[t].lf[i] < -1 || ts[t].lf[i] >= nn ||
                ts[t].rt[i] < -1 || ts[t].rt[i] >= nn || ts[t].cls[i] < 0 || ts[t].cls[i] > 255) {
                fprintf(stderr, "bad weights content\n"); return 3;
            }
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float votes[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        for (int c = 0; c < 256; c++) votes[c] = 0.0f;
        for (int t = 0; t < nt; t++) {
            const Tree *tr = &ts[t];
            int32_t nd = 0;
            while (tr->feat[nd] >= 0)
                nd = (xi[tr->feat[nd]] <= (uint32_t)tr->thr[nd]) ? tr->lf[nd] : tr->rt[nd];
            votes[tr->cls[nd]] += 1.0f;
        }
        unsigned char best = 0;
        for (int c = 1; c < 256; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```