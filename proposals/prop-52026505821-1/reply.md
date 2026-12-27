```hypothesis
Family: label-extratrees — Extremely Randomized Trees (Geurts et al. 2006) for fixed-size byte items.
Why here: optdigits is a small, low-dimensional (64 ordinal pixels) classification problem where axis-aligned
threshold ensembles excel; ExtraTrees adds random per-split thresholds over random 8-pixel subsets, giving more
decorrelated trees than plain forests, and 200 soft-voting trees should land at or above label-gbdt's 0.9791
(ExtraTrees is typically a bit stronger than GBDT on optdigits-like data). Inference is only ~200 root-to-leaf
paths (~10 comparisons each) plus 10-vote accumulation: ~4-6k Ir/item, roughly 10x cheaper than label-gbdt's
41743 Ir/item, so even matching accuracy wins on cost. Training is pure numpy tree building, well inside 20 min,
deterministic via one seeded generator (byte-identical weights on rerun).
What would show it fails: dev accuracy below ~0.979 with no cost advantage, or trees collapsing to stumps
(constant-pixel nodes dominate) giving near-majority accuracy.
```

```python
"""ExtraTrees family for label tasks with fixed-size byte items (Geurts, Ernst & Wehenkel 2006).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread, numpy only)
Each split picks MAXF random pixels, takes the first that is non-constant, and a uniform random threshold in
[min,max]; leaves store class counts (soft voting). 200 unpruned-but-depth-limited trees, no bootstrap.
Weights format: int32 magic 0x31525458, n_trees, C, d; per tree: int32 n_nodes, then per node
int32 left, int32 right, int32 feature (-1 for leaf), float64 threshold, uint16[C] class counts."""
import json, struct, sys

import numpy as np

NTREES, MAXDEPTH, MINLEAF, MAXF, SEED = 200, 25, 2, 8, 1
MAGIC = 0x31525458  # "XTR1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NTREES):
        nodes = []

        def build(idx, depth):
            counts = np.bincount(y[idx], minlength=C).astype(np.uint16)
            if depth >= MAXDEPTH or idx.size < 2 * MINLEAF or int(counts.max()) == idx.size:
                nodes.append([-1, -1, -1, 0.0, counts])
                return len(nodes) - 1
            split = None
            for f in rng.choice(d, MAXF, replace=False):
                v = X[idx, int(f)]
                lo, hi = int(v.min()), int(v.max())
                if lo >= hi:
                    continue
                thr = float(rng.uniform(lo, hi))
                m = v <= thr
                nl = int(m.sum())
                if nl >= MINLEAF and idx.size - nl >= MINLEAF:
                    split = (int(f), thr, idx[m], idx[~m])
                    break
            if split is None:
                nodes.append([-1, -1, -1, 0.0, counts])
                return len(nodes) - 1
            f, thr, li, ri = split
            me = len(nodes)
            nodes.append(None)
            l = build(li, depth + 1)
            r = build(ri, depth + 1)
            nodes[me] = [l, r, f, thr, counts]
            return me

        build(np.arange(n), 0)
        trees.append(nodes)
    out = struct.pack("<4i", MAGIC, NTREES, C, d)
    for nodes in trees:
        out += struct.pack("<i", len(nodes))
        for nd in nodes:
            out += struct.pack("<3i", nd[0], nd[1], nd[2]) + struct.pack("<d", nd[3]) + nd[4].astype("<u2").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* ExtraTrees soft-voting classifier: ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel counts); output is one byte, the argmax class (first max wins).
 * Format: see train.py. Node = left,right,feature (int32 x3), threshold (float64), uint16 counts[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nt, C, d;
    memcpy(&magic, wb, 4); memcpy(&nt, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&d, wb + 12, 4);
    if (magic != 0x31525458 || nt < 1 || nt > 65536 || C < 1 || C > 256 || d < 1 || d > 4096) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long nodesz = 12 + 8 + 2L * C;
    /* pass 1: count nodes and validate the full size */
    long off = 16, total = 0;
    int32_t *tn = malloc(sizeof(int32_t) * nt);
    for (int32_t t = 0; t < nt; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, wb + off, 4); off += 4;
        if (nn < 1 || off + nn * nodesz > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        tn[t] = nn; total += nn; off += nn * nodesz;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *L = malloc(sizeof(int32_t) * total), *R = malloc(sizeof(int32_t) * total), *F = malloc(sizeof(int32_t) * total);
    double *TH = malloc(sizeof(double) * total);
    uint16_t *CNT = malloc(2L * total * C);
    int32_t *tstart = malloc(sizeof(int32_t) * nt);
    off = 16; long g = 0;
    for (int32_t t = 0; t < nt; t++) {
        off += 4; tstart[t] = (int32_t)g;
        for (int32_t i = 0; i < tn[t]; i++, g++) {
            memcpy(&L[g], wb + off, 4); memcpy(&R[g], wb + off + 4, 4); memcpy(&F[g], wb + off + 8, 4);
            memcpy(&TH[g], wb + off + 12, 8); memcpy(CNT + g * C, wb + off + 20, 2L * C);
            off += nodesz;
        }
    }
    free(wb); free(tn);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int32_t votes[256];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int32_t) * C);
        for (int32_t t = 0; t < nt; t++) {
            long nd = tstart[t];
            while (L[nd] >= 0) nd = ((double)xi[F[nd]] <= TH[nd]) ? L[nd] : R[nd];
            const uint16_t *c = CNT + nd * C;
            for (int cc = 0; cc < C; cc++) votes[cc] += c[cc];
        }
        unsigned char best = 0;
        for (int cc = 1; cc < C; cc++) if (votes[cc] > votes[best]) best = (unsigned char)cc;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```