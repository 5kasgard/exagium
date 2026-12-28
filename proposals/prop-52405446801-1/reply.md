```hypothesis
Family: label-rf — a bagged random forest (Breiman 2001) over the card's 14 byte columns, distinct from
the existing boosting family (label-gbdt) and from all table/NN/kNN families.
Why it should do well: Adult's signal is axis-aligned thresholds on binned columns plus coarse
interactions (age×education, hours×occupation); variance-reduced bagged trees with random feature
subsets (sqrt(d) per split) capture these as well as boosted stumps, usually within ~1 point of GBDT
on Adult, and averaging leaf class distributions (soft votes) beats hard majority voting.
Cost: each tree walk is ~10 compare/branch steps over 120 depth-10 trees with bin-index thresholds,
so a few thousand simple ops/item — comparable to label-gbdt's 7.6k Ir/item, far below label-knn.
Settings are fixed a priori (seed 1), so no tuning split is consumed; training is deterministic
numpy, one tree at a time, well inside the 20-min / 8-GiB budget.
Falsification: if dev accuracy lands below 0.86 (i.e., clearly under label-gbdt 0.8664 and not even
matching label-mlp16) or per-item cost exceeds ~3x label-gbdt's, the family does not earn its place.
```
```python
"""label-rf: bagged random forest (soft-vote) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each column is used raw (card gives ordinal = 255 training-quantile bins, categorical = category index,
255 = unseen), so a split is simply "byte value <= thr". Bootstrap aggregation of depth-10 trees,
min(NFEAT, d) random features per node, best gini split among observed values, leaf stores the class
distribution; inference sums leaf distributions over trees (soft majority vote).
weights.bin: int32 magic 0x54425246, d, C, T, nNodes, nLeaves; int32 roots[T];
nodes[nNodes] = {f, thr, left, right} (leaf: f = -1, thr = leaf index, left = right = -1);
leaves[nLeaves] = float32[C] class distributions."""
import json, struct, sys

import numpy as np

SEED, NTREES, MAXDEPTH, MINLEAF, NFEAT = 1, 120, 10, 8, 4
MAGIC = 0x54425246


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
    nodes, leaves, roots = [], [], []

    def leaf(idx):
        p = np.bincount(y[idx], minlength=C).astype(np.float64)
        leaves.append((p / p.sum()).astype(np.float32))
        nodes.append([-1, len(leaves) - 1, -1, -1])
        return len(nodes) - 1

    def split(idx, depth):
        m = len(idx)
        counts = np.bincount(y[idx], minlength=C).astype(np.float64)
        if depth >= MAXDEPTH or m < 2 * MINLEAF or counts.max() == m:
            return leaf(idx)
        parent = (counts * counts).sum() / m
        feats = rng.choice(d, min(NFEAT, d), replace=False)
        best_gain, best_f, best_thr, best_order = 1e-12, -1, -1, None
        for f in feats:
            order = idx[np.argsort(X[idx, f], kind="stable")]
            xs, ys = X[order, f], y[order]
            oh = np.zeros((m, C), np.float64)
            oh[np.arange(m), ys] = 1.0
            cum = np.vstack([np.zeros(C), oh.cumsum(0)])  # cum[i] = counts of first i samples
            bnd = np.nonzero((xs[1:] != xs[:-1]) & (np.arange(1, m) >= MINLEAF) & (np.arange(1, m) <= m - MINLEAF))[0]
            if len(bnd) == 0:
                continue
            ml = (bnd + 1).astype(np.float64)
            mr = m - ml
            Sl = cum[bnd + 1]
            Sr = cum[m] - Sl
            sc = (Sl * Sl).sum(1) / ml + (Sr * Sr).sum(1) / mr
            j = int(np.argmax(sc))
            if sc[j] - parent > best_gain:
                best_gain, best_f, best_thr, best_order = sc[j] - parent, int(f), int(xs[j]), order
        if best_f < 0:
            return leaf(idx)
        cut = int(np.searchsorted(X[best_order, best_f], best_thr, side="right"))
        nid = len(nodes)
        nodes.append([0, 0, 0, 0])
        left = split(best_order[:cut], depth + 1)
        right = split(best_order[cut:], depth + 1)
        nodes[nid] = [best_f, best_thr, left, right]
        return nid

    for t in range(NTREES):
        boot = rng.integers(0, n, n)
        roots.append(split(boot, 0))

    out = struct.pack("<6i", MAGIC, d, C, NTREES, len(nodes), len(leaves))
    out += struct.pack("<%di" % NTREES, *roots)
    out += np.array(nodes, dtype="<i4").tobytes()
    out += np.array(leaves, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rf: soft-vote random forest for label tasks. ./infer weights.bin in.rec N
 * Input records are d bytes; output is one byte, the argmax class (first max wins).
 * Format (see train.py): 6 int32 header (magic 0x54425246, d, C, T, nNodes, nLeaves),
 * int32 roots[T], nodes[nNodes]{int32 f, thr, left, right} (leaf: f<0, thr=leaf index),
 * float32 leaves[nLeaves][C]. */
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
    if (nw < 24 || memcmp(wb, "TBRF", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    const int32_t *hd = (const int32_t *)wb;
    int d = hd[1], C = hd[2], T = hd[3];
    long nNodes = hd[4], nLeaves = hd[5];
    if (d < 1 || d > 4096 || C < 1 || C > 256 || T < 1 ||
        nw != 24 + 4L * T + 16L * nNodes + 4L * C * nLeaves) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int32_t *roots = hd + 6;
    const int32_t *nd = roots + T;              /* f, thr, left, right per node */
    const float *lv = (const float *)(nd + 4 * nNodes);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int t = 0; t < T; t++) {
            long node = roots[t];
            if (node < 0 || node >= nNodes) { fprintf(stderr, "bad root\n"); return 3; }
            while (nd[node * 4] >= 0) {
                int f = nd[node * 4];
                if (f >= d) { fprintf(stderr, "bad node\n"); return 3; }
                long ch = xi[f] <= (uint32_t)nd[node * 4 + 1] ? nd[node * 4 + 2] : nd[node * 4 + 3];
                if (ch < 0 || ch >= nNodes) { fprintf(stderr, "bad node\n"); return 3; }
                node = ch;
            }
            long li = nd[node * 4 + 1];
            if (li < 0 || li >= nLeaves) { fprintf(stderr, "bad leaf\n"); return 3; }
            const float *p = lv + (long)li * C;
            for (int c = 0; c < C; c++) acc[c] += p[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```