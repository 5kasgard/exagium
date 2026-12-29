```hypothesis
Family: label-extrees — Extremely Randomized Trees (ExtraTrees, Geurts et al. 2006) for label tasks with
fixed-size byte items. Whole-data ensembles of depth-limited trees whose split feature AND threshold are both
drawn at random (no gain search), with Laplace-smoothed leaf class distributions summed as soft votes.
Why here: optdigits pixels are near-noise-free ordinal counts; variance-reduced randomized ensembles are known
to match boosted trees on such data while inference is just depth × trees node walks (array-indexed, no math),
so I expect ~0.975–0.98 dev accuracy at clearly fewer instructions/item than label-gbdt's 41743.
Falsified if: dev accuracy falls below label-linear (0.9613) or fails to approach gbdt within ~0.01 without
being cheaper; also fails if full-tree ensembles overfit the 2867-sample train split (watch the tuning split).
```
```python
"""ExtraTrees family for label tasks with fixed-size byte items (queue P3 step 1).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single process/thread)
Each tree is grown on the full training set: at every node a feature is drawn uniformly and a threshold is drawn
uniformly among the observed values of that feature at the node (no impurity search); splits that leave fewer
than MIN_LEAF samples on a side, nodes shallower than 2*MIN_LEAF, pure nodes and nodes at MAX_DEPTH become leaves
holding a Laplace-smoothed class distribution. Inference sums the leaf distributions of all trees and argmaxes.
Weights: int32 magic 0x31545845, d, C, T trees, n_nodes, n_leaves; T int32 root offsets; nodes as 4x int32
(feature, threshold, left/leaf_offset, right; feature<0 = leaf); n_leaves*C float32 leaf class distributions."""
import json, struct, sys

import numpy as np

SEED, N_TREES, MAX_DEPTH, MIN_LEAF = 1, 120, 12, 2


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    nodes, leaves, roots = [], [], []
    leaf_off = 0

    def leaf(idx):
        nonlocal leaf_off
        cnt = np.bincount(y[idx], minlength=C).astype(np.float64) + 1.0
        leaves.append((cnt / cnt.sum()).astype(np.float32))
        nodes.append((-1, 0, leaf_off, 0))
        leaf_off += C
        return len(nodes) - 1

    def grow(idx, depth):
        ys = y[idx]
        if depth >= MAX_DEPTH or len(idx) < 2 * MIN_LEAF or ys.min() == ys.max():
            return leaf(idx)
        j = int(rng.integers(d))
        xv = X[idx, j]
        u = np.unique(xv)
        if len(u) < 2:
            return leaf(idx)
        t = int(u[int(rng.integers(len(u) - 1))])
        mask = xv <= t
        nl = int(mask.sum())
        if nl < MIN_LEAF or len(idx) - nl < MIN_LEAF:
            return leaf(idx)
        li = grow(idx[mask], depth + 1)
        ri = grow(idx[~mask], depth + 1)
        nodes.append((j, t, li, ri))
        return len(nodes) - 1

    for _ in range(N_TREES):
        roots.append(grow(np.arange(n), 0))
    P = np.concatenate(leaves) if leaves else np.zeros(0, np.float32)
    n_nodes, n_leaves = len(nodes), len(leaves)
    out = struct.pack("<6i", 0x31545845, d, C, N_TREES, n_nodes, n_leaves)
    out += struct.pack("<%di" % len(roots), *roots)
    out += b"".join(struct.pack("<4i", *nd) for nd in nodes)
    out += P.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* ExtraTrees family for label tasks: ./infer weights.bin in.rec N
 * Each record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    int32_t *w = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || w[0] != 0x31545845) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = w[1], C = w[2], T = w[3], nn = w[4], nl = w[5];
    if (d < 1 || d > 4096 || C < 1 || C > 256 || T < 1 || nn < T || nl < 0 ||
        nw != 24L + 4L * T + 16L * nn + 4L * nl * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int32_t *roots = w + 6, *nd = roots + T;
    const float *pd = (const float *)(nd + 4L * nn);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int t = 0; t < T; t++) {
            long i32 = roots[t];
            for (;;) {
                if (i32 < 0 || i32 >= nn) { fprintf(stderr, "bad node index\n"); return 3; }
                const int32_t *nd4 = nd + 4 * i32;
                if (nd4[0] < 0) {
                    long off = nd4[2];
                    if (off < 0 || off >= nl) { fprintf(stderr, "bad leaf\n"); return 3; }
                    const float *p = pd + off * C;
                    for (int c = 0; c < C; c++) acc[c] += p[c];
                    break;
                }
                if (nd4[0] >= d) { fprintf(stderr, "bad feature\n"); return 3; }
                i32 = xi[nd4[0]] <= nd4[1] ? nd4[2] : nd4[3];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```