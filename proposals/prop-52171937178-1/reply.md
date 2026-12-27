```hypothesis
Family: label-forest — bagged random forest (extra diversity via feature subsampling, mtry=4 of 14) over CART trees grown directly on the card's byte encoding (quantile bins / category indices need no normalization). Forests excel on Adult-style tabular data: axis-aligned threshold splits capture the nonlinear interactions (age×hours, education×occupation) that give GBDT its edge, while bagging + feature subsampling decorrelates trees enough to rival boosting. Inference is 200 shallow depth-limited root-to-leaf walks (~2-8k instructions/item), comparable to label-gbdt's 7570, with deterministic seeded bootstrap so reproduce passes. Failure signature: if dev accuracy ≤ 0.8664 (label-gbdt) at similar cost, boosting's sequential reweighting beats bagging here and the family does not earn its place; the known risk is that variance reduction alone underfits Adult's sharp rule-like boundaries.
```

```python
"""label-forest: bagged random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 7, single thread)
Trees are CART on raw byte features (ordinal columns are already 255 quantile bins, categorical are indices),
mtry feature subsampling per node, seeded bootstrap. Weights format: int32 magic 0x46535431, d, n_trees, C;
per tree: int32 n_nodes, then int32 feat[n], thr[n], left[n], right[n], cnt[n][2] (feat -1 = leaf,
split is x[feat] <= thr -> left child)."""
import json, struct, sys

import numpy as np

MAGIC = 0x46535431
SEED, N_TREES, MTRY, MAX_DEPTH, MIN_LEAF = 7, 200, 4, 12, 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, idx, rng, d):
    feat, thr, left, right, cnt = [], [], [], [], []

    def new_node():
        feat.append(-1); thr.append(0); left.append(-1); right.append(-1); cnt.append([0, 0])
        return len(feat) - 1

    root = new_node()
    stack = [(root, idx, 0)]
    while stack:
        nid, ii, dep = stack.pop()
        yc = y[ii]
        c0 = int((yc == 0).sum()); c1 = len(ii) - c0
        cnt[nid] = [c0, c1]
        if dep >= MAX_DEPTH or len(ii) < 2 * MIN_LEAF or c0 == 0 or c1 == 0:
            continue
        cand = rng.choice(d, MTRY, replace=False)
        Xc = X[ii][:, cand].astype(np.int32)                # (m, MTRY)
        flat = Xc * 2 + yc[:, None] + np.arange(MTRY) * 512  # 256 bins x 2 classes per feature
        hist = np.bincount(flat.ravel(), minlength=MTRY * 512).reshape(MTRY, 512)
        cl0 = np.cumsum(hist[:, 0::2], axis=1)               # left class0, thresholds 0..255
        cl1 = np.cumsum(hist[:, 1::2], axis=1)
        L = np.arange(1, 257, dtype=np.float64)
        R = np.maximum(len(ii) - L, 1.0)
        gl = 1.0 - (cl0 / L) ** 2 - (cl1 / L) ** 2
        nl0 = cl0[:, -1:] - cl0; nl1 = cl1[:, -1:] - cl1
        gr = 1.0 - (nl0 / R) ** 2 - (nl1 / R) ** 2
        g = (L * gl + R * gr) / len(ii)
        valid = (L >= MIN_LEAF) & ((len(ii) - L) >= MIN_LEAF)
        g = np.where(valid, g, np.inf)
        b = np.unravel_index(int(np.argmin(g)), g.shape)
        if not np.isfinite(g[b]):
            continue
        j, thrv = int(cand[b[0]]), int(b[1])
        mask = X[ii, j] <= thrv
        feat[nid] = j; thr[nid] = thrv
        li = new_node(); ri = new_node()
        left[nid] = li; right[nid] = ri
        stack.append((li, ii[mask], dep + 1))
        stack.append((ri, ii[~mask], dep + 1))
    return (np.array(feat, np.int32), np.array(thr, np.int32),
            np.array(left, np.int32), np.array(right, np.int32), np.array(cnt, np.int32))


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    out = struct.pack("<4i", MAGIC, d, N_TREES, C)
    for _ in range(N_TREES):
        idx = rng.integers(0, n, n)
        f, t, l, r, c = build_tree(X, y, idx, rng, d)
        out += struct.pack("<i", len(f))
        out += f.astype("<i4").tobytes() + t.astype("<i4").tobytes()
        out += l.astype("<i4").tobytes() + r.astype("<i4").tobytes()
        out += c.astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-forest inference: ./infer weights.bin in.rec N
 * Majority vote over bagged CART trees; leaf class counts are summed, argmax with first-max tie.
 * Weights format: see train.py. Validates total file size against the tree headers. */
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

typedef struct { int32_t n; const int32_t *feat, *thr, *left, *right, *cnt; } Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, ntrees, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&ntrees, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x46535431 || d < 1 || d > 4096 || ntrees < 1 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    Tree *trees = malloc(sizeof(Tree) * ntrees);
    long off = 16;
    for (int t = 0; t < ntrees; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, wb + off, 4); off += 4;
        if (nn < 1 || off + 6L * nn * 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        trees[t].n = nn;
        trees[t].feat = (const int32_t *)(wb + off); off += 4L * nn;
        trees[t].thr  = (const int32_t *)(wb + off); off += 4L * nn;
        trees[t].left = (const int32_t *)(wb + off); off += 4L * nn;
        trees[t].right= (const int32_t *)(wb + off); off += 4L * nn;
        trees[t].cnt  = (const int32_t *)(wb + off); off += 8L * nn;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *acc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0;
        for (int t = 0; t < ntrees; t++) {
            const Tree *tr = &trees[t];
            int32_t node = 0, steps = 0;
            while (tr->feat[node] >= 0 && steps++ <= tr->n)
                node = (xi[tr->feat[node]] <= tr->thr[node]) ? tr->left[node] : tr->right[node];
            if (node < 0 || node >= tr->n) continue;
            acc[0] += tr->cnt[2L * node];
            if (C > 1) acc[1] += tr->cnt[2L * node + 1];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```