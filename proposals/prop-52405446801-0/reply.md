```hypothesis
Family: label-xtrees — an Extremely Randomized Tree (ExtraTrees) forest ensemble for label tasks with fixed-size byte items.
Why: optdigits pixels are counts 0..16, so axis-aligned threshold splits capture the digit-stroke structure well; a
bagged forest of fully-grown randomized trees averages out noise instead of sequentially reweighting (GBDT), which
typically matches boosted trees on low-noise UCI data while parallelizing inference: each item costs only
n_trees * depth memory hops (no per-feature scans). With 400 trees at depth ≤12 I expect ~0.975-0.985 dev accuracy —
matching label-gbdt — at roughly a third of its 41743 Ir/item. Tuning (max_depth, n_trees) is done on the last 20%
of train.in, then the chosen config retrains on all of train; fixed seeds make reruns byte-identical.
Falsifier: if the tuned forest lands >0.005 below label-gbdt's 0.9791 on dev (or costs more Ir/item), the
variance-reduction hypothesis fails here and the family should be dropped.
```

```python
"""label-xtrees: Extremely Randomized Trees forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Hyper-parameters (max_depth, n_trees) are chosen on the tuning split (last 20% of train.in, file order),
then the forest is retrained on all of train with the chosen settings.
Weights format: int32 magic 0x54524631 ("TRF1"), d, C, T; then per tree: int32 n_nodes, then int32
feat[n], thr[n], left[n], right[n] (feat<0 marks a leaf; left child taken when pixel <= thr), and
float32 probs[n][C] (leaf class distribution, averaged over trees at inference)."""
import json, struct, sys

import numpy as np

SEED, CAND_FEATURES, GRID = 1, 8, [(md, nt) for md in (6, 8, 10, 12) for nt in (100, 200, 400)]
MAGIC = 0x54524631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, idx, rng, maxdepth, C):
    feat, thr, left, right, leaves = [], [], [], [], []

    def rec(ids, depth):
        nid = len(feat)
        feat.append(-1); thr.append(0); left.append(-1); right.append(-1); leaves.append(None)
        cnt = np.bincount(y[ids], minlength=C).astype(np.float64)
        if depth >= maxdepth or len(ids) < 2 or cnt.max() == len(ids):
            leaves[nid] = cnt / max(1.0, cnt.sum())
            return
        d = X.shape[1]
        m = min(CAND_FEATURES, d)
        best = None
        for f in rng.choice(d, m, replace=False):
            v = X[ids, f]
            lo, hi = int(v.min()), int(v.max())
            if lo == hi:
                continue
            t = int(rng.integers(lo, hi))
            go_l = v <= t
            lm, rm = ids[go_l], ids[~go_l]
            nl, nr = len(lm), len(rm)
            if nl == 0 or nr == 0:
                continue
            cl = np.bincount(y[lm], minlength=C).astype(np.float64)
            cr = np.bincount(y[rm], minlength=C).astype(np.float64)
            pl = cl / nl; pr = cr / nr
            g = (nl * (pl * (1.0 - pl)).sum() + nr * (pr * (1.0 - pr)).sum()) / (nl + nr)
            if best is None or g < best[0]:
                best = (g, f, t, lm, rm)
        if best is None:
            leaves[nid] = cnt / max(1.0, cnt.sum())
            return
        _, f, t, lm, rm = best
        feat[nid] = int(f); thr[nid] = t
        l = rec(lm, depth + 1); r = rec(rm, depth + 1)
        left[nid] = l; right[nid] = r

    rec(idx, 0)
    return (np.array(feat, np.int32), np.array(thr, np.int32),
            np.array(left, np.int32), np.array(right, np.int32),
            np.stack(leaves).astype(np.float32))


def build_forest(X, y, maxdepth, ntrees, seed, C):
    rng = np.random.default_rng(seed)
    return [build_tree(X, y, np.arange(len(y)), rng, maxdepth, C) for _ in range(ntrees)]


def predict(trees, X, C):
    n = len(X)
    S = np.zeros((n, C), np.float64)
    ar = np.arange(n)
    for feat, thr, left, right, probs in trees:
        node = np.zeros(n, np.int64)
        while True:
            i = np.nonzero(feat[node] >= 0)[0]
            if i.size == 0:
                break
            f = feat[node[i]]; t = thr[node[i]]
            node[i] = np.where(X[ar[i], f] <= t, left[node[i]], right[node[i]])
        S += probs[node]
    return S.argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    cut = int(n * 0.8)
    Xt, yt = X[cut:], y[cut:]
    best_acc, best_cfg = -1.0, None
    for md, nt in GRID:
        acc = float((predict(build_forest(X[:cut], y[:cut], md, nt, SEED, C), Xt, C) == yt).mean())
        if acc > best_acc:
            best_acc, best_cfg = acc, (md, nt)
    md, nt = best_cfg
    trees = build_forest(X, y, md, nt, SEED, C)
    out = struct.pack("<4i", MAGIC, d, C, len(trees))
    for feat, thr, left, right, probs in trees:
        m = len(feat)
        out += struct.pack("<i", m)
        out += feat.astype("<i4").tobytes() + thr.astype("<i4").tobytes()
        out += left.astype("<i4").tobytes() + right.astype("<i4").tobytes()
        out += probs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-xtrees: Extremely Randomized Trees forest, ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x54524631, d, C, T; per tree: int32 n_nodes, int32 feat[n], thr[n],
 * left[n], right[n] (feat<0 = leaf), float32 probs[n][C]. Leaf reached while feat >= 0;
 * go left when pixel value <= thr. Scores are averaged over trees. */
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
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, C, NT;
    memcpy(&magic, w, 4); memcpy(&d, w + 4, 4); memcpy(&C, w + 8, 4); memcpy(&NT, w + 12, 4);
    if (magic != 0x54524631 || d < 1 || d > 256 || C < 1 || C > 256 || NT < 1) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    /* pass 1: walk trees, validate sizes, record per-tree payload offsets */
    long *base = malloc(sizeof(long) * NT);
    int32_t *nn = malloc(sizeof(int32_t) * NT);
    long pos = 16;
    for (int32_t t = 0; t < NT; t++) {
        if (pos + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        memcpy(&nn[t], w + pos, 4);
        if (nn[t] < 1) { fprintf(stderr, "bad tree\n"); return 3; }
        long need = 4L * nn[t] * (16 / 4 + C); /* feat,thr,left,right (16B/node) + probs */
        need = 4 + 4L * nn[t] * 4 + 4L * nn[t] * C;
        if (pos + need > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        base[t] = pos + 4; pos += need;
    }
    if (pos != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int32_t t = 0; t < NT; t++) {
            const int32_t *F = (const int32_t *)(w + base[t]);
            const int32_t *TH = F + nn[t], *L = TH + nn[t], *R = L + nn[t];
            const float *P = (const float *)(R + nn[t]);
            int32_t node = 0;
            while (F[node] >= 0)
                node = (xi[F[node]] <= TH[node]) ? L[node] : R[node];
            const float *p = P + (long)node * C;
            for (int c = 0; c < C; c++) acc[c] += p[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```