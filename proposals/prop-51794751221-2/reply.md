```hypothesis
Family: label-et — Extremely Randomized (totally randomized) decision-tree forest for
fixed-size byte label tasks. Unlike gradient boosting (label-gbdt), trees are grown
independently with one random feature and a random threshold per split, then averaged
by voting; this bagging-style ensemble has much lower variance per tree, handles the
ordinal 0..16 pixel counts natively (threshold splits, no scaling), and inference is a
fixed walk per tree: T*(depth) comparisons ≈ 200*10 = 2000 int compares/item, cheaper
than label-gbdt's 41743 Ir/item. Hyperparameters (T, depth) chosen on the card's
tuning split (last 20% of train.in), then retrained on all of train. optdigits is
nearly separable by axis-aligned pixel thresholds (knn/gbdt ~0.97-0.98), so a 200-400
tree fully random forest should land ~0.97-0.98 at a fraction of gbdt's inference cost.
Falsifier: if tuning-split accuracy of the best forest stays >1% below the tuning-split
accuracy of a strong single threshold-split criterion (or dev lands <0.97), random
splits are too weak here and the family fails.
```
```python
"""label-et: Extremely Randomized Trees (totally randomized forest) for label tasks
with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each split: one uniformly random pixel, one uniformly random threshold in [min,max)
of that pixel at the node (Geurts et al. 2006, "extremely randomized", total-random
variant). Prediction: unweighted vote over trees, first-max tie-break. Hyperparameters
(T, depth) are chosen on the card's tuning split (last 20% of train.in, file order),
then trees are re-grown on all of train.
Weights format: int32 magic 0x31525445, d, C, T, depth; then three arrays of
T*(2^(depth+1)) int32: feat (heap layout, -1 = leaf), thr, cls."""
import json, struct, sys

import numpy as np

SEED = 1
GRID = [(400, 10), (400, 8), (200, 10), (200, 8)]  # (n_trees, depth), tried in order


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_forest(X, y, rng, T, depth, C):
    nfeat = X.shape[1]
    maxnodes = 1 << (depth + 1)
    F = np.full((T, maxnodes), -1, np.int32)
    TH = np.zeros((T, maxnodes), np.int32)
    CL = np.zeros((T, maxnodes), np.int32)
    for t in range(T):
        stack = [(np.arange(len(y)), 0, 0)]
        while stack:
            idx, node, d = stack.pop()
            cnt = np.bincount(y[idx], minlength=C)
            CL[t, node] = int(np.argmax(cnt))
            if d >= depth or len(idx) <= 1 or cnt.max() == len(idx):
                continue
            j = int(rng.integers(nfeat))
            v = X[idx, j]
            lo, hi = int(v.min()), int(v.max())
            if lo == hi:
                continue
            th = int(rng.integers(lo, hi))
            m = v <= th
            li, ri = idx[m], idx[~m]
            if not len(li) or not len(ri):
                continue
            F[t, node] = j
            TH[t, node] = th
            stack.append((li, 2 * node + 1, d + 1))
            stack.append((ri, 2 * node + 2, d + 1))
    return F, TH, CL


def predict(F, TH, CL, X, C, depth):
    T, maxnodes = F.shape
    votes = np.zeros((len(X), C), np.int64)
    for t in range(T):
        node = np.zeros(len(X), np.int64)
        feat = F[t]; thr = TH[t]; cls = CL[t]
        active = np.arange(len(X))
        while len(active):
            f = feat[node[active]]
            leaf = f < 0
            for i in active[leaf]:
                votes[i, cls[node[i]]] += 1
            active = active[~leaf]
            if not len(active):
                break
            f = feat[node[active]]
            go_left = X[active, f] <= thr[node[active]]
            node[active[go_left]] = 2 * node[active[go_left]] + 1
            node[active[~go_left]] = 2 * node[active[~go_left]] + 2
    return votes.argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ntune = n - n * 4 // 5  # last 20% in file order
    Xtr, ytr, Xtu, ytu = X[:n - ntune], y[:n - ntune], X[n - ntune:], y[n - ntune:]
    rng = np.random.default_rng(SEED)
    best, best_acc, best_cfg = None, -1.0, None
    for cfg in GRID:
        T, depth = cfg
        Frng = np.random.default_rng(SEED * 1000003 + T * 131 + depth)
        F, TH, CL = build_forest(Xtr, ytr, Frng, T, depth, C)
        acc = float((predict(F, TH, CL, Xtu, C, depth) == ytu).mean())
        if acc > best_acc:
            best, best_acc, best_cfg = (F, TH, CL), acc, cfg
    T, depth = best_cfg
    Frng = np.random.default_rng(SEED * 1000003 + T * 131 + depth)
    F, TH, CL = build_forest(X, y, Frng, T, depth, C)
    out = struct.pack("<5i", 0x31525445, d, C, T, depth)
    out += F.tobytes() + TH.tobytes() + CL.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-et inference: ./infer weights.bin in.rec N
 * Fully randomized forest vote; format: int32 magic 0x31525445, d, C, T, depth;
 * then T*(2^(depth+1)) int32 feat (heap layout, -1 leaf), then thr, then cls. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x31525445) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], T = hd[3], depth = hd[4];
    if (d < 1 || C < 1 || C > 256 || T < 1 || depth < 1 || depth > 20) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long nodes = 1L << (depth + 1);
    if (nw != 20 + 12L * (long)T * nodes) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *F = hd + 5, *TH = F + (long)T * nodes, *CL = TH + (long)T * nodes;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = malloc(sizeof(int) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int) * C);
        for (int t = 0; t < T; t++) {
            const int32_t *f = F + (long)t * nodes, *th = TH + (long)t * nodes, *cl = CL + (long)t * nodes;
            long node = 0;
            while (f[node] >= 0)
                node = (xi[f[node]] <= (unsigned char)th[node]) ? 2 * node + 1 : 2 * node + 2;
            votes[cl[node]]++;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```