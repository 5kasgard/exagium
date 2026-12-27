```hypothesis
Family: label-rf — a bagged random forest of gini CART trees over the raw 0..16 pixel bins
(a genuinely different learner from the existing gradient-boosted family: bootstrap + per-node
random feature subsampling, soft voting, no boosting or shrinkage).

Why it should do well: optdigits is near-noise-free and tree ensembles are already strong here
(gbdt 0.9791); bagging trades a little bias for much lower variance and the per-pixel 17-bin
splits suit count features. Inference is a fixed sequence of integer compares (depth × n_trees
nodes), so with 100-200 shallow trees it should land near label-mlp16 accuracy at a fraction of
label-gbdt's 41743 Ir/item.

Hyperparameters (n_trees, max_depth) are chosen on the card's tuning split (last 20% of
train.in), then the forest is retrained on all of train; seed fixed, so reproduce gives
byte-identical weights.

Failure signal: if tuning-split accuracy of the chosen forest is below label-gbdt's dev mean
(0.9791) by more than one binomial sigma, or its measured Ir/item exceeds ~9000 without
matching 0.977, the family does not pay for itself and should be dropped.
```

```python
"""Random forest family (bagged gini CART over raw byte bins) for label tasks with fixed-size
byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each tree splits on raw pixel values (bin 0..16); mtry=8 candidate features per node, min leaf 4,
one bootstrap sample per tree; prediction is soft voting (sum of leaf class distributions).
Hyperparameters (n_trees, max_depth) are chosen on the card's tuning split (last 20% of train.in,
file order), then the chosen forest is retrained on all of train.
Weights format: <4i magic=0x52464553, d, C, n_trees>; per tree <i n_nodes> then n_nodes * 4i
(feature, threshold, left, right); leaf: feature=-1, left=leaf offset into the prob table,
right=-1; then float32 leaf_probs[n_leaves][C]."""
import json, struct, sys

import numpy as np

SEED = 1
MTRY = 8
MINLEAF = 4
GRIDS = [(100, 6), (100, 8), (200, 7)]
MAGIC = 0x52464553
BINS = 17


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, idx, rng, depth, C):
    cnt = np.bincount(y[idx], minlength=C)
    if depth == 0 or len(idx) < 2 * MINLEAF or int(cnt.max()) == len(idx):
        return ("leaf", (cnt / len(idx)).astype(np.float32))
    nf = X.shape[1]
    feats = rng.choice(nf, size=min(MTRY, nf), replace=False)
    best = None
    for f in feats:
        v = np.minimum(X[idx, f].astype(np.int64), BINS - 1)
        m = np.bincount(v * C + y[idx], minlength=BINS * C).reshape(BINS, C).astype(np.float64)
        cum = m.cumsum(0)[:BINS - 1]
        nL = cum.sum(1)
        nR = len(idx) - nL
        ok = (nL >= MINLEAF) & (nR >= MINLEAF)
        if not ok.any():
            continue
        with np.errstate(invalid="ignore"):
            gl = 1.0 - (cum ** 2).sum(1) / np.maximum(nL, 1) ** 2
            rr = m.sum(0)[None, :] - cum
            gr = 1.0 - (rr ** 2).sum(1) / np.maximum(nR, 1) ** 2
            cost = (gl * nL + gr * nR) / len(idx)
        cost[~ok] = np.inf
        i = int(cost.argmin())
        if best is None or cost[i] < best[0]:
            best = (cost[i], int(f), i)
    if best is None or best[0] == np.inf:
        return ("leaf", (cnt / len(idx)).astype(np.float32))
    _, f, t = best
    v = np.minimum(X[idx, f].astype(np.int64), BINS - 1)
    lt = build_tree(X, y, idx[v <= t], rng, depth - 1, C)
    rt = build_tree(X, y, idx[v > t], rng, depth - 1, C)
    return ("node", f, t, lt, rt)


def flatten(t, nodes, probs):
    if t[0] == "leaf":
        off = len(probs) // len(t[1])
        probs.extend(t[1].tolist())
        nodes.append([-1, 0, off, -1])
        return len(nodes) - 1
    _, f, th, lt, rt = t
    nodes.append([f, th, 0, 0])
    i = len(nodes) - 1
    l = flatten(lt, nodes, probs)
    r = flatten(rt, nodes, probs)
    nodes[i][2] = l
    nodes[i][3] = r
    return i


def forest(X, y, C, nt, dep, seed):
    rng = np.random.default_rng(seed)
    trees, probs = [], []
    for _ in range(nt):
        idx = rng.integers(0, len(y), len(y))
        nodes = []
        flatten(build_tree(X, y, idx, rng, dep, C), nodes, probs)
        trees.append(np.array(nodes, dtype=np.int32))
    return trees, np.asarray(probs, dtype=np.float32).reshape(-1, C)


def predict(X, trees, probs, C):
    n = len(X)
    acc = np.zeros((n, C))
    for nodes in trees:
        cur = np.zeros(n, dtype=np.int64)
        active = nodes[cur, 0] >= 0
        while active.any():
            a = np.nonzero(active)[0]
            f = nodes[cur[a], 0]
            t = nodes[cur[a], 1]
            gl = X[a, f] <= t
            cur[a] = np.where(gl, nodes[cur[a], 2], nodes[cur[a], 3])
            active = nodes[cur, 0] >= 0
        acc += probs[nodes[cur, 2]]
    return acc.argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    cut = n - n // 5  # tuning split: last 20% in file order
    best, best_acc = GRIDS[0], -1.0
    for g, (nt, dep) in enumerate(GRIDS):
        trees, probs = forest(X[:cut], y[:cut], C, nt, dep, SEED + 1001 + g)
        acc = float((predict(X[cut:], trees, probs, C) == y[cut:]).mean())
        if acc > best_acc:
            best, best_acc = (nt, dep), acc
    nt, dep = best
    trees, probs = forest(X, y, C, nt, dep, SEED)
    out = struct.pack("<4i", MAGIC, d, C, len(trees))
    for nodes in trees:
        out += struct.pack("<i", len(nodes)) + nodes.astype("<i4").tobytes()
    out += probs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random forest for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: see train.py. Soft voting: sum of leaf class distributions over all trees. */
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

static int32_t i32(const unsigned char *p) {
    return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 |
                     (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || i32(wb) != 0x52464553) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = i32(wb + 4), C = i32(wb + 8), nt = i32(wb + 12);
    if (d < 1 || d > 4096 || C < 1 || C > 256 || nt < 1 || nt > 100000) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    /* pass 1: tree sizes */
    long *tbase = malloc(sizeof(long) * nt), *tnn = malloc(sizeof(long) * nt);
    long total = 0;
    for (int32_t t = 0; t < nt; t++) {
        if (pos + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        long nn = i32(wb + pos); pos += 4;
        if (nn < 1 || pos + 16 * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        tbase[t] = total; tnn[t] = nn; total += nn; pos += 16 * nn;
    }
    long probs_off = pos, nprob = (nw - pos) / 4;
    if ((nw - pos) % 4 != 0 || nprob < C || nprob % C != 0) { fprintf(stderr, "bad weights size\n"); return 3; }
    long nleaves = nprob / C;
    /* pass 2: validate nodes, count leaves */
    long leafcnt = 0;
    for (int32_t t = 0; t < nt; t++) {
        long p = 16 + 4 * (t * 0 + (tbase[t] - tbase[0]) + t) + 4; /* recompute below instead */
        (void)p;
    }
    pos = 16;
    for (int32_t t = 0; t < nt; t++) {
        pos += 4;
        for (long i = 0; i < tnn[t]; i++) {
            int32_t f = i32(wb + pos), th = i32(wb + pos + 4);
            int32_t l = i32(wb + pos + 8), r = i32(wb + pos + 12);
            pos += 16;
            if (f < 0) { leafcnt++; if (l < 0 || l >= nleaves || r != -1) { fprintf(stderr, "bad node\n"); return 3; } }
            else {
                if (f >= d || th < 0 || th > 255 || l < 0 || l >= tnn[t] || r < 0 || r >= tnn[t]) {
                    fprintf(stderr, "bad node\n"); return 3;
                }
            }
        }
    }
    if (pos != probs_off || leafcnt != nleaves) { fprintf(stderr, "bad weights size\n"); return 3; }
    /* materialize global node arrays */
    int32_t *F = malloc(sizeof(int32_t) * total), *T = malloc(sizeof(int32_t) * total);
    int32_t *Lc = malloc(sizeof(int32_t) * total), *Rc = malloc(sizeof(int32_t) * total);
    long *roots = malloc(sizeof(long) * nt);
    pos = 16;
    for (int32_t t = 0; t < nt; t++) {
        pos += 4; roots[t] = tbase[t];
        for (long i = 0; i < tnn[t]; i++) {
            long g = tbase[t] + i;
            int32_t f = i32(wb + pos), th = i32(wb + pos + 4);
            int32_t l = i32(wb + pos + 8), r = i32(wb + pos + 12);
            pos += 16;
            F[g] = f; T[g] = th;
            if (f < 0) { Lc[g] = l; Rc[g] = -1; }
            else { Lc[g] = tbase[t] + l; Rc[g] = tbase[t] + r; }
        }
    }
    const float *probs = (const float *)(wb + probs_off);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, sizeof(float) * C);
        for (int32_t t = 0; t < nt; t++) {
            long nd = roots[t];
            while (F[nd] >= 0) nd = xi[F[nd]] <= (unsigned)T[nd] ? Lc[nd] : Rc[nd];
            const float *p = probs + (long)Lc[nd] * C;
            for (int c = 0; c < C; c++) acc[c] += p[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```