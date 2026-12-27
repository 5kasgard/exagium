```hypothesis
Family: label-rf — a bootstrap-aggregated random forest of axis-aligned decision trees (deterministic, numpy-only gini splits, 8 random features per node), exported as a flat node table.
Why: on 8x8 ordinal digits, an ensemble of shallow axis-aligned trees approximates the pixel-threshold rules that GBDT finds, and bagging + feature subsampling de-correlates the trees, so a 128-tree vote should land near label-gbdt (0.9791) while inference is only ~depth-many table hops per tree (~1-3k instructions/item, roughly 10-20x cheaper than GBDT's 41743). Even at label-mlp16 accuracy (0.9770) it would win on cost per item.
Falsified if: dev accuracy with tuned depth stays below ~0.965 (forests underfit these smooth ordinal features) or per-item cost exceeds label-gbdt's.
Risk check: depth is chosen on the card's tuning split (last 20% of train.in), then retrained on all of train; fixed seed so reproduce gives identical bytes.
```

```python
"""Random forest family for label tasks with fixed-size byte items (label-rf).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single process/thread)
Bootstrap-aggregated axis-aligned trees, 8 random features per node, gini splits, uint8 features.
Depth chosen on the card's tuning split (last 20% of train.in, file order), then retrained on all of train.
Weights: int32 magic 0x46545231 ('TRF1'), n_trees, C; per tree: n_nodes, nodes int32[n_nodes][5]
  (left, right, feat, thr, leaf_id; internal: left/right >= 0, leaf_id = -1; leaf: left = right = -1),
  n_leaves, leaf class counts uint16[n_leaves][C]. Prediction: sum leaf counts over trees, argmax (first max)."""
import json, struct, sys

import numpy as np

SEED, N_TREES, MAX_FEATURES, MAX_DEPTH = 1, 128, 8, 12
DEPTHS = [8, 10, 12]
MAGIC = 0x46545231


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, idx, rng, max_depth, C):
    nodes, leaves = [], []

    def rec(ii, depth):
        nid = len(nodes)
        cnt = np.bincount(y[ii], minlength=C)
        if depth >= max_depth or cnt.max() == len(ii) or len(ii) < 2:
            lid = len(leaves)
            leaves.append(cnt.astype(np.int64))
            nodes.append([-1, -1, -1, -1, lid])
            return nid
        feats = rng.choice(X.shape[1], MAX_FEATURES, replace=False)
        best = None
        for f in feats:
            v = X[ii, f].astype(np.int64)
            order = np.argsort(v, kind="stable")
            vs, ys = v[order], y[ii][order]
            m = len(ii)
            oh = np.zeros((m, C), dtype=np.int64)
            oh[np.arange(m), ys] = 1
            cs = np.cumsum(oh, axis=0)[:-1]
            nl = np.arange(1, m, dtype=np.int64)[:, None]
            gl = cs / nl
            gr = (cnt - cs) / (m - nl)
            gini = nl[:, 0] * (1.0 - (gl ** 2).sum(1)) + (m - nl[:, 0]) * (1.0 - (gr ** 2).sum(1))
            valid = vs[:-1] != vs[1:]
            if not valid.any():
                continue
            gini = np.where(valid, gini, np.inf)
            i = int(np.argmin(gini))
            if best is None or gini[i] < best[0]:
                best = (float(gini[i]), int(f), int(vs[i]), order[:i + 1], order[i + 1:])
        if best is None:
            lid = len(leaves)
            leaves.append(cnt.astype(np.int64))
            nodes.append([-1, -1, -1, -1, lid])
            return nid
        _, f, t, li, ri = best
        nodes.append([0, 0, f, t, -1])  # placeholder keeps node ids stable
        left = rec(li, depth + 1)
        right = rec(ri, depth + 1)
        nodes[nid] = [left, right, f, t, -1]
        return nid

    rec(idx, 0)
    return np.array(nodes, dtype=np.int32), np.array(leaves, dtype=np.int64)


def tree_leaf(nodes, X):
    node = np.zeros(len(X), dtype=np.int64)
    while True:
        internal = nodes[node, 0] >= 0
        if not internal.any():
            break
        ii = np.nonzero(internal)[0]
        f = nodes[node[ii], 2]
        t = nodes[node[ii], 3]
        goleft = X[ii, f] <= t
        node[ii] = np.where(goleft, nodes[node[ii], 0], nodes[node[ii], 1])
    return nodes[node, 4]


def train_forest(X, y, rng, depth, C):
    forest = []
    n = len(X)
    for _ in range(N_TREES):
        boot = rng.integers(0, n, n)
        forest.append(build_tree(X, y, boot, rng, depth, C))
    return forest


def predict(forest, X, C):
    acc = np.zeros((len(X), C), dtype=np.int64)
    for nodes, leaves in forest:
        acc += leaves[tree_leaf(nodes, X)]
    return acc.argmax(axis=1)


def serialize(forest, C):
    out = struct.pack("<3i", MAGIC, len(forest), C)
    for nodes, leaves in forest:
        out += struct.pack("<i", len(nodes))
        out += nodes.astype("<i4").tobytes()
        lc = np.minimum(leaves, 65535).astype("<u2")
        out += struct.pack("<i", len(lc)) + lc.tobytes()
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    n_tr = n - max(1, n // 5)  # tuning split: last 20%, file order
    rng = np.random.default_rng(SEED)

    best_depth, best_acc = DEPTHS[0], -1.0
    for depth in DEPTHS:
        r = np.random.default_rng(SEED)
        f = train_forest(X[:n_tr], y[:n_tr], r, depth, C)
        acc = float((predict(f, X[n_tr:], C) == y[n_tr:]).mean())
        if acc > best_acc:
            best_depth, best_acc = depth, acc

    rng = np.random.default_rng(SEED)
    forest = train_forest(X, y, rng, best_depth, C)
    open(sys.argv[4], "wb").write(serialize(forest, C))


if __name__ == "__main__":
    main()
```

```c
/* label-rf: ./infer weights.bin in.rec N — random-forest vote over fixed-size byte records.
 * Weights (see train.py): int32 magic 0x46545231, n_trees, C; per tree: n_nodes, nodes int32[n_nodes][5]
 * (left, right, feat, thr, leaf_id), n_leaves, leaf counts uint16[n_leaves][C].
 * Output: one byte per record, the argmax class (first max wins). N = 0 writes nothing. */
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

static int32_t rd_i32(const unsigned char *p) { int32_t v; memcpy(&v, p, 4); return v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 12 || rd_i32(w) != 0x46545231) { fprintf(stderr, "bad weights\n"); return 3; }
    int nt = rd_i32(w + 4), C = rd_i32(w + 8);
    if (nt < 1 || nt > 4096 || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }

    /* validate sizes and locate tree sections */
    const unsigned char **tnodes = malloc(sizeof(*tnodes) * nt);
    const uint16_t **tleaves = malloc(sizeof(*tleaves) * nt);
    const int32_t *tnn = malloc(sizeof(int32_t) * nt);
    long off = 12;
    for (int t = 0; t < nt; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn = rd_i32(w + off); off += 4;
        if (nn < 1 || nn > 1000000 || off + 20L * nn + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        tnodes[t] = w + off; off += 20L * nn; tnn[t] = nn;
        int32_t nl = rd_i32(w + off); off += 4;
        if (nl < 1 || nl > 1000000 || off + 2L * nl * C > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        tleaves[t] = (const uint16_t *)(w + off); off += 2L * nl * C;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int32_t *acc = malloc(sizeof(int32_t) * C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        for (int c = 0; c < C; c++) acc[c] = 0;
        for (int t = 0; t < nt; t++) {
            const int32_t *nd = tnodes[t];
            int node = 0;
            while (nd[5 * node] >= 0) {
                uint32_t f = (uint32_t)nd[5 * node + 2];
                if (f >= k) { fprintf(stderr, "feature out of range\n"); return 3; }
                node = (xi[f] <= (uint32_t)nd[5 * node + 3]) ? nd[5 * node] : nd[5 * node + 1];
                if (node < 0 || node >= tnn[t]) { fprintf(stderr, "corrupt tree\n"); return 3; }
            }
            int leaf = nd[5 * node + 4];
            const uint16_t *lf = tleaves[t] + (long)leaf * C;
            for (int c = 0; c < C; c++) acc[c] += lf[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```