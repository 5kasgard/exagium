```hypothesis
Family: model-tree (decision tree with logistic-regression leaves). The tree splits only on the 6 ordinal features (max depth 4, min leaf 200) to partition the space, then fits a local logistic regression per leaf using the same one-hot/scaled encoding as label-linear. This captures feature interactions and non-linearities that a single linear model misses, while keeping inference extremely cheap (4 integer comparisons + one 14-feature dot product). If dev accuracy ≤ 0.8664 (label-gbdt) or instructions/item > 2000, the idea fails.
```

```python
"""model-tree: decision tree (ordinal splits) with logistic-regression leaves.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH = 4
MIN_LEAF = 200
MIN_GAIN = 1e-6
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 20  # per-leaf fine-tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(y):
    if len(y) == 0:
        return 0.0
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / len(y)
    return 1.0 - np.sum(p * p)


def build_tree(X_ord, y, idx, depth, rng, nodes, leaves):
    """Recursively build CART on ordinal features only. Returns node index."""
    node_idx = len(nodes)
    if depth == MAX_DEPTH or len(idx) < MIN_LEAF:
        leaves.append(idx.copy())
        nodes.append((-1, 0.0, -1, -1, len(leaves) - 1))  # leaf marker
        return node_idx

    best_gain = 0.0
    best_feat = best_thr = None
    best_left = best_right = None
    parent_gini = gini(y[idx])

    for f in range(X_ord.shape[1]):  # only ordinal features
        vals = X_ord[idx, f]
        uniq = np.unique(vals)
        if len(uniq) < 2:
            continue
        for i in range(len(uniq) - 1):
            thr = (uniq[i] + uniq[i + 1]) * 0.5
            left_mask = vals <= thr
            left = idx[left_mask]
            right = idx[~left_mask]
            if len(left) < 50 or len(right) < 50:
                continue
            gain = parent_gini - (len(left) * gini(y[left]) + len(right) * gini(y[right])) / len(idx)
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, f, thr
                best_left, best_right = left, right

    if best_gain > MIN_GAIN:
        left_node = build_tree(X_ord, y, best_left, depth + 1, rng, nodes, leaves)
        right_node = build_tree(X_ord, y, best_right, depth + 1, rng, nodes, leaves)
        nodes.append((best_feat, best_thr, left_node, right_node, -1))
        return node_idx
    else:
        leaves.append(idx.copy())
        nodes.append((-1, 0.0, -1, -1, len(leaves) - 1))
        return node_idx


def train_logistic(Z, y, C, rng, init_W=None, init_b=None):
    """Adam on cross-entropy, returns W (k,C), b (C)."""
    n, k = Z.shape
    if init_W is None:
        W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    else:
        W = init_W.astype(np.float32).copy()
    b = init_b.astype(np.float32).copy() if init_b is not None else np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(0)
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # --- global encoding (same as label-linear) ---
    enc = []
    ord_idx = []
    cat_idx = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
            enc.append(E)
            ord_idx.append(j)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            cat_idx.append(j)

    # full design matrix Z (n, total_dim)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # --- global linear model for leaf initialization ---
    W_global, b_global = train_logistic(Z, y, C, rng)

    # --- build tree on ordinal features only ---
    X_ord = X[:, ord_idx]
    nodes, leaves = [], []
    build_tree(X_ord, y, np.arange(n), 0, rng, nodes, leaves)
    num_leaves = len(leaves)
    num_nodes = len(nodes)

    # --- train leaf models ---
    leaf_T = []   # list of (d, 256, C)
    leaf_b = []   # list of (C,)
    for leaf_idx in leaves:
        if len(leaf_idx) == 0:
            # fallback to global
            W_leaf, b_leaf = W_global.copy(), b_global.copy()
        else:
            W_leaf, b_leaf = train_logistic(Z[leaf_idx], y[leaf_idx], C, rng, W_global, b_global)
        # convert to per-feature lookup tables T[j][v][c]
        T = np.zeros((d, 256, C), np.float32)
        off = 0
        for j, E in enumerate(enc):
            dim = E.shape[1]
            T[j] = (E @ W_leaf[off:off + dim]).astype(np.float32)
            off += dim
        leaf_T.append(T)
        leaf_b.append(b_leaf.astype(np.float32))

    # --- write weights ---
    # magic 'TSLM' = 0x4D4C5354 little-endian
    magic = 0x4D4C5354
    out = struct.pack("<iiii", magic, d, num_leaves, C)
    out += struct.pack("<i", num_nodes)
    for (feat, thr, left, right, leaf) in nodes:
        out += struct.pack("<ifiii", feat, thr, left, right, leaf)
    for T, b in zip(leaf_T, leaf_b):
        out += T.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* model-tree inference: ./infer weights.bin in.rec N
 * Tree on ordinal features + logistic-regression leaves (same encoding as label-linear). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4D4C5354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], L = hd[2], C = hd[3], num_nodes = hd[4];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad header dims\n"); return 3; }

    /* tree nodes: each 5 int32 (feat, thr, left, right, leaf) */
    int32_t *nodes = hd + 5;
    long expected = 20L + (long)num_nodes * 20L + (long)L * d * 256 * C * 4 + (long)L * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    /* leaf models follow nodes */
    float *leaf_T = (float *)(nodes + 5L * num_nodes);
    float *leaf_b = leaf_T + (long)L * d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* traverse tree */
        int node = 0;
        while (1) {
            int32_t *nd = nodes + 5L * node;
            int feat = nd[0];
            if (feat == -1) { /* leaf */
                int leaf = nd[4];
                const float *T = leaf_T + (long)leaf * d * 256 * C;
                const float *b = leaf_b + (long)leaf * C;
                for (int c = 0; c < C; c++) scores[c] = b[c];
                for (int j = 0; j < d; j++) {
                    const float *t = T + ((long)j * 256 + xi[j]) * C;
                    for (int c = 0; c < C; c++) scores[c] += t[c];
                }
                break;
            }
            float thr = *(float *)&nd[1];  // thr stored as float32
            float xval = (float)xi[feat];
            node = (xval <= thr) ? nd[2] : nd[3];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```