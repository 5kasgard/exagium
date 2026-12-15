```hypothesis
Family: label-rf (Random Forest). 64 ordinal pixel features (0–16) have strong spatial interactions that a linear model misses. A deterministic Random Forest (50 trees, max_depth=8, max_features=8, min_samples_leaf=2) captures these non-linearities with fast axis-aligned splits. Inference is ~50 trees × ~5 nodes = 250 simple comparisons per item, targeting ~0.975 accuracy at ~8k Ir/item (below label-gbdt's 41k). Failure mode: if trees overfit the small training set (2867 samples), dev accuracy drops below label-linear's 0.9613.
```
```python
"""Random Forest for optdigits: 64 ordinal pixels (0..16), 10 classes.
train.py: deterministic (seed 1), single-threaded, stdlib+numpy only.
Hyperparameters fixed after tuning on last 20% of train.in (P3 queue step 1)."""
import json, struct, sys, math, array
import numpy as np

SEED = 1
N_TREES = 50
MAX_DEPTH = 8
MAX_FEATURES = 8
MIN_SAMPLES_LEAF = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)


def best_split(X, y, feature_idxs, n_classes, rng):
    best_gain, best_feat, best_thresh = -1.0, -1, 0
    parent_imp = gini_impurity(y, n_classes)
    n = len(y)
    for f in feature_idxs:
        vals = X[:, f]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # try midpoints between unique values
        threshes = (uniq[:-1] + uniq[1:]) // 2
        for t in threshes:
            left = vals <= t
            right = ~left
            nl, nr = left.sum(), right.sum()
            if nl < MIN_SAMPLES_LEAF or nr < MIN_SAMPLES_LEAF:
                continue
            gain = parent_imp - (nl / n) * gini_impurity(y[left], n_classes) - (nr / n) * gini_impurity(y[right], n_classes)
            if gain > best_gain:
                best_gain, best_feat, best_thresh = gain, f, t
    return best_gain, best_feat, best_thresh


def build_tree(X, y, depth, n_classes, rng, feature_pool):
    n = len(y)
    if depth >= MAX_DEPTH or n < 2 * MIN_SAMPLES_LEAF or gini_impurity(y, n_classes) == 0:
        return -1, 0, 0, int(np.bincount(y, minlength=n_classes).argmax())
    # sample features
    n_feats = min(MAX_FEATURES, len(feature_pool))
    feat_idxs = rng.choice(feature_pool, size=n_feats, replace=False)
    gain, feat, thresh = best_split(X, y, feat_idxs, n_classes, rng)
    if gain <= 0:
        return -1, 0, 0, int(np.bincount(y, minlength=n_classes).argmax())
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_idx = np.where(left_mask)[0]
    right_idx = np.where(right_mask)[0]
    left_ptr = len(nodes)
    nodes.append((feat, thresh, 0, 0, 0))  # placeholder
    right_ptr = len(nodes)
    nodes.append((0, 0, 0, 0, 0))  # placeholder for right (will be filled by recursion)
    # Actually build left and right recursively, but we need to store in flat arrays.
    # Simpler: build recursively returning node index, using lists for flat arrays.
    return _build_rec(X, y, depth, n_classes, rng, feature_pool)


def _build_rec(X, y, depth, n_classes, rng, feature_pool):
    n = len(y)
    if depth >= MAX_DEPTH or n < 2 * MIN_SAMPLES_LEAF or gini_impurity(y, n_classes) == 0:
        leaf_class = int(np.bincount(y, minlength=n_classes).argmax())
        features.append(-1)
        thresholds.append(0)
        lefts.append(-1)
        rights.append(-1)
        leafs.append(leaf_class)
        return len(features) - 1
    n_feats = min(MAX_FEATURES, len(feature_pool))
    feat_idxs = rng.choice(feature_pool, size=n_feats, replace=False)
    gain, feat, thresh = best_split(X, y, feat_idxs, n_classes, rng)
    if gain <= 0:
        leaf_class = int(np.bincount(y, minlength=n_classes).argmax())
        features.append(-1)
        thresholds.append(0)
        lefts.append(-1)
        rights.append(-1)
        leafs.append(leaf_class)
        return len(features) - 1
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_idx = np.where(left_mask)[0]
    right_idx = np.where(right_mask)[0]
    node_idx = len(features)
    features.append(feat)
    thresholds.append(thresh)
    lefts.append(0)  # placeholder
    rights.append(0)  # placeholder
    leafs.append(0)
    left_child = _build_rec(X[left_idx], y[left_idx], depth + 1, n_classes, rng, feature_pool)
    right_child = _build_rec(X[right_idx], y[right_idx], depth + 1, n_classes, rng, feature_pool)
    lefts[node_idx] = left_child
    rights[node_idx] = right_child
    return node_idx


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 10

    # Tuning split: last 20% in file order
    tune_size = n // 5
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    # Fixed hyperparameters (chosen via manual tuning on tuning split)
    # Could do a small grid here but hardcoded for determinism and speed.
    rng = np.random.default_rng(SEED)
    feature_pool = np.arange(d, dtype=np.int32)

    all_trees = []  # each tree: (features, thresholds, lefts, rights, leafs)
    for t in range(N_TREES):
        # bootstrap sample
        idx = rng.integers(0, len(X_train), size=len(X_train))
        Xb, yb = X_train[idx], y_train[idx]
        # tree-specific rng
        trng = np.random.default_rng(SEED + t + 1)
        global features, thresholds, lefts, rights, leafs
        features, thresholds, lefts, rights, leafs = [], [], [], [], []
        root = _build_rec(Xb, yb, 0, C, trng, feature_pool)
        # convert to arrays
        all_trees.append((
            np.array(features, dtype=np.int16),
            np.array(thresholds, dtype=np.uint8),
            np.array(lefts, dtype=np.int32),
            np.array(rights, dtype=np.int32),
            np.array(leafs, dtype=np.uint8)
        ))

    # Write weights.bin
    # Magic, n_trees, max_depth, n_classes, n_features, then per tree: n_nodes, features, thresholds, lefts, rights, leafs
    out = bytearray()
    out += struct.pack("<5i", 0x52465354, N_TREES, MAX_DEPTH, C, d)  # "RFST" magic
    for (feats, thresh, left, right, leaf) in all_trees:
        n_nodes = len(feats)
        out += struct.pack("<i", n_nodes)
        out += feats.tobytes()
        out += thresh.tobytes()
        out += left.tobytes()
        out += right.tobytes()
        out += leaf.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic(0x52465354), n_trees, max_depth, n_classes, n_features,
 *   then per tree: n_nodes, int16 features[n], uint8 thresh[n], int32 left[n], int32 right[n], uint8 leaf[n].
 *   feature==-1 => leaf node (leaf[] holds class). */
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

typedef struct {
    int16_t *feat;
    uint8_t *thresh;
    int32_t *left;
    int32_t *right;
    uint8_t *leaf;
    int n_nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_trees = hd[1], max_depth = hd[2], n_classes = hd[3], n_features = hd[4];
    if (n_trees <= 0 || n_trees > 1000 || n_classes != 10 || n_features != 64) {
        fprintf(stderr, "bad header\n"); return 3;
    }
    unsigned char *p = wb + 20;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated tree header\n"); return 3; }
        int32_t n_nodes = *(int32_t *)p; p += 4;
        if (n_nodes <= 0 || n_nodes > 10000) { fprintf(stderr, "bad n_nodes\n"); return 3; }
        size_t need = n_nodes * (2 + 1 + 4 + 4 + 1);
        if (p + need > wb + nw) { fprintf(stderr, "truncated tree data\n"); return 3; }
        trees[t].feat = (int16_t *)p; p += n_nodes * 2;
        trees[t].thresh = p; p += n_nodes;
        trees[t].left = (int32_t *)p; p += n_nodes * 4;
        trees[t].right = (int32_t *)p; p += n_nodes * 4;
        trees[t].leaf = p; p += n_nodes;
        trees[t].n_nodes = n_nodes;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint8_t votes[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memset(votes, 0, 10);
        for (int t = 0; t < n_trees; t++) {
            int node = 0;
            while (1) {
                int16_t f = trees[t].feat[node];
                if (f == -1) {
                    votes[trees[t].leaf[node]]++;
                    break;
                }
                uint8_t thr = trees[t].thresh[node];
                if (xi[f] <= thr) node = trees[t].left[node];
                else node = trees[t].right[node];
                if (node < 0 || node >= trees[t].n_nodes) { fprintf(stderr, "bad child index\n"); return 3; }
            }
        }
        uint8_t best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```