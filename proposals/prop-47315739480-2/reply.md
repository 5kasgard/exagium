```hypothesis
A single CART decision tree (max depth 10, min leaf 20) using binary splits on all 14 raw byte features will capture non-linear interactions that logistic regression misses. Inference requires only ~10 comparisons per sample, so it should exceed label-linear's 0.8524 accuracy at lower CPU cost. Failure would indicate that treating categorical features as ordinal (due to arbitrary category indices) destroys too much signal.
```

```python
"""Decision tree family for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports a binary tree: magic 0x54524545, num_nodes, num_features; then flat arrays
left, right (int32), feature, threshold, is_leaf, leaf_class (uint8)."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
PARAM_GRID = {
    "max_depth": [5, 10, 15],
    "min_samples_leaf": [10, 20, 50],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)


def best_split(X, y, min_leaf):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1:
            continue
        for thresh in vals[:-1]:
            left = X[:, feat] <= thresh
            right = ~left
            if left.sum() < min_leaf or right.sum() < min_leaf:
                continue
            g = (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gini


def build_tree(X, y, max_depth, min_leaf, depth=0):
    n = len(y)
    if n < 2 * min_leaf or depth >= max_depth or gini(y) == 0:
        leaf_class = np.bincount(y).argmax()
        return {"leaf": True, "class": int(leaf_class)}
    feat, thresh, _ = best_split(X, y, min_leaf)
    if feat == -1:
        leaf_class = np.bincount(y).argmax()
        return {"leaf": True, "class": int(leaf_class)}
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], max_depth, min_leaf, depth + 1)
    right = build_tree(X[right_mask], y[right_mask], max_depth, min_leaf, depth + 1)
    return {"leaf": False, "feat": int(feat), "thresh": int(thresh), "left": left, "right": right}


def flatten_tree(node, nodes):
    idx = len(nodes)
    if node["leaf"]:
        nodes.append(( -1, -1, 0, 0, 1, node["class"]))
    else:
        nodes.append((0, 0, node["feat"], node["thresh"], 0, 0))
        left_idx = flatten_tree(node["left"], nodes)
        right_idx = flatten_tree(node["right"], nodes)
        nodes[idx] = (left_idx, right_idx, node["feat"], node["thresh"], 0, 0)
    return idx


def evaluate_tree(nodes, X):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        idx = 0
        while True:
            left, right, feat, thresh, is_leaf, leaf_class = nodes[idx]
            if is_leaf:
                preds[i] = leaf_class
                break
            if X[i, feat] <= thresh:
                idx = left
            else:
                idx = right
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    tune_size = int(n * TUNE_FRAC)
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    best_acc = -1.0
    best_params = None
    best_tree = None
    rng = np.random.default_rng(SEED)

    for max_depth in PARAM_GRID["max_depth"]:
        for min_leaf in PARAM_GRID["min_samples_leaf"]:
            tree = build_tree(X_train, y_train, max_depth, min_leaf)
            nodes = []
            flatten_tree(tree, nodes)
            preds = evaluate_tree(nodes, X_tune)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_tree = tree

    # Retrain on full data with best params
    max_depth, min_leaf = best_params
    final_tree = build_tree(X, y, max_depth, min_leaf)
    nodes = []
    flatten_tree(final_tree, nodes)

    # Write weights.bin
    num_nodes = len(nodes)
    num_features = X.shape[1]
    magic = 0x54524545  # 'ETRT'
    out = struct.pack("<3i", magic, num_nodes, num_features)
    left_arr = np.array([n[0] for n in nodes], dtype=np.int32)
    right_arr = np.array([n[1] for n in nodes], dtype=np.int32)
    feat_arr = np.array([n[2] for n in nodes], dtype=np.uint8)
    thresh_arr = np.array([n[3] for n in nodes], dtype=np.uint8)
    is_leaf_arr = np.array([n[4] for n in nodes], dtype=np.uint8)
    leaf_class_arr = np.array([n[5] for n in nodes], dtype=np.uint8)
    out += left_arr.tobytes() + right_arr.tobytes()
    out += feat_arr.tobytes() + thresh_arr.tobytes() + is_leaf_arr.tobytes() + leaf_class_arr.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = *(int32_t*)(wb + 4);
    int32_t num_features = *(int32_t*)(wb + 8);
    if (num_nodes <= 0 || num_features <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 12L + num_nodes * (4L + 4L + 1L + 1L + 1L + 1L);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *left = (int32_t*)(wb + 12);
    int32_t *right = (int32_t*)(wb + 12 + 4L * num_nodes);
    uint8_t *feat = wb + 12 + 8L * num_nodes;
    uint8_t *thresh = feat + num_nodes;
    uint8_t *is_leaf = thresh + num_nodes;
    uint8_t *leaf_class = is_leaf + num_nodes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)num_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, num_features); return 3; }
        int idx = 0;
        while (1) {
            if (is_leaf[idx]) {
                unsigned char c = leaf_class[idx];
                put_rec(stdout, &c, 1);
                break;
            }
            uint8_t f = feat[idx];
            uint8_t t = thresh[idx];
            if (xi[f] <= t) idx = left[idx];
            else idx = right[idx];
        }
    }
    return 0;
}
```