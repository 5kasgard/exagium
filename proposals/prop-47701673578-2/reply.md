```hypothesis
Family: label-tree (single CART decision tree on raw bytes, ordinal ≤ threshold, categorical == value).
Why: Adult has mixed ordinal/categorical features; a shallow tree captures non-linear interactions that logistic regression misses, while staying extremely fast at inference (a few byte comparisons per record). Tuning max_depth on the last 20% of train.in should beat label-linear's 0.8524 or match it with lower CPU cost.
Failure: If dev accuracy ≤ 0.8524 or instructions/item ≥ label-linear's 719, the hypothesis is disproved.
```

```python
"""label-tree: single deterministic CART decision tree on raw byte features.
train.py card.json train.in train.key weights.bin
Ordinal features: split on x[j] <= threshold (threshold in 0..254).
Categorical features: split on x[j] == value (value in 0..254, 255 is unseen).
Hyperparameter: max_depth chosen on last 20% of train.in (file order).
Exported weights: magic 0x54524545, d, num_nodes, then nodes (6 int32 each):
  feature, split_type (0=ordinal_le, 1=cat_eq), threshold, left, right, leaf_class (-1 for internal).
"""
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_SPLIT = 20
MIN_SAMPLES_LEAF = 10
MAX_DEPTH_CANDIDATES = list(range(1, 11))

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
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, types, rng):
    n, d = X.shape
    best_gini = 1.0
    best_feature = -1
    best_type = -1
    best_threshold = -1
    for j in range(d):
        if types[j] == "ordinal":
            vals = np.unique(X[:, j])
            for v in vals[:-1]:
                left = y[X[:, j] <= v]
                right = y[X[:, j] > v]
                if len(left) < MIN_SAMPLES_LEAF or len(right) < MIN_SAMPLES_LEAF:
                    continue
                g = (len(left) * gini(left) + len(right) * gini(right)) / n
                if g < best_gini:
                    best_gini = g
                    best_feature = j
                    best_type = 0
                    best_threshold = int(v)
        else:
            vals = np.unique(X[:, j])
            for v in vals:
                if v == 255:
                    continue
                left = y[X[:, j] == v]
                right = y[X[:, j] != v]
                if len(left) < MIN_SAMPLES_LEAF or len(right) < MIN_SAMPLES_LEAF:
                    continue
                g = (len(left) * gini(left) + len(right) * gini(right)) / n
                if g < best_gini:
                    best_gini = g
                    best_feature = j
                    best_type = 1
                    best_threshold = int(v)
    return best_feature, best_type, best_threshold, best_gini

def build_tree(X, y, types, depth, max_depth, rng):
    if depth >= max_depth or len(y) < MIN_SAMPLES_SPLIT or gini(y) == 0.0:
        leaf_class = int(np.bincount(y).argmax())
        return [(-1, -1, -1, -1, -1, leaf_class)]
    feature, split_type, threshold, _ = best_split(X, y, types, rng)
    if feature == -1:
        leaf_class = int(np.bincount(y).argmax())
        return [(-1, -1, -1, -1, -1, leaf_class)]
    if split_type == 0:
        mask = X[:, feature] <= threshold
    else:
        mask = X[:, feature] == threshold
    left_idx = np.where(mask)[0]
    right_idx = np.where(~mask)[0]
    left_tree = build_tree(X[left_idx], y[left_idx], types, depth + 1, max_depth, rng)
    right_tree = build_tree(X[right_idx], y[right_idx], types, depth + 1, max_depth, rng)
    left_size = len(left_tree)
    node = (feature, split_type, threshold, 1, 1 + left_size, -1)
    return [node] + left_tree + right_tree

def evaluate_tree(tree, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node_idx = 0
        while True:
            feature, split_type, threshold, left, right, leaf_class = tree[node_idx]
            if feature == -1:
                if leaf_class == y[i]:
                    correct += 1
                break
            if split_type == 0:
                go_left = X[i, feature] <= threshold
            else:
                go_left = X[i, feature] == threshold
            node_idx = left if go_left else right
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_depth = 1
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        tree = build_tree(X_train, y_train, types, 0, depth, rng)
        acc = evaluate_tree(tree, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    final_tree = build_tree(X, y, types, 0, best_depth, rng)
    num_nodes = len(final_tree)
    out = struct.pack("<3i", 0x54524545, X.shape[1], num_nodes)
    for node in final_tree:
        out += struct.pack("<6i", *node)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights format: magic 0x54524545, int32 d, int32 num_nodes,
 * then num_nodes * 6 int32: feature, split_type, threshold, left, right, leaf_class.
 */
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
    if (nw < 12 || hd[0] != 0x54524545) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int num_nodes = hd[2];
    int32_t *nodes = hd + 3;
    long expected = 12L + 24L * num_nodes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            int32_t feature = nodes[node_idx * 6 + 0];
            int32_t split_type = nodes[node_idx * 6 + 1];
            int32_t threshold = nodes[node_idx * 6 + 2];
            int32_t left = nodes[node_idx * 6 + 3];
            int32_t right = nodes[node_idx * 6 + 4];
            int32_t leaf_class = nodes[node_idx * 6 + 5];
            if (feature == -1) {
                unsigned char out = (unsigned char)leaf_class;
                put_rec(stdout, &out, 1);
                break;
            }
            unsigned char val = xi[feature];
            int go_left = 0;
            if (split_type == 0) {
                go_left = val <= (unsigned char)threshold;
            } else {
                go_left = val == (unsigned char)threshold;
            }
            node_idx = go_left ? left : right;
        }
    }
    return 0;
}
```