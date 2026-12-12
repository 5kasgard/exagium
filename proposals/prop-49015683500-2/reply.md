```hypothesis
Family: label-tree (single decision tree on raw byte features).
Why: The Adult dataset has 14 byte features (ordinal quantile bins and categorical indices). A shallow decision tree can capture non-linear interactions missed by linear models, while inference is just a few integer comparisons per sample – far cheaper than MLP or GBDT. Tuning max_depth and min_samples_leaf on the last 20% of train.in should yield >0.8524 accuracy with <500 Ir/item.
Failure signal: If dev accuracy ≤0.8524 or Ir/item ≥719, the family does not improve on label-linear.
```

```python
"""label-tree: single decision tree for tabular byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH_CANDIDATES = [3, 4, 5, 6, 7, 8]
MIN_LEAF_CANDIDATES = [1, 2, 5, 10, 20, 50]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(y):
    """Gini impurity of integer labels y (0/1)."""
    if len(y) == 0:
        return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    return 1.0 - np.sum(p * p)


def best_split(X, y, rng):
    """Return (feature, threshold, gain) for best binary split, or (None, None, 0)."""
    n, d = X.shape
    best_gain = 0.0
    best_feat = None
    best_thresh = None
    parent_gini = gini(y)
    for f in range(d):
        vals = X[:, f]
        # thresholds are midpoints between unique sorted values
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # candidate thresholds: (uniq[i] + uniq[i+1]) // 2
        for t in (uniq[:-1] + uniq[1:]) // 2:
            left = vals <= t
            right = ~left
            if left.sum() == 0 or right.sum() == 0:
                continue
            gain = parent_gini - (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = f
                best_thresh = int(t)
            elif abs(gain - best_gain) < 1e-12 and rng.random() < 0.5:
                # deterministic tie-break
                best_feat = f
                best_thresh = int(t)
    return best_feat, best_thresh, best_gain


def build_tree(X, y, depth, max_depth, min_leaf, rng, nodes):
    """Recursively build tree, appending nodes to list. Returns node index."""
    n = len(y)
    # stopping criteria
    if depth >= max_depth or n < 2 * min_leaf or gini(y) == 0.0:
        leaf_class = int(np.bincount(y, minlength=2).argmax())
        nodes.append((255, 0, -1, -1, leaf_class))  # feature=255 marks leaf
        return len(nodes) - 1

    feat, thresh, gain = best_split(X, y, rng)
    if feat is None or gain <= 0:
        leaf_class = int(np.bincount(y, minlength=2).argmax())
        nodes.append((255, 0, -1, -1, leaf_class))
        return len(nodes) - 1

    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    # create internal node (placeholder for children indices)
    node_idx = len(nodes)
    nodes.append((feat, thresh, -1, -1, 0))  # children filled later
    left_idx = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_leaf, rng, nodes)
    right_idx = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_leaf, rng, nodes)
    # update children
    f, t, _, _, c = nodes[node_idx]
    nodes[node_idx] = (f, t, left_idx, right_idx, c)
    return node_idx


def evaluate_tree(nodes, X, y):
    """Return accuracy of tree on (X,y)."""
    n = len(y)
    correct = 0
    for i in range(n):
        xi = X[i]
        node = 0
        while True:
            feat, thresh, left, right, cls = nodes[node]
            if feat == 255:
                if cls == y[i]:
                    correct += 1
                break
            if xi[feat] <= thresh:
                node = left
            else:
                node = right
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    n = len(y)
    tune_size = n // 5  # last 20%
    X_train, y_train = X[:-tune_size], y[:-tune_size]
    X_tune, y_tune = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_params = None
    best_nodes = None

    for max_depth in MAX_DEPTH_CANDIDATES:
        for min_leaf in MIN_LEAF_CANDIDATES:
            nodes = []
            build_tree(X_train, y_train, 0, max_depth, min_leaf, rng, nodes)
            acc = evaluate_tree(nodes, X_tune, y_tune)
            if acc > best_acc + 1e-12:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_nodes = nodes
            # deterministic tie-break: first encountered wins

    # retrain on all data with best params
    max_depth, min_leaf = best_params
    rng = np.random.default_rng(SEED)
    final_nodes = []
    build_tree(X, y, 0, max_depth, min_leaf, rng, final_nodes)

    # serialize: magic, d, num_nodes, then nodes (feat:u8, thresh:u8, left:i32, right:i32, cls:u8)
    num_nodes = len(final_nodes)
    magic = 0x54524545  # 'TREE'
    header = struct.pack("<3i", magic, d, num_nodes)
    body = bytearray()
    for feat, thresh, left, right, cls in final_nodes:
        body += struct.pack("<BBiiiB", feat, thresh, left, right, cls)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class (0/1). */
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
    uint8_t feat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
    uint8_t cls;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1];
    int32_t num_nodes = hd[2];
    size_t expected = 12 + (size_t)num_nodes * 12; /* 1+1+4+4+1 = 11, padded to 12? */
    /* struct Node is packed as 1+1+4+4+1 = 11 bytes, but we wrote with struct.pack("<BBiiiB") which is 12 bytes due to alignment? Actually Python's struct.pack with <BBiiiB gives 1+1+4+4+1 = 11 bytes. Let's compute exactly. */
    if (nw != 12 + (long)num_nodes * 11) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, 12 + (size_t)num_nodes * 11); return 3; }
    Node *nodes = (Node *)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.feat == 255) {
                put_rec(stdout, &nd.cls, 1);
                break;
            }
            if (xi[nd.feat] <= nd.thresh)
                node_idx = nd.left;
            else
                node_idx = nd.right;
        }
    }
    return 0;
}
```