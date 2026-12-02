```hypothesis
Family: label-dtree (single deterministic decision tree with Gini splits on quantized features).
Why: Tabular data with mixed ordinal/categorical features often benefits from axis-aligned splits; a shallow tree captures non-linear interactions that linear models miss, while remaining extremely fast at inference (just a few comparisons per sample).
Failure signal: If dev accuracy <= 0.8524 (label-linear) or inference cost > 2x label-linear, the family does not justify its existence.
```

```python
"""label-dtree: single decision tree for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Hyperparameters chosen on last 20% of train.in (file order), then retrained on all data.
Exported as flat node array: magic 0x44545245, d, n_nodes; then per node:
  uint8 feature, uint8 threshold, int32 left, int32 right, uint8 is_leaf, uint8 pred_class."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH_GRID = [3, 4, 5, 6, 7]
MIN_LEAF_GRID = [5, 10, 20]
MIN_SPLIT = 20  # fixed


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_from_counts(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)


def build_tree(X, y, max_depth, min_leaf, depth=0):
    n = X.shape[0]
    # leaf condition
    if depth >= max_depth or n < MIN_SPLIT:
        return make_leaf(y)
    # find best split
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    total_gini = gini_from_counts(np.bincount(y, minlength=2))
    for feat in range(X.shape[1]):
        # compute class counts per value (0..255)
        vals = X[:, feat]
        # 256 x 2 array
        counts = np.zeros((256, 2), dtype=np.int32)
        np.add.at(counts, (vals, y), 1)
        # cumulative sums for thresholds 0..254
        cum = counts.cumsum(axis=0)
        left_counts = cum[:-1]          # thresholds 0..254
        right_counts = cum[-1] - left_counts
        left_totals = left_counts.sum(axis=1)
        right_totals = right_counts.sum(axis=1)
        # ignore splits where either side < min_leaf
        valid = (left_totals >= min_leaf) & (right_totals >= min_leaf)
        if not np.any(valid):
            continue
        left_gini = np.array([gini_from_counts(lc) for lc in left_counts])
        right_gini = np.array([gini_from_counts(rc) for rc in right_counts])
        weighted_gini = (left_totals * left_gini + right_totals * right_gini) / n
        gain = total_gini - weighted_gini
        gain[~valid] = -1.0
        idx = np.argmax(gain)
        if gain[idx] > best_gain:
            best_gain = gain[idx]
            best_feat = feat
            best_thresh = idx
    if best_gain <= 0:
        return make_leaf(y)
    # split
    mask = X[:, best_feat] <= best_thresh
    left = build_tree(X[mask], y[mask], max_depth, min_leaf, depth + 1)
    right = build_tree(X[~mask], y[~mask], max_depth, min_leaf, depth + 1)
    return {"feat": best_feat, "thresh": best_thresh, "left": left, "right": right}


def make_leaf(y):
    counts = np.bincount(y, minlength=2)
    pred = int(np.argmax(counts))  # ties broken by smaller class
    return {"leaf": True, "pred": pred}


def flatten_tree(node, nodes):
    if node.get("leaf", False):
        idx = len(nodes)
        nodes.append((0, 0, -1, -1, 1, node["pred"]))
        return idx
    left_idx = flatten_tree(node["left"], nodes)
    right_idx = flatten_tree(node["right"], nodes)
    idx = len(nodes)
    nodes.append((node["feat"], node["thresh"], left_idx, right_idx, 0, 0))
    return idx


def accuracy(tree_nodes, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node_idx = 0
        while True:
            feat, thresh, left, right, is_leaf, pred = tree_nodes[node_idx]
            if is_leaf:
                if pred == y[i]:
                    correct += 1
                break
            if X[i, feat] <= thresh:
                node_idx = left
            else:
                node_idx = right
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1.0
    best_params = None
    best_nodes = None

    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            tree = build_tree(X_train, y_train, max_depth, min_leaf)
            nodes = []
            flatten_tree(tree, nodes)
            acc = accuracy(nodes, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_nodes = nodes

    # retrain on full data with best params
    max_depth, min_leaf = best_params
    tree = build_tree(X, y, max_depth, min_leaf)
    nodes = []
    flatten_tree(tree, nodes)

    d = X.shape[1]
    n_nodes = len(nodes)
    magic = 0x44545245  # 'DTRE'
    out = struct.pack("<3I", magic, d, n_nodes)
    for feat, thresh, left, right, is_leaf, pred in nodes:
        out += struct.pack("<BBiiiBB", feat, thresh, left, right, is_leaf, pred)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index per record. */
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
    uint8_t is_leaf;
    uint8_t pred;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x44545245) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    uint32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    uint32_t n_nodes = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    long expected = 12 + (long)n_nodes * 16; // Node size = 16 bytes (packed)
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    Node *nodes = (Node *)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.is_leaf) {
                put_rec(stdout, &nd.pred, 1);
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