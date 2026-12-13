```hypothesis
Family: label-tree (single deterministic decision tree, max depth 4–5). Why: Adult has strong feature interactions (e.g., education × occupation × hours) that linear models miss; a shallow tree captures these with few splits. Inference is a handful of branchless comparisons, so CPU cost should undercut label-linear's 719 Ir/item. Failure: if dev accuracy ≤ 0.8524 or Ir/item ≥ 719, the hypothesis is falsified.
```

```python
"""label-tree: single deterministic decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Trains on first 80% of train.in (file order), tunes max_depth/min_samples on last 20%,
then retrains on 100%. Exports compact tree: magic 0x54524531, d, num_nodes, then per node:
uint8 feature, uint8 split_type (0=<=, 1==), uint8 threshold, int32 left, int32 right, uint8 leaf_class.
Leaf nodes have left=right=-1. Deterministic: fixed seed, tie-break by feature then threshold."""
import json, struct, sys
import numpy as np

SEED = 1
CANDIDATE_DEPTHS = [3, 4, 5]
CANDIDATE_MIN_SAMPLES = [10, 20, 50]
MIN_GAIN = 1e-7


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


def best_split(X, y, types, min_samples):
    n, d = X.shape
    best_gain = -1.0
    best_j = -1
    best_thresh = 0
    best_type = 0  # 0: <=, 1: ==
    parent_gini = gini(y)
    for j in range(d):
        vals = X[:, j]
        if types[j] == "ordinal":
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) // 2
            for th in thresholds:
                left = vals <= th
                nl, nr = left.sum(), (~left).sum()
                if nl < min_samples or nr < min_samples:
                    continue
                gain = parent_gini - (nl * gini(y[left]) + nr * gini(y[~left])) / n
                if gain > best_gain + MIN_GAIN or (abs(gain - best_gain) < MIN_GAIN and (j < best_j or (j == best_j and th < best_thresh))):
                    best_gain, best_j, best_thresh, best_type = gain, j, th, 0
        else:  # categorical: equality splits
            uniq = np.unique(vals)
            for v in uniq:
                left = vals == v
                nl, nr = left.sum(), (~left).sum()
                if nl < min_samples or nr < min_samples:
                    continue
                gain = parent_gini - (nl * gini(y[left]) + nr * gini(y[~left])) / n
                if gain > best_gain + MIN_GAIN or (abs(gain - best_gain) < MIN_GAIN and (j < best_j or (j == best_j and v < best_thresh))):
                    best_gain, best_j, best_thresh, best_type = gain, j, v, 1
    return best_j, best_thresh, best_type, best_gain


def build_tree(X, y, types, max_depth, min_samples, depth=0):
    n = len(y)
    if depth == max_depth or n < min_samples * 2 or gini(y) == 0.0:
        leaf_class = int(np.bincount(y).argmax())
        return {"leaf": True, "class": leaf_class}
    j, th, st, gain = best_split(X, y, types, min_samples)
    if j == -1 or gain < MIN_GAIN:
        leaf_class = int(np.bincount(y).argmax())
        return {"leaf": True, "class": leaf_class}
    if st == 0:
        left_mask = X[:, j] <= th
    else:
        left_mask = X[:, j] == th
    left = build_tree(X[left_mask], y[left_mask], types, max_depth, min_samples, depth + 1)
    right = build_tree(X[~left_mask], y[~left_mask], types, max_depth, min_samples, depth + 1)
    return {"leaf": False, "feature": j, "threshold": th, "split_type": st, "left": left, "right": right}


def flatten_tree(node, nodes_list):
    """Pre-order traversal, returns index of this node."""
    idx = len(nodes_list)
    if node["leaf"]:
        nodes_list.append((-1, -1, -1, -1, -1, node["class"]))  # feature, thresh, type, left, right, class
    else:
        left_idx = flatten_tree(node["left"], nodes_list)
        right_idx = flatten_tree(node["right"], nodes_list)
        nodes_list.append((node["feature"], node["threshold"], node["split_type"], left_idx, right_idx, 0))
    return idx


def pack_tree(nodes, d):
    num_nodes = len(nodes)
    # magic, d, num_nodes
    out = struct.pack("<3i", 0x54524531, d, num_nodes)
    for feat, thresh, stype, left, right, cls in nodes:
        out += struct.pack("<BBBiiB", feat, thresh, stype, left, right, cls)
    return out


def evaluate_tree(tree, X, y):
    """Iterative evaluation for speed."""
    nodes = []
    flatten_tree(tree, nodes)
    n = X.shape[0]
    pred = np.zeros(n, dtype=np.int64)
    for i in range(n):
        idx = 0
        while True:
            feat, thresh, stype, left, right, cls = nodes[idx]
            if left == -1:
                pred[i] = cls
                break
            xv = X[i, feat]
            if stype == 0:
                idx = left if xv <= thresh else right
            else:
                idx = left if xv == thresh else right
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Split 80/20 by file order (last 20% is tuning)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1.0
    best_params = None
    best_tree = None
    for max_depth in CANDIDATE_DEPTHS:
        for min_samples in CANDIDATE_MIN_SAMPLES:
            tree = build_tree(X_train, y_train, types, max_depth, min_samples)
            acc = evaluate_tree(tree, X_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples)
                best_tree = tree

    # Retrain on full data with best params
    max_depth, min_samples = best_params
    final_tree = build_tree(X, y, types, max_depth, min_samples)
    nodes = []
    flatten_tree(final_tree, nodes)
    weights = pack_tree(nodes, d)
    open(sys.argv[4], "wb").write(weights)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class.
 * Weights format: magic 0x54524531, int32 d, int32 num_nodes,
 * then per node: uint8 feature, uint8 threshold, uint8 split_type (0=<=,1==),
 * int32 left, int32 right, uint8 leaf_class. Leaf: left=right=-1. */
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
    uint8_t feature;
    uint8_t threshold;
    uint8_t split_type;
    int32_t left;
    int32_t right;
    uint8_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524531) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t num_nodes = *(int32_t*)(wb + 8);
    if (d != 14 || num_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 12L + num_nodes * 12L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    Node *nodes = (Node*)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int32_t idx = 0;
        while (1) {
            Node *nd = &nodes[idx];
            if (nd->left == -1) {
                put_rec(stdout, &nd->leaf_class, 1);
                break;
            }
            uint8_t xv = xi[nd->feature];
            if (nd->split_type == 0) {
                idx = (xv <= nd->threshold) ? nd->left : nd->right;
            } else {
                idx = (xv == nd->threshold) ? nd->left : nd->right;
            }
        }
    }
    return 0;
}
```