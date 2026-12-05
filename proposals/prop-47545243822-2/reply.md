```hypothesis
A single decision tree (CART) with tuned depth and minimum leaf size can capture non-linear feature interactions in the Adult dataset. It should exceed label-linear's 0.8524 accuracy because the income boundary is highly non-linear (e.g., capital gain/loss thresholds, education-occupation combos). Inference cost will be very low (a few branch predictions per record). If dev accuracy ≤ 0.8524, the hypothesis fails.
```

```python
"""label-tree: CART decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses last 20% of train.in for hyperparameter tuning,
then retrains on all data. Exports a flat array of nodes (magic 0x54524531)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning on validation split
MAX_DEPTH_GRID = [5, 10, 15, 20]
MIN_LEAF_GRID = [1, 5, 10, 20]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)


def find_best_split(X, y, idx, min_leaf):
    """Return (feature, threshold, left_idx, right_idx) or None."""
    n = len(idx)
    if n < 2 * min_leaf:
        return None
    classes = y[idx]
    parent_gini = gini(np.bincount(classes, minlength=2))
    best_gain = -1.0
    best_feat = best_thr = None
    best_left = best_right = None

    for f in range(X.shape[1]):
        vals = X[idx, f]
        uniq = np.unique(vals)
        if len(uniq) == 1:
            continue
        # thresholds are midpoints between consecutive unique values
        thresholds = (uniq[:-1] + uniq[1:]) // 2
        for thr in thresholds:
            left_mask = vals <= thr
            left_idx = idx[left_mask]
            right_idx = idx[~left_mask]
            if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
                continue
            left_gini = gini(np.bincount(y[left_idx], minlength=2))
            right_gini = gini(np.bincount(y[right_idx], minlength=2))
            gain = parent_gini - (len(left_idx) * left_gini + len(right_idx) * right_gini) / n
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = f
                best_thr = thr
                best_left = left_idx
                best_right = right_idx
    if best_gain <= 0:
        return None
    return best_feat, best_thr, best_left, best_right


def build_tree(X, y, max_depth, min_leaf):
    """Iterative BFS tree construction. Returns list of nodes (dicts)."""
    n = len(y)
    root_idx = np.arange(n, dtype=np.int32)
    nodes = []  # each node: dict with keys 'leaf', 'class', 'feat', 'thr', 'left', 'right'
    queue = [(root_idx, 0)]  # (indices, depth)
    while queue:
        idx, depth = queue.pop(0)
        classes = y[idx]
        counts = np.bincount(classes, minlength=2)
        leaf_class = int(np.argmax(counts))  # ties broken by smaller class (0)
        if depth >= max_depth or len(idx) < 2 * min_leaf or counts[leaf_class] == len(idx):
            nodes.append({'leaf': True, 'class': leaf_class})
            continue
        split = find_best_split(X, y, idx, min_leaf)
        if split is None:
            nodes.append({'leaf': True, 'class': leaf_class})
            continue
        feat, thr, left_idx, right_idx = split
        node_id = len(nodes)
        nodes.append({'leaf': False, 'feat': feat, 'thr': thr,
                      'left': node_id + 1, 'right': node_id + 2})
        queue.append((left_idx, depth + 1))
        queue.append((right_idx, depth + 1))
    return nodes


def evaluate(nodes, X, y):
    n = len(y)
    correct = 0
    for i in range(n):
        xi = X[i]
        node = 0
        while not nodes[node]['leaf']:
            if xi[nodes[node]['feat']] <= nodes[node]['thr']:
                node = nodes[node]['left']
            else:
                node = nodes[node]['right']
        if nodes[node]['class'] == y[i]:
            correct += 1
    return correct / n


def serialize(nodes, num_features, num_classes):
    """Pack nodes into bytes: magic, num_nodes, num_features, num_classes, then nodes.
    Node format (16 bytes): type (u8), feat (u8), thr (u8), class (u8), left (i32), right (i32), pad[4]."""
    magic = 0x54524531  # 'TRE1' little-endian
    num_nodes = len(nodes)
    header = struct.pack("<4i", magic, num_nodes, num_features, num_classes)
    body = bytearray()
    for nd in nodes:
        if nd['leaf']:
            body += struct.pack("<BBBBii4x", 0, 0, 0, nd['class'], -1, -1)
        else:
            body += struct.pack("<BBBBii4x", 1, nd['feat'], nd['thr'], 0,
                                nd['left'], nd['right'])
    return header + body


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    best_acc = -1.0
    best_params = None
    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            nodes = build_tree(X_tr, y_tr, max_depth, min_leaf)
            acc = evaluate(nodes, X_val, y_val)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
    # Retrain on full data with best params
    max_depth, min_leaf = best_params
    nodes = build_tree(X, y, max_depth, min_leaf)
    blob = serialize(nodes, X.shape[1], card["classes"])
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class per record. */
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
    uint8_t type;      // 0 = leaf, 1 = split
    uint8_t feat;      // feature index (if split)
    uint8_t thr;       // threshold (if split)
    uint8_t cls;       // class (if leaf)
    int32_t left;      // left child index (if split)
    int32_t right;     // right child index (if split)
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524531) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = *(int32_t*)(wb + 4);
    int32_t num_feats = *(int32_t*)(wb + 8);
    int32_t num_cls = *(int32_t*)(wb + 12);
    if (num_cls != 2 || num_feats <= 0 || num_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + (long)num_nodes * 16;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != num_feats) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, num_feats); return 3; }
        int node = 0;
        while (nodes[node].type == 1) {
            if (xi[nodes[node].feat] <= nodes[node].thr)
                node = nodes[node].left;
            else
                node = nodes[node].right;
        }
        unsigned char out = nodes[node].cls;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```