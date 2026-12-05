```hypothesis
Family: label-tree (single decision tree, max depth 10). The 8x8 optdigits pixels have strong spatial interactions (strokes, loops) that a linear per-pixel model misses. A shallow tree captures these via axis-aligned splits (e.g., "pixel[3,4]>8 AND pixel[3,5]>8") with minimal inference cost (~10 integer comparisons). We tune max_depth on the last 20% of train (per card rules), then retrain on all data. Expected: >0.965 dev accuracy at <2000 Ir/item. Failure mode: if best depth <=5 on tuning split (accuracy <=0.961), the family adds no value over label-linear.
```
```python
"""label-tree: Single decision tree for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Tunes max_depth on last 20% of train, then retrains on all.
Exports: int32 magic 0x45455254, n_nodes, max_depth, d; then per node (packed): int16 feature, int16 threshold, int32 left, int32 right, int16 class_label."""
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 10
MIN_GAIN = 1e-7
DEPTH_CANDIDATES = [5, 6, 7, 8, 9, 10, 12]
NODE_SIZE = 14  # 2+2+4+4+2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y):
    n, d = X.shape
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)
    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1: continue
        for v in vals[:-1]:
            mask = X[:, feat] <= v
            n_left, n_right = mask.sum(), (~mask).sum()
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            gain = parent_gini - (n_left * gini(y[mask]) + n_right * gini(y[~mask])) / n
            if gain > best_gain + MIN_GAIN:
                best_gain = gain
                best_feat = feat
                best_thresh = int(v)
    return best_feat, best_thresh, best_gain

class Node:
    __slots__ = ('feature', 'threshold', 'left', 'right', 'class_label', 'is_leaf')
    def __init__(self):
        self.feature = -1
        self.threshold = 0
        self.left = -1
        self.right = -1
        self.class_label = 0
        self.is_leaf = False

def build_tree(X, y, depth, max_depth, nodes, node_idx):
    node = nodes[node_idx]
    if depth >= max_depth or len(y) < 2 * MIN_SAMPLES_LEAF:
        node.is_leaf = True
        node.class_label = int(np.bincount(y).argmax())
        node.feature = -1
        return
    if len(np.unique(y)) == 1:
        node.is_leaf = True
        node.class_label = int(y[0])
        node.feature = -1
        return
    feat, thresh, gain = best_split(X, y)
    if feat == -1 or gain < MIN_GAIN:
        node.is_leaf = True
        node.class_label = int(np.bincount(y).argmax())
        node.feature = -1
        return
    node.feature = feat
    node.threshold = thresh
    node.is_leaf = False
    mask = X[:, feat] <= thresh
    node.left = len(nodes)
    nodes.append(Node())
    node.right = len(nodes)
    nodes.append(Node())
    build_tree(X[mask], y[mask], depth + 1, max_depth, nodes, node.left)
    build_tree(X[~mask], y[~mask], depth + 1, max_depth, nodes, node.right)

def train_tree(X, y, max_depth):
    nodes = [Node()]
    build_tree(X, y, 0, max_depth, nodes, 0)
    return nodes

def evaluate(nodes, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        idx = 0
        while True:
            node = nodes[idx]
            if node.is_leaf:
                if node.class_label == y[i]:
                    correct += 1
                break
            if X[i, node.feature] <= node.threshold:
                idx = node.left
            else:
                idx = node.right
    return correct / n

def serialize(nodes, max_depth, d):
    n_nodes = len(nodes)
    out = struct.pack("<4i", 0x45455254, n_nodes, max_depth, d)
    for node in nodes:
        feat = node.feature if not node.is_leaf else -1
        thresh = node.threshold if not node.is_leaf else 0
        left = node.left if not node.is_leaf else -1
        right = node.right if not node.is_leaf else -1
        cls = node.class_label if node.is_leaf else 0
        out += struct.pack("<hhiih", feat, thresh, left, right, cls)
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    
    best_depth = DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in DEPTH_CANDIDATES:
        nodes = train_tree(X_train, y_train, depth)
        acc = evaluate(nodes, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth
    
    final_nodes = train_tree(X, y, best_depth)
    weights = serialize(final_nodes, best_depth, d)
    open(sys.argv[4], "wb").write(weights)

if __name__ == "__main__":
    main()
```
```c
/* label-tree: single decision tree inference. ./infer weights.bin in.rec N */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x45455254) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_nodes = hd[1];
    int32_t max_depth = hd[2];
    int32_t d = hd[3];
    if (nw != 16 + (long)n_nodes * 14) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *nodes = wb + 16;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int32_t idx = 0;
        while (1) {
            unsigned char *node = nodes + (long)idx * 14;
            int16_t feature = *(int16_t *)(node + 0);
            if (feature == -1) {
                int16_t cls = *(int16_t *)(node + 12);
                unsigned char out = (unsigned char)cls;
                put_rec(stdout, &out, 1);
                break;
            }
            int16_t thresh = *(int16_t *)(node + 2);
            int32_t left = *(int32_t *)(node + 4);
            int32_t right = *(int32_t *)(node + 8);
            if (xi[feature] <= thresh) idx = left;
            else idx = right;
        }
    }
    return 0;
}
```