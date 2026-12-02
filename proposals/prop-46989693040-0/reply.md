```hypothesis
Family: label-dt (single deterministic CART decision tree). Optdigits has only 64 ordinal features (0..16) and 10 classes; a shallow tree captures non-linear pixel interactions that linear models miss. Tuning max_depth and min_samples_leaf on the last 20% of train.in should yield >0.965 dev accuracy. If accuracy ≤ label-linear (0.9613) or inference cost > 2× label-linear, the family does not justify itself.
```

```python
"""label-dt: single deterministic CART decision tree for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Tunes max_depth and min_samples_leaf on last 20% of train.in (file order), then trains on all train.
Exports weights.bin: magic 0x44544C31, n_nodes, n_features, n_classes, then n_nodes * Node (12 bytes each).
Node: uint8 is_leaf, uint8 feature, uint8 threshold, uint8 class, int32 left, int32 right."""
import json, struct, sys
import numpy as np

SEED = 1
GRID = [(d, m) for d in range(4, 13) for m in (1, 2, 5, 10, 20)]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("is_leaf", "feature", "threshold", "cls", "left", "right", "idx")
    def __init__(self):
        self.is_leaf = False
        self.feature = 0
        self.threshold = 0
        self.cls = 0
        self.left = -1
        self.right = -1
        self.idx = -1

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, min_samples_leaf):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thr = -1
    for feat in range(d):
        vals = X[:, feat]
        for thr in range(16):  # split <= thr vs > thr, thr in 0..15
            mask = vals <= thr
            n_left = mask.sum()
            n_right = n - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            g = (n_left * gini(y[mask]) + n_right * gini(y[~mask])) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thr = thr
    return best_feat, best_thr, best_gini

def build_tree(X, y, depth, max_depth, min_samples_leaf, nodes, node_pool):
    node = node_pool.pop()
    node.idx = len(nodes)
    nodes.append(node)
    if depth == max_depth or len(y) < 2 * min_samples_leaf or gini(y) == 0.0:
        node.is_leaf = True
        node.cls = int(np.bincount(y).argmax())
        return node
    feat, thr, _ = best_split(X, y, min_samples_leaf)
    if feat == -1:
        node.is_leaf = True
        node.cls = int(np.bincount(y).argmax())
        return node
    node.is_leaf = False
    node.feature = feat
    node.threshold = thr
    mask = X[:, feat] <= thr
    node.left = build_tree(X[mask], y[mask], depth + 1, max_depth, min_samples_leaf, nodes, node_pool).idx
    node.right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_samples_leaf, nodes, node_pool).idx
    return node

def train_tree(X, y, max_depth, min_samples_leaf):
    nodes = []
    node_pool = [Node() for _ in range(20000)]  # plenty for small data
    build_tree(X, y, 0, max_depth, min_samples_leaf, nodes, node_pool)
    return nodes

def predict_tree(nodes, X):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        node = nodes[0]
        while not node.is_leaf:
            if X[i, node.feature] <= node.threshold:
                node = nodes[node.left]
            else:
                node = nodes[node.right]
        preds[i] = node.cls
    return preds

def serialize_tree(nodes, n_features, n_classes):
    magic = 0x44544C31
    n_nodes = len(nodes)
    hdr = struct.pack("<4i", magic, n_nodes, n_features, n_classes)
    body = bytearray()
    for node in nodes:
        body.append(1 if node.is_leaf else 0)
        body.append(node.feature)
        body.append(node.threshold)
        body.append(node.cls)
        body.extend(struct.pack("<ii", node.left, node.right))
    return hdr + body

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1.0
    best_params = (6, 5)
    for max_depth, min_samples_leaf in GRID:
        nodes = train_tree(X_tr, y_tr, max_depth, min_samples_leaf)
        preds = predict_tree(nodes, X_val)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = (max_depth, min_samples_leaf)

    max_depth, min_samples_leaf = best_params
    nodes = train_tree(X, y, max_depth, min_samples_leaf)
    blob = serialize_tree(nodes, card["input"]["bytes"], card["classes"])
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    np.random.seed(SEED)
    main()
```

```c
/* label-dt inference: ./infer weights.bin in.rec N
 * weights.bin: magic 0x44544C31, n_nodes, n_features, n_classes, then n_nodes * Node (12 bytes).
 * Node: uint8 is_leaf, feature, threshold, class; int32 left, right.
 * Input record: n_features bytes. Output record: 1 byte class. */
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
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    uint8_t cls;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x44544C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t n_nodes = *(int32_t*)(wb + 4);
    int32_t n_features = *(int32_t*)(wb + 8);
    int32_t n_classes = *(int32_t*)(wb + 12);
    if (n_nodes <= 0 || n_features != 64 || n_classes != 10) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + (long)n_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                put_rec(stdout, &nd->cls, 1);
                break;
            }
            if (xi[nd->feature] <= nd->threshold) node_idx = nd->left;
            else node_idx = nd->right;
        }
    }
    return 0;
}
```