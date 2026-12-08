```hypothesis
Family: label-tree (single CART decision tree on the 14 byte features).
Why: Adult is a classic tabular dataset where a shallow tree captures non-linear interactions that a linear model misses, while staying extremely fast at inference (a handful of integer comparisons per record). The features are already quantized to 0-255, so splits are simple thresholds.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 719 Ir/item.
```
```python
"""label-tree: single deterministic CART decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Trains a binary classification tree on the 14 byte features (0-255). Uses Gini impurity,
max_depth tuned on the last 20% of train.in (file order), then retrained on all train.
Exports a flat array of nodes: magic 0x54524545, n_nodes, n_features, n_classes;
then per node (int32 left, int32 right, uint8 feat, uint8 thresh, uint8 is_leaf, uint8 cls)."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH_CANDIDATES = [5, 6, 7, 8, 9, 10, 11, 12]  # tuned on 20% hold-out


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


def best_split(X, y, rng):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1:
            continue
        # try thresholds between consecutive values
        for t in (vals[:-1] + vals[1:]) // 2:
            mask = X[:, feat] <= t
            if mask.all() or (~mask).all():
                continue
            g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = t
    return best_feat, best_thresh, best_gini


def build_tree(X, y, depth, max_depth, rng, nodes):
    # returns node index
    node_idx = len(nodes)
    if depth == max_depth or gini(y) == 0.0:
        cls = int(np.bincount(y).argmax())
        nodes.append((-1, -1, 0, 0, 1, cls))
        return node_idx
    feat, thresh, _ = best_split(X, y, rng)
    if feat == -1:
        cls = int(np.bincount(y).argmax())
        nodes.append((-1, -1, 0, 0, 1, cls))
        return node_idx
    mask = X[:, feat] <= thresh
    left = build_tree(X[mask], y[mask], depth + 1, max_depth, rng, nodes)
    right = build_tree(X[~mask], y[~mask], depth + 1, max_depth, rng, nodes)
    nodes.append((left, right, feat, thresh, 0, 0))
    return node_idx


def evaluate(nodes, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node = 0
        while True:
            left, right, feat, thresh, is_leaf, cls = nodes[node]
            if is_leaf:
                if cls == y[i]:
                    correct += 1
                break
            if X[i, feat] <= thresh:
                node = left
            else:
                node = right
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for d in MAX_DEPTH_CANDIDATES:
        nodes = []
        build_tree(X_train, y_train, 0, d, rng, nodes)
        acc = evaluate(nodes, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = d

    # retrain on all data
    nodes = []
    build_tree(X, y, 0, best_depth, rng, nodes)

    # write weights.bin
    magic = 0x54524545  # 'TREE'
    n_nodes = len(nodes)
    n_features = card["input"]["bytes"]
    n_classes = card["classes"]
    out = struct.pack("<4i", magic, n_nodes, n_features, n_classes)
    for left, right, feat, thresh, is_leaf, cls in nodes:
        out += struct.pack("<iiBBBB", left, right, feat, thresh, is_leaf, cls)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (features). Output record: 1 byte (class 0 or 1). */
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
    int32_t left, right;
    uint8_t feat, thresh, is_leaf, cls;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_nodes = *(int32_t*)(wb + 4);
    int32_t n_features = *(int32_t*)(wb + 8);
    int32_t n_classes = *(int32_t*)(wb + 12);
    if (n_classes != 2 || n_features != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)n_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        int node = 0;
        while (1) {
            Node nd = nodes[node];
            if (nd.is_leaf) {
                put_rec(stdout, &nd.cls, 1);
                break;
            }
            if (xi[nd.feat] <= nd.thresh) node = nd.left;
            else node = nd.right;
        }
    }
    return 0;
}
```