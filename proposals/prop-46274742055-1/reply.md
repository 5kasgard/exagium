```hypothesis
A single decision tree (CART) with max depth tuned on the validation split captures pixel interactions
better than linear logistic regression while keeping inference extremely cheap (a handful of integer
comparisons). It should reach ~97% accuracy on dev, well above label-linear's 96.1%, with lower
instructions-per-item than label-mlp16. If it fails to exceed 96.2% or its inference cost exceeds
label-linear's, the family is not worthwhile.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH_CANDIDATES = list(range(1, 11))
MIN_SAMPLES_LEAF = 5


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


def best_split(X, y, feature_indices):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for feat in feature_indices:
        vals = X[:, feat]
        # values are 0..16, try thresholds 0..15 (<= thresh goes left)
        for thresh in range(16):
            left = vals <= thresh
            if left.sum() == 0 or left.sum() == n:
                continue
            g = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gini


class Node:
    __slots__ = ("feat", "thresh", "left", "right", "cls")
    def __init__(self, feat=-1, thresh=-1, left=None, right=None, cls=-1):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.cls = cls

    def is_leaf(self):
        return self.feat == -1


def build_tree(X, y, depth, max_depth, rng):
    n = len(y)
    if depth == max_depth or n < 2 * MIN_SAMPLES_LEAF or gini(y) == 0.0:
        cls = np.bincount(y, minlength=10).argmax()
        return Node(cls=cls)
    # deterministic: consider features in fixed order
    feat, thresh, _ = best_split(X, y, np.arange(X.shape[1]))
    if feat == -1:
        cls = np.bincount(y, minlength=10).argmax()
        return Node(cls=cls)
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    if left_mask.sum() < MIN_SAMPLES_LEAF or right_mask.sum() < MIN_SAMPLES_LEAF:
        cls = np.bincount(y, minlength=10).argmax()
        return Node(cls=cls)
    left = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, rng)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, rng)
    return Node(feat=feat, thresh=thresh, left=left, right=right)


def predict_tree(root, x):
    node = root
    while not node.is_leaf():
        if x[node.feat] <= node.thresh:
            node = node.left
        else:
            node = node.right
    return node.cls


def count_nodes(root):
    if root.is_leaf():
        return 1
    return 1 + count_nodes(root.left) + count_nodes(root.right)


def flatten_tree(root, nodes_list):
    """pre-order traversal, fill nodes_list with (feat, thresh, left_idx, right_idx, cls)"""
    idx = len(nodes_list)
    if root.is_leaf():
        nodes_list.append((255, 0, -1, -1, root.cls))
    else:
        # placeholder for children indices
        nodes_list.append((root.feat, root.thresh, -1, -1, 0))
        left_idx = flatten_tree(root.left, nodes_list)
        right_idx = flatten_tree(root.right, nodes_list)
        nodes_list[idx] = (root.feat, root.thresh, left_idx, right_idx, 0)
    return idx


def evaluate(root, X, y):
    correct = 0
    for i in range(len(y)):
        if predict_tree(root, X[i]) == y[i]:
            correct += 1
    return correct / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # last 20% for validation (tuning)
    val_size = n // 5
    tr_X, val_X = X[:-val_size], X[-val_size:]
    tr_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_depth = 1
    best_acc = -1.0
    for d in MAX_DEPTH_CANDIDATES:
        tree = build_tree(tr_X, tr_y, 0, d, rng)
        acc = evaluate(tree, val_X, val_y)
        if acc > best_acc:
            best_acc = acc
            best_depth = d

    # retrain on all data
    final_tree = build_tree(X, y, 0, best_depth, rng)

    # flatten
    nodes = []
    flatten_tree(final_tree, nodes)
    n_nodes = len(nodes)

    # pack weights.bin
    # magic: 0x44545231 ('DTR1')
    # d, C, n_nodes, best_depth
    # then per node: feat (uint8), thresh (uint8), left (int32), right (int32), cls (uint8), pad[3]
    magic = 0x44545231
    d = X.shape[1]
    C = card["classes"]
    header = struct.pack("<5I", magic, d, C, n_nodes, best_depth)
    body = bytearray()
    for feat, thresh, left, right, cls in nodes:
        body.append(feat & 0xFF)
        body.append(thresh & 0xFF)
        body.extend(struct.pack("<ii", left, right))
        body.append(cls & 0xFF)
        body.extend(b'\x00\x00\x00')  # padding to 12 bytes per node
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x44545231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], n_nodes = hdr[3], max_depth = hdr[4];
    if (d != 64 || C != 10 || n_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20 + (long)n_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 20);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int idx = 0;
        while (1) {
            Node nd = nodes[idx];
            if (nd.feat == 255) { put_rec(stdout, &nd.cls, 1); break; }
            if (xi[nd.feat] <= nd.thresh) idx = nd.left;
            else idx = nd.right;
        }
    }
    return 0;
}
```