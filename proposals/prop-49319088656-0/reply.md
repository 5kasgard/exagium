```hypothesis
Family: label-tree (single CART decision tree). The 8x8 optdigits pixels have strong local interactions (strokes, loops) that a linear model misses. A shallow tree captures these with axis-aligned splits on raw pixel counts (0–16), requires no feature scaling, and yields very fast inference (a few integer comparisons per sample). We tune max_depth, min_samples_split, min_samples_leaf on the last 20% of train.in, then refit on all data. If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear, the approach fails.
```

```python
"""label-tree: CART decision tree for fixed-size byte items (ordinal features).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, struct, sys
import numpy as np

SEED = 1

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

def best_split(X, y, min_leaf):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thr = -1
    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1:
            continue
        # thresholds are midpoints between consecutive integer values
        for thr in vals[:-1]:
            left = X[:, feat] <= thr
            right = ~left
            if left.sum() < min_leaf or right.sum() < min_leaf:
                continue
            g = (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thr = thr
    return best_feat, best_thr, best_gini

def build_tree(X, y, depth, max_depth, min_split, min_leaf):
    if depth >= max_depth or len(y) < min_split or gini(y) == 0.0:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}
    feat, thr, _ = best_split(X, y, min_leaf)
    if feat == -1:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}
    left_mask = X[:, feat] <= thr
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_split, min_leaf)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_split, min_leaf)
    return {'leaf': False, 'feat': feat, 'thr': thr, 'left': left, 'right': right}

def count_nodes(node):
    if node['leaf']:
        return 1
    return 1 + count_nodes(node['left']) + count_nodes(node['right'])

def serialize(node, nodes, idx):
    """Pre-order fill nodes list; returns next free index."""
    if node['leaf']:
        nodes.append((1, 0, 0, node['class'], 0, 0))
        return idx + 1
    left_idx = idx + 1
    right_idx = serialize(node['left'], nodes, left_idx)
    right_idx = serialize(node['right'], nodes, right_idx)
    # go back and fill current node with correct child indices
    nodes[idx] = (0, node['feat'], node['thr'], 0, left_idx, right_idx)
    return right_idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = None
    best_tree = None
    for max_depth in [5, 6, 7, 8, 9, 10, 12, 15]:
        for min_split in [2, 5, 10, 20]:
            for min_leaf in [1, 2, 5, 10]:
                tree = build_tree(X_train, y_train, 0, max_depth, min_split, min_leaf)
                # predict on validation
                def predict_one(x, node):
                    while not node['leaf']:
                        if x[node['feat']] <= node['thr']:
                            node = node['left']
                        else:
                            node = node['right']
                    return node['class']
                preds = np.array([predict_one(x, tree) for x in X_val])
                acc = (preds == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (max_depth, min_split, min_leaf)
                    best_tree = tree

    # retrain on all data with best params
    max_depth, min_split, min_leaf = best_params
    final_tree = build_tree(X, y, 0, max_depth, min_split, min_leaf)

    # serialize
    N = count_nodes(final_tree)
    nodes = [None] * N
    serialize(final_tree, nodes, 0)

    # write weights.bin
    # magic 0x54524545 ("TREE"), d=64, N nodes, each node 12 bytes
    magic = 0x54524545
    d = X.shape[1]
    out = struct.pack("<3I", magic, d, N)
    for node in nodes:
        # type (uint8), feat (uint8), thr (uint8), class (uint8), left (uint32), right (uint32)
        out += struct.pack("<4B2I", *node)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output: one byte class 0..9. */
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
    uint8_t type;      // 0 internal, 1 leaf
    uint8_t feat;
    uint8_t thr;
    uint8_t cls;       // valid if leaf
    uint32_t left;
    uint32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1];
    uint32_t Nnodes = hdr[2];
    if (d != 64) { fprintf(stderr, "bad dimension %d\n", d); return 3; }
    if (nw != 12 + (long)Nnodes * 12) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        uint32_t idx = 0;
        while (1) {
            Node *nd = &nodes[idx];
            if (nd->type) { put_rec(stdout, &nd->cls, 1); break; }
            if (xi[nd->feat] <= nd->thr) idx = nd->left;
            else idx = nd->right;
        }
    }
    return 0;
}
```