```hypothesis
Family: label-tree (single deterministic CART decision tree). The Adult features are already quantized to 256 bins, making histogram-based splits extremely fast. A depth-limited tree (max_depth=6, min_leaf=20) captures non-linear interactions that linear models miss, while inference is just a few branch predictions per item. If dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 2000, the model does not justify its complexity.
```
```python
"""label-tree: single deterministic CART decision tree for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed, no randomness), single thread, stdlib + numpy.
Exports a flat pre-order node array: magic 0x54524545, d, C, n_nodes;
each node: uint8 is_leaf, uint8 feature, uint8 threshold, uint8 pad, int32 left, int32 right.
Leaf: left = class (0/1), right = 0. Split: left/right = child indices."""
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 6
MIN_LEAF = 20
TUNE_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)


def best_split(X, y, n_classes, feature_idx, depth):
    """Return (feature, threshold, gain, left_mask) or None if no split."""
    n = X.shape[0]
    if n < 2 * MIN_LEAF or depth >= MAX_DEPTH:
        return None
    parent_gini = gini_impurity(np.bincount(y, minlength=n_classes))
    best_gain = -1.0
    best_thr = None
    best_left = None
    for f in feature_idx:
        vals = X[:, f]
        # histogram of class counts per value (0..255)
        hist = np.zeros((256, n_classes), dtype=np.int32)
        np.add.at(hist, (vals, y), 1)
        left_counts = np.zeros(n_classes, dtype=np.int32)
        right_counts = hist.sum(axis=0)
        for thr in range(255):  # split: <= thr vs > thr
            left_counts += hist[thr]
            right_counts -= hist[thr]
            nl = left_counts.sum()
            nr = right_counts.sum()
            if nl < MIN_LEAF or nr < MIN_LEAF:
                continue
            gain = parent_gini - (nl / n) * gini_impurity(left_counts) - (nr / n) * gini_impurity(right_counts)
            if gain > best_gain:
                best_gain = gain
                best_thr = thr
                best_left = (vals <= thr)
    if best_gain <= 1e-12:
        return None
    return feature_idx[0], best_thr, best_gain, best_left  # feature_idx[0] is the winning feature


def build_tree(X, y, n_classes, feature_idx, depth=0):
    """Recursively build tree, return (nodes_list, root_index). Nodes are dicts."""
    node = {}
    counts = np.bincount(y, minlength=n_classes)
    node['class'] = int(np.argmax(counts))
    if depth >= MAX_DEPTH or len(y) < 2 * MIN_LEAF or np.all(y == y[0]):
        node['is_leaf'] = True
        return [node], 0
    split = best_split(X, y, n_classes, feature_idx, depth)
    if split is None:
        node['is_leaf'] = True
        return [node], 0
    f, thr, _, left_mask = split
    node['is_leaf'] = False
    node['feature'] = int(f)
    node['threshold'] = int(thr)
    left_nodes, left_root = build_tree(X[left_mask], y[left_mask], n_classes, feature_idx, depth + 1)
    right_nodes, right_root = build_tree(X[~left_mask], y[~left_mask], n_classes, feature_idx, depth + 1)
    # pre-order: current, left subtree, right subtree
    nodes = [node] + left_nodes + right_nodes
    node['left'] = 1
    node['right'] = 1 + len(left_nodes)
    return nodes, 0


def tune_hyperparams(X, y, n_classes, feature_idx, tune_idx):
    """Grid search over (MAX_DEPTH, MIN_LEAF) on tuning split."""
    best_acc = -1.0
    best_params = (MAX_DEPTH, MIN_LEAF)
    for md in [4, 5, 6, 7]:
        for ml in [5, 10, 20, 50]:
            global MAX_DEPTH, MIN_LEAF
            MAX_DEPTH, MIN_LEAF = md, ml
            nodes, _ = build_tree(X[:tune_idx], y[:tune_idx], n_classes, feature_idx)
            # evaluate on tune set
            correct = 0
            for i in range(tune_idx, len(y)):
                node_idx = 0
                while not nodes[node_idx]['is_leaf']:
                    f = nodes[node_idx]['feature']
                    thr = nodes[node_idx]['threshold']
                    if X[i, f] <= thr:
                        node_idx = nodes[node_idx]['left']
                    else:
                        node_idx = nodes[node_idx]['right']
                if nodes[node_idx]['class'] == y[i]:
                    correct += 1
            acc = correct / (len(y) - tune_idx)
            if acc > best_acc:
                best_acc = acc
                best_params = (md, ml)
    return best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    feature_idx = list(range(d))

    n = len(y)
    tune_idx = int(n * (1 - TUNE_FRAC))  # first 80% train, last 20% tune

    # choose hyperparameters on tuning split
    global MAX_DEPTH, MIN_LEAF
    MAX_DEPTH, MIN_LEAF = tune_hyperparams(X, y, C, feature_idx, tune_idx)

    # train on all data with chosen hyperparameters
    nodes, _ = build_tree(X, y, C, feature_idx)

    # flatten nodes to pre-order array (already in pre-order from build_tree)
    n_nodes = len(nodes)
    out = struct.pack("<4I", 0x54524545, d, C, n_nodes)
    for nd in nodes:
        if nd['is_leaf']:
            out += struct.pack("<BBBBii", 1, 0, 0, 0, nd['class'], 0)
        else:
            out += struct.pack("<BBBBii", 0, nd['feature'], nd['threshold'], 0, nd['left'], nd['right'])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index. */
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
    uint8_t pad;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_nodes = hd[3];
    if (d != 14 || C != 2 || nw != 16 + (long)n_nodes * 12) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (!nodes[node_idx].is_leaf) {
            int f = nodes[node_idx].feature;
            int thr = nodes[node_idx].threshold;
            if (xi[f] <= thr) node_idx = nodes[node_idx].left;
            else node_idx = nodes[node_idx].right;
        }
        unsigned char cls = (unsigned char)nodes[node_idx].left;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```