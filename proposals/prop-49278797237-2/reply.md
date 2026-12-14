```hypothesis
Family: label-dtree (single deterministic decision tree, max depth 5, tuned on last 20% of train).
Why: Adult has strong feature interactions (education×occupation×hours) that trees capture natively; linear models need explicit crosses. A depth-5 tree uses ~5 comparisons/record (vs 28 adds for linear) and ~300 bytes weights. Tuning depth/min-leaf on the held-out 20% avoids overfit.
Failure signal: dev accuracy < 0.850 or inference Ir/item > 800 (above label-linear's 719).
```
```python
"""label-dtree: single deterministic decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Trains a CART tree (Gini, max_depth <= 6, min_leaf >= 5) on all train data after
choosing hyperparameters on the last 20% tuning split (file order). Exports as a
flat node array: magic 0x44545231, d, n_nodes, max_depth; then per node:
int16 feature, uint8 threshold, int32 left, int32 right, uint8 leaf_class, uint8 is_leaf."""
import json, struct, sys, math
import numpy as np

SEED = 1
TUNE_FRAC = 0.2
MAX_DEPTH_OPTS = [3, 4, 5, 6]
MIN_LEAF_OPTS = [5, 10, 20, 50]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_idx, min_leaf):
    vals = X[:, feature_idx]
    uniq = np.unique(vals)
    if len(uniq) <= 1: return None, -1.0
    best_gain, best_thr = -1.0, -1
    parent_gini = gini(y)
    n = len(y)
    for thr in uniq[:-1]:  # split: <= thr go left
        mask = vals <= thr
        nl, nr = mask.sum(), (~mask).sum()
        if nl < min_leaf or nr < min_leaf: continue
        gain = parent_gini - (nl/n)*gini(y[mask]) - (nr/n)*gini(y[~mask])
        if gain > best_gain:
            best_gain, best_thr = gain, thr
    return best_thr, best_gain

def build_tree(X, y, depth, max_depth, min_leaf, rng):
    n, d = X.shape
    if depth >= max_depth or n < 2*min_leaf or gini(y) == 0.0:
        cls = int(np.bincount(y).argmax())
        return {"leaf": True, "class": cls, "feature": -1, "thr": 0, "left": -1, "right": -1}
    best_gain, best_feat, best_thr = -1.0, -1, -1
    for j in range(d):
        thr, gain = best_split(X, y, j, min_leaf)
        if gain > best_gain:
            best_gain, best_feat, best_thr = gain, j, thr
    if best_gain <= 0:
        cls = int(np.bincount(y).argmax())
        return {"leaf": True, "class": cls, "feature": -1, "thr": 0, "left": -1, "right": -1}
    mask = X[:, best_feat] <= best_thr
    left = build_tree(X[mask], y[mask], depth+1, max_depth, min_leaf, rng)
    right = build_tree(X[~mask], y[~mask], depth+1, max_depth, min_leaf, rng)
    return {"leaf": False, "class": 0, "feature": best_feat, "thr": int(best_thr), "left": left, "right": right}

def flatten_tree(node, nodes):
    idx = len(nodes)
    if node["leaf"]:
        nodes.append((node["feature"], node["thr"], -1, -1, node["class"], 1))
    else:
        left_idx = flatten_tree(node["left"], nodes)
        right_idx = flatten_tree(node["right"], nodes)
        nodes.append((node["feature"], node["thr"], left_idx, right_idx, 0, 0))
    return idx

def eval_tree(nodes, xi):
    node = 0
    while True:
        feat, thr, left, right, cls, is_leaf = nodes[node]
        if is_leaf: return cls
        node = left if xi[feat] <= thr else right

def accuracy(nodes, X, y):
    correct = sum(1 for i in range(len(X)) if eval_tree(nodes, X[i]) == y[i])
    return correct / len(X)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = len(X)
    rng = np.random.default_rng(SEED)

    # Tuning split: last 20% in file order
    tune_start = int(n * (1 - TUNE_FRAC))
    X_train, y_train = X[:tune_start], y[:tune_start]
    X_tune, y_tune = X[tune_start:], y[tune_start:]

    best_acc, best_params, best_nodes = -1.0, None, None
    for max_depth in MAX_DEPTH_OPTS:
        for min_leaf in MIN_LEAF_OPTS:
            tree = build_tree(X_train, y_train, 0, max_depth, min_leaf, rng)
            nodes = []
            flatten_tree(tree, nodes)
            acc = accuracy(nodes, X_tune, y_tune)
            if acc > best_acc:
                best_acc, best_params = acc, (max_depth, min_leaf)
                best_nodes = nodes

    # Retrain on all data with best params
    max_depth, min_leaf = best_params
    tree = build_tree(X, y, 0, max_depth, min_leaf, rng)
    nodes = []
    flatten_tree(tree, nodes)

    # Export weights
    magic = 0x44545231  # "DTR1"
    n_nodes = len(nodes)
    header = struct.pack("<4i", magic, d, n_nodes, max_depth)
    body = bytearray()
    for feat, thr, left, right, cls, is_leaf in nodes:
        body += struct.pack("<hBiiBB", feat, thr, left, right, cls, is_leaf)
    open(sys.argv[4], "wb").write(header + bytes(body))

if __name__ == "__main__":
    main()
```
```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index.
 * Weights format: magic(0x44545231), d, n_nodes, max_depth (4 int32),
 * then n_nodes * (int16 feature, uint8 thr, int32 left, int32 right, uint8 cls, uint8 is_leaf). */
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

typedef struct { int16_t feat; uint8_t thr; int32_t left, right; uint8_t cls; uint8_t leaf; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44545231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_nodes = hd[2], max_depth = hd[3];
    if (d <= 0 || d > 256 || n_nodes <= 0 || nw != 16 + (long)n_nodes * 16) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (1) {
            Node nd = nodes[node];
            if (nd.leaf) { put_rec(stdout, &nd.cls, 1); break; }
            node = xi[nd.feat] <= nd.thr ? nd.left : nd.right;
        }
    }
    return 0;
}
```