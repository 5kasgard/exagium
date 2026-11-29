```hypothesis
We propose a "label-tree" family: a single decision tree of limited depth trained with Gini impurity.
Decision trees naturally capture non-linear interactions between pixels, which are important for handwritten
digit recognition, while remaining extremely fast at inference (a few dozen comparisons per sample).
On the tuning split we select max_depth and min_samples_leaf; if the dev accuracy does not exceed
label-linear (0.9613) or the instruction cost exceeds label-mlp16 (8685 Ir/item), the approach fails.
```
```python
"""label-tree: single decision tree for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses max_depth and min_samples_leaf on last 20% of train,
then trains on all train. Exports a flat array of nodes (16 bytes each) with magic 0x54524531."""
import json
import math
import struct
import sys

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

def build_tree(X, y, depth, max_depth, min_samples_leaf):
    n = len(y)
    # stopping criteria
    if depth >= max_depth or n < 2 * min_samples_leaf or gini(y) == 0.0:
        # leaf: majority class (tie -> smallest)
        vals, counts = np.unique(y, return_counts=True)
        cls = vals[np.argmax(counts)]
        return {"leaf": True, "class": int(cls)}
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    best_mask = None
    # try all features and thresholds
    for feat in range(X.shape[1]):
        vals = X[:, feat]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # thresholds are midpoints between sorted unique values
        for t in uniq[:-1]:
            mask = vals <= t
            n_left = np.sum(mask)
            n_right = n - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            g = (n_left * gini(y[mask]) + n_right * gini(y[~mask])) / n
            if g < best_gini or (g == best_gini and (feat < best_feat or (feat == best_feat and t < best_thresh))):
                best_gini = g
                best_feat = feat
                best_thresh = int(t)
                best_mask = mask
    if best_feat == -1:
        vals, counts = np.unique(y, return_counts=True)
        cls = vals[np.argmax(counts)]
        return {"leaf": True, "class": int(cls)}
    left = build_tree(X[best_mask], y[best_mask], depth + 1, max_depth, min_samples_leaf)
    right = build_tree(X[~best_mask], y[~best_mask], depth + 1, max_depth, min_samples_leaf)
    return {"leaf": False, "feat": best_feat, "thresh": best_thresh, "left": left, "right": right}

def flatten_tree(node, nodes):
    """BFS flattening: returns index of this node in nodes list."""
    idx = len(nodes)
    if node["leaf"]:
        nodes.append((1, node["class"], 0, 0, 0, 0))  # is_leaf, class, feat, thresh, left, right
    else:
        # placeholder for children indices
        nodes.append((0, 0, node["feat"], node["thresh"], -1, -1))
        left_idx = flatten_tree(node["left"], nodes)
        right_idx = flatten_tree(node["right"], nodes)
        # update this node's children
        nodes[idx] = (0, 0, node["feat"], node["thresh"], left_idx, right_idx)
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # tuning split: last 20%
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = None
    for max_depth in [5, 6, 7, 8, 9, 10]:
        for min_samples_leaf in [1, 2, 5, 10]:
            tree = build_tree(train_X, train_y, 0, max_depth, min_samples_leaf)
            nodes = []
            flatten_tree(tree, nodes)
            # evaluate on tuning set
            correct = 0
            for xi, yi in zip(tune_X, tune_y):
                idx = 0
                while True:
                    is_leaf, cls, feat, thresh, left, right = nodes[idx]
                    if is_leaf:
                        pred = cls
                        break
                    if xi[feat] <= thresh:
                        idx = left
                    else:
                        idx = right
                if pred == yi:
                    correct += 1
            acc = correct / len(tune_y)
            if acc > best_acc or (acc == best_acc and (max_depth < best_params[0] or (max_depth == best_params[0] and min_samples_leaf < best_params[1]))):
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)

    # final training on all data
    max_depth, min_samples_leaf = best_params
    tree = build_tree(X, y, 0, max_depth, min_samples_leaf)
    nodes = []
    flatten_tree(tree, nodes)

    # serialize
    magic = 0x54524531  # "TRE1"
    num_nodes = len(nodes)
    num_features = card["input"]["bytes"]
    num_classes = card["classes"]
    header = struct.pack("<4I", magic, num_nodes, num_features, num_classes)
    # each node: uint8 is_leaf, uint8 class, uint16 feat, uint16 thresh, uint32 left, uint32 right
    # but we'll pack as 16 bytes for alignment: left, right, feat, thresh, is_leaf, class, pad[2]
    body = bytearray()
    for is_leaf, cls, feat, thresh, left, right in nodes:
        body += struct.pack("<IIHHBBxx", left, right, feat, thresh, is_leaf, cls)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=64); output is one byte class.
 * Weights format: magic(0x54524531), num_nodes, num_features, num_classes (all uint32),
 * then num_nodes * 16 bytes: left, right (uint32), feat, thresh (uint16), is_leaf (uint8), class (uint8), pad[2]. */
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
    uint32_t left, right;
    uint16_t feat, thresh;
    uint8_t is_leaf, cls;
    uint8_t pad[2];
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54524531) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t num_nodes = hd[1], num_features = hd[2], num_classes = hd[3];
    if (num_features != 64 || num_classes != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + (long)num_nodes * 16;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != num_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, num_features); return 3; }
        uint32_t idx = 0;
        while (1) {
            Node n = nodes[idx];
            if (n.is_leaf) {
                put_rec(stdout, &n.cls, 1);
                break;
            }
            if (xi[n.feat] <= n.thresh)
                idx = n.left;
            else
                idx = n.right;
        }
    }
    return 0;
}
```