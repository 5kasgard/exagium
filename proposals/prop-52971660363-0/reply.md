```hypothesis
Random Forest (bagged decision trees) on raw pixels: 100 trees, max depth 12, sqrt(64)=8 features per split, bootstrap sampling. Exploits local pixel interactions better than linear models, more robust than single trees, and faster than GBDT/k-NN at inference with shallow trees. Target: >0.980 accuracy at <20k Ir/item. Fails if accuracy <0.975 or inference >25k Ir/item.
```
```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic 0x52465354, d, n_trees, n_classes; then per tree: n_nodes, and for each node:
  int32 feature (0..d-1 for split, -1 for leaf), int32 threshold (0..255), int32 left, int32 right, float32 class_counts[C] (leaf only)."""
import json, struct, sys

import numpy as np

N_TREES = 100
MAX_DEPTH = 12
MIN_SAMPLES_SPLIT = 5
MIN_SAMPLES_LEAF = 2
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini_impurity(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, n_classes, feature_indices, rng):
    n_samples, n_features = X.shape
    if n_samples < MIN_SAMPLES_SPLIT:
        return None, None, None
    parent_gini = gini_impurity(y, n_classes)
    best_gain, best_feat, best_thresh = 0.0, -1, -1
    for feat in feature_indices:
        vals = X[:, feat]
        unique_vals = np.unique(vals)
        if len(unique_vals) <= 1:
            continue
        thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
        for thresh in thresholds:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if left_mask.sum() < MIN_SAMPLES_LEAF or right_mask.sum() < MIN_SAMPLES_LEAF:
                continue
            n_left, n_right = left_mask.sum(), right_mask.sum()
            gain = parent_gini - (n_left / n_samples) * gini_impurity(y[left_mask], n_classes) \
                                 - (n_right / n_samples) * gini_impurity(y[right_mask], n_classes)
            if gain > best_gain:
                best_gain, best_feat, best_thresh = gain, feat, thresh
    return best_feat, best_thresh, best_gain

def build_tree(X, y, n_classes, n_features, depth, rng):
    n_samples = len(y)
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    if depth >= MAX_DEPTH or n_samples < MIN_SAMPLES_SPLIT or len(np.unique(y)) == 1:
        return {"leaf": True, "counts": counts}
    feature_indices = rng.choice(n_features, size=min(int(np.sqrt(n_features)), n_features), replace=False)
    feat, thresh, gain = best_split(X, y, n_classes, feature_indices, rng)
    if feat is None or gain <= 1e-8:
        return {"leaf": True, "counts": counts}
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], n_classes, n_features, depth + 1, rng)
    right = build_tree(X[right_mask], y[right_mask], n_classes, n_features, depth + 1, rng)
    return {"leaf": False, "feat": feat, "thresh": thresh, "left": left, "right": right}

def tree_to_arrays(tree, nodes_list):
    idx = len(nodes_list)
    if tree["leaf"]:
        counts = tree["counts"]
        nodes_list.append((-1, 0, -1, -1, counts))
    else:
        nodes_list.append((tree["feat"], int(tree["thresh"]), -1, -1, None))
        left_idx = tree_to_arrays(tree["left"], nodes_list)
        right_idx = tree_to_arrays(tree["right"], nodes_list)
        nodes_list[idx] = (tree["feat"], int(tree["thresh"]), left_idx, right_idx, None)
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_samples, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    trees_nodes = []
    for t in range(N_TREES):
        idx = rng.choice(n_samples, n_samples, replace=True)
        X_boot, y_boot = X[idx], y[idx]
        tree = build_tree(X_boot, y_boot, C, d, 0, rng)
        nodes = []
        tree_to_arrays(tree, nodes)
        trees_nodes.append(nodes)
    out = bytearray()
    out += struct.pack("<4i", 0x52465354, d, N_TREES, C)
    for nodes in trees_nodes:
        out += struct.pack("<i", len(nodes))
        for feat, thresh, left, right, counts in nodes:
            out += struct.pack("<4i", feat, thresh, left, right)
            if feat == -1:
                out += np.array(counts, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority vote class.
 * Weights format: magic 0x52465354, d, n_trees, C; per tree: n_nodes, then per node:
 *   int32 feat, thresh, left, right; if feat==-1: float32 counts[C]. */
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

typedef struct { int32_t feat, thresh, left, right; float *counts; } Node;
typedef struct { int n_nodes; Node *nodes; } Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], n_trees = hdr[2], C = hdr[3];
    if (d <= 0 || C <= 0 || C > 256 || n_trees <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    uint8_t *ptr = wb + 16;
    Tree *trees = calloc(n_trees, sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        if (ptr + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int n_nodes = *(int32_t *)ptr; ptr += 4;
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = calloc(n_nodes, sizeof(Node));
        for (int i = 0; i < n_nodes; i++) {
            if (ptr + 16 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            int32_t *nd = (int32_t *)ptr;
            trees[t].nodes[i].feat = nd[0];
            trees[t].nodes[i].thresh = nd[1];
            trees[t].nodes[i].left = nd[2];
            trees[t].nodes[i].right = nd[3];
            ptr += 16;
            if (nd[0] == -1) {
                if (ptr + 4 * C > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
                trees[t].nodes[i].counts = (float *)ptr;
                ptr += 4 * C;
            } else {
                trees[t].nodes[i].counts = NULL;
            }
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *votes = calloc(C, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, C * sizeof(float));
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *nd = &trees[t].nodes[node_idx];
                if (nd->feat == -1) {
                    for (int c = 0; c < C; c++) votes[c] += nd->counts[c];
                    break;
                }
                uint8_t val = xi[nd->feat];
                node_idx = (val <= nd->thresh) ? nd->left : nd->right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```