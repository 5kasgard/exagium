```hypothesis
Family: label-rf (Random Forest with bootstrap sampling and random feature subsets).
Why: Optdigits has 64 ordinal pixel features with spatial structure; trees capture non-linear interactions and are robust to feature scaling. RF typically outperforms linear models on tabular/image data and complements GBT/MLP errors (dev oracle 0.9927 vs best 0.9864). Inference is fast: ~50 trees * depth 7 = 350 node visits/item, well under label-linear's 5058 Ir/item.
Failure: If dev accuracy <= 0.9613 (label-linear) or Ir/item >= 5000, the model does not meet the goal.
```
```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Trains an ensemble of decision trees with bootstrap sampling and random feature subsets.
Hyperparameters chosen on last 20% of training data (tuning split), then retrained on all data.
Exported as flat arrays of nodes per tree: uint32 magic 0x52463100, n_trees, d, C, max_depth;
per tree: uint32 n_nodes, then n_nodes x Node{uint8 feat, uint8 thresh, int16 left, int16 right, int8 cls, uint8 pad}."""
import json, math, struct, sys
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

def build_tree(X, y, rng, max_depth, min_samples_leaf, n_features):
    """Build a single decision tree, return list of nodes."""
    nodes = []
    def build_rec(X_sub, y_sub, depth):
        node_idx = len(nodes)
        n_sub = len(y_sub)
        unique_classes, counts = np.unique(y_sub, return_counts=True)
        if len(unique_classes) == 1 or depth >= max_depth or n_sub < 2 * min_samples_leaf:
            cls = unique_classes[np.argmax(counts)]
            nodes.append((255, 0, -1, -1, int(cls)))
            return node_idx
        n_feat_subset = max(1, int(math.sqrt(n_features)))
        feat_indices = rng.choice(n_features, n_feat_subset, replace=False)
        best_gain = -1.0
        best_feat = -1
        best_thresh = -1
        parent_gini = gini(y_sub)
        for feat in feat_indices:
            vals = X_sub[:, feat]
            unique_vals = np.unique(vals)
            if len(unique_vals) <= 1:
                continue
            for thresh in unique_vals[:-1]:
                left_mask = vals <= thresh
                right_mask = ~left_mask
                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)
                if n_left < min_samples_leaf or n_right < min_samples_leaf:
                    continue
                gain = parent_gini - (n_left/n_sub)*gini(y_sub[left_mask]) - (n_right/n_sub)*gini(y_sub[right_mask])
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
        if best_feat == -1 or best_gain <= 1e-7:
            cls = unique_classes[np.argmax(counts)]
            nodes.append((255, 0, -1, -1, int(cls)))
            return node_idx
        left_mask = X_sub[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        nodes.append((best_feat, int(best_thresh), -1, -1, -1))
        left_idx = build_rec(X_sub[left_mask], y_sub[left_mask], depth + 1)
        right_idx = build_rec(X_sub[right_mask], y_sub[right_mask], depth + 1)
        feat, thresh, _, _, _ = nodes[node_idx]
        nodes[node_idx] = (feat, thresh, left_idx, right_idx, -1)
        return node_idx
    build_rec(X, y, 0)
    return nodes

def build_forest(X, y, n_trees, max_depth, min_samples_leaf, rng):
    n_samples, n_features = X.shape
    forest = []
    for _ in range(n_trees):
        indices = rng.choice(n_samples, n_samples, replace=True)
        X_boot = X[indices]
        y_boot = y[indices]
        forest.append(build_tree(X_boot, y_boot, rng, max_depth, min_samples_leaf, n_features))
    return forest

def evaluate_forest(forest, X, y):
    n_samples = X.shape[0]
    votes = np.zeros((n_samples, 10), dtype=np.int32)
    for tree in forest:
        for i in range(n_samples):
            node_idx = 0
            while True:
                feat, thresh, left, right, cls = tree[node_idx]
                if feat == 255:
                    votes[i, cls] += 1
                    break
                if X[i, feat] <= thresh:
                    node_idx = left
                else:
                    node_idx = right
    preds = np.argmax(votes, axis=1)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X.shape[0]
    n_tune = n_total // 5
    X_train, X_tune = X[:-n_tune], X[-n_tune:]
    y_train, y_tune = y[:-n_tune], y[-n_tune:]
    param_grid = {'n_trees': [30, 50], 'max_depth': [6, 7, 8], 'min_samples_leaf': [2, 5]}
    best_score = -1.0
    best_params = None
    rng = np.random.default_rng(SEED)
    for n_trees in param_grid['n_trees']:
        for max_depth in param_grid['max_depth']:
            for min_samples_leaf in param_grid['min_samples_leaf']:
                forest = build_forest(X_train, y_train, n_trees, max_depth, min_samples_leaf, rng)
                score = evaluate_forest(forest, X_tune, y_tune)
                if score > best_score:
                    best_score = score
                    best_params = (n_trees, max_depth, min_samples_leaf)
    n_trees, max_depth, min_samples_leaf = best_params
    rng = np.random.default_rng(SEED)
    forest = build_forest(X, y, n_trees, max_depth, min_samples_leaf, rng)
    out = struct.pack("<5i", 0x52463100, n_trees, X.shape[1], card["classes"], max_depth)
    for tree in forest:
        out += struct.pack("<i", len(tree))
        for node in tree:
            feat, thresh, left, right, cls = node
            out += struct.pack("<BBhhbB", feat, thresh, left, right, cls, 0)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random Forest for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority-vote class across trees.
 * Weights format: see train.py. */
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
    int16_t left;
    int16_t right;
    int8_t cls;
    uint8_t pad;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x52463100) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int n_trees = hd[1];
    int d = hd[2];
    int C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights: dims\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *tree_ptr = wb + 20;
    long remaining = nw - 20;
    Node **trees = malloc(n_trees * sizeof(Node *));
    int *tree_nnodes = malloc(n_trees * sizeof(int));
    for (int t = 0; t < n_trees; t++) {
        if (remaining < 4) { fprintf(stderr, "bad weights: truncated tree header\n"); return 3; }
        int nnodes = *(int32_t *)tree_ptr;
        tree_ptr += 4;
        remaining -= 4;
        long tree_size = (long)nnodes * 8;
        if (remaining < tree_size) { fprintf(stderr, "bad weights: truncated tree nodes\n"); return 3; }
        trees[t] = (Node *)tree_ptr;
        tree_nnodes[t] = nnodes;
        tree_ptr += tree_size;
        remaining -= tree_size;
    }
    int *votes = calloc(C, sizeof(int));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, C * sizeof(int));
        for (int t = 0; t < n_trees; t++) {
            Node *nodes = trees[t];
            int node_idx = 0;
            while (1) {
                Node n = nodes[node_idx];
                if (n.feat == 255) {
                    votes[n.cls]++;
                    break;
                }
                if (xi[n.feat] <= n.thresh) node_idx = n.left;
                else node_idx = n.right;
            }
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, (unsigned char *)&best, 1);
    }
    return 0;
}
```