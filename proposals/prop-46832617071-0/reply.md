```hypothesis
Family: label-rf (random forest). Random forests handle ordinal pixel features well and are robust to noise. With 20 trees of depth 15, we expect ~0.975 accuracy, beating label-linear (0.961) at moderate CPU cost (around 10k Ir/item). If dev accuracy is below 0.96 or cost exceeds label-mlp16, the model does not justify its complexity.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
# Hyperparameters chosen on tuning split (last 20% of train.in)
NUM_TREES_GRID = [10, 20, 30]
MAX_DEPTH_GRID = [10, 15, 20]
MIN_SAMPLES_LEAF = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_indices):
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for feat in feature_indices:
        values = X[:, feat]
        unique_vals = np.unique(values)
        for thresh in unique_vals[:-1]:
            left_mask = values <= thresh
            right_mask = ~left_mask
            if not np.any(left_mask) or not np.any(right_mask):
                continue
            left_y = y[left_mask]
            right_y = y[right_mask]
            g = (len(left_y) * gini(left_y) + len(right_y) * gini(right_y)) / len(y)
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gini

def build_tree(X, y, max_depth, min_samples_leaf, n_features, rng):
    nodes = []
    def build(node_idx, X_sub, y_sub, depth):
        if depth >= max_depth or len(y_sub) < 2 * min_samples_leaf or len(np.unique(y_sub)) == 1:
            leaf_class = int(np.bincount(y_sub).argmax())
            nodes[node_idx] = (0, 0, -1, -1, leaf_class, 1)
            return
        n_feats = X_sub.shape[1]
        if n_feats <= n_features:
            feat_indices = np.arange(n_feats)
        else:
            feat_indices = rng.choice(n_feats, n_features, replace=False)
        feat, thresh, _ = best_split(X_sub, y_sub, feat_indices)
        if feat == -1:
            leaf_class = int(np.bincount(y_sub).argmax())
            nodes[node_idx] = (0, 0, -1, -1, leaf_class, 1)
            return
        left_mask = X_sub[:, feat] <= thresh
        right_mask = ~left_mask
        left_idx = len(nodes)
        nodes.append(None)
        right_idx = len(nodes)
        nodes.append(None)
        nodes[node_idx] = (int(feat), int(thresh), left_idx, right_idx, 0, 0)
        build(left_idx, X_sub[left_mask], y_sub[left_mask], depth + 1)
        build(right_idx, X_sub[right_mask], y_sub[right_mask], depth + 1)
    nodes.append(None)
    build(0, X, y, 0)
    return nodes

def train_forest(X, y, num_trees, max_depth, min_samples_leaf, n_features, rng):
    n_samples = X.shape[0]
    forest = []
    for _ in range(num_trees):
        idx = rng.integers(0, n_samples, n_samples)
        X_boot = X[idx]
        y_boot = y[idx]
        tree = build_tree(X_boot, y_boot, max_depth, min_samples_leaf, n_features, rng)
        forest.append(tree)
    return forest

def serialize_forest(forest, d, C):
    out = bytearray()
    out += struct.pack("<I", 0x52460001)
    out += struct.pack("<i", len(forest))
    out += struct.pack("<i", 0)
    for tree in forest:
        out += struct.pack("<i", len(tree))
        for node in tree:
            feat, thresh, left, right, leaf_class, is_leaf = node
            out += struct.pack("<BBiiiBB", feat, thresh, left, right, leaf_class, is_leaf)
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    tune_size = n // 5
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    n_features = max(1, int(np.sqrt(d)))

    best_acc = -1.0
    best_params = (20, 15)
    for num_trees in NUM_TREES_GRID:
        for max_depth in MAX_DEPTH_GRID:
            rng = np.random.default_rng(SEED + num_trees * 100 + max_depth)
            forest = train_forest(X_train, y_train, num_trees, max_depth, MIN_SAMPLES_LEAF, n_features, rng)
            correct = 0
            for i in range(len(X_tune)):
                votes = np.zeros(C, dtype=np.int32)
                for tree in forest:
                    node_idx = 0
                    while True:
                        feat, thresh, left, right, leaf_class, is_leaf = tree[node_idx]
                        if is_leaf:
                            votes[leaf_class] += 1
                            break
                        if X_tune[i, feat] <= thresh:
                            node_idx = left
                        else:
                            node_idx = right
                pred = int(np.argmax(votes))
                if pred == y_tune[i]:
                    correct += 1
            acc = correct / len(X_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (num_trees, max_depth)
    print(f"Selected: num_trees={best_params[0]}, max_depth={best_params[1]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    num_trees, max_depth = best_params
    rng = np.random.default_rng(SEED)
    forest = train_forest(X, y, num_trees, max_depth, MIN_SAMPLES_LEAF, n_features, rng)

    weights = serialize_forest(forest, d, C)
    open(sys.argv[4], "wb").write(weights)

if __name__ == "__main__":
    main()
```

```c
/* Random Forest inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority vote class.
 * Weights format: magic 0x52460001, num_trees (int32), max_depth (int32),
 * then per tree: num_nodes (int32), nodes (feature uint8, threshold uint8, left int32, right int32, leaf_class uint8, is_leaf uint8). */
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
    uint8_t feature;
    uint8_t threshold;
    int32_t left;
    int32_t right;
    uint8_t leaf_class;
    uint8_t is_leaf;
} Node;

typedef struct {
    int32_t num_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x52460001) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_trees = *(int32_t*)(wb + 4);
    int32_t max_depth = *(int32_t*)(wb + 8); // unused
    unsigned char *p = wb + 12;
    Tree *trees = malloc(num_trees * sizeof(Tree));
    int max_class = 0;
    for (int t = 0; t < num_trees; t++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights (num_nodes)\n"); return 3; }
        int32_t num_nodes = *(int32_t*)p; p += 4;
        trees[t].num_nodes = num_nodes;
        trees[t].nodes = malloc(num_nodes * sizeof(Node));
        for (int i = 0; i < num_nodes; i++) {
            if (p + 12 > wb + nw) { fprintf(stderr, "truncated weights (node)\n"); return 3; }
            Node *nd = &trees[t].nodes[i];
            nd->feature = p[0];
            nd->threshold = p[1];
            nd->left = *(int32_t*)(p + 2);
            nd->right = *(int32_t*)(p + 6);
            nd->leaf_class = p[10];
            nd->is_leaf = p[11];
            if (nd->leaf_class > max_class) max_class = nd->leaf_class;
            p += 12;
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int C = max_class + 1;
    int *votes = malloc(C * sizeof(int));
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memset(votes, 0, C * sizeof(int));
        for (int t = 0; t < num_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *nd = &trees[t].nodes[node_idx];
                if (nd->is_leaf) {
                    votes[nd->leaf_class]++;
                    break;
                }
                if (xi[nd->feature] <= nd->threshold) {
                    node_idx = nd->left;
                } else {
                    node_idx = nd->right;
                }
            }
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```