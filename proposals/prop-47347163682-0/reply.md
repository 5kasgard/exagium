```hypothesis
label-rf: Random Forest with 15 trees, max depth 10, sqrt(64)=8 features per split.
Captures non-linear pixel interactions (strokes, loops) that linear models miss.
Fast inference: ~150 node visits/item (branchy but no memory lookups).
Fails if dev accuracy < 0.965 or Ir/item > 6000.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
N_TREES_OPTIONS = [10, 15, 20]
MAX_DEPTH_OPTIONS = [8, 10, 12]
MIN_SAMPLES_LEAF = 5
MIN_SAMPLES_SPLIT = 10
N_FEATURES_SUBSET = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_indices, rng):
    best_gain = -1.0
    best_feat = -1
    best_thresh = 0
    parent_gini = gini(y)
    n_samples = len(y)
    for feat in feature_indices:
        values = X[:, feat]
        unique_vals = np.unique(values)
        for thresh in unique_vals[:-1]:
            left_mask = values <= thresh
            right_mask = ~left_mask
            n_left, n_right = left_mask.sum(), right_mask.sum()
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            gain = parent_gini - (n_left/n_samples)*gini(y[left_mask]) - (n_right/n_samples)*gini(y[right_mask])
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gain

def build_tree(X, y, depth, max_depth, rng):
    n_samples = len(y)
    if depth >= max_depth or n_samples < MIN_SAMPLES_SPLIT or len(np.unique(y)) == 1:
        leaf_class = int(np.bincount(y).argmax())
        return {'leaf': True, 'class': leaf_class}
    n_features = X.shape[1]
    feat_indices = rng.choice(n_features, N_FEATURES_SUBSET, replace=False)
    feat_indices.sort()
    best_feat, best_thresh, best_gain = best_split(X, y, feat_indices, rng)
    if best_gain <= 1e-12 or best_feat == -1:
        leaf_class = int(np.bincount(y).argmax())
        return {'leaf': True, 'class': leaf_class}
    left_mask = X[:, best_feat] <= best_thresh
    right_mask = ~left_mask
    left_tree = build_tree(X[left_mask], y[left_mask], depth+1, max_depth, rng)
    right_tree = build_tree(X[right_mask], y[right_mask], depth+1, max_depth, rng)
    return {'leaf': False, 'feature': int(best_feat), 'threshold': int(best_thresh),
            'left': left_tree, 'right': right_tree}

def tree_to_array(tree, max_nodes):
    nodes = np.zeros(max_nodes, dtype=[('feature', 'u1'), ('threshold', 'u1'), ('leaf_class', 'i1'), ('pad', 'u1')])
    def fill(node_dict, idx):
        if idx >= max_nodes: return
        if node_dict['leaf']:
            nodes[idx] = (255, 0, node_dict['class'], 0)
        else:
            nodes[idx] = (node_dict['feature'], node_dict['threshold'], -1, 0)
            fill(node_dict['left'], 2*idx+1)
            fill(node_dict['right'], 2*idx+2)
    fill(tree, 0)
    return nodes

def predict_tree(nodes, x, max_nodes):
    idx = 0
    while idx < max_nodes:
        node = nodes[idx]
        if node['leaf_class'] >= 0:
            return node['leaf_class']
        if x[node['feature']] <= node['threshold']:
            idx = 2*idx + 1
        else:
            idx = 2*idx + 2
    return 0

def evaluate(X, y, trees, max_nodes):
    correct = 0
    for i in range(len(X)):
        votes = np.zeros(10, dtype=int)
        for tree_nodes in trees:
            c = predict_tree(tree_nodes, X[i], max_nodes)
            votes[c] += 1
        if votes.argmax() == y[i]:
            correct += 1
    return correct / len(X)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = len(X_all)
    n_tune = n_total // 5
    n_train = n_total - n_tune
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_tune, y_tune = X_all[n_train:], y_all[n_train:]
    best_acc = -1.0
    best_params = None
    for n_trees in N_TREES_OPTIONS:
        for max_depth in MAX_DEPTH_OPTIONS:
            max_nodes = (1 << max_depth) - 1
            rng = np.random.default_rng(SEED)
            trees = []
            for t in range(n_trees):
                idx = rng.choice(n_train, n_train, replace=True)
                tree = build_tree(X_train[idx], y_train[idx], 0, max_depth, rng)
                trees.append(tree_to_array(tree, max_nodes))
            acc = evaluate(X_tune, y_tune, trees, max_nodes)
            if acc > best_acc:
                best_acc = acc
                best_params = (n_trees, max_depth, max_nodes)
    n_trees, max_depth, max_nodes = best_params
    rng = np.random.default_rng(SEED)
    trees = []
    for t in range(n_trees):
        idx = rng.choice(n_total, n_total, replace=True)
        tree = build_tree(X_all[idx], y_all[idx], 0, max_depth, rng)
        trees.append(tree_to_array(tree, max_nodes))
    header = struct.pack("<6I", 0x52465354, n_trees, max_depth, 10, 64, max_nodes)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        for tree_nodes in trees:
            f.write(tree_nodes.tobytes())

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

typedef struct { uint8_t feature; uint8_t threshold; int8_t leaf_class; uint8_t pad; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x52465354) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    uint32_t n_trees = hd[1], max_depth = hd[2], n_classes = hd[3], n_features = hd[4], max_nodes = hd[5];
    if (n_classes != 10 || n_features != 64 || n_trees == 0 || max_nodes == 0) {
        fprintf(stderr, "bad weights: params\n"); return 3;
    }
    uint32_t expected = 24 + n_trees * max_nodes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights: size %ld != %u\n", nw, expected); return 3; }
    Node *trees = (Node *)(wb + 24);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        int votes[10] = {0};
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees + t * max_nodes;
            uint32_t idx = 0;
            while (idx < max_nodes) {
                Node node = nodes[idx];
                if (node.leaf_class >= 0) { votes[node.leaf_class]++; break; }
                if (xi[node.feature] <= node.threshold) idx = 2*idx + 1;
                else idx = 2*idx + 2;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```