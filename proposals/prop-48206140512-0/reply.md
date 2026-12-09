```hypothesis
Family: label-rf (random forest). Random forests capture non-linear feature interactions in the 8x8 digit images, improving over linear models. With 20 trees of depth 12, we expect >0.97 dev accuracy at similar inference cost to label-linear (~5000 Ir/item). Failure would be dev accuracy ≤0.9613 (not beating label-linear) or inference cost >2x label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning on the last 20% of train.in
N_TREES_LIST = [10, 20, 30]
MAX_DEPTH_LIST = [10, 12, 15]
MIN_SAMPLES_LEAF_LIST = [5, 10]
MAX_FEATURES = 8  # sqrt(64)
SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini_impurity(y, n_classes=10):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)

def best_split(X, y, feat_idx, n_classes=10):
    n_samples = X.shape[0]
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for f in feat_idx:
        # values are 0..16, thresholds 0..15
        for t in range(16):
            left_mask = X[:, f] <= t
            n_left = left_mask.sum()
            n_right = n_samples - n_left
            if n_left == 0 or n_right == 0:
                continue
            left_gini = gini_impurity(y[left_mask], n_classes)
            right_gini = gini_impurity(y[~left_mask], n_classes)
            gini = (n_left * left_gini + n_right * right_gini) / n_samples
            if gini < best_gini:
                best_gini = gini
                best_feat = f
                best_thresh = t
    return best_feat, best_thresh, best_gini

def build_tree(X, y, depth, rng, max_depth, min_samples_leaf, max_features, n_classes=10):
    n_samples = X.shape[0]
    if depth >= max_depth or n_samples <= min_samples_leaf or len(np.unique(y)) == 1:
        leaf_class = int(np.bincount(y, minlength=n_classes).argmax())
        return {'is_leaf': True, 'leaf_class': leaf_class}
    n_features = X.shape[1]
    if max_features < n_features:
        feat_idx = rng.choice(n_features, max_features, replace=False)
    else:
        feat_idx = np.arange(n_features)
    best_feat, best_thresh, _ = best_split(X, y, feat_idx, n_classes)
    if best_feat == -1:
        leaf_class = int(np.bincount(y, minlength=n_classes).argmax())
        return {'is_leaf': True, 'leaf_class': leaf_class}
    left_mask = X[:, best_feat] <= best_thresh
    left_tree = build_tree(X[left_mask], y[left_mask], depth+1, rng, max_depth, min_samples_leaf, max_features, n_classes)
    right_tree = build_tree(X[~left_mask], y[~left_mask], depth+1, rng, max_depth, min_samples_leaf, max_features, n_classes)
    return {'is_leaf': False, 'feature': int(best_feat), 'threshold': int(best_thresh),
            'left': left_tree, 'right': right_tree}

def flatten_tree(tree):
    """BFS flatten: returns list of nodes with fields for writing."""
    nodes = []
    def bfs(node):
        idx = len(nodes)
        if node['is_leaf']:
            nodes.append({'is_leaf': 1, 'leaf_class': node['leaf_class'],
                          'feature': 0, 'threshold': 0, 'left': -1, 'right': -1})
        else:
            nodes.append({'is_leaf': 0, 'feature': node['feature'], 'threshold': node['threshold'],
                          'left': -1, 'right': -1, 'leaf_class': 0})
            left_idx = bfs(node['left'])
            right_idx = bfs(node['right'])
            nodes[idx]['left'] = left_idx
            nodes[idx]['right'] = right_idx
        return idx
    bfs(tree)
    return nodes

def train_forest(X, y, n_trees, max_depth, min_samples_leaf, max_features, rng, n_classes=10):
    n_samples = X.shape[0]
    forest = []
    for _ in range(n_trees):
        # bootstrap sample
        idx = rng.choice(n_samples, n_samples, replace=True)
        X_bs, y_bs = X[idx], y[idx]
        tree = build_tree(X_bs, y_bs, 0, rng, max_depth, min_samples_leaf, max_features, n_classes)
        forest.append(flatten_tree(tree))
    return forest

def eval_forest(forest, X, y, n_classes=10):
    correct = 0
    for i in range(X.shape[0]):
        votes = np.zeros(n_classes, dtype=np.int32)
        for tree in forest:
            node_idx = 0
            while True:
                node = tree[node_idx]
                if node['is_leaf']:
                    votes[node['leaf_class']] += 1
                    break
                feat = node['feature']
                thresh = node['threshold']
                if X[i, feat] <= thresh:
                    node_idx = node['left']
                else:
                    node_idx = node['right']
        pred = int(np.argmax(votes))  # tie broken by smallest class
        if pred == y[i]:
            correct += 1
    return correct / X.shape[0]

def write_forest(forest, n_classes, n_features, path):
    MAGIC = 0x52460001  # 'RF' + version
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', MAGIC))
        f.write(struct.pack('<I', len(forest)))
        f.write(struct.pack('<I', n_classes))
        f.write(struct.pack('<I', n_features))
        for tree in forest:
            f.write(struct.pack('<I', len(tree)))
            for node in tree:
                if node['is_leaf']:
                    f.write(struct.pack('<BB', 1, node['leaf_class']))
                else:
                    f.write(struct.pack('<BBBii', 0, node['feature'], node['threshold'],
                                         node['left'], node['right']))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n_features = card["input"]["bytes"]
    n_samples = X.shape[0]

    # tuning split: last 20%
    n_val = n_samples // 5
    X_train, y_train = X[:-n_val], y[:-n_val]
    X_val, y_val = X[-n_val:], y[-n_val:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_forest = None

    for n_trees in N_TREES_LIST:
        for max_depth in MAX_DEPTH_LIST:
            for min_samples_leaf in MIN_SAMPLES_LEAF_LIST:
                forest = train_forest(X_train, y_train, n_trees, max_depth, min_samples_leaf,
                                      MAX_FEATURES, rng, n_classes)
                acc = eval_forest(forest, X_val, y_val, n_classes)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (n_trees, max_depth, min_samples_leaf)
                    best_forest = forest

    # retrain on full data with best config
    n_trees, max_depth, min_samples_leaf = best_cfg
    rng_full = np.random.default_rng(SEED)  # fresh RNG for full training
    final_forest = train_forest(X, y, n_trees, max_depth, min_samples_leaf,
                                MAX_FEATURES, rng_full, n_classes)

    write_forest(final_forest, n_classes, n_features, sys.argv[4])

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
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t threshold;
    int32_t left;
    int32_t right;
    uint8_t leaf_class;
} Node;

typedef struct {
    int n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *p = wb;
    const unsigned char *end = wb + nw;

    #define READ_U32(dst) do { if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; } \
        dst = p[0] | p[1]<<8 | p[2]<<16 | (uint32_t)p[3]<<24; p += 4; } while(0)
    #define READ_U8(dst) do { if (p >= end) { fprintf(stderr, "truncated weights\n"); return 3; } \
        dst = *p++; } while(0)
    #define READ_I32(dst) do { if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; } \
        dst = (int32_t)(p[0] | p[1]<<8 | p[2]<<16 | (uint32_t)p[3]<<24); p += 4; } while(0)

    uint32_t magic, n_trees, n_classes, n_features;
    READ_U32(magic);
    if (magic != 0x52460001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    READ_U32(n_trees);
    READ_U32(n_classes);
    READ_U32(n_features);
    if (n_classes < 1 || n_classes > 256 || n_features != 64) { fprintf(stderr, "bad weights header\n"); return 3; }

    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        uint32_t n_nodes;
        READ_U32(n_nodes);
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = malloc(n_nodes * sizeof(Node));
        for (uint32_t i = 0; i < n_nodes; i++) {
            Node *node = &trees[t].nodes[i];
            READ_U8(node->is_leaf);
            if (node->is_leaf) {
                READ_U8(node->leaf_class);
                node->feature = node->threshold = 0;
                node->left = node->right = -1;
            } else {
                READ_U8(node->feature);
                READ_U8(node->threshold);
                READ_I32(node->left);
                READ_I32(node->right);
                node->leaf_class = 0;
            }
        }
    }
    if (p != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    int *votes = malloc(n_classes * sizeof(int));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(int));
        for (uint32_t t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *node = &trees[t].nodes[node_idx];
                if (node->is_leaf) {
                    votes[node->leaf_class]++;
                    break;
                }
                uint8_t val = xi[node->feature];
                if (val <= node->threshold) node_idx = node->left;
                else node_idx = node->right;
            }
        }
        int best = 0;
        for (int c = 1; c < (int)n_classes; c++)
            if (votes[c] > votes[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```