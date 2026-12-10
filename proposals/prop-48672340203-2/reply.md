```hypothesis
We propose "label-rf": a random forest of 5 shallow decision trees (max depth 10, min leaf 10, sqrt(14)≈4 features per split) trained on bootstrap samples. Tabular data with mixed ordinal/categorical features often benefits from tree ensembles; a small forest should capture non-linear interactions better than logistic regression while keeping inference fast (≈50 node visits/item). If dev accuracy does not exceed label-linear's 0.8524 or if instruction count exceeds ~1500 Ir/item, the model does not meet its goal.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"n_trees": 5, "max_depth": 8, "min_leaf": 10, "feat_sub": 4},
    {"n_trees": 5, "max_depth": 10, "min_leaf": 10, "feat_sub": 4},
    {"n_trees": 5, "max_depth": 12, "min_leaf": 10, "feat_sub": 4},
    {"n_trees": 5, "max_depth": 10, "min_leaf": 5, "feat_sub": 4},
    {"n_trees": 5, "max_depth": 10, "min_leaf": 20, "feat_sub": 4},
    {"n_trees": 5, "max_depth": 10, "min_leaf": 10, "feat_sub": 3},
    {"n_trees": 5, "max_depth": 10, "min_leaf": 10, "feat_sub": 5},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_tree(X, y, indices, rng, max_depth, min_leaf, feat_sub):
    """Returns tree as list of nodes in post-order (children before parent)."""
    nodes = []
    def recurse(idx_arr, depth):
        n = len(idx_arr)
        if depth == max_depth or n < min_leaf or np.all(y[idx_arr] == y[idx_arr[0]]):
            classes, counts = np.unique(y[idx_arr], return_counts=True)
            leaf_class = int(classes[np.argmax(counts)])
            nodes.append((1, leaf_class, 0, 0, 0, 0))  # is_leaf, class, feat, thresh, left, right
            return len(nodes) - 1
        # feature subset
        feats = np.arange(X.shape[1])
        rng.shuffle(feats)
        feats = feats[:feat_sub]
        best_gini = 1.0
        best_feat = best_thresh = None
        for f in feats:
            vals = X[idx_arr, f]
            mask0 = (y[idx_arr] == 0)
            vals0 = vals[mask0]
            vals1 = vals[~mask0]
            hist0 = np.bincount(vals0, minlength=256)
            hist1 = np.bincount(vals1, minlength=256)
            cum0 = np.cumsum(hist0)
            cum1 = np.cumsum(hist1)
            tot0, tot1 = cum0[-1], cum1[-1]
            n_left = cum0 + cum1
            n_right = (tot0 + tot1) - n_left
            valid = (n_left > 0) & (n_right > 0)
            if not np.any(valid):
                continue
            gini_left = 1 - (cum0 / n_left)**2 - (cum1 / n_left)**2
            gini_right = 1 - ((tot0 - cum0) / n_right)**2 - ((tot1 - cum1) / n_right)**2
            gini = (n_left * gini_left + n_right * gini_right) / (n_left + n_right)
            gini[~valid] = 1.0
            idx = np.argmin(gini)
            if gini[idx] < best_gini:
                best_gini, best_feat, best_thresh = gini[idx], f, idx
        if best_feat is None:
            classes, counts = np.unique(y[idx_arr], return_counts=True)
            leaf_class = int(classes[np.argmax(counts)])
            nodes.append((1, leaf_class, 0, 0, 0, 0))
            return len(nodes) - 1
        left_mask = X[idx_arr, best_feat] <= best_thresh
        left_idx = recurse(idx_arr[left_mask], depth + 1)
        right_idx = recurse(idx_arr[~left_mask], depth + 1)
        nodes.append((0, 0, int(best_feat), int(best_thresh), left_idx, right_idx))
        return len(nodes) - 1
    recurse(indices, 0)
    return nodes  # root is last element

def train_forest(X, y, indices, rng, hp):
    forest = []
    n = len(indices)
    for t in range(hp["n_trees"]):
        # bootstrap sample
        boot = rng.integers(0, n, n, dtype=np.int64)
        tree_nodes = build_tree(X, y, boot, rng, hp["max_depth"], hp["min_leaf"], hp["feat_sub"])
        forest.append(tree_nodes)
    return forest

def predict_forest(forest, X, idx_arr):
    n = len(idx_arr)
    votes = np.zeros(n, dtype=np.int64)
    for tree in forest:
        # traverse each sample
        for i, idx in enumerate(idx_arr):
            node_idx = len(tree) - 1  # root
            while True:
                is_leaf, cls, feat, thresh, left, right = tree[node_idx]
                if is_leaf:
                    votes[i] += cls
                    break
                if X[idx, feat] <= thresh:
                    node_idx = left
                else:
                    node_idx = right
    # majority vote (tie -> 0)
    return (votes > len(forest) / 2).astype(np.int64)

def evaluate_forest(forest, X, y, idx_arr):
    preds = predict_forest(forest, X, idx_arr)
    return np.mean(preds == y[idx_arr])

def write_weights(forest, d, C, path):
    MAGIC = 0x464F5246  # "FORF"
    n_trees = len(forest)
    # compute total size
    total_nodes = sum(len(t) for t in forest)
    # header: magic, n_trees, d, C
    header = struct.pack("<4I", MAGIC, n_trees, d, C)
    body = bytearray()
    for tree in forest:
        body += struct.pack("<I", len(tree))
        for node in tree:
            is_leaf, cls, feat, thresh, left, right = node
            if is_leaf:
                body += struct.pack("<BB", 1, cls)
            else:
                body += struct.pack("<BBIII", 0, feat, thresh, left, right)
    with open(path, "wb") as f:
        f.write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    # tuning split: last 20%
    n_tune = n // 5
    train_idx = np.arange(n - n_tune)
    tune_idx = np.arange(n - n_tune, n)

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_hp = None
    best_forest = None

    for i, hp in enumerate(GRID):
        # deterministic seed per config
        hp_rng = np.random.default_rng(SEED + i + 1)
        forest = train_forest(X, y, train_idx, hp_rng, hp)
        acc = evaluate_forest(forest, X, y, tune_idx)
        if acc > best_acc:
            best_acc, best_hp, best_forest = acc, hp, forest

    # retrain on all data with best hyperparameters
    final_rng = np.random.default_rng(SEED + 100)
    final_forest = train_forest(X, y, np.arange(n), final_rng, best_hp)
    write_weights(final_forest, d, C, sys.argv[4])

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    uint8_t feat;
    uint8_t thresh;
    uint8_t cls;
    uint32_t left;
    uint32_t right;
} Node;

typedef struct {
    uint32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464F5246) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hd[1], d = hd[2], C = hd[3];
    if (C != 2) { fprintf(stderr, "expected 2 classes\n"); return 3; }
    unsigned char *p = wb + 16;
    unsigned char *end = wb + nw;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t nn = *(uint32_t *)p; p += 4;
        trees[t].n_nodes = nn;
        trees[t].nodes = malloc(nn * sizeof(Node));
        for (uint32_t i = 0; i < nn; i++) {
            if (p + 1 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
            uint8_t leaf = *p++;
            if (leaf) {
                if (p + 1 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
                trees[t].nodes[i].is_leaf = 1;
                trees[t].nodes[i].cls = *p++;
                trees[t].nodes[i].feat = trees[t].nodes[i].thresh = 0;
                trees[t].nodes[i].left = trees[t].nodes[i].right = 0;
            } else {
                if (p + 13 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
                trees[t].nodes[i].is_leaf = 0;
                trees[t].nodes[i].feat = *p++;
                trees[t].nodes[i].thresh = *p++;
                trees[t].nodes[i].left = *(uint32_t *)p; p += 4;
                trees[t].nodes[i].right = *(uint32_t *)p; p += 4;
                trees[t].nodes[i].cls = 0;
            }
        }
    }
    if (p != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        int votes = 0;
        for (uint32_t t = 0; t < n_trees; t++) {
            uint32_t node_idx = trees[t].n_nodes - 1; // root is last
            while (1) {
                Node *nd = &trees[t].nodes[node_idx];
                if (nd->is_leaf) {
                    votes += nd->cls;
                    break;
                }
                if (xi[nd->feat] <= nd->thresh) node_idx = nd->left;
                else node_idx = nd->right;
            }
        }
        out_byte = (votes > (int)n_trees / 2) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```