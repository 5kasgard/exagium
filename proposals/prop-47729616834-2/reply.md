```hypothesis
Propose label-rf: a random forest of extra-trees on the encoded features (ordinal z-scored, categorical one-hot).
Extra-trees use random thresholds for fast deterministic training; bagging and feature subsampling reduce variance.
Tuning on the last 20% of train.in selects n_trees, max_depth, min_samples_leaf.
If dev accuracy does not exceed label-linear (0.8524) or inference cost is higher, the family fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
TUNING_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d_raw = X_raw.shape
    types = card["input"]["types"]
    C = card["classes"]

    # Encoding: ordinal -> z-scored, categorical -> one-hot over seen values
    enc_info = []          # list of (col, cat_val) for each encoded feature; cat_val=-1 for ordinal
    ordinal_params = []    # (mean, std) per raw column
    cat_maps = []          # per raw column: dict value->feature_index (for categorical)
    X_enc_parts = []
    feature_idx = 0
    for j, t in enumerate(types):
        col = X_raw[:, j]
        if t == "ordinal":
            mu = col.mean()
            sd = col.std() or 1.0
            ordinal_params.append((mu, sd))
            X_enc_parts.append(((col - mu) / sd).astype(np.float32).reshape(-1, 1))
            enc_info.append((j, -1))
            cat_maps.append(None)
            feature_idx += 1
        else:
            vals = np.unique(col)
            vals = vals[vals != 255]  # 255 is unseen, not in training
            mapping = {v: i for i, v in enumerate(vals)}
            cat_maps.append(mapping)
            ordinal_params.append((0.0, 1.0))  # placeholder
            part = np.zeros((n, len(vals)), dtype=np.float32)
            for v, idx in mapping.items():
                part[col == v, idx] = 1.0
            X_enc_parts.append(part)
            for v in vals:
                enc_info.append((j, int(v)))
            feature_idx += len(vals)
    X_enc = np.concatenate(X_enc_parts, axis=1)
    d_enc = X_enc.shape[1]

    # Split: last 20% for tuning
    split = int(n * (1 - TUNING_FRAC))
    idx_all = np.arange(n)
    idx_train, idx_tune = idx_all[:split], idx_all[split:]
    X_tr, y_tr = X_enc[idx_train], y[idx_train]
    X_tu, y_tu = X_enc[idx_tune], y[idx_tune]
    n_tr = len(y_tr)

    rng = np.random.default_rng(SEED)

    # Hyperparameter grid
    n_trees_choices = [10, 20, 50]
    max_depth_choices = [5, 10, 15]
    min_samples_leaf_choices = [1, 5, 10]
    max_features = max(1, int(math.sqrt(d_enc)))

    best_acc = -1.0
    best_params = None
    best_forest = None

    for n_trees in n_trees_choices:
        for max_depth in max_depth_choices:
            for min_leaf in min_samples_leaf_choices:
                # Train forest on training split
                forest = []
                for t in range(n_trees):
                    # Bootstrap sample
                    boot_idx = rng.choice(n_tr, n_tr, replace=True)
                    X_boot, y_boot = X_tr[boot_idx], y_tr[boot_idx]
                    tree = build_tree(X_boot, y_boot, 0, max_depth, min_leaf, max_features, rng)
                    forest.append(tree)
                # Evaluate on tuning split
                preds = predict_forest(forest, X_tu)
                acc = (preds == y_tu).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (n_trees, max_depth, min_leaf)
                    best_forest = forest
                    print(f"New best: n_trees={n_trees}, max_depth={max_depth}, min_leaf={min_leaf}, acc={acc:.4f}")

    print(f"Best params: {best_params}, tuning acc={best_acc:.4f}")

    # Retrain on full data with best params
    n_trees, max_depth, min_leaf = best_params
    forest = []
    for t in range(n_trees):
        boot_idx = rng.choice(n, n, replace=True)
        X_boot, y_boot = X_enc[boot_idx], y[boot_idx]
        tree = build_tree(X_boot, y_boot, 0, max_depth, min_leaf, max_features, rng)
        forest.append(tree)

    # Save weights
    save_weights(sys.argv[4], card, types, ordinal_params, enc_info, forest, C)

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def build_tree(X, y, depth, max_depth, min_leaf, max_features, rng):
    n, d = X.shape
    # Stopping criteria
    if depth >= max_depth or n < min_leaf or gini(y) == 0.0:
        return make_leaf(y)
    # Feature subsampling
    feat_idx = rng.choice(d, max_features, replace=False)
    best_gain = -1.0
    best_feat = -1
    best_thresh = 0.0
    for f in feat_idx:
        col = X[:, f]
        # Determine if binary (categorical) or continuous
        unique_vals = np.unique(col)
        if len(unique_vals) == 2 and set(unique_vals) == {0.0, 1.0}:
            # Binary feature: only split at 0.5
            thresholds = [0.5]
        else:
            # Continuous: sample a few random thresholds from the range
            min_v, max_v = col.min(), col.max()
            if min_v == max_v:
                continue
            # Use 10 random thresholds
            thresholds = rng.uniform(min_v, max_v, 10)
        for thresh in thresholds:
            left_mask = col <= thresh
            right_mask = ~left_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            gini_parent = gini(y)
            gini_left = gini(y[left_mask])
            gini_right = gini(y[right_mask])
            n_left, n_right = left_mask.sum(), right_mask.sum()
            gain = gini_parent - (n_left * gini_left + n_right * gini_right) / n
            if gain > best_gain:
                best_gain = gain
                best_feat = f
                best_thresh = thresh
    if best_gain <= 0:
        return make_leaf(y)
    left_mask = X[:, best_feat] <= best_thresh
    right_mask = ~left_mask
    left_tree = build_tree(X[left_mask], y[left_mask], depth+1, max_depth, min_leaf, max_features, rng)
    right_tree = build_tree(X[right_mask], y[right_mask], depth+1, max_depth, min_leaf, max_features, rng)
    return {"split": True, "feat": best_feat, "thresh": best_thresh, "left": left_tree, "right": right_tree}

def make_leaf(y):
    counts = np.bincount(y, minlength=2)
    total = counts.sum()
    if total == 0:
        probs = np.array([0.5, 0.5], dtype=np.float32)
    else:
        probs = (counts / total).astype(np.float32)
    return {"split": False, "probs": probs}

def predict_forest(forest, X):
    n = X.shape[0]
    prob_sum = np.zeros((n, 2), dtype=np.float32)
    for tree in forest:
        prob_sum += predict_tree(tree, X)
    return prob_sum.argmax(axis=1)

def predict_tree(tree, X):
    n = X.shape[0]
    probs = np.zeros((n, 2), dtype=np.float32)
    if not tree["split"]:
        probs[:] = tree["probs"]
        return probs
    feat = tree["feat"]
    thresh = tree["thresh"]
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    if left_mask.any():
        probs[left_mask] = predict_tree(tree["left"], X[left_mask])
    if right_mask.any():
        probs[right_mask] = predict_tree(tree["right"], X[right_mask])
    return probs

def save_weights(path, card, types, ordinal_params, enc_info, forest, C):
    # Flatten trees into arrays for binary writing
    # We'll assign each node an index in a flat list per tree.
    tree_flat = []
    for tree in forest:
        nodes = []
        def flatten(node):
            idx = len(nodes)
            if node["split"]:
                nodes.append((0, node["feat"], node["thresh"], 0, 0))  # left,right to be filled
                left_idx = flatten(node["left"])
                right_idx = flatten(node["right"])
                nodes[idx] = (0, node["feat"], node["thresh"], left_idx, right_idx)
            else:
                nodes.append((1, node["probs"][0], node["probs"][1], 0, 0))
            return idx
        flatten(tree)
        tree_flat.append(nodes)

    with open(path, "wb") as f:
        # Magic
        f.write(struct.pack("<I", 0x52463031))  # 'RF01'
        # d_raw, d_enc, n_cols
        d_enc = len(enc_info)
        n_cols = len(types)
        f.write(struct.pack("<III", d_enc, n_cols, C))
        # Column types (1 byte each)
        type_bytes = bytes([0 if t == "ordinal" else 1 for t in types])
        f.write(type_bytes)
        # Ordinal means and stds (float32 each, length n_cols)
        means = np.array([ordinal_params[i][0] for i in range(n_cols)], dtype=np.float32)
        stds = np.array([ordinal_params[i][1] for i in range(n_cols)], dtype=np.float32)
        f.write(means.tobytes())
        f.write(stds.tobytes())
        # Feature info: for each encoded feature, (col, cat_val) as two int32
        for col, cat_val in enc_info:
            f.write(struct.pack("<ii", col, cat_val))
        # Number of trees
        f.write(struct.pack("<I", len(forest)))
        # Each tree: n_nodes, then nodes
        for nodes in tree_flat:
            f.write(struct.pack("<I", len(nodes)))
            for node in nodes:
                is_leaf = node[0]
                if is_leaf:
                    # leaf: is_leaf=1, prob0, prob1, 0, 0
                    f.write(struct.pack("<Bfffii", 1, node[1], node[2], 0.0, 0, 0))
                else:
                    # split: is_leaf=0, feat, thresh, left, right
                    f.write(struct.pack("<Biffii", 0, node[1], node[2], node[3], node[4]))

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    int32_t feat;
    float thresh;
    int32_t left;
    int32_t right;
    float prob0;
    float prob1;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    uint32_t *u32 = (uint32_t *)w;
    if (nw < 4 || u32[0] != 0x52463031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_enc = u32[1];
    int n_cols = u32[2];
    int C = u32[3];
    if (C != 2) { fprintf(stderr, "only binary supported\n"); return 3; }

    unsigned char *p = w + 16;
    uint8_t *col_types = (uint8_t *)p; p += n_cols;
    float *ord_means = (float *)p; p += n_cols * sizeof(float);
    float *ord_stds = (float *)p; p += n_cols * sizeof(float);
    int32_t *feat_col = (int32_t *)p; p += d_enc * sizeof(int32_t);
    int32_t *feat_cat = (int32_t *)p; p += d_enc * sizeof(int32_t);

    uint32_t n_trees = *(uint32_t *)p; p += sizeof(uint32_t);
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        uint32_t n_nodes = *(uint32_t *)p; p += sizeof(uint32_t);
        tree_sizes[t] = n_nodes;
        trees[t] = (Node *)p;
        p += n_nodes * sizeof(Node);
    }

    // For each record, compute prediction
    float *prob_sum = malloc(2 * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_cols) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_cols); return 3; }

        prob_sum[0] = 0.0f; prob_sum[1] = 0.0f;

        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees[t];
            int node_idx = 0;
            while (1) {
                Node *nd = &nodes[node_idx];
                if (nd->is_leaf) {
                    prob_sum[0] += nd->prob0;
                    prob_sum[1] += nd->prob1;
                    break;
                }
                // Compute feature value
                int f = nd->feat;
                int col = feat_col[f];
                int cat_val = feat_cat[f];
                float feat_val;
                if (cat_val == -1) { // ordinal
                    float raw = xi[col];
                    feat_val = (raw - ord_means[col]) / ord_stds[col];
                } else { // categorical
                    feat_val = (xi[col] == (uint8_t)cat_val) ? 1.0f : 0.0f;
                }
                if (feat_val <= nd->thresh) {
                    node_idx = nd->left;
                } else {
                    node_idx = nd->right;
                }
            }
        }
        unsigned char best = (prob_sum[1] > prob_sum[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```