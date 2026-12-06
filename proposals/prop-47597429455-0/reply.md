```hypothesis
We propose a random forest family (label-rf). Random forests handle ordinal pixel features well, capture non-linear interactions, and are robust to noise. With 100 trees of depth 10, we expect to exceed label-linear (96.13%) and approach label-gbdt (97.9%) while keeping inference fast (tree traversal only). If dev accuracy falls below 96.5%, the added complexity is not justified over the linear baseline.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 42
GRID = {
    "n_trees": [100],
    "max_depth": [8, 10],
    "min_samples_leaf": [1, 5],
    "max_features": [8],  # sqrt(64)
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class DecisionTree:
    def __init__(self, max_depth, min_samples_leaf, max_features, n_classes, rng):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_classes = n_classes
        self.rng = rng
        self.nodes = []  # list of dicts

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def _best_split(self, X, y, feature_indices):
        best_gini = float('inf')
        best_feat = None
        best_thresh = None
        for feat in feature_indices:
            vals = X[:, feat]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0
            for thresh in thresholds:
                left = vals <= thresh
                right = ~left
                if left.sum() < self.min_samples_leaf or right.sum() < self.min_samples_leaf:
                    continue
                gini_left = self._gini(y[left])
                gini_right = self._gini(y[right])
                n_left = left.sum()
                n_right = right.sum()
                gini = (n_left * gini_left + n_right * gini_right) / (n_left + n_right)
                if gini < best_gini:
                    best_gini = gini
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh, best_gini

    def _build(self, X, y, depth, node_idx):
        # check stopping criteria
        if depth >= self.max_depth or len(y) < self.min_samples_leaf * 2 or self._gini(y) == 0.0:
            # leaf
            counts = np.bincount(y, minlength=self.n_classes)
            self.nodes[node_idx] = {"is_leaf": True, "counts": counts}
            return

        n_features = X.shape[1]
        feat_indices = self.rng.choice(n_features, self.max_features, replace=False)
        best_feat, best_thresh, best_gini = self._best_split(X, y, feat_indices)

        if best_feat is None:
            counts = np.bincount(y, minlength=self.n_classes)
            self.nodes[node_idx] = {"is_leaf": True, "counts": counts}
            return

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        self.nodes[node_idx] = {
            "is_leaf": False,
            "feature": best_feat,
            "threshold": best_thresh,
            "left": None,
            "right": None,
        }
        left_idx = len(self.nodes)
        self.nodes.append(None)
        self.nodes[node_idx]["left"] = left_idx
        self._build(X[left_mask], y[left_mask], depth + 1, left_idx)

        right_idx = len(self.nodes)
        self.nodes.append(None)
        self.nodes[node_idx]["right"] = right_idx
        self._build(X[right_mask], y[right_mask], depth + 1, right_idx)

    def fit(self, X, y):
        self.nodes = [None]
        self._build(X, y, 0, 0)
        return self

    def predict_one(self, x):
        idx = 0
        while True:
            node = self.nodes[idx]
            if node["is_leaf"]:
                return np.argmax(node["counts"])
            if x[node["feature"]] <= node["threshold"]:
                idx = node["left"]
            else:
                idx = node["right"]


class RandomForest:
    def __init__(self, n_trees, max_depth, min_samples_leaf, max_features, n_classes, seed):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_classes = n_classes
        self.seed = seed
        self.trees = []

    def fit(self, X, y):
        n = len(y)
        base_rng = np.random.default_rng(self.seed)
        self.trees = []
        for i in range(self.n_trees):
            tree_rng = np.random.default_rng(self.seed + i + 1)
            # bootstrap sample
            idx = base_rng.choice(n, n, replace=True)
            X_boot = X[idx]
            y_boot = y[idx]
            tree = DecisionTree(self.max_depth, self.min_samples_leaf, self.max_features,
                                self.n_classes, tree_rng)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
        return self

    def predict(self, X):
        n = X.shape[0]
        votes = np.zeros((n, self.n_classes), dtype=np.int32)
        for tree in self.trees:
            for i in range(n):
                c = tree.predict_one(X[i])
                votes[i, c] += 1
        return np.argmax(votes, axis=1)

    def accuracy(self, X, y):
        pred = self.predict(X)
        return np.mean(pred == y)

    def to_bytes(self):
        # serialize: magic, n_trees, n_classes, n_features, then per tree: n_nodes, nodes
        magic = 0x52463131  # "RF11"
        n_features = 64
        out = struct.pack("<4i", magic, self.n_trees, self.n_classes, n_features)
        for tree in self.trees:
            nodes = tree.nodes
            out += struct.pack("<i", len(nodes))
            for node in nodes:
                if node["is_leaf"]:
                    out += struct.pack("<B", 1)  # is_leaf
                    counts = node["counts"]
                    out += struct.pack("<10i", *counts)
                else:
                    out += struct.pack("<B", 0)  # not leaf
                    out += struct.pack("<B", node["feature"])
                    # threshold is float, but we know it's half-integer between 0-16.
                    # store as uint8: threshold * 2 (so 0.5 -> 1, 1.0 -> 2, ..., 15.5 -> 31)
                    thresh_int = int(round(node["threshold"] * 2))
                    out += struct.pack("<B", thresh_int)
                    out += struct.pack("<i", node["left"])
                    out += struct.pack("<i", node["right"])
        return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    # tuning split: last 20% in file order
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    best_acc = -1.0
    best_cfg = None
    best_model = None
    for n_trees in GRID["n_trees"]:
        for max_depth in GRID["max_depth"]:
            for min_samples_leaf in GRID["min_samples_leaf"]:
                for max_features in GRID["max_features"]:
                    cfg = (n_trees, max_depth, min_samples_leaf, max_features)
                    model = RandomForest(n_trees, max_depth, min_samples_leaf, max_features, C, SEED)
                    model.fit(train_X, train_y)
                    acc = model.accuracy(tune_X, tune_y)
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = cfg
                        best_model = model
    # retrain on full data with best config
    n_trees, max_depth, min_samples_leaf, max_features = best_cfg
    final_model = RandomForest(n_trees, max_depth, min_samples_leaf, max_features, C, SEED)
    final_model.fit(X, y)
    weights = final_model.to_bytes()
    open(sys.argv[4], "wb").write(weights)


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
    uint8_t threshold;  // stored as threshold*2 (0..31)
    int32_t left;
    int32_t right;
    int32_t counts[10];
} Node;

typedef struct {
    int32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *p = wb;
    const unsigned char *end = wb + nw;

    auto read_u32 = [&](uint32_t *out) {
        if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); exit(3); }
        *out = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
        p += 4;
    };
    auto read_i32 = [&](int32_t *out) {
        if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); exit(3); }
        *out = (int32_t)(p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24);
        p += 4;
    };
    auto read_u8 = [&](uint8_t *out) {
        if (p >= end) { fprintf(stderr, "truncated weights\n"); exit(3); }
        *out = *p++;
    };

    uint32_t magic;
    read_u32(&magic);
    if (magic != 0x52463131) { fprintf(stderr, "bad weights magic\n"); return 3; }

    int32_t n_trees, n_classes, n_features;
    read_i32(&n_trees);
    read_i32(&n_classes);
    read_i32(&n_features);
    if (n_classes != 10 || n_features != 64) { fprintf(stderr, "bad weights header\n"); return 3; }

    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        int32_t n_nodes;
        read_i32(&n_nodes);
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = malloc(n_nodes * sizeof(Node));
        for (int i = 0; i < n_nodes; i++) {
            uint8_t is_leaf;
            read_u8(&is_leaf);
            trees[t].nodes[i].is_leaf = is_leaf;
            if (is_leaf) {
                for (int c = 0; c < n_classes; c++) {
                    read_i32(&trees[t].nodes[i].counts[c]);
                }
                trees[t].nodes[i].feature = 0;
                trees[t].nodes[i].threshold = 0;
                trees[t].nodes[i].left = -1;
                trees[t].nodes[i].right = -1;
            } else {
                uint8_t feat, thresh;
                read_u8(&feat);
                read_u8(&thresh);
                int32_t left, right;
                read_i32(&left);
                read_i32(&right);
                trees[t].nodes[i].feature = feat;
                trees[t].nodes[i].threshold = thresh;
                trees[t].nodes[i].left = left;
                trees[t].nodes[i].right = right;
                for (int c = 0; c < n_classes; c++) trees[t].nodes[i].counts[c] = 0;
            }
        }
    }

    int32_t votes[10];
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memset(votes, 0, sizeof(votes));
        for (int t = 0; t < n_trees; t++) {
            int idx = 0;
            while (1) {
                Node *node = &trees[t].nodes[idx];
                if (node->is_leaf) {
                    for (int c = 0; c < n_classes; c++) votes[c] += node->counts[c];
                    break;
                }
                uint8_t feat = node->feature;
                uint8_t thresh2 = node->threshold; // threshold * 2
                // compare: xi[feat] <= thresh2/2.0  <=> 2*xi[feat] <= thresh2
                if (2 * xi[feat] <= thresh2) idx = node->left;
                else idx = node->right;
            }
        }
        int best = 0;
        for (int c = 1; c < n_classes; c++) if (votes[c] > votes[best]) best = c;
        out_byte = (unsigned char)best;
        put_rec(stdout, &out_byte, 1);
    }

    for (int t = 0; t < n_trees; t++) free(trees[t].nodes);
    free(trees);
    free(wb);
    if (x) free(x);
    return 0;
}
```