```hypothesis
Propose a Random Forest family (label-rf) for tabular classification. It builds an ensemble of decision trees on bootstrap samples with feature subsampling, capturing non-linear interactions that linear models miss. Adult's mixed ordinal/categorical features (14 columns, 256 bins each) suit tree splits well. Hyperparameters (n_trees, max_depth, min_samples_leaf, max_features) are tuned on the last 20% of train.in. If dev accuracy does not exceed label-linear's 0.8524, the family fails.
```
```python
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

class TreeBuilder:
    def __init__(self, X, y, max_depth, min_samples_leaf, max_features, rng):
        self.X = X
        self.y = y
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng
        self.d = X.shape[1]
        self.nodes = []

    def build(self, indices, depth=0):
        n = len(indices)
        # stopping criteria
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            p1 = self.y[indices].mean()
            node = {'feature': -1, 'threshold': 0, 'left': -1, 'right': -1, 'prob1': float(p1)}
            self.nodes.append(node)
            return len(self.nodes) - 1
        if np.all(self.y[indices] == self.y[indices[0]]):
            p1 = float(self.y[indices[0]])
            node = {'feature': -1, 'threshold': 0, 'left': -1, 'right': -1, 'prob1': p1}
            self.nodes.append(node)
            return len(self.nodes) - 1

        # random feature subset
        feats = self.rng.choice(self.d, size=self.max_features, replace=False)
        best_gini = 1.0
        best_feat = -1
        best_thresh = -1

        for feat in feats:
            vals = self.X[indices, feat]
            labels = self.y[indices]
            # histograms
            c0 = np.bincount(vals, weights=(labels == 0).astype(int), minlength=256)
            c1 = np.bincount(vals, weights=(labels == 1).astype(int), minlength=256)
            tot0, tot1 = c0.sum(), c1.sum()
            # cumulative for thresholds 0..254
            cum0 = np.cumsum(c0[:-1])
            cum1 = np.cumsum(c1[:-1])
            left_n = cum0 + cum1
            right_n = n - left_n
            valid = (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            p1_left = cum1 / left_n
            p1_right = (tot1 - cum1) / right_n
            gini_left = 2 * p1_left * (1 - p1_left)
            gini_right = 2 * p1_right * (1 - p1_right)
            wgini = (left_n * gini_left + right_n * gini_right) / n
            wgini[~valid] = 1.0
            idx = np.argmin(wgini)
            if wgini[idx] < best_gini:
                best_gini = wgini[idx]
                best_feat = feat
                best_thresh = idx  # split <= idx

        if best_feat == -1:
            p1 = self.y[indices].mean()
            node = {'feature': -1, 'threshold': 0, 'left': -1, 'right': -1, 'prob1': float(p1)}
            self.nodes.append(node)
            return len(self.nodes) - 1

        left_mask = self.X[indices, best_feat] <= best_thresh
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]

        # pre-order: create parent placeholder
        parent_idx = len(self.nodes)
        self.nodes.append(None)
        left_child = self.build(left_idx, depth + 1)
        right_child = self.build(right_idx, depth + 1)
        node = {'feature': best_feat, 'threshold': best_thresh,
                'left': left_child, 'right': right_child, 'prob1': 0.0}
        self.nodes[parent_idx] = node
        return parent_idx

def train_forest(X, y, n_trees, max_depth, min_samples_leaf, max_features, seed):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    trees = []
    for t in range(n_trees):
        # bootstrap sample
        idx = rng.choice(n, size=n, replace=True)
        tree_rng = np.random.default_rng(rng.integers(2**32))
        builder = TreeBuilder(X, y, max_depth, min_samples_leaf, max_features, tree_rng)
        root = builder.build(np.arange(n)[idx])
        # root should be 0 (pre-order)
        assert root == 0
        trees.append(builder.nodes)
    return trees

def predict_forest(trees, X):
    n = X.shape[0]
    prob1_sum = np.zeros(n, dtype=np.float32)
    for tree in trees:
        # traverse tree for all samples iteratively? We'll do per-sample for simplicity (n=26048, trees~20, depth~10 -> okay)
        for i in range(n):
            node_idx = 0
            while True:
                node = tree[node_idx]
                if node['feature'] == -1:
                    prob1_sum[i] += node['prob1']
                    break
                feat = node['feature']
                thresh = node['threshold']
                if X[i, feat] <= thresh:
                    node_idx = node['left']
                else:
                    node_idx = node['right']
    return (prob1_sum / len(trees) > 0.5).astype(np.uint8)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # tuning split: last 20%
    n = len(X)
    tune_size = int(0.2 * n)
    tr_X, tr_y = X[:-tune_size], y[:-tune_size]
    tu_X, tu_y = X[-tune_size:], y[-tune_size:]

    # hyperparameter grid
    best_acc = -1
    best_params = None
    for n_trees in [10, 20, 30]:
        for max_depth in [5, 7, 10, 15]:
            for min_leaf in [1, 5, 10]:
                for max_feat in [3, 4, 5]:
                    # deterministic seed per combo
                    seed = hash((n_trees, max_depth, min_leaf, max_feat)) & 0xFFFFFFFF
                    trees = train_forest(tr_X, tr_y, n_trees, max_depth, min_leaf, max_feat, seed)
                    pred = predict_forest(trees, tu_X)
                    acc = (pred == tu_y).mean()
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (n_trees, max_depth, min_leaf, max_feat)
    print(f"Best tuning acc: {best_acc:.4f} params: {best_params}", file=sys.stderr)

    # final training on all data
    n_trees, max_depth, min_leaf, max_feat = best_params
    final_seed = 42
    trees = train_forest(X, y, n_trees, max_depth, min_leaf, max_feat, final_seed)

    # serialize
    MAGIC = 0x46524652  # 'RFRF'
    total_nodes = sum(len(t) for t in trees)
    tree_starts = []
    offset = 0
    for t in trees:
        tree_starts.append(offset)
        offset += len(t)

    out = struct.pack("<Iiii", MAGIC, d, len(trees), total_nodes)
    out += struct.pack(f"<{len(trees)}i", *tree_starts)
    for t in trees:
        for node in t:
            out += struct.pack("<iiif", node['feature'], node['threshold'], node['left'], node['right'], node['prob1'])
    open(sys.argv[4], "wb").write(out)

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
    int32_t feature;
    int32_t threshold;
    int32_t left;
    int32_t right;
    float prob1;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x46524652) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hdr = (int32_t*)(wb + 4);
    int d = hdr[0];
    int n_trees = hdr[1];
    int total_nodes = hdr[2];
    if (n_trees <= 0 || total_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *tree_starts = (int32_t*)(wb + 16);
    size_t expected = 16 + 4L * n_trees + 20L * total_nodes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 16 + 4L * n_trees);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float prob1_sum = 0.0f;
        for (int t = 0; t < n_trees; t++) {
            int node_idx = tree_starts[t];
            while (1) {
                Node *nd = &nodes[node_idx];
                if (nd->feature == -1) {
                    prob1_sum += nd->prob1;
                    break;
                }
                if (xi[nd->feature] <= nd->threshold)
                    node_idx = nd->left;
                else
                    node_idx = nd->right;
            }
        }
        pred = (prob1_sum / n_trees > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```