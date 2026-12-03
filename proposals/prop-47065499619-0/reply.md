```hypothesis
We propose a decision-tree family "label-dt". The 8×8 optdigits pixels are ordinal (0–16) and exhibit local spatial interactions that a shallow tree can capture with axis-aligned splits. A single deterministic CART tree (max depth 5–7, min leaf 1–10) tuned on the last 20% of train should exceed label-linear’s 0.9613 dev accuracy while inference requires only a few integer comparisons per sample (≈1k instructions/item). If dev accuracy ≤0.96 the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth=5, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.nodes = []          # list of dicts, root at index 0
        self.n_features = None

    def gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def best_split(self, X, y, features):
        best_gini = float('inf')
        best_feat = None
        best_thresh = None
        best_left_mask = None
        best_right_mask = None
        for feat in features:
            vals = X[:, feat]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            # thresholds are integers from min to max-1
            for t in range(uniq[0], uniq[-1]):
                left_mask = vals <= t
                right_mask = ~left_mask
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                gini_left = self.gini(y[left_mask])
                gini_right = self.gini(y[right_mask])
                weighted_gini = (n_left * gini_left + n_right * gini_right) / (n_left + n_right)
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thresh = t
                    best_left_mask = left_mask
                    best_right_mask = right_mask
        return best_feat, best_thresh, best_left_mask, best_right_mask

    def build(self, X, y, depth, features):
        # create node placeholder first (pre-order)
        node_idx = len(self.nodes)
        self.nodes.append(None)   # placeholder
        # stopping criteria
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or len(np.unique(y)) == 1:
            cls = int(np.bincount(y).argmax())
            self.nodes[node_idx] = {'leaf': True, 'class': cls}
            return node_idx
        best_feat, best_thresh, left_mask, right_mask = self.best_split(X, y, features)
        if best_feat is None:
            cls = int(np.bincount(y).argmax())
            self.nodes[node_idx] = {'leaf': True, 'class': cls}
            return node_idx
        left_idx = self.build(X[left_mask], y[left_mask], depth + 1, features)
        right_idx = self.build(X[right_mask], y[right_mask], depth + 1, features)
        self.nodes[node_idx] = {'leaf': False, 'feature': int(best_feat),
                                'threshold': int(best_thresh),
                                'left': left_idx, 'right': right_idx}
        return node_idx

    def fit(self, X, y):
        self.n_features = X.shape[1]
        self.nodes = []
        self.build(X, y, 0, list(range(self.n_features)))

    def predict(self, X):
        n = X.shape[0]
        preds = np.zeros(n, dtype=np.uint8)
        for i in range(n):
            node = 0
            while True:
                nd = self.nodes[node]
                if nd['leaf']:
                    preds[i] = nd['class']
                    break
                if X[i, nd['feature']] <= nd['threshold']:
                    node = nd['left']
                else:
                    node = nd['right']
        return preds

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # tuning split: last 20% in file order
    tune_start = int(0.8 * n)
    X_train, y_train = X[:tune_start], y[:tune_start]
    X_tune, y_tune = X[tune_start:], y[tune_start:]

    # hyperparameter grid
    best_acc = -1.0
    best_params = None
    for max_depth in [4, 5, 6, 7, 8]:
        for min_leaf in [1, 2, 5, 10]:
            tree = DecisionTree(max_depth=max_depth, min_samples_leaf=min_leaf)
            tree.fit(X_train, y_train)
            preds = tree.predict(X_tune)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)

    # retrain on full data
    tree = DecisionTree(max_depth=best_params[0], min_samples_leaf=best_params[1])
    tree.fit(X, y)

    # write weights.bin
    # magic 0x44544C42 ("BDTD" little-endian), d, C, n_nodes, root_idx (always 0)
    magic = 0x44544C42
    d = tree.n_features
    C = card["classes"]
    n_nodes = len(tree.nodes)
    root_idx = 0
    header = struct.pack("<5I", magic, d, C, n_nodes, root_idx)
    node_bytes = bytearray()
    for nd in tree.nodes:
        if nd['leaf']:
            node_bytes.append(1)
            node_bytes.append(nd['class'])
        else:
            node_bytes.append(0)
            node_bytes.append(nd['feature'])
            node_bytes.append(nd['threshold'])
            node_bytes += struct.pack("<II", nd['left'], nd['right'])
    open(sys.argv[4], "wb").write(header + node_bytes)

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
    uint8_t leaf;
    uint8_t class_idx;
    uint8_t feature;
    uint8_t threshold;
    uint32_t left;
    uint32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x44544C42) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_nodes = hd[3], root_idx = hd[4];
    if (d != 64 || C != 10 || root_idx != 0) { fprintf(stderr, "bad header\n"); return 3; }
    const unsigned char *ptr = wb + 20;
    Node *nodes = malloc(n_nodes * sizeof(Node));
    for (int i = 0; i < n_nodes; i++) {
        if (ptr + 1 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        nodes[i].leaf = *ptr++;
        if (nodes[i].leaf) {
            if (ptr + 1 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            nodes[i].class_idx = *ptr++;
        } else {
            if (ptr + 1 + 1 + 4 + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
            nodes[i].feature = *ptr++;
            nodes[i].threshold = *ptr++;
            nodes[i].left = ptr[0] | ptr[1]<<8 | ptr[2]<<16 | (uint32_t)ptr[3]<<24; ptr += 4;
            nodes[i].right = ptr[0] | ptr[1]<<8 | ptr[2]<<16 | (uint32_t)ptr[3]<<24; ptr += 4;
        }
    }
    if (ptr != wb + nw) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_rec[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (1) {
            Node *nd = &nodes[node];
            if (nd->leaf) { out_rec[0] = nd->class_idx; break; }
            if (xi[nd->feature] <= nd->threshold) node = nd->left;
            else node = nd->right;
        }
        put_rec(stdout, out_rec, 1);
    }
    return 0;
}
```