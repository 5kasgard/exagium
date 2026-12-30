```hypothesis
Family: label-dtree (single decision tree on per-byte features).
Why: The anomaly patterns (spike, level shift, frequency change) are local non-linear deviations in a 64-step sinusoid. A depth-limited decision tree can capture simple threshold rules on individual time steps (e.g. "byte 30 > 200") and their interactions, which a linear model cannot. Trees are also extremely fast at inference (a few dozen integer comparisons per item).
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute) or if inference cost exceeds 2× label-linear, the family is not worthwhile.
```

```python
"""label-dtree: single decision tree for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Hyperparameters (max_depth, min_samples_leaf) chosen on last 20% of train.in,
then final tree trained on all train.in.
Weights format: magic 0x44545245 ('DTRE'), int32 num_nodes,
then per node: int32 feature, int32 threshold, int32 left, int32 right.
Leaf: feature=-1, threshold=class (0/1), left=right=-1."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2
PARAM_GRID = {
    "max_depth": [4, 5, 6, 7, 8, 9, 10],
    "min_samples_leaf": [1, 2, 5, 10],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class DecisionTree:
    def __init__(self, max_depth=6, min_samples_leaf=1, seed=1):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.rng = np.random.default_rng(seed)
        self.nodes = []  # each node: (feature, threshold, left_idx, right_idx)

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p1 = y.mean()
        return 1.0 - p1 * p1 - (1 - p1) * (1 - p1)

    def _best_split(self, X, y, idxs):
        n = len(idxs)
        if n < 2 * self.min_samples_leaf:
            return None, None
        best_gini = 1.0
        best_feat = -1
        best_thresh = -1
        # X is (n, 64) uint8, y is (n,) int64
        for feat in range(X.shape[1]):
            vals = X[idxs, feat]
            # sort unique values
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            # try thresholds between unique values
            for thresh in uniq[:-1]:
                left = idxs[vals <= thresh]
                right = idxs[vals > thresh]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                gini_left = self._gini(y[left])
                gini_right = self._gini(y[right])
                weighted = (len(left) * gini_left + len(right) * gini_right) / n
                if weighted < best_gini:
                    best_gini = weighted
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh

    def _build(self, X, y, idxs, depth):
        node_idx = len(self.nodes)
        self.nodes.append(None)  # placeholder
        # stopping criteria
        if depth >= self.max_depth or len(idxs) < 2 * self.min_samples_leaf:
            # leaf
            class_label = int(np.bincount(y[idxs]).argmax())
            self.nodes[node_idx] = (-1, class_label, -1, -1)
            return node_idx
        feat, thresh = self._best_split(X, y, idxs)
        if feat is None:
            class_label = int(np.bincount(y[idxs]).argmax())
            self.nodes[node_idx] = (-1, class_label, -1, -1)
            return node_idx
        left_idxs = idxs[X[idxs, feat] <= thresh]
        right_idxs = idxs[X[idxs, feat] > thresh]
        left_child = self._build(X, y, left_idxs, depth + 1)
        right_child = self._build(X, y, right_idxs, depth + 1)
        self.nodes[node_idx] = (feat, int(thresh), left_child, right_child)
        return node_idx

    def fit(self, X, y):
        self.nodes = []
        idxs = np.arange(len(y))
        self._build(X, y, idxs, 0)
        return self

    def predict_one(self, x):
        node = 0
        while True:
            feat, thresh, left, right = self.nodes[node]
            if feat == -1:
                return thresh
            if x[feat] <= thresh:
                node = left
            else:
                node = right

    def to_bytes(self):
        # magic, num_nodes, then nodes
        out = struct.pack("<2i", 0x44545245, len(self.nodes))
        for feat, thresh, left, right in self.nodes:
            out += struct.pack("<4i", feat, thresh, left, right)
        return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = int(n * (1 - TUNE_FRAC))
    # tune on last 20% (file order)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1.0
    best_params = None
    for max_depth in PARAM_GRID["max_depth"]:
        for min_leaf in PARAM_GRID["min_samples_leaf"]:
            tree = DecisionTree(max_depth=max_depth, min_samples_leaf=min_leaf, seed=SEED)
            tree.fit(X_train, y_train)
            preds = np.array([tree.predict_one(x) for x in X_tune])
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)

    # retrain on all data
    final_tree = DecisionTree(max_depth=best_params[0], min_samples_leaf=best_params[1], seed=SEED)
    final_tree.fit(X, y)
    open(sys.argv[4], "wb").write(final_tree.to_bytes())


if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Reads a decision tree (magic DTRE) and runs N records through it.
 * Each input record is 64 bytes. Output: one byte class per record. */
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

typedef struct { int32_t feature, threshold, left, right; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = hdr[1];
    long expected = 8L + (long)num_nodes * 16L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    Node *nodes = (Node *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node = 0;
        while (1) {
            Node nd = nodes[node];
            if (nd.feature == -1) {
                unsigned char out = (unsigned char)nd.threshold;
                put_rec(stdout, &out, 1);
                break;
            }
            uint8_t val = xi[nd.feature];
            node = (val <= (uint8_t)nd.threshold) ? nd.left : nd.right;
        }
    }
    return 0;
}
```