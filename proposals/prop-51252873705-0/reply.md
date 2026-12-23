```hypothesis
Family: label-dtree (single deterministic decision tree). The anomalies are local in time and magnitude; a decision tree can isolate them with axis-aligned splits on specific sample indices and value thresholds, capturing non-linear interactions that a linear model misses. Inference is a few integer comparisons per item. If the tree overfits the 10% anomaly rate or the optimal splits require more complex boundaries, dev accuracy will not beat label-linear.
```

```python
"""Decision tree family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: fixed seed, single thread, tie-breaking by feature then threshold.
Tunes max_depth on last 20% of train.in, then retrains on all data.
Exported as flat node array: magic 0x44545245, num_nodes, num_features, max_depth;
then per node: uint8 is_leaf, uint8 feature_or_class, uint8 threshold, uint8 pad,
int32 left, int32 right."""
import json, struct, sys

import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 10
MAX_DEPTH_CANDIDATES = list(range(1, 11))

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class DecisionTree:
    def __init__(self, max_depth, min_samples_leaf, n_features):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_features = n_features
        self.nodes = []  # each node: (is_leaf, feature_or_class, threshold, left, right)

    def _make_leaf(self, y):
        # class is majority (0 or 1)
        cls = 1 if np.sum(y) > len(y) // 2 else 0
        idx = len(self.nodes)
        self.nodes.append((1, cls, 0, 0, 0))
        return idx

    def _make_internal(self, feature, threshold, left, right):
        idx = len(self.nodes)
        self.nodes.append((0, feature, threshold, left, right))
        return idx

    def _find_best_split(self, X, y):
        n = len(y)
        best_gini = 1.0
        best_feature = -1
        best_threshold = -1
        for f in range(self.n_features):
            v = X[:, f]
            counts = np.zeros((256, 2), dtype=int)
            np.add.at(counts, (v, y), 1)
            cum = counts.cumsum(axis=0)
            total = cum[-1]
            for t in range(255):
                left = cum[t]
                right = total - left
                if left.sum() == 0 or right.sum() == 0:
                    continue
                gini_l = 1.0 - (left[0]/left.sum())**2 - (left[1]/left.sum())**2
                gini_r = 1.0 - (right[0]/right.sum())**2 - (right[1]/right.sum())**2
                w_gini = (left.sum() * gini_l + right.sum() * gini_r) / n
                if w_gini < best_gini:
                    best_gini = w_gini
                    best_feature = f
                    best_threshold = t
        if best_feature == -1:
            return None
        return best_feature, best_threshold

    def _build(self, X, y, depth):
        if depth == self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return self._make_leaf(y)
        if np.all(y == y[0]):
            return self._make_leaf(y)
        split = self._find_best_split(X, y)
        if split is None:
            return self._make_leaf(y)
        f, th = split
        left_mask = X[:, f] <= th
        right_mask = ~left_mask
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return self._make_leaf(y)
        left_idx = self._build(X[left_mask], y[left_mask], depth + 1)
        right_idx = self._build(X[right_mask], y[right_mask], depth + 1)
        return self._make_internal(f, th, left_idx, right_idx)

    def fit(self, X, y):
        self.nodes = []
        self._build(X, y, 0)

    def predict(self, X):
        n = X.shape[0]
        preds = np.zeros(n, dtype=int)
        for i in range(n):
            node_idx = 0
            while True:
                is_leaf, f_or_c, th, left, right = self.nodes[node_idx]
                if is_leaf:
                    preds[i] = f_or_c
                    break
                if X[i, f_or_c] <= th:
                    node_idx = left
                else:
                    node_idx = right
        return preds

    def save(self, path):
        num_nodes = len(self.nodes)
        magic = 0x44545245
        header = struct.pack("<4i", magic, num_nodes, self.n_features, self.max_depth)
        body = b""
        for node in self.nodes:
            is_leaf, f_or_c, th, left, right = node
            body += struct.pack("<BBBBii", is_leaf, f_or_c, th, 0, left, right)
        with open(path, "wb") as f:
            f.write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    best_depth = 1
    best_acc = -1.0
    for d in MAX_DEPTH_CANDIDATES:
        tree = DecisionTree(d, MIN_SAMPLES_LEAF, X.shape[1])
        tree.fit(train_X, train_y)
        pred = tree.predict(tune_X)
        acc = (pred == tune_y).mean()
        if acc > best_acc:
            best_acc = acc
            best_depth = d

    # retrain on full data
    final_tree = DecisionTree(best_depth, MIN_SAMPLES_LEAF, X.shape[1])
    final_tree.fit(X, y)
    final_tree.save(sys.argv[4])

if __name__ == "__main__":
    np.random.seed(SEED)
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class index (0 or 1). */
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
    uint8_t feature_or_class;
    uint8_t threshold;
    uint8_t pad;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t num_nodes = *(int32_t*)(wb + 4);
    int32_t num_features = *(int32_t*)(wb + 8);
    int32_t max_depth = *(int32_t*)(wb + 12);
    if (num_nodes <= 0 || num_features != 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (long)num_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != num_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, num_features); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.is_leaf) {
                put_rec(stdout, &nd.feature_or_class, 1);
                break;
            }
            if (xi[nd.feature_or_class] <= nd.threshold)
                node_idx = nd.left;
            else
                node_idx = nd.right;
        }
    }
    return 0;
}
```