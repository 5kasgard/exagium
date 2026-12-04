```hypothesis
Family: label-dtree (single CART decision tree with tuned max depth).
Why: Optdigits pixels are ordinal (0..16) and axis-aligned splits can capture spatial patterns (e.g., "pixel at (3,4) > 8"). A single tree with depth chosen on the 20% tuning split should reach ~0.96 accuracy (matching label-linear) while inference requires only ~10 integer comparisons per item, drastically lowering CPU cost. If dev accuracy stays below 0.955, it shows axis-aligned splits alone are insufficient for this dataset.
```

```python
"""label-dtree: CART decision tree for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Tunes max_depth on last 20% of train,
then retrains on all data. Exports tree as flat int32 arrays."""
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 5
DEPTH_CANDIDATES = [5, 10, 15, 20, 25, 30, 35, 40]
MAGIC = 0x44545245  # "DTRE"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class TreeBuilder:
    def __init__(self, max_depth, n_classes):
        self.max_depth = max_depth
        self.n_classes = n_classes
        self.features = []
        self.thresholds = []
        self.left = []
        self.right = []
        self.leaf_class = []

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def _best_split(self, X, y):
        n, d = X.shape
        best_gini = self._gini(y)
        best_feat = -1
        best_thresh = -1
        for feat in range(d):
            vals = X[:, feat]
            # thresholds are integers 1..16 (since values 0..16)
            for thresh in range(1, 17):
                mask = vals <= thresh
                if mask.sum() < MIN_SAMPLES_LEAF or (~mask).sum() < MIN_SAMPLES_LEAF:
                    continue
                gini_left = self._gini(y[mask])
                gini_right = self._gini(y[~mask])
                weighted_gini = (mask.sum() * gini_left + (~mask).sum() * gini_right) / n
                if weighted_gini < best_gini - 1e-12:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh, best_gini

    def _build(self, X, y, depth):
        node_idx = len(self.features)
        # placeholder, will fill after recursion
        self.features.append(-1)
        self.thresholds.append(-1)
        self.left.append(-1)
        self.right.append(-1)
        self.leaf_class.append(-1)

        # stopping criteria
        if depth >= self.max_depth or len(y) < 2 * MIN_SAMPLES_LEAF or self._gini(y) == 0.0:
            # leaf: majority class (smallest class on tie)
            classes, counts = np.unique(y, return_counts=True)
            self.leaf_class[node_idx] = classes[np.argmax(counts)]
            return node_idx

        feat, thresh, _ = self._best_split(X, y)
        if feat == -1:
            classes, counts = np.unique(y, return_counts=True)
            self.leaf_class[node_idx] = classes[np.argmax(counts)]
            return node_idx

        mask = X[:, feat] <= thresh
        left_idx = self._build(X[mask], y[mask], depth + 1)
        right_idx = self._build(X[~mask], y[~mask], depth + 1)

        self.features[node_idx] = feat
        self.thresholds[node_idx] = thresh
        self.left[node_idx] = left_idx
        self.right[node_idx] = right_idx
        return node_idx

    def fit(self, X, y):
        self._build(X, y, 0)
        return self

    def to_bytes(self):
        num_nodes = len(self.features)
        # magic, num_nodes, max_depth
        header = struct.pack("<3i", MAGIC, num_nodes, self.max_depth)
        body = bytearray()
        for i in range(num_nodes):
            body += struct.pack("<5i",
                                self.features[i],
                                self.thresholds[i],
                                self.left[i],
                                self.right[i],
                                self.leaf_class[i])
        return header + body

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    best_depth = DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in DEPTH_CANDIDATES:
        builder = TreeBuilder(depth, card["classes"])
        builder.fit(X[train_idx], y[train_idx])
        # evaluate on validation
        correct = 0
        for i in val_idx:
            xi = X[i]
            node = 0
            while builder.leaf_class[node] == -1:
                feat = builder.features[node]
                thresh = builder.thresholds[node]
                if xi[feat] <= thresh:
                    node = builder.left[node]
                else:
                    node = builder.right[node]
            if builder.leaf_class[node] == y[i]:
                correct += 1
        acc = correct / len(val_idx)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    # retrain on all data
    final_builder = TreeBuilder(best_depth, card["classes"])
    final_builder.fit(X, y)

    with open(sys.argv[4], "wb") as f:
        f.write(final_builder.to_bytes())

if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class index. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x44545245) { fprintf(stderr, "bad weights\n"); return 3; }
    int num_nodes = hd[1];
    int max_depth = hd[2];
    if (num_nodes <= 0 || nw != 12 + (long)num_nodes * 20) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    int32_t *nodes = hd + 3;
    int *feat = (int *)malloc(num_nodes * sizeof(int));
    int *thresh = (int *)malloc(num_nodes * sizeof(int));
    int *left = (int *)malloc(num_nodes * sizeof(int));
    int *right = (int *)malloc(num_nodes * sizeof(int));
    int *leaf_class = (int *)malloc(num_nodes * sizeof(int));
    for (int i = 0; i < num_nodes; i++) {
        feat[i] = nodes[5*i];
        thresh[i] = nodes[5*i+1];
        left[i] = nodes[5*i+2];
        right[i] = nodes[5*i+3];
        leaf_class[i] = nodes[5*i+4];
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node = 0;
        while (leaf_class[node] == -1) {
            int f = feat[node];
            int t = thresh[node];
            if (xi[f] <= t) node = left[node];
            else node = right[node];
        }
        unsigned char out = (unsigned char)leaf_class[node];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```