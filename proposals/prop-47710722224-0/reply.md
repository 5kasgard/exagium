```hypothesis
Family: label-tree (single deterministic CART decision tree). The 8x8 ordinal pixels (0..16) have clear axis-aligned decision boundaries; a depth-limited tree captures non-linearities that linear models miss while keeping inference to a few integer comparisons per sample. Hyperparameters (max_depth, min_samples_leaf) are chosen on the last 20% of train.in, then the tree is retrained on all data. Success: dev accuracy > 0.9613 (label-linear) with similar or lower ns/item. Failure: accuracy ≤ 0.9613 or inference cost exceeds label-linear.
```

```python
"""label-tree: deterministic CART decision tree for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Exports: magic 0x54524545, num_nodes, num_features; then arrays
  int16_t feature[num_nodes], uint8_t threshold[num_nodes],
  int32_t left[num_nodes], int32_t right[num_nodes], uint8_t class[num_nodes].
Leaves have feature=-1. Split: x[feature] <= threshold -> left else right.
Hyperparameters tuned on last 20% of train.in (file order), then retrain on all."""
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH_CANDIDATES = [5, 10, 15, 20, 25]
MIN_LEAF_CANDIDATES = [1, 2, 5, 10]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class TreeBuilder:
    def __init__(self, max_depth, min_samples_leaf, n_features, n_classes):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_features = n_features
        self.n_classes = n_classes
        self.nodes = []  # each node: dict(feature, threshold, left, right, class)

    def gini(self, y):
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p * p)

    def best_split(self, X, y):
        n, d = X.shape
        best_gini = 1.0
        best_feat = -1
        best_thresh = -1
        parent_gini = self.gini(y)
        for feat in range(d):
            vals = X[:, feat]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            # thresholds are midpoints between unique values, but since values are integers 0..16,
            # we can split on <= t for t in uniq[:-1]
            for t in uniq[:-1]:
                left_mask = vals <= t
                right_mask = ~left_mask
                if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
                    continue
                gini_left = self.gini(y[left_mask])
                gini_right = self.gini(y[right_mask])
                weighted_gini = (left_mask.sum() * gini_left + right_mask.sum() * gini_right) / n
                if weighted_gini < best_gini - 1e-12:
                    best_gini = weighted_gini
                    best_feat = feat
                    best_thresh = t
                elif abs(weighted_gini - best_gini) < 1e-12:
                    # tie-break: smaller feature index, then smaller threshold
                    if feat < best_feat or (feat == best_feat and t < best_thresh):
                        best_feat = feat
                        best_thresh = t
        if best_feat == -1:
            return None, None, None
        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        return best_feat, best_thresh, (left_mask, right_mask)

    def build(self, X, y, depth=0):
        node_idx = len(self.nodes)
        self.nodes.append(None)  # placeholder
        n_samples = len(y)
        # stopping criteria
        if depth >= self.max_depth or n_samples <= self.min_samples_leaf or len(np.unique(y)) == 1:
            leaf_class = np.bincount(y, minlength=self.n_classes).argmax()
            self.nodes[node_idx] = {
                'feature': -1, 'threshold': 0, 'left': -1, 'right': -1, 'class': int(leaf_class)
            }
            return node_idx
        split = self.best_split(X, y)
        if split[0] is None:
            leaf_class = np.bincount(y, minlength=self.n_classes).argmax()
            self.nodes[node_idx] = {
                'feature': -1, 'threshold': 0, 'left': -1, 'right': -1, 'class': int(leaf_class)
            }
            return node_idx
        feat, thresh, (left_mask, right_mask) = split
        left_idx = self.build(X[left_mask], y[left_mask], depth + 1)
        right_idx = self.build(X[right_mask], y[right_mask], depth + 1)
        self.nodes[node_idx] = {
            'feature': int(feat), 'threshold': int(thresh),
            'left': left_idx, 'right': right_idx, 'class': 0
        }
        return node_idx

    def get_arrays(self):
        n = len(self.nodes)
        feature = np.zeros(n, dtype=np.int16)
        threshold = np.zeros(n, dtype=np.uint8)
        left = np.zeros(n, dtype=np.int32)
        right = np.zeros(n, dtype=np.int32)
        cls = np.zeros(n, dtype=np.uint8)
        for i, node in enumerate(self.nodes):
            feature[i] = node['feature']
            threshold[i] = node['threshold']
            left[i] = node['left']
            right[i] = node['right']
            cls[i] = node['class']
        return feature, threshold, left, right, cls

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # tuning split: last 20% in file order
    split_idx = int(n * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    best_acc = -1.0
    best_params = None
    for max_depth in MAX_DEPTH_CANDIDATES:
        for min_leaf in MIN_LEAF_CANDIDATES:
            builder = TreeBuilder(max_depth, min_leaf, d, C)
            builder.build(X_train, y_train)
            # predict on validation
            feat_arr, thresh_arr, left_arr, right_arr, class_arr = builder.get_arrays()
            correct = 0
            for i in range(len(X_val)):
                x = X_val[i]
                node = 0
                while feat_arr[node] != -1:
                    f = feat_arr[node]
                    if x[f] <= thresh_arr[node]:
                        node = left_arr[node]
                    else:
                        node = right_arr[node]
                if class_arr[node] == y_val[i]:
                    correct += 1
            acc = correct / len(X_val)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)

    # retrain on all data with best params
    max_depth, min_leaf = best_params
    builder = TreeBuilder(max_depth, min_leaf, d, C)
    builder.build(X, y)
    feat_arr, thresh_arr, left_arr, right_arr, class_arr = builder.get_arrays()
    num_nodes = len(builder.nodes)

    # write weights.bin
    # header: magic, num_nodes, num_features (all int32)
    header = struct.pack("<III", 0x54524545, num_nodes, d)
    # features (int16)
    feat_bytes = feat_arr.astype("<i2").tobytes()
    # thresholds (uint8)
    thresh_bytes = thresh_arr.astype("<u1").tobytes()
    # padding to align left to 4 bytes
    offset = 12 + len(feat_bytes) + len(thresh_bytes)
    pad = (4 - (offset % 4)) % 4
    pad_bytes = b"\x00" * pad
    # left, right (int32)
    left_bytes = left_arr.astype("<i4").tobytes()
    right_bytes = right_arr.astype("<i4").tobytes()
    # classes (uint8)
    class_bytes = class_arr.astype("<u1").tobytes()

    out = header + feat_bytes + thresh_bytes + pad_bytes + left_bytes + right_bytes + class_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = w[0] | w[1] << 8 | w[2] << 16 | (uint32_t)w[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = *(int32_t*)(w + 4);
    int32_t d = *(int32_t*)(w + 8);
    if (num_nodes <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    // arrays layout
    const int16_t *feature = (const int16_t*)(w + 12);
    const uint8_t *threshold = (const uint8_t*)(w + 12 + 2 * num_nodes);
    // align left to 4 bytes
    long offset = 12 + 2 * num_nodes + num_nodes;
    long pad = (4 - (offset % 4)) % 4;
    offset += pad;
    const int32_t *left = (const int32_t*)(w + offset);
    const int32_t *right = left + num_nodes;
    const uint8_t *cls = (const uint8_t*)(right + num_nodes);

    // validate total size
    long expected = (long)cls + num_nodes - (long)w;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (feature[node] != -1) {
            int f = feature[node];
            if (xi[f] <= threshold[node]) node = left[node];
            else node = right[node];
        }
        unsigned char out = cls[node];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```