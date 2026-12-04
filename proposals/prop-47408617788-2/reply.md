```hypothesis
We propose a "label-tree" family: a single decision tree of limited depth (tuned on the last 20% of training data) that splits directly on the 14 byte features. Decision trees capture non‑linear interactions that linear models miss, and with depth ≤5 they remain extremely fast at inference (a few comparisons per item). If the dev accuracy does not exceed label‑linear’s 0.8524, the hypothesis fails.
```

```python
"""label-tree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single thread, stdlib + numpy only.
Trains a CART tree (Gini, binary splits on feature <= threshold) with
max_depth and min_samples_leaf tuned on the last 20% of train.in (file order).
Exports a compact binary tree: magic 0x54524545, d, C, node_count,
then per node: int16 feature, int16 threshold, int16 left, int16 right.
Leaf nodes have feature = -1, threshold = class (0/1)."""
import json, struct, sys

import numpy as np


def read_records(path):
    data = open(path, "rb").read()
    i, out = 0, []
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_recs = read_records(sys.argv[2])
    y_recs = read_records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_recs], dtype=np.uint8)
    n, d = X.shape
    C = card["classes"]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    train_idx = np.arange(split)
    val_idx = np.arange(split, n)

    # Hyperparameter grid
    max_depths = [3, 4, 5, 6]
    min_samples_leafs = [1, 5, 10, 20, 50]

    best_acc = -1.0
    best_params = (4, 10)
    best_tree = None

    # Tree building functions (closed over hyperparameters)
    def build_tree(max_depth, min_samples_leaf):
        features = []
        thresholds = []
        lefts = []
        rights = []

        def make_leaf(indices):
            cls = int(np.bincount(y[indices]).argmax())
            node_idx = len(features)
            features.append(-1)
            thresholds.append(cls)
            lefts.append(-1)
            rights.append(-1)
            return node_idx

        def find_best_split(indices):
            X_sub = X[indices]
            y_sub = y[indices]
            total = len(indices)
            parent_counts = np.bincount(y_sub, minlength=C)
            parent_gini = 1.0 - np.sum((parent_counts / total) ** 2)

            best_gain = -1.0
            best_f = -1
            best_thresh = -1

            for f in range(d):
                vals = X_sub[:, f]
                # Histogram of class counts per feature value (0..255)
                hist = np.zeros((256, C), dtype=np.int32)
                for c in range(C):
                    mask = (y_sub == c)
                    if np.any(mask):
                        hist[:, c] = np.bincount(vals[mask], minlength=256)

                left_counts = np.zeros(C, dtype=np.int32)
                right_counts = hist.sum(axis=0)

                for thresh in range(255):  # split <= thresh vs > thresh
                    left_counts += hist[thresh]
                    right_counts -= hist[thresh]
                    left_total = left_counts.sum()
                    right_total = right_counts.sum()
                    if left_total < min_samples_leaf or right_total < min_samples_leaf:
                        continue
                    left_gini = 1.0 - np.sum((left_counts / left_total) ** 2)
                    right_gini = 1.0 - np.sum((right_counts / right_total) ** 2)
                    weighted_gini = (left_total * left_gini + right_total * right_gini) / total
                    gain = parent_gini - weighted_gini
                    if gain > best_gain:
                        best_gain = gain
                        best_f = f
                        best_thresh = thresh

            if best_gain <= 0:
                return None
            return best_f, best_thresh

        def build_node(indices, depth):
            if depth >= max_depth or len(indices) < 2 * min_samples_leaf:
                return make_leaf(indices)
            if np.all(y[indices] == y[indices[0]]):
                return make_leaf(indices)

            split = find_best_split(indices)
            if split is None:
                return make_leaf(indices)

            f, thresh = split
            left_mask = X[indices, f] <= thresh
            left_indices = indices[left_mask]
            right_indices = indices[~left_mask]

            if len(left_indices) < min_samples_leaf or len(right_indices) < min_samples_leaf:
                return make_leaf(indices)

            left_child = build_node(left_indices, depth + 1)
            right_child = build_node(right_indices, depth + 1)

            node_idx = len(features)
            features.append(f)
            thresholds.append(thresh)
            lefts.append(left_child)
            rights.append(right_child)
            return node_idx

        root = build_node(train_idx, 0)
        return root, features, thresholds, lefts, rights

    def evaluate(root, features, thresholds, lefts, rights, X_eval, y_eval):
        correct = 0
        for xi, yi in zip(X_eval, y_eval):
            node = root
            while features[node] != -1:
                f = features[node]
                thresh = thresholds[node]
                if xi[f] <= thresh:
                    node = lefts[node]
                else:
                    node = rights[node]
            if thresholds[node] == yi:
                correct += 1
        return correct / len(y_eval)

    # Tune
    for max_depth in max_depths:
        for min_samples_leaf in min_samples_leafs:
            root, feats, threshs, lefts, rights = build_tree(max_depth, min_samples_leaf)
            acc = evaluate(root, feats, threshs, lefts, rights, X[val_idx], y[val_idx])
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_tree = (root, feats, threshs, lefts, rights)

    # Retrain on all data with best hyperparameters
    root, feats, threshs, lefts, rights = build_tree(*best_params)

    # Serialize
    node_count = len(feats)
    magic = 0x54524545  # "TREE"
    out = struct.pack("<IHHH", magic, d, C, node_count)
    for i in range(node_count):
        out += struct.pack("<hhhh", feats[i], threshs[i], lefts[i], rights[i])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class index.
 * Weights format: uint32 magic (0x54524545), uint16 d, uint16 C, uint16 node_count,
 * then node_count * (int16 feature, int16 threshold, int16 left, int16 right).
 * Leaf: feature = -1, threshold = class. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 10) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8;
    int C = wb[6] | wb[7] << 8;
    int node_count = wb[8] | wb[9] << 8;
    if (d != 14 || C != 2 || node_count <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    long expected = 10 + (long)node_count * 8;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    int16_t *feat = (int16_t *)(wb + 10);
    int16_t *thresh = feat + node_count;
    int16_t *left = thresh + node_count;
    int16_t *right = left + node_count;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (feat[node] != -1) {
            int f = feat[node];
            int t = thresh[node];
            if (xi[f] <= t) node = left[node];
            else node = right[node];
        }
        out_byte = (unsigned char)thresh[node];
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```