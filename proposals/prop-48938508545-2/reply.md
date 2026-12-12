```hypothesis
Family: label-rf (random forest). Random forests handle mixed ordinal/categorical tabular data well and often beat logistic regression on Adult. With 30 trees of depth 10, inference is ~300 node visits/item, far cheaper than label-gbdt (7570 Ir/item). If dev accuracy <= 0.8524 or Ir/item > 2000, the model does not meet the goal.
```

```python
"""Random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Features used directly as uint8 (0-255).
Forest: 30 trees, max_depth 10, min_samples_leaf 5, max_features 4 (sqrt(14)).
Exported as flat arrays: magic 0x52464C31, n_trees, n_features, n_classes;
per tree: node_count, left[i], right[i], feature[i], threshold[i], value[i] (prob class 1)."""
import json, math, struct, sys

import numpy as np

N_TREES = 30
MAX_DEPTH = 10
MIN_SAMPLES_LEAF = 5
MAX_FEATURES = 4
SEED = 1
MIN_IMPURITY_DECREASE = 1e-7


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(p):
    return 2.0 * p * (1.0 - p)


def build_tree(X, y, rng, max_depth, min_samples_leaf, max_features):
    n_samples, n_features = X.shape
    # node arrays
    left = []
    right = []
    feat = []
    thresh = []
    value = []

    # stack: (node_idx, sample_indices, depth)
    stack = [(0, np.arange(n_samples), 0)]
    left.append(-1); right.append(-1); feat.append(-1); thresh.append(0.0); value.append(0.0)

    while stack:
        node_idx, idx, depth = stack.pop()
        y_idx = y[idx]
        n = len(idx)
        p = y_idx.mean()
        value[node_idx] = p

        if depth >= max_depth or n < 2 * min_samples_leaf:
            continue

        # parent gini
        parent_gini = gini_impurity(p)
        best_gini = parent_gini
        best_f = -1
        best_t = 0.0

        # random subset of features
        features = rng.choice(n_features, size=min(max_features, n_features), replace=False)
        for f in features:
            vals = X[idx, f]
            # histogram of class 1 counts per value (0-255)
            counts = np.bincount(vals, minlength=256).astype(np.float64)
            sums = np.bincount(vals, weights=y_idx.astype(np.float64), minlength=256)
            cum_counts = np.cumsum(counts)
            cum_sums = np.cumsum(sums)
            total_count = cum_counts[-1]
            total_sum = cum_sums[-1]
            if total_count == 0:
                continue
            # thresholds 0..254
            left_count = cum_counts[:-1]
            left_sum = cum_sums[:-1]
            right_count = total_count - left_count
            right_sum = total_sum - left_sum
            mask = (left_count >= min_samples_leaf) & (right_count >= min_samples_leaf)
            if not np.any(mask):
                continue
            p_left = left_sum[mask] / left_count[mask]
            p_right = right_sum[mask] / right_count[mask]
            gini_left = gini_impurity(p_left)
            gini_right = gini_impurity(p_right)
            weighted_gini = (left_count[mask] * gini_left + right_count[mask] * gini_right) / total_count
            min_idx = np.argmin(weighted_gini)
            if weighted_gini[min_idx] < best_gini - MIN_IMPURITY_DECREASE:
                best_gini = weighted_gini[min_idx]
                best_f = f
                # threshold is the value where split occurs (<= threshold go left)
                # the threshold index in masked array corresponds to original threshold t
                # we need to map back to the actual threshold value
                # the masked array corresponds to thresholds where mask is True
                # find the actual threshold value
                valid_thresholds = np.where(mask)[0]
                best_t = float(valid_thresholds[min_idx]) + 0.5

        if best_f == -1:
            continue

        # split
        feat[node_idx] = best_f
        thresh[node_idx] = best_t
        go_left = X[idx, best_f] <= best_t
        left_idx = idx[go_left]
        right_idx = idx[~go_left]

        # create left child
        left_child = len(left)
        left.append(-1); right.append(-1); feat.append(-1); thresh.append(0.0); value.append(0.0)
        left[node_idx] = left_child
        stack.append((left_child, left_idx, depth + 1))

        # create right child
        right_child = len(left)
        left.append(-1); right.append(-1); feat.append(-1); thresh.append(0.0); value.append(0.0)
        right[node_idx] = right_child
        stack.append((right_child, right_idx, depth + 1))

    return (np.array(left, dtype=np.int32),
            np.array(right, dtype=np.int32),
            np.array(feat, dtype=np.int32),
            np.array(thresh, dtype=np.float32),
            np.array(value, dtype=np.float32))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_features = X.shape[1]
    n_classes = card["classes"]
    rng = np.random.default_rng(SEED)

    trees = []
    for _ in range(N_TREES):
        # bootstrap sample
        boot_idx = rng.choice(len(X), size=len(X), replace=True)
        X_boot = X[boot_idx]
        y_boot = y[boot_idx]
        tree = build_tree(X_boot, y_boot, rng, MAX_DEPTH, MIN_SAMPLES_LEAF, MAX_FEATURES)
        trees.append(tree)

    # write weights.bin
    magic = 0x52464C31  # "RLF1"
    out = bytearray()
    out += struct.pack("<IIII", magic, N_TREES, n_features, n_classes)
    for left, right, feat, thresh, value in trees:
        node_count = len(left)
        out += struct.pack("<I", node_count)
        out += left.astype("<i4").tobytes()
        out += right.astype("<i4").tobytes()
        out += feat.astype("<i4").tobytes()
        out += thresh.astype("<f4").tobytes()
        out += value.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random forest inference for label tasks: ./infer weights.bin in.rec N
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
    int32_t node_count;
    int32_t *left;
    int32_t *right;
    int32_t *feat;
    float *thresh;
    float *value;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x52464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t n_trees = hd[1], n_features = hd[2], n_classes = hd[3];
    if (n_classes != 2 || n_features != 14) { fprintf(stderr, "bad header\n"); return 3; }

    Tree *trees = malloc(n_trees * sizeof(Tree));
    unsigned char *ptr = wb + 16;
    unsigned char *end = wb + nw;
    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t nc = *(uint32_t *)ptr; ptr += 4;
        trees[t].node_count = nc;
        size_t need = (size_t)nc * (4 * sizeof(int32_t) + 2 * sizeof(float));
        if (ptr + need > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t].left = (int32_t *)ptr; ptr += nc * sizeof(int32_t);
        trees[t].right = (int32_t *)ptr; ptr += nc * sizeof(int32_t);
        trees[t].feat = (int32_t *)ptr; ptr += nc * sizeof(int32_t);
        trees[t].thresh = (float *)ptr; ptr += nc * sizeof(float);
        trees[t].value = (float *)ptr; ptr += nc * sizeof(float);
    }
    if (ptr != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        float sum = 0.0f;
        for (uint32_t t = 0; t < n_trees; t++) {
            int node = 0;
            while (trees[t].left[node] != -1) {
                int f = trees[t].feat[node];
                float th = trees[t].thresh[node];
                if (xi[f] <= th) node = trees[t].left[node];
                else node = trees[t].right[node];
            }
            sum += trees[t].value[node];
        }
        unsigned char pred = (sum / n_trees > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```