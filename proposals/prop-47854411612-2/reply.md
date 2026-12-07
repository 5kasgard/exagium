```hypothesis
We propose a gradient-boosted decision tree family (label-gbdt-small) with 50 trees of max depth 3. The Adult dataset is tabular with mixed ordinal/categorical features already quantized to 256 bins; shallow trees capture non-linear interactions and threshold splits on integer codes naturally handle both feature types. This should exceed label-linear's 0.8524 accuracy while keeping inference cost low (a few hundred instructions/item). If dev accuracy is ≤0.855, the model fails to meaningfully beat the linear baseline.
```

```python
"""Gradient boosted decision trees for tabular classification (label-gbdt-small).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x424F4F54, version, n_trees, n_features, initial_bias, then per tree: n_nodes, nodes (feature, threshold, left, right, value)."""
import json, math, struct, sys

import numpy as np

SEED = 1
N_TREES = 50
MAX_DEPTH = 3
LEARNING_RATE = 0.1
LAMBDA = 1.0
MIN_CHILD_WEIGHT = 10.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def build_tree(X, grad, hess, indices, depth, rng):
    """Returns list of nodes (feature, threshold, left, right, value). Leaf: feature=-1."""
    nodes = []
    # stack entries: (node_index, indices, depth)
    stack = [(0, indices, depth)]
    # placeholder for root
    nodes.append(None)

    while stack:
        node_idx, idx, dep = stack.pop()
        if len(idx) == 0:
            # should not happen
            leaf_val = 0.0
            nodes[node_idx] = (-1, 0, 0, 0, leaf_val)
            continue

        g = grad[idx]
        h = hess[idx]
        sum_g = g.sum()
        sum_h = h.sum()
        parent_weight = - (sum_g * sum_g) / (sum_h + LAMBDA)

        best_gain = 0.0
        best_feature = -1
        best_threshold = 0
        best_left_idx = None
        best_right_idx = None

        if dep < MAX_DEPTH:
            for f in range(X.shape[1]):
                vals = X[idx, f]
                # histogram over 256 values
                hist_g = np.bincount(vals, weights=g, minlength=256)
                hist_h = np.bincount(vals, weights=h, minlength=256)
                # cumulative from left
                cum_g = np.cumsum(hist_g[:-1])  # thresholds 0..254
                cum_h = np.cumsum(hist_h[:-1])
                left_g = cum_g
                left_h = cum_h
                right_g = sum_g - left_g
                right_h = sum_h - left_h
                # valid splits: both children have enough hessian weight
                valid = (left_h >= MIN_CHILD_WEIGHT) & (right_h >= MIN_CHILD_WEIGHT)
                if not np.any(valid):
                    continue
                gain = - (left_g[valid] * left_g[valid]) / (left_h[valid] + LAMBDA) \
                       - (right_g[valid] * right_g[valid]) / (right_h[valid] + LAMBDA) \
                       - parent_weight
                max_gain_idx = np.argmax(gain)
                if gain[max_gain_idx] > best_gain:
                    best_gain = gain[max_gain_idx]
                    best_feature = f
                    # find the threshold corresponding to max_gain_idx among valid ones
                    valid_thresholds = np.where(valid)[0]
                    best_threshold = valid_thresholds[max_gain_idx]
                    # split indices
                    left_mask = X[idx, f] <= best_threshold
                    best_left_idx = idx[left_mask]
                    best_right_idx = idx[~left_mask]

        if best_gain <= 0.0 or best_feature == -1:
            # make leaf
            leaf_val = LEARNING_RATE * (-sum_g / (sum_h + LAMBDA))
            nodes[node_idx] = (-1, 0, 0, 0, leaf_val)
        else:
            # internal node
            left_node_idx = len(nodes)
            right_node_idx = len(nodes) + 1
            nodes.append(None)
            nodes.append(None)
            nodes[node_idx] = (best_feature, best_threshold, left_node_idx, right_node_idx, 0.0)
            stack.append((right_node_idx, best_right_idx, dep + 1))
            stack.append((left_node_idx, best_left_idx, dep + 1))

    return nodes


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 14

    rng = np.random.default_rng(SEED)

    # initial bias
    pos = y.mean()
    if pos <= 0.0 or pos >= 1.0:
        initial_bias = 0.0
    else:
        initial_bias = math.log(pos / (1.0 - pos))

    pred = np.full(n, initial_bias, dtype=np.float32)

    all_trees = []

    for _ in range(N_TREES):
        p = sigmoid(pred)
        grad = p - y
        hess = p * (1.0 - p)
        indices = np.arange(n)
        tree_nodes = build_tree(X, grad, hess, indices, 0, rng)
        all_trees.append(tree_nodes)
        # update predictions
        # traverse tree for all samples (vectorized per tree)
        # We'll do a simple loop over samples for clarity; n=26048, trees=50 -> 1.3M iterations, fine.
        for i in range(n):
            node_idx = 0
            while True:
                feat, thr, left, right, val = tree_nodes[node_idx]
                if feat == -1:
                    pred[i] += val
                    break
                if X[i, feat] <= thr:
                    node_idx = left
                else:
                    node_idx = right

    # Save model
    magic = 0x424F4F54  # "BOOT"
    version = 1
    out = bytearray()
    out += struct.pack("<IIIIff", magic, version, N_TREES, d, initial_bias, LEARNING_RATE)
    for tree in all_trees:
        out += struct.pack("<I", len(tree))
        for node in tree:
            feat, thr, left, right, val = node
            out += struct.pack("<iiii f", feat, thr, left, right, val)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Gradient boosted decision trees inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1). */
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
    float value;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t *hdu = (uint32_t *)wb;
    float *hdf = (float *)(wb + 16);
    if (hdu[0] != 0x424F4F54) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t version = hdu[1];
    uint32_t n_trees = hdu[2];
    uint32_t d = hdu[3];
    float initial_bias = hdf[0];
    float learning_rate = hdf[1];  // not used, baked into leaf values

    unsigned char *nodes_buf = wb + 24;
    long nodes_buf_len = nw - 24;

    // Build tree offsets: array of pointers to node arrays
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    unsigned char *ptr = nodes_buf;
    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t n_nodes = *(uint32_t *)ptr;
        ptr += 4;
        if (ptr + (long)n_nodes * 20 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[t] = (Node *)ptr;
        tree_sizes[t] = n_nodes;
        ptr += (long)n_nodes * 20;
    }
    if (ptr != wb + nw) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        float sum = initial_bias;
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees[t];
            uint32_t node_idx = 0;
            while (1) {
                Node *nd = &nodes[node_idx];
                if (nd->feature == -1) {
                    sum += nd->value;
                    break;
                }
                if (xi[nd->feature] <= (uint32_t)nd->threshold) {
                    node_idx = nd->left;
                } else {
                    node_idx = nd->right;
                }
            }
        }
        unsigned char cls = (sum > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```