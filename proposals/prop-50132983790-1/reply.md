```hypothesis
We propose a decision tree family (label-dtree) that learns axis-aligned splits on the 64 quantized time-series samples. Anomalies (spike, level shift, frequency change) create local deviations in the byte sequence; a shallow tree can isolate these with few splits, beating a linear model on accuracy while keeping inference to a handful of integer comparisons. If dev accuracy does not exceed label-linear, the anomalies are not separable by axis-aligned cuts in the raw byte space.
```

```python
"""Decision tree family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes max_depth and min_samples on last 20% of train.in, then trains on all.
Exports a compact binary tree: magic 0x44545245, max_depth, n_nodes,
then per node (12 bytes): is_leaf (u8), class_or_feature (u8), threshold (u8),
left (i32), right (i32), pad (u8)."""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH_GRID = [3, 4, 5, 6]
MIN_SAMPLES_GRID = [5, 10, 20]
VAL_FRACTION = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(counts):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return 1.0 - np.sum(p * p)


def build_tree(X, y, indices, depth, max_depth, min_samples, nodes):
    """Recursively build tree, return node index."""
    n = len(indices)
    if n == 0:
        # Should not happen with min_samples guard, but fallback
        leaf_class = 0
        nodes.append((1, leaf_class, 0, 0, -1, -1, 0))
        return len(nodes) - 1

    # Majority class
    classes, counts = np.unique(y[indices], return_counts=True)
    majority = classes[np.argmax(counts)]

    # Stopping criteria
    if depth >= max_depth or n < min_samples or len(classes) == 1:
        nodes.append((1, majority, 0, 0, -1, -1, 0))
        return len(nodes) - 1

    # Find best split
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    best_left = None
    best_right = None

    for feat in range(X.shape[1]):
        vals = X[indices, feat]
        # Histogram per class (binary: 0 and 1)
        hist0 = np.zeros(256, dtype=np.int32)
        hist1 = np.zeros(256, dtype=np.int32)
        for idx in indices:
            v = vals[idx] if isinstance(vals, np.ndarray) else vals  # but vals is already indexed
            if y[idx] == 0:
                hist0[v] += 1
            else:
                hist1[v] += 1
        # Cumulative counts
        cum0 = np.cumsum(hist0)
        cum1 = np.cumsum(hist1)
        total0 = cum0[-1]
        total1 = cum1[-1]
        for thresh in range(1, 256):  # split: < thresh vs >= thresh
            left0 = cum0[thresh - 1]
            left1 = cum1[thresh - 1]
            right0 = total0 - left0
            right1 = total1 - left1
            left_n = left0 + left1
            right_n = right0 + right1
            if left_n < min_samples or right_n < min_samples:
                continue
            gini_left = gini(np.array([left0, left1]))
            gini_right = gini(np.array([right0, right1]))
            weighted_gini = (left_n * gini_left + right_n * gini_right) / n
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feat = feat
                best_thresh = thresh
                # We'll compute indices later
    if best_feat == -1:
        nodes.append((1, majority, 0, 0, -1, -1, 0))
        return len(nodes) - 1

    # Split indices
    left_indices = indices[X[indices, best_feat] < best_thresh]
    right_indices = indices[X[indices, best_feat] >= best_thresh]

    # Create internal node placeholder (will fill children after recursion)
    node_idx = len(nodes)
    nodes.append((0, best_feat, best_thresh, 0, -1, -1, 0))  # left,right to be filled
    left_child = build_tree(X, y, left_indices, depth + 1, max_depth, min_samples, nodes)
    right_child = build_tree(X, y, right_indices, depth + 1, max_depth, min_samples, nodes)
    # Update node with children
    nodes[node_idx] = (0, best_feat, best_thresh, 0, left_child, right_child, 0)
    return node_idx


def predict_tree(X, nodes, root_idx):
    """Predict for a batch of samples (vectorized for speed)."""
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        node = root_idx
        while True:
            is_leaf, feat, thresh, _, left, right, _ = nodes[node]
            if is_leaf:
                preds[i] = feat  # feat stores class for leaf
                break
            if X[i, feat] < thresh:
                node = left
            else:
                node = right
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    val_start = int(n * (1 - VAL_FRACTION))
    train_idx = np.arange(val_start)
    val_idx = np.arange(val_start, n)

    best_acc = -1.0
    best_params = None
    best_nodes = None

    for max_depth in MAX_DEPTH_GRID:
        for min_samples in MIN_SAMPLES_GRID:
            nodes = []
            build_tree(X, y, train_idx, 0, max_depth, min_samples, nodes)
            preds = predict_tree(X[val_idx], nodes, 0)
            acc = (preds == y[val_idx]).mean()
            if acc > best_acc or (acc == best_acc and (max_depth < best_params[0] or (max_depth == best_params[0] and min_samples < best_params[1]))):
                best_acc = acc
                best_params = (max_depth, min_samples)
                best_nodes = nodes

    # Retrain on all data with best params
    max_depth, min_samples = best_params
    nodes = []
    build_tree(X, y, np.arange(n), 0, max_depth, min_samples, nodes)

    # Serialize
    magic = 0x44545245  # 'DTRE'
    n_nodes = len(nodes)
    out = struct.pack("<3i", magic, max_depth, n_nodes)
    for node in nodes:
        is_leaf, feat, thresh, _, left, right, _ = node
        if is_leaf:
            cls = feat
            out += struct.pack("<BBBiib", 1, cls, 0, 0, 0, 0)  # pad to 12 bytes? Actually BBBiib is 1+1+1+4+4+1=12? Wait: B B B i i b -> 1+1+1+4+4+1=12. Good.
        else:
            out += struct.pack("<BBBiib", 0, feat, thresh, 0, left, right)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Decision tree inference for label tasks: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    uint8_t class_or_feature;
    uint8_t threshold;
    int32_t left;
    int32_t right;
    uint8_t pad;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t max_depth = *(int32_t*)(wb + 4);
    int32_t n_nodes = *(int32_t*)(wb + 8);
    if (nw != 12 + (long)n_nodes * 12) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 12);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int d = 64;  // fixed by task

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.is_leaf) {
                unsigned char cls = nd.class_or_feature;
                put_rec(stdout, &cls, 1);
                break;
            }
            if (xi[nd.class_or_feature] < nd.threshold)
                node_idx = nd.left;
            else
                node_idx = nd.right;
        }
    }
    return 0;
}
```