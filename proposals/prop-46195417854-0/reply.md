```hypothesis
Family: label-tree (single decision tree with ordinal/categorical splits).  
Why: The Adult dataset has strong non-linear feature interactions (e.g., education × occupation) that logistic regression (label-linear) cannot capture. A decision tree naturally handles mixed ordinal/categorical features, requires no heavy matrix ops, and can be tuned (max_depth, min_samples_leaf) on the 20% tuning split to beat label-linear's 0.8524 dev accuracy while keeping inference extremely fast (simple tree traversal).  
Failure condition: If dev accuracy ≤ 0.8524 or instructions per item exceed label-linear's 719 Ir/item without accuracy improvement.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
np.random.seed(SEED)


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_from_counts(counts, total):
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)


def build_tree(X, y, feature_types, max_depth, min_samples_split, min_samples_leaf):
    n_samples = X.shape[0]
    nodes = []  # each node: (feature, split_type, threshold, left, right, leaf_class)
    # queue entries: (node_idx, indices, depth)
    nodes.append(None)  # placeholder for root
    queue = [(0, np.arange(n_samples, dtype=np.int32), 0)]

    while queue:
        node_idx, indices, depth = queue.pop(0)
        n = len(indices)
        y_node = y[indices]

        # stopping criteria
        if depth >= max_depth or n < min_samples_split:
            leaf_class = 1 if np.sum(y_node) > n / 2 else 0
            nodes[node_idx] = (-1, -1, -1, -1, -1, leaf_class)
            continue

        total_counts = np.bincount(y_node, minlength=2)
        parent_gini = gini_from_counts(total_counts, n)

        best_gain = 0.0
        best_feature = -1
        best_split_type = -1
        best_threshold = -1

        # compute histograms for all features
        hist = np.zeros((14, 256, 2), dtype=np.int32)
        for f in range(14):
            vals = X[indices, f]
            y0 = (y_node == 0)
            y1 = (y_node == 1)
            if np.any(y0):
                hist[f, :, 0] = np.bincount(vals[y0], minlength=256)
            if np.any(y1):
                hist[f, :, 1] = np.bincount(vals[y1], minlength=256)

        for f in range(14):
            if feature_types[f] == "ordinal":
                cum0 = np.cumsum(hist[f, :, 0])
                cum1 = np.cumsum(hist[f, :, 1])
                cum_total = cum0 + cum1
                left_counts = np.stack([cum0[:-1], cum1[:-1]], axis=1)  # (255,2)
                left_total = cum_total[:-1]
                right_total = n - left_total
                right_counts = total_counts - left_counts
                valid = (left_total >= min_samples_leaf) & (right_total >= min_samples_leaf)
                if not np.any(valid):
                    continue
                left_gini = 1.0 - np.sum((left_counts / left_total[:, None]) ** 2, axis=1)
                right_gini = 1.0 - np.sum((right_counts / right_total[:, None]) ** 2, axis=1)
                weighted_gini = (left_total * left_gini + right_total * right_gini) / n
                gain = parent_gini - weighted_gini
                gain[~valid] = -1
                t = np.argmax(gain)
                if gain[t] > best_gain:
                    best_gain = gain[t]
                    best_feature = f
                    best_split_type = 0
                    best_threshold = t
            else:
                appears = (hist[f].sum(axis=1) > 0)
                appear_vals = np.where(appears)[0]
                left_counts = hist[f, appears]
                left_total = left_counts.sum(axis=1)
                right_total = n - left_total
                right_counts = total_counts - left_counts
                valid = (left_total >= min_samples_leaf) & (right_total >= min_samples_leaf)
                if not np.any(valid):
                    continue
                valid_idx = np.where(valid)[0]
                left_counts_v = left_counts[valid_idx]
                left_total_v = left_total[valid_idx]
                right_total_v = right_total[valid_idx]
                right_counts_v = right_counts[valid_idx]
                left_gini = 1.0 - np.sum((left_counts_v / left_total_v[:, None]) ** 2, axis=1)
                right_gini = 1.0 - np.sum((right_counts_v / right_total_v[:, None]) ** 2, axis=1)
                weighted_gini = (left_total_v * left_gini + right_total_v * right_gini) / n
                gain = parent_gini - weighted_gini
                best_v_idx = np.argmax(gain)
                if gain[best_v_idx] > best_gain:
                    best_gain = gain[best_v_idx]
                    best_feature = f
                    best_split_type = 1
                    best_threshold = appear_vals[valid_idx[best_v_idx]]

        if best_gain <= 1e-9:
            leaf_class = 1 if np.sum(y_node) > n / 2 else 0
            nodes[node_idx] = (-1, -1, -1, -1, -1, leaf_class)
            continue

        # split indices
        if best_split_type == 0:
            left_mask = X[indices, best_feature] <= best_threshold
        else:
            left_mask = X[indices, best_feature] == best_threshold
        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        # create children placeholders
        left_node_idx = len(nodes)
        nodes.append(None)
        right_node_idx = len(nodes)
        nodes.append(None)

        nodes[node_idx] = (best_feature, best_split_type, best_threshold, left_node_idx, right_node_idx, -1)

        queue.append((left_node_idx, left_indices, depth + 1))
        queue.append((right_node_idx, right_indices, depth + 1))

    return nodes


def predict_tree(X_data, nodes):
    preds = np.zeros(len(X_data), dtype=np.int64)
    for i in range(len(X_data)):
        node_idx = 0
        while True:
            feat, stype, thresh, left, right, leaf = nodes[node_idx]
            if feat == -1:
                preds[i] = leaf
                break
            val = X_data[i, feat]
            if stype == 0:
                node_idx = left if val <= thresh else right
            else:
                node_idx = left if val == thresh else right
    return preds


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    feature_types = card["input"]["types"]

    # split train/tune: last 20% for tuning
    n = len(X)
    split_idx = int(0.8 * n)
    X_train, X_tune = X[:split_idx], X[split_idx:]
    y_train, y_tune = y[:split_idx], y[split_idx:]

    # hyperparameter search on tuning split
    best_acc = -1.0
    best_params = None
    best_nodes = None
    for max_depth in [5, 7, 9, 11, 13]:
        for min_samples_leaf in [1, 5, 10, 20]:
            min_samples_split = 2 * min_samples_leaf
            nodes = build_tree(X_train, y_train, feature_types, max_depth, min_samples_split, min_samples_leaf)
            preds = predict_tree(X_tune, nodes)
            acc = np.mean(preds == y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_nodes = nodes

    # retrain on full data with best params
    max_depth, min_samples_leaf = best_params
    min_samples_split = 2 * min_samples_leaf
    final_nodes = build_tree(X, y, feature_types, max_depth, min_samples_split, min_samples_leaf)

    # write weights.bin
    magic = 0x54524545  # "TREE"
    d = X.shape[1]
    num_nodes = len(final_nodes)
    type_map = {"ordinal": 0, "categorical": 1}
    ft_bytes = bytes([type_map[t] for t in feature_types])

    out = bytearray()
    out += struct.pack("<iii", magic, d, num_nodes)
    out += ft_bytes
    for node in final_nodes:
        out += struct.pack("<iiiiii", *node)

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
    int32_t split_type;
    int32_t threshold;
    int32_t left;
    int32_t right;
    int32_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *p = wbuf;
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; p += 4;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t *)p; p += 4;
    int32_t num_nodes = *(int32_t *)p; p += 4;
    if (d != 14) { fprintf(stderr, "bad feature count\n"); return 3; }
    if (nw != 16 + 14 + (long)num_nodes * 24) { fprintf(stderr, "bad weights size\n"); return 3; }

    uint8_t feature_types[14];
    memcpy(feature_types, p, 14); p += 14;

    Node *nodes = malloc(num_nodes * sizeof(Node));
    for (int i = 0; i < num_nodes; i++) {
        nodes[i].feature = *(int32_t *)p; p += 4;
        nodes[i].split_type = *(int32_t *)p; p += 4;
        nodes[i].threshold = *(int32_t *)p; p += 4;
        nodes[i].left = *(int32_t *)p; p += 4;
        nodes[i].right = *(int32_t *)p; p += 4;
        nodes[i].leaf_class = *(int32_t *)p; p += 4;
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int node_idx = 0;
        while (1) {
            Node *n = &nodes[node_idx];
            if (n->feature == -1) {
                unsigned char out = (unsigned char)n->leaf_class;
                put_rec(stdout, &out, 1);
                break;
            }
            uint8_t val = xi[n->feature];
            if (n->split_type == 0) {
                node_idx = (val <= n->threshold) ? n->left : n->right;
            } else {
                node_idx = (val == n->threshold) ? n->left : n->right;
            }
        }
    }
    return 0;
}
```