```hypothesis
We propose "label-dtree": a single decision tree with threshold splits on the 255 quantile bins.
Adult's mixed ordinal/categorical features are already discretized; a shallow tree (depth 5‑8) can model
non‑linear interactions that linear models miss. Inference is just a handful of comparisons per item,
so CPU cost should be far below label‑linear. If dev accuracy stays below 0.852 or instructions/item
exceed label‑linear, the family does not meet its goal.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 10
MAX_DEPTH_CANDIDATES = [3, 4, 5, 6, 7, 8, 9, 10]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class TreeBuilder:
    def __init__(self, X, y, max_depth, min_samples_leaf, n_features, n_classes):
        self.X = X
        self.y = y
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_features = n_features
        self.n_classes = n_classes
        self.nodes = []  # each node: (feature, threshold, left, right, leaf_class)
        self.rng = np.random.default_rng(SEED)

    def gini(self, counts):
        total = counts.sum()
        if total == 0:
            return 0.0
        p = counts / total
        return 1.0 - np.sum(p * p)

    def build(self, indices, depth):
        n = len(indices)
        y_node = self.y[indices]
        class_counts = np.bincount(y_node, minlength=self.n_classes)
        leaf_class = int(np.argmax(class_counts))

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or self.gini(class_counts) == 0.0:
            node_idx = len(self.nodes)
            self.nodes.append((-1, 0, -1, -1, leaf_class))
            return node_idx

        best_gain = -1.0
        best_feature = -1
        best_threshold = -1
        best_left_indices = None
        best_right_indices = None

        for f in range(self.n_features):
            vals = self.X[indices, f]
            # compute class counts per value
            count0 = np.bincount(vals[y_node == 0], minlength=256)
            count1 = np.bincount(vals[y_node == 1], minlength=256)
            total0 = count0.sum()
            total1 = count1.sum()
            if total0 == 0 or total1 == 0:
                continue
            # cumulative counts for thresholds 0..254
            cum0 = np.cumsum(count0[:-1])
            cum1 = np.cumsum(count1[:-1])
            left_counts = np.stack([cum0, cum1], axis=1)
            right_counts = np.array([total0, total1]) - left_counts
            left_totals = left_counts.sum(axis=1)
            right_totals = right_counts.sum(axis=1)
            # avoid splits that create too small leaves
            valid = (left_totals >= self.min_samples_leaf) & (right_totals >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            parent_gini = self.gini(class_counts)
            left_gini = np.array([self.gini(lc) for lc in left_counts])
            right_gini = np.array([self.gini(rc) for rc in right_counts])
            gain = parent_gini - (left_totals * left_gini + right_totals * right_gini) / n
            gain[~valid] = -1
            idx = np.argmax(gain)
            if gain[idx] > best_gain + 1e-12:
                best_gain = gain[idx]
                best_feature = f
                best_threshold = idx
                # we'll split later
            elif abs(gain[idx] - best_gain) < 1e-12 and gain[idx] > best_gain - 1e-12:
                # deterministic tie-break: smaller feature, then smaller threshold
                if f < best_feature or (f == best_feature and idx < best_threshold):
                    best_feature = f
                    best_threshold = idx

        if best_gain <= 0:
            node_idx = len(self.nodes)
            self.nodes.append((-1, 0, -1, -1, leaf_class))
            return node_idx

        # split indices
        vals = self.X[indices, best_feature]
        left_mask = vals <= best_threshold
        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        node_idx = len(self.nodes)
        # placeholder, will fill after children are built
        self.nodes.append((best_feature, best_threshold, -1, -1, -1))
        left_child = self.build(left_indices, depth + 1)
        right_child = self.build(right_indices, depth + 1)
        self.nodes[node_idx] = (best_feature, best_threshold, left_child, right_child, -1)
        return node_idx

    def get_nodes_array(self):
        # convert to structured array for writing
        dt = np.dtype([('feature', '<i2'), ('threshold', 'u1'), ('pad', 'u1'),
                       ('left', '<i4'), ('right', '<i4'), ('leaf_class', '<i4')])
        arr = np.zeros(len(self.nodes), dtype=dt)
        for i, (f, th, l, r, lc) in enumerate(self.nodes):
            arr[i] = (f, th, 0, l, r, lc)
        return arr

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_features = card["input"]["bytes"]
    n_classes = card["classes"]

    # tuning split: last 20% in file order
    tune_start = int(n * 0.8)
    train_idx = np.arange(tune_start)
    tune_idx = np.arange(tune_start, n)

    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        builder = TreeBuilder(X[train_idx], y[train_idx], depth, MIN_SAMPLES_LEAF, n_features, n_classes)
        builder.build(np.arange(len(train_idx)), 0)
        nodes_arr = builder.get_nodes_array()
        # evaluate on tuning set
        correct = 0
        for i in tune_idx:
            xi = X[i]
            node = 0
            while True:
                f, th, l, r, lc = nodes_arr[node][['feature','threshold','left','right','leaf_class']]
                if f == -1:
                    pred = lc
                    break
                if xi[f] <= th:
                    node = l
                else:
                    node = r
            if pred == y[i]:
                correct += 1
        acc = correct / len(tune_idx)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    # final training on all data
    builder = TreeBuilder(X, y, best_depth, MIN_SAMPLES_LEAF, n_features, n_classes)
    builder.build(np.arange(n), 0)
    nodes_arr = builder.get_nodes_array()

    # write weights.bin
    # header: magic 0x44545245 ('DTRE'), n_nodes, max_depth, n_features, n_classes
    header = struct.pack("<5I", 0x44545245, len(nodes_arr), best_depth, n_features, n_classes)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(nodes_arr.tobytes())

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
    int16_t feature;
    uint8_t threshold;
    uint8_t pad;
    int32_t left;
    int32_t right;
    int32_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wbuf;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t n_nodes = hdr[1];
    uint32_t max_depth = hdr[2];
    uint32_t d = hdr[3];
    uint32_t n_classes = hdr[4];
    if (n_classes != 2) { fprintf(stderr, "only binary classification supported\n"); return 3; }
    size_t expected = 20 + (size_t)n_nodes * sizeof(Node);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wbuf + 20);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != (int)d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        uint32_t node = 0;
        while (1) {
            Node nd = nodes[node];
            if (nd.feature == -1) {
                out_byte = (unsigned char)nd.leaf_class;
                break;
            }
            if (xi[nd.feature] <= nd.threshold)
                node = nd.left;
            else
                node = nd.right;
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```