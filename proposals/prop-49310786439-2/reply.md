```hypothesis
We propose a "label-tree" family: a single decision tree of limited depth (3–5) with binary splits on all features using 256‑bit masks. It should do well because tabular data often benefits from non‑linear interactions captured by trees, and the quantile‑binned ordinal features are naturally handled by threshold splits while categorical features are split by target‑mean ordering. The model is extremely fast at inference (a few bitwise operations per node) and tiny in memory. If dev accuracy does not exceed label‑linear (0.8524) or inference cost exceeds label‑linear (719 Ir/item), the hypothesis fails.
```

```python
"""label-tree: single decision tree for tabular classification.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH_CANDIDATES = [3, 4, 5]
MIN_SAMPLES_LEAF_CANDIDATES = [1, 5, 10, 20]
TUNING_FRACTION = 0.2  # last 20% of train.in in file order


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(y):
    if len(y) == 0:
        return 0.0
    p1 = y.mean()
    return 2.0 * p1 * (1.0 - p1)


def find_best_split(X, y, feature_idx, feature_type):
    """Return (mask, gain) for the best binary split on one feature.
    mask is a 256-bit integer (as Python int) where bit v=1 means go left."""
    n = len(y)
    if n == 0:
        return 0, 0.0
    parent_gini = gini(y)
    vals = X[:, feature_idx]
    best_gain = 0.0
    best_mask = 0

    # Compute target mean per category
    means = np.zeros(256, dtype=np.float64)
    counts = np.zeros(256, dtype=np.int64)
    for v in range(256):
        mask = (vals == v)
        if mask.any():
            means[v] = y[mask].mean()
            counts[v] = mask.sum()

    if feature_type == "ordinal":
        # try thresholds 0..254 (split: value <= thresh -> left)
        for thresh in range(255):
            left_mask = (vals <= thresh)
            if left_mask.sum() == 0 or left_mask.sum() == n:
                continue
            gain = parent_gini - (left_mask.sum() * gini(y[left_mask]) +
                                   (n - left_mask.sum()) * gini(y[~left_mask])) / n
            if gain > best_gain + 1e-12:
                best_gain = gain
                # build 256-bit mask: bits 0..thresh set
                best_mask = (1 << (thresh + 1)) - 1
    else:
        # categorical: sort categories by target mean, try splits between consecutive
        order = np.argsort(means)
        # accumulate categories in sorted order
        left_mask_arr = np.zeros(256, dtype=bool)
        left_count = 0
        left_sum = 0.0
        for idx in range(255):  # at least one category on each side
            v = order[idx]
            left_mask_arr[v] = True
            left_count += counts[v]
            left_sum += means[v] * counts[v]
            if left_count == 0 or left_count == n:
                continue
            # compute Gini for left and right
            p1_left = left_sum / left_count if left_count else 0.0
            gini_left = 2.0 * p1_left * (1.0 - p1_left)
            right_count = n - left_count
            p1_right = (y.sum() - left_sum) / right_count if right_count else 0.0
            gini_right = 2.0 * p1_right * (1.0 - p1_right)
            gain = parent_gini - (left_count * gini_left + right_count * gini_right) / n
            if gain > best_gain + 1e-12:
                best_gain = gain
                # convert left_mask_arr to 256-bit integer
                mask_int = 0
                for v in range(256):
                    if left_mask_arr[v]:
                        mask_int |= (1 << v)
                best_mask = mask_int
    return best_mask, best_gain


def build_tree(X, y, depth, max_depth, min_samples_leaf, feature_types, rng, nodes):
    """Recursively build tree, append nodes to list, return node index."""
    n = len(y)
    # leaf conditions
    if depth == max_depth or n < min_samples_leaf or y.min() == y.max():
        leaf_class = 1 if y.mean() >= 0.5 else 0
        nodes.append({
            'feature': 0, 'is_leaf': 1, 'class': leaf_class,
            'mask': 0, 'left': -1, 'right': -1
        })
        return len(nodes) - 1

    # find best split across all features
    best_gain = 0.0
    best_feature = -1
    best_mask = 0
    for f in range(X.shape[1]):
        mask, gain = find_best_split(X, y, f, feature_types[f])
        if gain > best_gain + 1e-12:
            best_gain = gain
            best_feature = f
            best_mask = mask

    if best_gain <= 1e-12:  # no useful split
        leaf_class = 1 if y.mean() >= 0.5 else 0
        nodes.append({
            'feature': 0, 'is_leaf': 1, 'class': leaf_class,
            'mask': 0, 'left': -1, 'right': -1
        })
        return len(nodes) - 1

    # split data
    left_idx = (X[:, best_feature] & best_mask) != 0  # bit test: value in left set
    # Actually best_mask is a 256-bit integer; we need to test if bit corresponding to value is set.
    # We'll do it vectorized:
    vals = X[:, best_feature]
    left_mask = np.array([(best_mask >> v) & 1 for v in vals], dtype=bool)
    right_mask = ~left_mask

    # build children
    left_child = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_leaf,
                            feature_types, rng, nodes)
    right_child = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_samples_leaf,
                             feature_types, rng, nodes)

    nodes.append({
        'feature': best_feature, 'is_leaf': 0, 'class': 0,
        'mask': best_mask, 'left': left_child, 'right': right_child
    })
    return len(nodes) - 1


def train_tree(X, y, max_depth, min_samples_leaf, feature_types):
    rng = np.random.default_rng(SEED)
    nodes = []
    build_tree(X, y, 0, max_depth, min_samples_leaf, feature_types, rng, nodes)
    return nodes


def evaluate(nodes, X, y):
    n = len(y)
    correct = 0
    for i in range(n):
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node['is_leaf']:
                pred = node['class']
                break
            v = X[i, node['feature']]
            if (node['mask'] >> v) & 1:
                node_idx = node['left']
            else:
                node_idx = node['right']
        if pred == y[i]:
            correct += 1
    return correct / n


def write_weights(nodes, d, path):
    """Write weights.bin with magic 0x44454354 ('DECT' little-endian)."""
    magic = 0x44454354
    num_nodes = len(nodes)
    # Each node: 1B feature, 1B is_leaf, 1B class, 1B pad, 4x uint64 mask (32B), 2x int32 left/right (8B) = 44B
    header = struct.pack("<3i", magic, d, num_nodes)
    body = bytearray()
    for node in nodes:
        feat = node['feature']
        is_leaf = node['is_leaf']
        cls = node['class'] if is_leaf else 0
        mask = node['mask']
        left = node['left']
        right = node['right']
        # mask as 4 little-endian uint64
        mask_bytes = struct.pack("<4Q",
                                 mask & 0xFFFFFFFFFFFFFFFF,
                                 (mask >> 64) & 0xFFFFFFFFFFFFFFFF,
                                 (mask >> 128) & 0xFFFFFFFFFFFFFFFF,
                                 (mask >> 192) & 0xFFFFFFFFFFFFFFFF)
        body += struct.pack("<BBBB", feat, is_leaf, cls, 0)
        body += mask_bytes
        body += struct.pack("<ii", left, right)
    with open(path, "wb") as f:
        f.write(header)
        f.write(body)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    feature_types = card["input"]["types"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y_all)

    # split off last 20% for tuning (by file order)
    split_idx = int(n * (1 - TUNING_FRACTION))
    X_train, X_tune = X_all[:split_idx], X_all[split_idx:]
    y_train, y_tune = y_all[:split_idx], y_all[split_idx:]

    best_acc = -1.0
    best_params = None
    best_nodes = None

    for max_depth in MAX_DEPTH_CANDIDATES:
        for min_samples_leaf in MIN_SAMPLES_LEAF_CANDIDATES:
            nodes = train_tree(X_train, y_train, max_depth, min_samples_leaf, feature_types)
            acc = evaluate(nodes, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_nodes = nodes

    # retrain on all data with best params
    max_depth, min_samples_leaf = best_params
    final_nodes = train_tree(X_all, y_all, max_depth, min_samples_leaf, feature_types)
    write_weights(final_nodes, d, sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1). */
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
    uint8_t feature;
    uint8_t is_leaf;
    uint8_t cls;
    uint8_t pad;
    uint64_t mask[4];
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x44454354) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int num_nodes = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    if (num_nodes <= 0) { fprintf(stderr, "no nodes\n"); return 3; }
    size_t expected = 12 + (size_t)num_nodes * 44;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    Node *nodes = (Node *)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                unsigned char out = nd->cls;
                put_rec(stdout, &out, 1);
                break;
            }
            uint8_t v = xi[nd->feature];
            uint64_t m = nd->mask[v >> 6];
            if ((m >> (v & 63)) & 1) node_idx = nd->left;
            else node_idx = nd->right;
        }
    }
    return 0;
}
```