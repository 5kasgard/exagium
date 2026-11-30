```hypothesis
Family: label-tree (decision tree on ordinal pixel features).
Why: Optdigits has 64 ordinal features (0..16) with local spatial structure; a single decision tree can capture non-linear interactions and thresholds that linear models miss, while remaining extremely fast at inference (just a few integer comparisons). Tuning max_depth on the held-out 20% should yield a sweet spot around depth 8-12.
Failure: If dev accuracy does not exceed label-linear's 0.9613 (or matches it but with higher per-item cost), the hypothesis is disproved.
```

```python
"""label-tree: deterministic decision tree for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Trains a CART tree with gini impurity, ordinal splits (feature <= threshold).
Tunes max_depth on last 20% of train.in (file order), then retrains on all data.
Exports flat node array: magic(0x54524531), n_nodes, then per node: left, right, feature, threshold, class (int32 each)."""
import json, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)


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
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)


def best_split(X, y, feature_idx):
    """Find best threshold for a single feature (0..16). Returns (threshold, gini_gain)."""
    vals = X[:, feature_idx]
    best_gain = -1.0
    best_thr = None
    parent_gini = gini(y)
    for thr in range(16):  # split <= thr
        left = y[vals <= thr]
        right = y[vals > thr]
        if len(left) == 0 or len(right) == 0:
            continue
        gain = parent_gini - (len(left) * gini(left) + len(right) * gini(right)) / len(y)
        if gain > best_gain:
            best_gain = gain
            best_thr = thr
    return best_thr, best_gain


def build_tree(X, y, depth, max_depth):
    """Recursively build tree, return list of nodes (dicts). Node format: {left, right, feature, threshold, class}."""
    # Stopping criteria
    if depth >= max_depth or len(np.unique(y)) == 1:
        cls = np.bincount(y).argmax()
        return [{"left": -1, "right": -1, "feature": 0, "threshold": 0, "class": int(cls)}]

    # Find best split across all features
    best_gain = -1.0
    best_feat = None
    best_thr = None
    for f in range(X.shape[1]):
        thr, gain = best_split(X, y, f)
        if gain > best_gain:
            best_gain = gain
            best_feat = f
            best_thr = thr

    if best_gain <= 1e-9:  # no useful split
        cls = np.bincount(y).argmax()
        return [{"left": -1, "right": -1, "feature": 0, "threshold": 0, "class": int(cls)}]

    left_mask = X[:, best_feat] <= best_thr
    right_mask = ~left_mask
    left_nodes = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth)
    right_nodes = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth)

    # Current node index will be 0 after we prepend; children indices shift by 1 + len(left_nodes)
    left_start = 1
    right_start = 1 + len(left_nodes)
    node = {"left": left_start, "right": right_start, "feature": best_feat, "threshold": best_thr, "class": 0}
    return [node] + left_nodes + right_nodes


def evaluate(tree, X, y):
    correct = 0
    for xi, yi in zip(X, y):
        node_idx = 0
        while True:
            node = tree[node_idx]
            if node["left"] == -1:
                pred = node["class"]
                break
            if xi[node["feature"]] <= node["threshold"]:
                node_idx = node["left"]
            else:
                node_idx = node["right"]
        if pred == yi:
            correct += 1
    return correct / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_depth = 1
    best_acc = 0.0
    for max_depth in range(1, 21):
        tree = build_tree(X_train, y_train, 0, max_depth)
        acc = evaluate(tree, X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_depth = max_depth

    # Retrain on full data
    tree = build_tree(X, y, 0, best_depth)

    # Serialize
    nodes = []
    for node in tree:
        nodes.append(node["left"])
        nodes.append(node["right"])
        nodes.append(node["feature"])
        nodes.append(node["threshold"])
        nodes.append(node["class"])
    n_nodes = len(tree)
    magic = 0x54524531  # "TRE1" little-endian
    out = struct.pack("<2i", magic, n_nodes)
    out += struct.pack("<" + "i" * (5 * n_nodes), *nodes)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte (class 0..9). */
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
    if (nw < 8 || hd[0] != 0x54524531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_nodes = hd[1];
    long expected = 8 + (long)n_nodes * 5 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    int32_t *nodes = hd + 2;  // flat array: left, right, feature, threshold, class per node
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int32_t node_idx = 0;
        while (1) {
            int32_t left = nodes[node_idx * 5 + 0];
            int32_t right = nodes[node_idx * 5 + 1];
            int32_t feature = nodes[node_idx * 5 + 2];
            int32_t threshold = nodes[node_idx * 5 + 3];
            int32_t cls = nodes[node_idx * 5 + 4];
            if (left == -1) {
                unsigned char out = (unsigned char)cls;
                put_rec(stdout, &out, 1);
                break;
            }
            if (xi[feature] <= threshold)
                node_idx = left;
            else
                node_idx = right;
        }
    }
    return 0;
}
```