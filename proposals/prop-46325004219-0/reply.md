```hypothesis
Propose "label-tree": a single CART decision tree splitting on the 14 raw byte features (treating ordinal and categorical uniformly as ordered integers). It should capture non-linear interactions in Adult that linear models miss, while inference is a few branch predictions per item (much cheaper than MLP/GBDT). If dev accuracy ≤ 0.8524 or instructions/item ≥ 719 (label-linear), the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_LEAF_GRID = [1, 5, 10, 20, 50]
MAX_DEPTH_GRID = [3, 4, 5, 6, 7, 8, 9, 10]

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
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)

def majority_class(y):
    if len(y) == 0:
        return 0
    vals, counts = np.unique(y, return_counts=True)
    return int(vals[np.argmax(counts)])

def build_tree(X, y, depth, max_depth, min_samples_leaf, nodes):
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_samples_leaf:
        leaf_class = majority_class(y)
        nodes.append((-1, 0, -1, -1, leaf_class))
        return len(nodes) - 1

    # if pure
    if np.all(y == y[0]):
        leaf_class = int(y[0])
        nodes.append((-1, 0, -1, -1, leaf_class))
        return len(nodes) - 1

    best_gini = 1.0
    best_feature = -1
    best_threshold = 0
    n = len(y)

    for f in range(X.shape[1]):
        # thresholds 0..254
        for t in range(255):
            left_mask = X[:, f] <= t
            right_mask = ~left_mask
            nl = np.count_nonzero(left_mask)
            nr = n - nl
            if nl < min_samples_leaf or nr < min_samples_leaf:
                continue
            gini_left = gini(y[left_mask])
            gini_right = gini(y[right_mask])
            weighted = (nl * gini_left + nr * gini_right) / n
            if weighted < best_gini:
                best_gini = weighted
                best_feature = f
                best_threshold = t

    if best_feature == -1:
        leaf_class = majority_class(y)
        nodes.append((-1, 0, -1, -1, leaf_class))
        return len(nodes) - 1

    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask

    # placeholder for this node; will fill children after recursion
    node_idx = len(nodes)
    nodes.append(None)  # placeholder

    left_idx = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_leaf, nodes)
    right_idx = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_samples_leaf, nodes)

    nodes[node_idx] = (best_feature, best_threshold, left_idx, right_idx, 0)
    return node_idx

def evaluate_tree(nodes, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        xi = X[i]
        node = 0
        while True:
            feature, threshold, left, right, leaf_class = nodes[node]
            if feature == -1:
                pred = leaf_class
                break
            if xi[feature] <= threshold:
                node = left
            else:
                node = right
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    all_X_bytes = records(sys.argv[2])
    all_y_bytes = records(sys.argv[3])
    n = len(all_X_bytes)
    split = int(0.8 * n)

    X = np.frombuffer(b"".join(all_X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in all_y_bytes], dtype=np.int64)

    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1.0
    best_params = (MAX_DEPTH_GRID[0], MIN_SAMPLES_LEAF_GRID[0])
    for max_depth in MAX_DEPTH_GRID:
        for min_samples_leaf in MIN_SAMPLES_LEAF_GRID:
            nodes = []
            build_tree(X_train, y_train, 0, max_depth, min_samples_leaf, nodes)
            acc = evaluate_tree(nodes, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)

    # train on full data with best params
    max_depth, min_samples_leaf = best_params
    nodes = []
    build_tree(X, y, 0, max_depth, min_samples_leaf, nodes)

    # write weights: magic, n_nodes, then each node: int16 feature, uint8 threshold, int32 left, int32 right, uint8 leaf_class
    magic = 0x54524545  # "TREE"
    n_nodes = len(nodes)
    out = struct.pack("<I i", magic, n_nodes)
    for node in nodes:
        feature, threshold, left, right, leaf_class = node
        out += struct.pack("<h b i i b", feature, threshold, left, right, leaf_class)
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
    int16_t feature;
    uint8_t threshold;
    int32_t left;
    int32_t right;
    uint8_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_nodes = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24);
    long expected = 8L + n_nodes * (long)sizeof(Node);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.feature == -1) {
                put_rec(stdout, &nd.leaf_class, 1);
                break;
            }
            if (xi[nd.feature] <= nd.threshold) node_idx = nd.left;
            else node_idx = nd.right;
        }
    }
    return 0;
}
```