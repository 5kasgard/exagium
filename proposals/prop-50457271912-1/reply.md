```hypothesis
Family: label-dtree (decision tree). The anomalies (spike, level shift, frequency change) create localized or global deviations in the 64-sample sinusoid that are well captured by axis-aligned splits on individual time steps (e.g., "sample 10 > 200"). A shallow decision tree learns such rules with few parameters, yielding very fast inference (a handful of integer comparisons per record). It should beat the linear model which cannot easily model non-linear interactions like a spike at a specific position. If it does not beat the linear model, the anomalies may be too subtle for single-feature thresholds, or the linear model's per-position embeddings already capture the necessary non-linearities.
```

```python
import json, struct, sys
import numpy as np

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_tree(X, y, max_depth, min_samples_leaf):
    n_samples = X.shape[0]
    nodes = []  # each node: (is_leaf, feature, threshold, left, right, leaf_class)
    sys.setrecursionlimit(10000)

    def build(indices, depth):
        n = len(indices)
        classes = y[indices]
        n_class1 = np.sum(classes)
        n_class0 = n - n_class1

        # stopping criteria
        if n_class1 == 0 or n_class0 == 0:
            leaf_class = 1 if n_class1 > 0 else 0
            nodes.append((1, leaf_class, 0, -1, -1, leaf_class))
            return len(nodes) - 1
        if depth == max_depth or n <= min_samples_leaf:
            leaf_class = 1 if n_class1 >= n_class0 else 0
            nodes.append((1, leaf_class, 0, -1, -1, leaf_class))
            return len(nodes) - 1

        best_gini = 1.0
        best_feature = -1
        best_threshold = -1

        for feat in range(64):
            vals = X[indices, feat]
            mask1 = (classes == 1)
            vals0 = vals[~mask1]
            vals1 = vals[mask1]
            cnt0 = np.bincount(vals0, minlength=256)
            cnt1 = np.bincount(vals1, minlength=256)
            cum0 = np.cumsum(cnt0)
            cum1 = np.cumsum(cnt1)
            total0 = cum0[-1]
            total1 = cum1[-1]
            total = total0 + total1

            for t in range(255):
                n_left = cum0[t] + cum1[t]
                n_right = total - n_left
                if n_left < min_samples_leaf or n_right < min_samples_leaf:
                    continue
                if n_left > 0:
                    p1_left = cum1[t] / n_left
                    gini_left = 2 * p1_left * (1 - p1_left)
                else:
                    gini_left = 0
                if n_right > 0:
                    p1_right = (total1 - cum1[t]) / n_right
                    gini_right = 2 * p1_right * (1 - p1_right)
                else:
                    gini_right = 0
                weighted_gini = (n_left * gini_left + n_right * gini_right) / total
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feat
                    best_threshold = t

        if best_feature == -1:
            leaf_class = 1 if n_class1 >= n_class0 else 0
            nodes.append((1, leaf_class, 0, -1, -1, leaf_class))
            return len(nodes) - 1

        left_mask = X[indices, best_feature] <= best_threshold
        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        left_child = build(left_indices, depth + 1)
        right_child = build(right_indices, depth + 1)
        nodes.append((0, best_feature, best_threshold, left_child, right_child, 0))
        return len(nodes) - 1

    root_idx = build(np.arange(n_samples), 0)
    return nodes, root_idx

def evaluate_tree(nodes, root_idx, X, y):
    n_samples = X.shape[0]
    correct = 0
    for i in range(n_samples):
        node_idx = root_idx
        while True:
            is_leaf, feature, threshold, left, right, leaf_class = nodes[node_idx]
            if is_leaf:
                pred = leaf_class
                break
            if X[i, feature] <= threshold:
                node_idx = left
            else:
                node_idx = right
        if pred == y[i]:
            correct += 1
    return correct / n_samples

def write_weights(nodes, root_idx, path):
    num_nodes = len(nodes)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x44545245, root_idx, num_nodes))  # magic 'DTRE'
        for node in nodes:
            is_leaf, feature, threshold, left, right, leaf_class = node
            f.write(struct.pack('<BBBBii', is_leaf, feature, threshold, 0, left, right))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_tune, y_tune = X[train_size:], y[train_size:]

    best_acc = -1.0
    best_params = None
    best_nodes = None
    best_root = None

    for max_depth in [3, 4, 5, 6, 7, 8, 9, 10]:
        for min_samples_leaf in [1, 2, 5, 10, 20]:
            nodes, root_idx = build_tree(X_train, y_train, max_depth, min_samples_leaf)
            acc = evaluate_tree(nodes, root_idx, X_tune, y_tune)
            if (acc > best_acc or
                (acc == best_acc and (max_depth < best_params[0] or
                 (max_depth == best_params[0] and min_samples_leaf > best_params[1])))):
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_nodes = nodes
                best_root = root_idx
                print(f"Tune: depth={max_depth}, min_leaf={min_samples_leaf}, acc={acc:.4f}")

    print(f"Best params: depth={best_params[0]}, min_leaf={best_params[1]}, tune_acc={best_acc:.4f}")
    final_nodes, final_root = build_tree(X, y, best_params[0], best_params[1])
    write_weights(final_nodes, final_root, sys.argv[4])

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    uint8_t feature;
    uint8_t threshold;
    uint8_t pad;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t root_idx = (int32_t)hdr[1];
    int32_t num_nodes = (int32_t)hdr[2];
    long expected = 12 + 12L * num_nodes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    if (root_idx < 0 || root_idx >= num_nodes) { fprintf(stderr, "bad root index\n"); return 3; }
    Node *nodes = (Node *)(wb + 12);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int32_t node_idx = root_idx;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.is_leaf) {
                out_byte = nd.feature;  // leaf class stored in feature
                break;
            }
            if (xi[nd.feature] <= nd.threshold)
                node_idx = nd.left;
            else
                node_idx = nd.right;
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```