```hypothesis
A single decision tree (label-tree) on raw 14-byte features will beat label-linear (0.8524) because it captures non-linear interactions and threshold effects that a linear model misses. The tree uses the original 255-bin ordinal and categorical indices directly, avoiding one-hot expansion. Hyperparameters (max_depth, min_samples_leaf) are chosen on the last 20% tuning split. If dev accuracy does not exceed 0.8524, the task is more linear than expected.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    p = np.bincount(y, minlength=2) / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, idx, min_leaf):
    n = len(idx)
    if n < 2 * min_leaf: return None
    classes = np.bincount(y[idx], minlength=2)
    if classes[0] == n or classes[1] == n: return None
    best_gain = 0.0
    best_feat = -1
    best_thr = -1
    best_left = None
    best_right = None
    parent_gini = gini(y[idx])
    for j in range(X.shape[1]):
        vals = X[idx, j]
        order = np.argsort(vals, kind='stable')
        sorted_idx = idx[order]
        sorted_vals = vals[order]
        sorted_y = y[sorted_idx]
        left_counts = np.zeros(2, dtype=np.int64)
        right_counts = np.bincount(sorted_y, minlength=2).astype(np.int64)
        for i in range(n - 1):
            c = sorted_y[i]
            left_counts[c] += 1
            right_counts[c] -= 1
            if sorted_vals[i] == sorted_vals[i + 1]:
                continue
            n_left = i + 1
            n_right = n - n_left
            if n_left < min_leaf or n_right < min_leaf:
                continue
            g_left = 1.0 - np.sum((left_counts / n_left) ** 2)
            g_right = 1.0 - np.sum((right_counts / n_right) ** 2)
            gain = parent_gini - (n_left * g_left + n_right * g_right) / n
            if gain > best_gain:
                best_gain = gain
                best_feat = j
                best_thr = sorted_vals[i]
                best_left = sorted_idx[:n_left]
                best_right = sorted_idx[n_left:]
    if best_gain <= 0:
        return None
    return best_feat, best_thr, best_left, best_right

def build_tree(X, y, max_depth, min_leaf):
    nodes = []
    stack = [(np.arange(len(y)), 0)]
    while stack:
        idx, depth = stack.pop()
        if depth == max_depth or len(idx) < 2 * min_leaf:
            leaf_class = 1 if np.sum(y[idx]) * 2 >= len(idx) else 0
            nodes.append((255, 0, -1, -1, leaf_class))
            continue
        split = best_split(X, y, idx, min_leaf)
        if split is None:
            leaf_class = 1 if np.sum(y[idx]) * 2 >= len(idx) else 0
            nodes.append((255, 0, -1, -1, leaf_class))
            continue
        feat, thr, left_idx, right_idx = split
        node_idx = len(nodes)
        nodes.append((feat, thr, -1, -1, -1))
        stack.append((right_idx, depth + 1))
        stack.append((left_idx, depth + 1))
        nodes[node_idx] = (feat, thr, len(nodes), len(nodes) + (len(right_idx) > 0), -1)
    return nodes

def predict_tree(nodes, x):
    i = 0
    while True:
        feat, thr, left, right, leaf = nodes[i]
        if feat == 255:
            return leaf
        if x[feat] <= thr:
            i = left
        else:
            i = right

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]
    best_acc = -1.0
    best_params = None
    best_nodes = None
    for max_depth in [5, 8, 12, 16, 20]:
        for min_leaf in [1, 5, 10, 20]:
            nodes = build_tree(X_train, y_train, max_depth, min_leaf)
            correct = 0
            for i in range(len(y_tune)):
                pred = predict_tree(nodes, X_tune[i])
                if pred == y_tune[i]:
                    correct += 1
            acc = correct / len(y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_nodes = nodes
    final_nodes = build_tree(X, y, *best_params)
    num_nodes = len(final_nodes)
    magic = 0x54524545
    out = struct.pack("<2i", magic, num_nodes)
    for feat, thr, left, right, leaf in final_nodes:
        out += struct.pack("<BBiii", feat, thr, left, right, leaf)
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
    uint8_t feat;
    uint8_t thr;
    int32_t left;
    int32_t right;
    int8_t leaf;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = *(int32_t*)(wb + 4);
    if (nw != 8 + (long)num_nodes * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        int ni = 0;
        while (1) {
            Node nd = nodes[ni];
            if (nd.feat == 255) {
                unsigned char out = nd.leaf;
                put_rec(stdout, &out, 1);
                break;
            }
            if (xi[nd.feat] <= nd.thr) ni = nd.left;
            else ni = nd.right;
        }
    }
    return 0;
}
```