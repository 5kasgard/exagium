```hypothesis
Family: label-dt (single CART decision tree). The 8x8 optdigits pixels are ordinal with only 17 values, making histogram-based splitting extremely fast and effective. A depth-limited tree captures non-linear boundaries that linear models miss, while inference is just a handful of comparisons per sample (<< linear's dot products). If dev accuracy does not exceed label-linear's 0.9613, the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_tree(X, y, depth, max_depth, min_samples_split, min_samples_leaf, nodes):
    n = len(y)
    if n < min_samples_split or depth >= max_depth:
        cls = int(np.argmax(np.bincount(y, minlength=10)))
        nodes.append([-1, -1, -1, -1, cls])
        return len(nodes) - 1
    class_counts = np.bincount(y, minlength=10)
    n_float = float(n)
    gini_parent = 1.0 - np.sum((class_counts / n_float) ** 2)
    best_gain = 0.0
    best_feature = -1
    best_threshold = -1
    for j in range(X.shape[1]):
        indices = X[:, j] * 10 + y
        counts = np.bincount(indices, minlength=170)
        hist = counts.reshape(17, 10)
        cum_hist = np.cumsum(hist, axis=0)
        total_hist = cum_hist[-1]
        left_counts = cum_hist[:-1]
        right_counts = total_hist - left_counts
        n_left = left_counts.sum(axis=1)
        n_right = right_counts.sum(axis=1)
        valid = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
        if not np.any(valid):
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            gini_left = 1.0 - np.sum((left_counts / n_left[:, None]) ** 2, axis=1)
            gini_right = 1.0 - np.sum((right_counts / n_right[:, None]) ** 2, axis=1)
        gini_left[~valid] = 0
        gini_right[~valid] = 0
        gain = gini_parent - (n_left / n_float) * gini_left - (n_right / n_float) * gini_right
        gain[~valid] = -1
        t_best = int(np.argmax(gain))
        gain_best = gain[t_best]
        if gain_best > best_gain or (gain_best == best_gain and (best_feature == -1 or j < best_feature or (j == best_feature and t_best < best_threshold))):
            best_gain = gain_best
            best_feature = j
            best_threshold = t_best
    if best_gain <= 0:
        cls = int(np.argmax(np.bincount(y, minlength=10)))
        nodes.append([-1, -1, -1, -1, cls])
        return len(nodes) - 1
    mask = X[:, best_feature] <= best_threshold
    left_idx = build_tree(X[mask], y[mask], depth+1, max_depth, min_samples_split, min_samples_leaf, nodes)
    right_idx = build_tree(X[~mask], y[~mask], depth+1, max_depth, min_samples_split, min_samples_leaf, nodes)
    nodes.append([best_feature, best_threshold, left_idx, right_idx, -1])
    return len(nodes) - 1

def evaluate(nodes, root_idx, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node_idx = root_idx
        while True:
            feat, thresh, left, right, cls = nodes[node_idx]
            if feat == -1:
                if cls == y[i]:
                    correct += 1
                break
            if X[i, feat] <= thresh:
                node_idx = left
            else:
                node_idx = right
    return correct / n

def main():
    np.random.seed(1)
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.uint8)
    n = X.shape[0]
    split_idx = int(n * 0.8)
    X_train, X_tune = X[:split_idx], X[split_idx:]
    y_train, y_tune = y[:split_idx], y[split_idx:]
    best_acc = -1.0
    best_params = None
    best_nodes = None
    best_root = None
    for max_depth in [10, 12, 15, 18, 20]:
        for min_samples_leaf in [1, 2, 5]:
            for min_samples_split in [2, 5, 10]:
                nodes = []
                root = build_tree(X_train, y_train, 0, max_depth, min_samples_split, min_samples_leaf, nodes)
                acc = evaluate(nodes, root, X_tune, y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (max_depth, min_samples_split, min_samples_leaf)
                    best_nodes = nodes
                    best_root = root
    final_nodes = []
    final_root = build_tree(X, y, 0, *best_params, final_nodes)
    n_nodes = len(final_nodes)
    flat = np.array(final_nodes, dtype=np.int32).ravel()
    header = struct.pack("<4i", 0x44544C31, n_nodes, final_root, d)
    out = header + flat.tobytes()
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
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
    if (nw < 16 || hd[0] != 0x44544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_nodes = hd[1];
    int32_t root_idx = hd[2];
    int32_t d = hd[3];
    if (n_nodes <= 0 || root_idx < 0 || root_idx >= n_nodes || d <= 0) { fprintf(stderr, "bad tree params\n"); return 3; }
    long expected = 16 + (long)n_nodes * 5 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *nodes = hd + 4;
    for (int i = 0; i < n_nodes; i++) {
        int32_t feat = nodes[i*5 + 0];
        if (feat != -1) {
            if (feat < 0 || feat >= d) { fprintf(stderr, "bad feature index\n"); return 3; }
            int32_t l = nodes[i*5 + 2];
            int32_t r = nodes[i*5 + 3];
            if (l < 0 || l >= n_nodes || r < 0 || r >= n_nodes) { fprintf(stderr, "bad child index\n"); return 3; }
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int32_t node = root_idx;
        while (1) {
            int32_t feat = nodes[node*5 + 0];
            if (feat == -1) {
                unsigned char out = (unsigned char)nodes[node*5 + 4];
                put_rec(stdout, &out, 1);
                break;
            }
            int32_t thresh = nodes[node*5 + 1];
            if (xi[feat] <= thresh) node = nodes[node*5 + 2];
            else node = nodes[node*5 + 3];
        }
    }
    return 0;
}
```