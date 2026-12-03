```hypothesis
Family: label-tree (single decision tree with histogram-based splits on raw bytes).
Why: Adult has strong feature interactions (e.g., education × occupation) that linear models miss; a depth-limited tree captures these non-linearities with minimal inference cost (only ~10 byte comparisons per item). The raw byte encoding (ordinal quantiles, categorical indices) works directly with axis-aligned splits.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 719 (label-linear cost).
```
```python
import json, math, struct, sys
import numpy as np

MAX_DEPTHS = [5, 8, 10, 12, 15]
MIN_SAMPLES_LEAF = [5, 10, 20, 50]
MIN_GAINS = [0.0, 1e-7, 1e-6]

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def entropy_vec(counts):
    total = counts.sum(axis=1, keepdims=True)
    p = counts / total
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log2(p)).sum(axis=1)

def find_best_split(X, y, min_samples_leaf):
    n, d = X.shape
    parent_counts = np.bincount(y, minlength=2)
    parent_entropy = entropy_vec(parent_counts[None, :])[0]
    best_gain = -1.0
    best_f = -1
    best_t = -1
    for f in range(d):
        hist = np.zeros((256, 2), dtype=np.int32)
        np.add.at(hist, (X[:, f], y), 1)
        cum = hist.cumsum(axis=0)
        total = cum[-1]
        left_counts = cum[:-1]
        right_counts = total - left_counts
        left_n = left_counts.sum(axis=1)
        right_n = right_counts.sum(axis=1)
        valid = (left_n >= min_samples_leaf) & (right_n >= min_samples_leaf)
        if not valid.any():
            continue
        left_entropy = entropy_vec(left_counts[valid])
        right_entropy = entropy_vec(right_counts[valid])
        n_left = left_n[valid]
        n_right = right_n[valid]
        gain = parent_entropy - (n_left * left_entropy + n_right * right_entropy) / n
        idx = np.argmax(gain)
        if gain[idx] > best_gain:
            best_gain = gain[idx]
            best_f = f
            best_t = np.where(valid)[0][idx]
    return best_gain, best_f, best_t

def build_tree(X, y, max_depth, min_samples_leaf, min_gain):
    sys.setrecursionlimit(10000)
    def recurse(X, y, depth):
        n = len(y)
        if depth >= max_depth or n < 2 * min_samples_leaf:
            return int(np.bincount(y).argmax())
        gain, f, t = find_best_split(X, y, min_samples_leaf)
        if gain < min_gain or f == -1:
            return int(np.bincount(y).argmax())
        left_mask = X[:, f] <= t
        right_mask = ~left_mask
        left = recurse(X[left_mask], y[left_mask], depth + 1)
        right = recurse(X[right_mask], y[right_mask], depth + 1)
        return (f, t, left, right)
    return recurse(X, y, 0)

def flatten_tree(tree):
    nodes = []
    def traverse(node):
        if isinstance(node, tuple):
            f, t, left, right = node
            idx = len(nodes)
            nodes.append([f, t, None, None])
            left_idx = traverse(left)
            right_idx = traverse(right)
            nodes[idx][2] = left_idx
            nodes[idx][3] = right_idx
            return idx
        else:
            idx = len(nodes)
            nodes.append([255, 0, node, 0])
            return idx
    traverse(tree)
    return nodes

def evaluate_tree(nodes, X):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        xi = X[i]
        node_idx = 0
        while True:
            f, t, left, right = nodes[node_idx]
            if f == 255:
                preds[i] = left
                break
            if xi[f] <= t:
                node_idx = left
            else:
                node_idx = right
    return preds

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n_total = len(y)
    split = int(n_total * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    
    best_acc = -1.0
    best_params = None
    for max_depth in MAX_DEPTHS:
        for min_samples_leaf in MIN_SAMPLES_LEAF:
            for min_gain in MIN_GAINS:
                tree = build_tree(X_train, y_train, max_depth, min_samples_leaf, min_gain)
                nodes = flatten_tree(tree)
                preds = evaluate_tree(nodes, X_val)
                acc = (preds == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (max_depth, min_samples_leaf, min_gain)
    max_depth, min_samples_leaf, min_gain = best_params
    tree = build_tree(X, y, max_depth, min_samples_leaf, min_gain)
    nodes = flatten_tree(tree)
    magic = 0x54524545  # 'TREE'
    n_nodes = len(nodes)
    d = X.shape[1]
    C = 2
    out = struct.pack("<4i", magic, n_nodes, d, C)
    for node in nodes:
        out += struct.pack("<BBii", node[0], node[1], node[2], node[3])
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

typedef struct __attribute__((packed)) {
    uint8_t feature;
    uint8_t threshold;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_nodes = hd[1];
    int d = hd[2];
    int C = hd[3];
    if (C != 2 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)n_nodes * 10;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.feature == 255) {
                unsigned char best = (unsigned char)nd.left;
                put_rec(stdout, &best, 1);
                break;
            }
            if (xi[nd.feature] <= nd.threshold) {
                node_idx = nd.left;
            } else {
                node_idx = nd.right;
            }
        }
    }
    return 0;
}
```