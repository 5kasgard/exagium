```hypothesis
Family: label-tree (single CART decision tree). The 8x8 optdigits pixels are ordinal (0..16) and low-dimensional (64 features), so a shallow tree can capture non-linear boundaries that logistic regression misses. Tuning max_depth on the last 20% of train.in should yield >0.9613 dev accuracy (label-linear) with far fewer instructions per item (only a few comparisons per sample). Failure: dev accuracy ≤ 0.9613 or inference cost not lower than label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_SPLIT = 10
MAX_DEPTH_CANDIDATES = list(range(5, 16))  # 5..15

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, rng):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1:
            continue
        # thresholds are midpoints between consecutive values, but since values are integers 0..16,
        # we can split at <= v for v in vals[:-1]
        for v in vals[:-1]:
            mask = X[:, feat] <= v
            if mask.sum() < MIN_SAMPLES_SPLIT or (~mask).sum() < MIN_SAMPLES_SPLIT:
                continue
            g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
            if g < best_gini - 1e-12:
                best_gini = g
                best_feat = feat
                best_thresh = v
    return best_feat, best_thresh, best_gini

def build_tree(X, y, depth, max_depth, nodes, rng):
    # nodes: list of dicts, each will become a node in the tree
    # returns node index
    if depth >= max_depth or len(y) < MIN_SAMPLES_SPLIT or gini(y) == 0.0:
        # leaf
        cls = np.bincount(y, minlength=10).argmax()
        nodes.append({"feat": 255, "thresh": 0, "left": -1, "right": -1, "leaf": cls})
        return len(nodes) - 1
    feat, thresh, _ = best_split(X, y, rng)
    if feat == -1:
        cls = np.bincount(y, minlength=10).argmax()
        nodes.append({"feat": 255, "thresh": 0, "left": -1, "right": -1, "leaf": cls})
        return len(nodes) - 1
    mask = X[:, feat] <= thresh
    left_idx = build_tree(X[mask], y[mask], depth+1, max_depth, nodes, rng)
    right_idx = build_tree(X[~mask], y[~mask], depth+1, max_depth, nodes, rng)
    nodes.append({"feat": feat, "thresh": thresh, "left": left_idx, "right": right_idx, "leaf": 0})
    return len(nodes) - 1

def predict_tree(nodes, x):
    idx = 0
    while True:
        node = nodes[idx]
        if node["feat"] == 255:
            return node["leaf"]
        if x[node["feat"]] <= node["thresh"]:
            idx = node["left"]
        else:
            idx = node["right"]

def evaluate(nodes, X, y):
    correct = 0
    for i in range(len(y)):
        if predict_tree(nodes, X[i]) == y[i]:
            correct += 1
    return correct / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    # tuning split: last 20%
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        nodes = []
        build_tree(X_train, y_train, 0, depth, nodes, rng)
        acc = evaluate(nodes, X_val, y_val)
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_depth = depth

    # retrain on all data
    nodes = []
    build_tree(X, y, 0, best_depth, nodes, rng)

    # write weights.bin
    # header: magic (0x54524545 "TREE"), n_nodes (int32)
    # then for each node in order (0..n_nodes-1):
    #   feat: uint8, thresh: uint8, left: int32, right: int32, leaf: uint8
    n_nodes = len(nodes)
    magic = 0x54524545
    out = struct.pack("<II", magic, n_nodes)
    for node in nodes:
        out += struct.pack("<BBiiB", node["feat"], node["thresh"], node["left"], node["right"], node["leaf"])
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = w[0] | w[1]<<8 | w[2]<<16 | (uint32_t)w[3]<<24;
    uint32_t n_nodes = w[4] | w[5]<<8 | w[6]<<16 | (uint32_t)w[7]<<24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    long expected = 8 + 11L * n_nodes;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const unsigned char *feat = w + 8;
    const unsigned char *thresh = feat + n_nodes;
    const int32_t *left = (const int32_t *)(thresh + n_nodes);
    const int32_t *right = left + n_nodes;
    const unsigned char *leaf = (const unsigned char *)(right + n_nodes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        uint32_t idx = 0;
        while (1) {
            unsigned char f = feat[idx];
            if (f == 255) { put_rec(stdout, &leaf[idx], 1); break; }
            unsigned char t = thresh[idx];
            if (xi[f] <= t) idx = (uint32_t)left[idx];
            else idx = (uint32_t)right[idx];
        }
    }
    return 0;
}
```