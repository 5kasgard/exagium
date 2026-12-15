```hypothesis
Family: label-tree (single CART decision tree, max depth tuned on validation split).
Why: Trees capture feature interactions that linear models miss; Adult has known interactions (e.g., education×occupation). A single shallow tree (depth 6–10) has O(depth) inference cost—far fewer instructions than MLP/GBDT—while often beating linear accuracy on tabular data.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 719, the family does not improve the Pareto frontier.
```
```python
"""label-tree: single CART decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Tuning: last 20% of train.in chooses max_depth.
Weights format (little-endian):
  uint32 magic=0x54524545 ("TREE")
  uint8  d (input bytes)
  uint8  max_depth
  uint32 n_nodes
  uint8  feature_idx[n_nodes]
  uint8  threshold[n_nodes]
  int32  left_child[n_nodes]   (-1 for leaf)
  int32  right_child[n_nodes]  (-1 for leaf)
  uint8  leaf_class[n_nodes]   (valid only if left_child==-1)
"""
import json, struct, sys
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
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, rng):
    n, d = X.shape
    best_gini = 1.0
    best_j = 0
    best_t = 0
    parent_gini = gini(y)
    for j in range(d):
        vals = X[:, j]
        # try thresholds 0..254 (split: <=t goes left)
        for t in range(255):
            mask = vals <= t
            if mask.all() or (~mask).all():
                continue
            n_left = mask.sum()
            n_right = n - n_left
            g = (n_left * gini(y[mask]) + n_right * gini(y[~mask])) / n
            if g < best_gini:
                best_gini = g
                best_j = j
                best_t = t
    if best_gini >= parent_gini - 1e-12:
        return None, None, None
    return best_j, best_t, best_gini

def build_tree(X, y, depth, max_depth, rng, nodes_f, nodes_t, nodes_l, nodes_r, nodes_c):
    idx = len(nodes_f)
    nodes_f.append(0); nodes_t.append(0); nodes_l.append(-1); nodes_r.append(-1); nodes_c.append(0)
    if depth >= max_depth or len(np.unique(y)) == 1:
        nodes_c[idx] = np.bincount(y).argmax()
        return idx
    j, t, _ = best_split(X, y, rng)
    if j is None:
        nodes_c[idx] = np.bincount(y).argmax()
        return idx
    nodes_f[idx] = j
    nodes_t[idx] = t
    mask = X[:, j] <= t
    nodes_l[idx] = build_tree(X[mask], y[mask], depth + 1, max_depth, rng, nodes_f, nodes_t, nodes_l, nodes_r, nodes_c)
    nodes_r[idx] = build_tree(X[~mask], y[~mask], depth + 1, max_depth, rng, nodes_f, nodes_t, nodes_l, nodes_r, nodes_c)
    return idx

def predict_tree(X, nodes_f, nodes_t, nodes_l, nodes_r, nodes_c):
    n = X.shape[0]
    out = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        node = 0
        while nodes_l[node] != -1:
            if X[i, nodes_f[node]] <= nodes_t[node]:
                node = nodes_l[node]
            else:
                node = nodes_r[node]
        out[i] = nodes_c[node]
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_depth = 6
    best_acc = 0.0
    for max_depth in range(3, 16):
        nodes_f, nodes_t, nodes_l, nodes_r, nodes_c = [], [], [], [], []
        build_tree(X_train, y_train, 0, max_depth, rng, nodes_f, nodes_t, nodes_l, nodes_r, nodes_c)
        pred = predict_tree(X_val, nodes_f, nodes_t, nodes_l, nodes_r, nodes_c)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_depth = max_depth

    # retrain on all data
    nodes_f, nodes_t, nodes_l, nodes_r, nodes_c = [], [], [], [], []
    build_tree(X, y, 0, best_depth, rng, nodes_f, nodes_t, nodes_l, nodes_r, nodes_c)

    d = X.shape[1]
    n_nodes = len(nodes_f)
    out = struct.pack("<I BB I", 0x54524545, d, best_depth, n_nodes)
    out += np.array(nodes_f, dtype=np.uint8).tobytes()
    out += np.array(nodes_t, dtype=np.uint8).tobytes()
    out += np.array(nodes_l, dtype=np.int32).tobytes()
    out += np.array(nodes_r, dtype=np.int32).tobytes()
    out += np.array(nodes_c, dtype=np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (matches training). Output: 1 byte class.
 * Weights format: see train.py. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint8_t d = wb[4];
    uint8_t max_depth = wb[5];
    uint32_t n_nodes = wb[6] | wb[7] << 8 | wb[8] << 16 | (uint32_t)wb[9] << 24;
    size_t expected = 10 + (size_t)n_nodes * (1 + 1 + 4 + 4 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const uint8_t *feature_idx = wb + 10;
    const uint8_t *threshold = feature_idx + n_nodes;
    const int32_t *left_child = (const int32_t *)(threshold + n_nodes);
    const int32_t *right_child = left_child + n_nodes;
    const uint8_t *leaf_class = (const uint8_t *)(right_child + n_nodes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        uint32_t node = 0;
        while (left_child[node] != -1) {
            if (xi[feature_idx[node]] <= threshold[node])
                node = (uint32_t)left_child[node];
            else
                node = (uint32_t)right_child[node];
        }
        unsigned char cls = leaf_class[node];
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```