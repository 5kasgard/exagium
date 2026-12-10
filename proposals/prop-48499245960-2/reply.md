```hypothesis
A single CART decision tree (max_depth=8, min_samples_leaf=20) on raw byte features.
The Adult data is already quantile-binned (ordinal) or index-encoded (categorical), so axis-aligned splits
capture non-linearities that a linear model misses. Inference is a few branch predictions per item, far cheaper
than label-mlp16. If dev accuracy < 0.855 the model is too weak for this task.
```
```python
"""CART decision tree for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 8
MIN_LEAF = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, rng):
    n, d = X.shape
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)
    for j in range(d):
        vals = X[:, j]
        for t in range(255):  # split: feature <= t
            mask = vals <= t
            nl, nr = mask.sum(), (~mask).sum()
            if nl < MIN_LEAF or nr < MIN_LEAF:
                continue
            gain = parent_gini - (nl/n)*gini(y[mask]) - (nr/n)*gini(y[~mask])
            if gain > best_gain + 1e-12:
                best_gain, best_feat, best_thresh = gain, j, t
    return best_feat, best_thresh, best_gain

def build_tree(X, y, depth, rng, nodes, node_idx):
    if depth >= MAX_DEPTH or len(y) < 2*MIN_LEAF or gini(y) == 0.0:
        # leaf
        cls = int(np.bincount(y).argmax())
        nodes.append((255, cls, 0xFFFF, 0xFFFF, cls))
        return node_idx
    feat, thresh, gain = best_split(X, y, rng)
    if feat == -1 or gain <= 1e-12:
        cls = int(np.bincount(y).argmax())
        nodes.append((255, cls, 0xFFFF, 0xFFFF, cls))
        return node_idx
    mask = X[:, feat] <= thresh
    left_idx = len(nodes)
    nodes.append((0, 0, 0, 0, 0))  # placeholder
    left_idx = build_tree(X[mask], y[mask], depth+1, rng, nodes, left_idx)
    right_idx = len(nodes)
    nodes.append((0, 0, 0, 0, 0))
    right_idx = build_tree(X[~mask], y[~mask], depth+1, rng, nodes, right_idx)
    # fill this node
    nodes[node_idx] = (feat, thresh, left_idx, right_idx, 0)
    return node_idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    # deterministic tie-breaking: shuffle once with fixed seed
    order = rng.permutation(len(X))
    X, y = X[order], y[order]

    nodes = []
    build_tree(X, y, 0, rng, nodes, 0)

    # pack: magic, num_nodes, then per node: feat(u8), thresh(u8), left(u16), right(u16), leaf_class(u8), pad(u8)
    magic = 0x43415254  # "CART"
    num_nodes = len(nodes)
    out = struct.pack("<II", magic, num_nodes)
    for feat, thresh, left, right, leaf_cls in nodes:
        out += struct.pack("<BBHHBB", feat, thresh, left, right, leaf_cls, 0)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* CART decision tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class.
 * Weights format: uint32 magic=0x43415254, uint32 num_nodes,
 *   then per node: u8 feat (255=leaf), u8 thresh, u16 left, u16 right, u8 leaf_class, u8 pad. */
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
    uint8_t thresh;
    uint16_t left;
    uint16_t right;
    uint8_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    uint32_t num_nodes = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    if (magic != 0x43415254 || nw != 8 + num_nodes * 6) { fprintf(stderr, "bad weights\n"); return 3; }
    Node *nodes = (Node *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)nodes[0].feat + 1) {} // dummy use to silence unused warning
        uint32_t idx = 0;
        while (1) {
            Node nd = nodes[idx];
            if (nd.feat == 255) { put_rec(stdout, &nd.leaf_class, 1); break; }
            if (xi[nd.feat] <= nd.thresh) idx = nd.left;
            else idx = nd.right;
        }
    }
    return 0;
}
```