```hypothesis
Family: label-tree (single greedy decision tree with axis-aligned splits on ordinal pixels).
Why: Optdigits has 64 ordinal pixel features (0–16) where axis-aligned splits naturally capture stroke
patterns; a depth-6 tree has ≤63 decision nodes, giving O(depth) inference faster than linear's O(d·C)
while modeling non-linear boundaries that linear models miss. The greedy build is deterministic,
single-threaded, and fits in <1s.
Failure signal: Dev accuracy ≤0.9613 (label-linear) or Ir/item ≥5059 (label-linear cost).
```
```python
"""label-tree: single greedy decision tree for fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Exports: magic 0x54524545, d, C, node_count,
then per node: int32 feature, int32 threshold (0..255), int32 left, int32 right (leaf: -1),
leaf: uint8 class. Inference walks tree per record."""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 6
MIN_SAMPLES_LEAF = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, rng):
    n, d = X.shape
    best_gain, best_feat, best_thr = -1.0, -1, -1
    parent_gini = gini(y)
    for feat in range(d):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1: continue
        thresholds = (vals[:-1] + vals[1:]) // 2
        for thr in thresholds:
            left = X[:, feat] <= thr
            right = ~left
            if left.sum() < MIN_SAMPLES_LEAF or right.sum() < MIN_SAMPLES_LEAF:
                continue
            gain = parent_gini - (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, feat, thr
    return best_feat, best_thr, best_gain

def build_tree(X, y, depth, rng, nodes):
    if depth >= MAX_DEPTH or len(np.unique(y)) == 1 or len(y) < 2 * MIN_SAMPLES_LEAF:
        cls = int(np.bincount(y).argmax())
        nodes.append((-1, -1, -1, -1, cls))
        return len(nodes) - 1
    feat, thr, gain = best_split(X, y, rng)
    if feat == -1 or gain <= 1e-9:
        cls = int(np.bincount(y).argmax())
        nodes.append((-1, -1, -1, -1, cls))
        return len(nodes) - 1
    left_mask = X[:, feat] <= thr
    right_mask = ~left_mask
    left_idx = build_tree(X[left_mask], y[left_mask], depth + 1, rng, nodes)
    right_idx = build_tree(X[right_mask], y[right_mask], depth + 1, rng, nodes)
    nodes.append((feat, thr, left_idx, right_idx, -1))
    return len(nodes) - 1

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)
    nodes = []
    build_tree(X, y, 0, rng, nodes)
    node_count = len(nodes)
    out = struct.pack("<4i", 0x54524545, d, C, node_count)
    for feat, thr, left, right, cls in nodes:
        out += struct.pack("<4i", feat, thr, left, right)
        out += struct.pack("B", cls if cls >= 0 else 0)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tree: ./infer weights.bin in.rec N
 * Single decision tree, axis-aligned splits on ordinal bytes. */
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
    if (nw < 16 || hd[0] != 0x54524545) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], node_count = hd[3];
    if (d <= 0 || C <= 0 || C > 256 || node_count <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *nodes = hd + 4;
    long expected = 16 + (long)node_count * (4 * 4 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (1) {
            int32_t feat = nodes[node * 5 + 0];
            int32_t thr  = nodes[node * 5 + 1];
            int32_t left = nodes[node * 5 + 2];
            int32_t right= nodes[node * 5 + 3];
            int32_t cls  = nodes[node * 5 + 4];
            if (feat == -1) { put_rec(stdout, (unsigned char*)&cls, 1); break; }
            if (xi[feat] <= (unsigned char)thr) node = left;
            else node = right;
        }
    }
    return 0;
}
```