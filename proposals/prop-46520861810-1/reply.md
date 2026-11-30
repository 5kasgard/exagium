```hypothesis
Family: label-rf (Random Forest). Optdigits has 64 ordinal pixel features (0–16) where axis-aligned splits work well; bagging reduces variance of deep trees. We train 20 trees, max depth 12, √d=8 random features per split, on z-scored features (like label-linear) with fixed seed for determinism. Inference walks 20 trees (≈200 node visits/item), majority-votes. Expected dev accuracy >97% (beats label-linear 96.13%, approaches label-gbdt 97.91%) at ~2k Ir/item (well below gbdt's 41k). Failure: dev accuracy ≤96.5%.
```
```python
"""label-rf: Random Forest for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic 0x52463100, d, n_trees, n_classes, max_depth;
tree_starts[n_trees] (uint32), tree_sizes[n_trees] (uint32);
nodes: each 12 bytes (uint8 feat, uint8 thresh, int16 left, int16 right, uint8 leaf_class, uint8 pad[3]).
Split: x[feat] <= thresh -> left, else right. Leaf stores majority class (0-9)."""
import json, struct, sys, math, array
import numpy as np

N_TREES = 20
MAX_DEPTH = 12
SEED = 1
MIN_SAMPLES_SPLIT = 5
MIN_SAMPLES_LEAF = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat_idxs, n_classes):
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for f in feat_idxs:
        vals = X[:, f]
        # thresholds are midpoints between unique sorted values
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        threshes = (uniq[:-1] + uniq[1:]) // 2  # integer midpoints
        for t in threshes:
            left = vals <= t
            right = ~left
            if left.sum() < MIN_SAMPLES_LEAF or right.sum() < MIN_SAMPLES_LEAF:
                continue
            g = (left.sum() * gini(y[left], n_classes) + right.sum() * gini(y[right], n_classes)) / len(y)
            if g < best_gini:
                best_gini = g
                best_feat = f
                best_thresh = t
    return best_feat, best_thresh, best_gini

def build_tree(X, y, feat_idxs, depth, n_classes, rng):
    n = len(y)
    if depth >= MAX_DEPTH or n < MIN_SAMPLES_SPLIT or gini(y, n_classes) == 0.0:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        return [(255, 0, -1, -1, leaf_class)]  # feat=255 marks leaf
    # random subset of features
    m = max(1, int(math.sqrt(len(feat_idxs))))
    chosen = rng.choice(feat_idxs, size=m, replace=False)
    feat, thresh, g = best_split(X, y, chosen, n_classes)
    if feat == -1:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        return [(255, 0, -1, -1, leaf_class)]
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_nodes = build_tree(X[left_mask], y[left_mask], feat_idxs, depth+1, n_classes, rng)
    right_nodes = build_tree(X[right_mask], y[right_mask], feat_idxs, depth+1, n_classes, rng)
    # current node + left + right
    left_start = 1
    right_start = 1 + len(left_nodes)
    return [(feat, thresh, left_start, right_start, 0)] + left_nodes + right_nodes

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # z-score per feature (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = ((X.astype(np.float32) - mu) / sd).astype(np.float32)
    # For tree splits, we need thresholds on original scale? But z-scored is continuous.
    # We'll split on z-scored values, but thresholds must be stored as float.
    # However, infer.c expects uint8 threshold. Let's quantize thresholds to uint8 by scaling.
    # Simpler: split on original uint8 values (0-16 for optdigits). The card says ordinal 0..16.
    # Use original X for tree building.
    X_tree = X  # uint8, 0-16

    rng = np.random.default_rng(SEED)
    feat_idxs = np.arange(d, dtype=np.int32)
    trees_nodes = []
    tree_starts = []
    tree_sizes = []

    for t in range(N_TREES):
        # bootstrap sample
        idx = rng.integers(0, n, n)
        Xb = X_tree[idx]
        yb = y[idx]
        nodes = build_tree(Xb, yb, feat_idxs, 0, C, rng)
        tree_starts.append(len(trees_nodes))
        tree_sizes.append(len(nodes))
        trees_nodes.extend(nodes)

    # Pack weights.bin
    # header: magic, d, n_trees, C, max_depth
    # tree_starts (n_trees * uint32)
    # tree_sizes (n_trees * uint32)
    # nodes: each node = uint8 feat, uint8 thresh, int16 left, int16 right, uint8 leaf_class, uint8 pad[3] = 12 bytes
    magic = 0x52463100
    header = struct.pack("<5I", magic, d, N_TREES, C, MAX_DEPTH)
    starts_bytes = struct.pack(f"<{N_TREES}I", *tree_starts)
    sizes_bytes = struct.pack(f"<{N_TREES}I", *tree_sizes)
    nodes_bytes = bytearray()
    for node in trees_nodes:
        feat, thresh, left, right, leaf_class = node
        # feat: 0-63 or 255 for leaf; thresh: 0-16; left/right: -1 or offset; leaf_class: 0-9
        nodes_bytes += struct.pack("<BBhhBBBB", feat, thresh, left, right, leaf_class, 0, 0, 0)
    with open(sys.argv[4], "wb") as f:
        f.write(header + starts_bytes + sizes_bytes + nodes_bytes)

if __name__ == "__main__":
    main()
```
```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Random Forest with majority vote. Weights format per train.py. */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x52463100) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hd[1], n_trees = hd[2], C = hd[3], max_depth = hd[4];
    if (d != 64 || C != 10 || n_trees != 20 || max_depth != 12) {
        fprintf(stderr, "bad weights: unexpected params d=%d C=%d nt=%d md=%d\n", d, C, n_trees, max_depth);
        return 3;
    }
    uint32_t *tree_starts = (uint32_t*)(wb + 20);
    uint32_t *tree_sizes = (uint32_t*)(wb + 20 + 4*n_trees);
    unsigned char *nodes = wb + 20 + 8*n_trees;
    long expected_nodes_bytes = 0;
    for (int t = 0; t < n_trees; t++) expected_nodes_bytes += 12L * tree_sizes[t];
    if (nw != 20 + 8*n_trees + expected_nodes_bytes) {
        fprintf(stderr, "bad weights: size mismatch %ld vs %ld\n", nw, 20 + 8*n_trees + expected_nodes_bytes);
        return 3;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int votes[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(votes));
        for (int t = 0; t < n_trees; t++) {
            uint32_t start = tree_starts[t];
            uint32_t size = tree_sizes[t];
            uint32_t node_idx = 0;
            while (node_idx < size) {
                unsigned char *nd = nodes + 12 * (start + node_idx);
                uint8_t feat = nd[0];
                uint8_t thresh = nd[1];
                int16_t left = *(int16_t*)(nd + 2);
                int16_t right = *(int16_t*)(nd + 4);
                uint8_t leaf_class = nd[6];
                if (feat == 255) {  // leaf
                    votes[leaf_class]++;
                    break;
                }
                if (xi[feat] <= thresh) node_idx = left;
                else node_idx = right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```