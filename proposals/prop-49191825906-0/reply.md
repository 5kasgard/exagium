```hypothesis
Family: label-rf (Random Forest with 10 trees, max depth 10, sqrt(64)=8 features per split).
Why: Optdigits pixels are ordinal 0-16 with local correlations; axis-aligned splits capture stroke
patterns well; RF averages 10 deep trees for accuracy > linear (0.9613) while inference is ~100
integer comparisons per sample (<< 5k Ir/item). Failure: dev accuracy ≤ 0.9613 or Ir/item ≥ 10000.
```

```python
"""label-rf: Random Forest for fixed-size byte items (ordinal features).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x52465354, n_trees, max_depth, n_classes, n_features;
per tree: n_nodes, then nodes[feature(int32), thresh(uint8), pad[3], left(int32), right(int32), counts[10](uint32)].
Leaf: feature=-1, left=right=-1, counts valid. Internal: feature>=0, split on x[feature] <= thresh -> left else right."""
import json, math, struct, sys

import numpy as np

N_TREES = 10
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 10
MIN_SAMPLES_LEAF = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(counts):
    n = counts.sum()
    if n == 0: return 0.0
    p = counts / n
    return 1.0 - np.sum(p * p)

def best_split(X, y, n_classes, feature_idxs, rng):
    n, n_features = X.shape
    best_gain = -1.0
    best_f = -1
    best_t = 0
    parent_gini = gini(np.bincount(y, minlength=n_classes))
    for f in feature_idxs:
        vals = X[:, f]
        # thresholds 0..15 (since values 0..16, split <= t)
        for t in range(16):
            mask = vals <= t
            n_left = mask.sum()
            n_right = n - n_left
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            left_counts = np.bincount(y[mask], minlength=n_classes)
            right_counts = np.bincount(y[~mask], minlength=n_classes)
            gain = parent_gini - (n_left * gini(left_counts) + n_right * gini(right_counts)) / n
            if gain > best_gain:
                best_gain = gain
                best_f = f
                best_t = t
    return best_f, best_t, best_gain

def build_tree(X, y, n_classes, n_features, depth, rng):
    n = X.shape[0]
    counts = np.bincount(y, minlength=n_classes).astype(np.uint32)
    # stopping criteria
    if depth >= MAX_DEPTH or n < MIN_SAMPLES_SPLIT or counts.max() == n:
        return np.array([-1, 0, 0, 0, -1, -1] + counts.tolist(), dtype=object)  # placeholder
    # random feature subset
    m = int(math.sqrt(n_features))
    if m == 0: m = 1
    feature_idxs = rng.choice(n_features, size=m, replace=False)
    best_f, best_t, best_gain = best_split(X, y, n_classes, feature_idxs, rng)
    if best_gain <= 0 or best_f == -1:
        return np.array([-1, 0, 0, 0, -1, -1] + counts.tolist(), dtype=object)
    mask = X[:, best_f] <= best_t
    left = build_tree(X[mask], y[mask], n_classes, n_features, depth + 1, rng)
    right = build_tree(X[~mask], y[~mask], n_classes, n_features, depth + 1, rng)
    # flatten: this node + left subtree + right subtree
    # we'll flatten later; for now return structured list
    return [best_f, best_t, left, right]

def flatten_tree(node, nodes_list):
    """Convert nested tree to flat array of nodes (pre-order), return index of this node."""
    if isinstance(node, list):
        f, t, left, right = node
        left_idx = flatten_tree(left, nodes_list)
        right_idx = flatten_tree(right, nodes_list)
        idx = len(nodes_list)
        nodes_list.append((f, t, left_idx, right_idx, None))  # counts None for internal
        return idx
    else:
        # leaf: node is array [-1,0,0,0,-1,-1, c0..c9]
        counts = np.array(node[6:], dtype=np.uint32)
        idx = len(nodes_list)
        nodes_list.append((-1, 0, -1, -1, counts))
        return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    all_trees = []
    for tree_idx in range(N_TREES):
        tree_rng = np.random.default_rng(SEED + tree_idx + 1)
        # bootstrap sample
        idx = tree_rng.choice(n, n, replace=True)
        Xb, yb = X[idx], y[idx]
        nested = build_tree(Xb, yb, C, d, 0, tree_rng)
        flat = []
        flatten_tree(nested, flat)
        all_trees.append(flat)

    # pack weights
    # header: magic, n_trees, max_depth, n_classes, n_features
    out = struct.pack("<5I", 0x52465354, N_TREES, MAX_DEPTH, C, d)
    for flat in all_trees:
        out += struct.pack("<I", len(flat))
        for f, t, left, right, counts in flat:
            if counts is None:
                counts_arr = np.zeros(C, dtype=np.uint32)
            else:
                counts_arr = counts
            out += struct.pack("<i B 3x i i", f, t, left, right) + counts_arr.astype("<u4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Random Forest with fixed-format weights. Each input record is d bytes; output 1 byte class. */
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

typedef struct { int32_t feature; uint8_t thresh; int32_t left; int32_t right; uint32_t counts[10]; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1], max_depth = hdr[2], C = hdr[3], d = hdr[4];
    if (C != 10 || C > 256 || n_trees == 0 || n_trees > 100) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *p = wb + 20;
    unsigned char *end = wb + nw;
    Node **trees = malloc(n_trees * sizeof(Node *));
    uint32_t *n_nodes_arr = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t ti = 0; ti < n_trees; ti++) {
        if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t nn = *(uint32_t *)p; p += 4;
        n_nodes_arr[ti] = nn;
        if (nn == 0 || nn > (1u << (max_depth + 1))) { fprintf(stderr, "bad n_nodes\n"); return 3; }
        size_t need = nn * sizeof(Node);
        if (p + need > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        trees[ti] = (Node *)p;
        p += need;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t votes[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(votes));
        for (uint32_t ti = 0; ti < n_trees; ti++) {
            Node *nodes = trees[ti];
            uint32_t node_idx = 0;
            while (1) {
                Node *nd = &nodes[node_idx];
                if (nd->feature == -1) {
                    for (uint32_t c = 0; c < C; c++) votes[c] += nd->counts[c];
                    break;
                }
                uint8_t val = xi[nd->feature];
                node_idx = (val <= nd->thresh) ? nd->left : nd->right;
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```