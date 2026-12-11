```hypothesis
Family: label-tree1 (single histogram-based decision tree, max depth 6). Why: Adult has 14 mixed-type features where pairwise interactions (e.g., education × occupation, capital-gain × hours) matter; a single depth-6 tree captures these non-linearities with ~63 leaves while inference is just 6 byte comparisons per item. Deterministic greedy split-finding on training histograms (256 bins per feature) ensures reproducibility. Failure: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000.
```

```python
"""label-tree1: single histogram-based decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Builds a depth-limited tree using
Gini impurity on per-feature histograms (256 bins). Exports compact tree."""
import json, struct, sys
import numpy as np

MAX_DEPTH = 6
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(hist_left, hist_right, total_left, total_right):
    """Gini impurity for a split given class histograms."""
    if total_left == 0 or total_right == 0:
        return 1.0
    gini_left = 1.0 - sum((c / total_left) ** 2 for c in hist_left)
    gini_right = 1.0 - sum((c / total_right) ** 2 for c in hist_right)
    return (total_left * gini_left + total_right * gini_right) / (total_left + total_right)

def build_tree(X, y, feature_types, depth=0):
    """Recursively build tree. Returns (nodes, leaf_classes)."""
    n, d = X.shape
    classes = np.unique(y)
    if len(classes) == 1 or depth >= MAX_DEPTH or n < 10:
        # Leaf: majority class
        leaf_class = int(np.bincount(y).argmax())
        return [], [leaf_class]

    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    best_left_idx = None
    best_right_idx = None

    # Try each feature
    for j in range(d):
        # Build histogram: 256 bins × 2 classes
        hist = np.zeros((256, 2), dtype=np.int32)
        for i in range(n):
            hist[X[i, j], y[i]] += 1
        
        total_hist = hist.sum(axis=1)
        cum_left = np.zeros(2, dtype=np.int32)
        cum_right = hist.sum(axis=0).astype(np.int32)
        
        # Try thresholds 0..254 (split between bin and bin+1)
        for t in range(255):
            cum_left += hist[t]
            cum_right -= hist[t]
            tl = cum_left.sum()
            tr = cum_right.sum()
            if tl == 0 or tr == 0:
                continue
            g = gini(cum_left, cum_right, tl, tr)
            if g < best_gini:
                best_gini = g
                best_feat = j
                best_thresh = t
                best_left_idx = cum_left.copy()
                best_right_idx = cum_right.copy()

    if best_feat == -1:
        leaf_class = int(np.bincount(y).argmax())
        return [], [leaf_class]

    # Split data
    left_mask = X[:, best_feat] <= best_thresh
    right_mask = ~left_mask

    left_nodes, left_leaves = build_tree(X[left_mask], y[left_mask], feature_types, depth + 1)
    right_nodes, right_leaves = build_tree(X[right_mask], y[right_mask], feature_types, depth + 1)

    # Node: feature, threshold, left_offset, right_offset
    # Offsets are indices into the combined nodes array
    left_start = len(left_nodes)
    right_start = left_start + len(left_nodes) + 1  # +1 for this node
    
    this_node = (best_feat, best_thresh, left_start, right_start)
    return [this_node] + left_nodes + right_nodes, left_leaves + right_leaves

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    feature_types = card["input"]["types"]

    # Deterministic shuffle for tie-breaking consistency
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(X))
    X, y = X[order], y[order]

    nodes, leaf_classes = build_tree(X, y, feature_types)

    # Pack weights: magic, d, num_nodes, num_leaves, then nodes, then leaf_classes
    # Node: uint8 feat, uint8 thresh, int32 left, int32 right (12 bytes, padded to 12)
    # Leaf: uint8 class
    magic = 0x54524531  # "TRE1"
    num_nodes = len(nodes)
    num_leaves = len(leaf_classes)
    
    out = struct.pack("<4i", magic, d, num_nodes, num_leaves)
    for feat, thresh, left, right in nodes:
        out += struct.pack("<BBii", feat, thresh, left, right)
    out += np.array(leaf_classes, dtype=np.uint8).tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree1 inference: ./infer weights.bin in.rec N
 * Single decision tree, max depth 6. Each input record is d bytes.
 * Output: one byte class per record (4-byte LE length + byte). */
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

typedef struct { uint8_t feat, thresh; int32_t left, right; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x54524531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], num_nodes = hdr[2], num_leaves = hdr[3];
    if (num_nodes < 0 || num_leaves < 1) { fprintf(stderr, "bad counts\n"); return 3; }
    size_t expected = 16 + (size_t)num_nodes * 12 + (size_t)num_leaves;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    Node *nodes = (Node *)(wb + 16);
    uint8_t *leaves = wb + 16 + num_nodes * 12;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (node_idx >= 0 && node_idx < num_nodes) {
            Node nd = nodes[node_idx];
            uint8_t val = xi[nd.feat];
            node_idx = (val <= nd.thresh) ? nd.left : nd.right;
        }
        if (node_idx < 0 || node_idx >= num_leaves) { fprintf(stderr, "bad leaf index %d\n", node_idx); return 3; }
        unsigned char cls = leaves[node_idx];
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```