```hypothesis
We propose a random forest family "label-rf" with 10 trees of max depth 10, using bootstrap sampling and random feature subsets (sqrt(64)=8). Random forests handle non-linear interactions in the 8x8 pixel data well and are fast at inference (only a few dozen integer comparisons per tree). If dev accuracy does not exceed label-linear (0.9613), the model fails to justify its added complexity.
```

```python
import json, struct, sys
import numpy as np

# Hyperparameters (fixed, no tuning)
N_TREES = 10
MAX_DEPTH = 10
MIN_LEAF = 5
FEATURE_SUBSET = 8
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def build_tree(X, y, depth, rng):
    n, d = X.shape
    counts = np.bincount(y, minlength=10)
    # Stopping conditions
    if depth >= MAX_DEPTH or n < MIN_LEAF or np.max(counts) == n:
        return {"leaf": True, "counts": counts}
    # Choose random subset of features
    features = rng.choice(d, size=min(FEATURE_SUBSET, d), replace=False)
    best_gini = float('inf')
    best_feat = -1
    best_thresh = -1
    best_left_mask = None
    for feat in features:
        vals = X[:, feat]
        unique = np.unique(vals)
        if len(unique) <= 1:
            continue
        thresholds = (unique[:-1] + unique[1:]) / 2.0
        for thresh in thresholds:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            left_counts = np.bincount(y[left_mask], minlength=10)
            right_counts = np.bincount(y[right_mask], minlength=10)
            g = (left_mask.sum() * gini(left_counts) + right_mask.sum() * gini(right_counts)) / n
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = thresh
                best_left_mask = left_mask
    if best_feat == -1:
        return {"leaf": True, "counts": counts}
    left_tree = build_tree(X[best_left_mask], y[best_left_mask], depth+1, rng)
    right_tree = build_tree(X[~best_left_mask], y[~best_left_mask], depth+1, rng)
    return {"leaf": False, "feat": best_feat, "thresh": best_thresh, "left": left_tree, "right": right_tree}

def serialize_tree_rec(tree, nodes_list):
    idx = len(nodes_list)
    if tree["leaf"]:
        nodes_list.append({"leaf": True, "counts": tree["counts"]})
    else:
        nodes_list.append({"leaf": False, "feat": tree["feat"], "thresh": tree["thresh"], "left": None, "right": None})
        left_idx = serialize_tree_rec(tree["left"], nodes_list)
        right_idx = serialize_tree_rec(tree["right"], nodes_list)
        nodes_list[idx]["left"] = left_idx
        nodes_list[idx]["right"] = right_idx
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    
    trees = []
    for t in range(N_TREES):
        idx = rng.integers(0, len(X), size=len(X))
        X_boot = X[idx]
        y_boot = y[idx]
        tree = build_tree(X_boot, y_boot, 0, rng)
        trees.append(tree)
    
    all_trees_nodes = []
    for tree in trees:
        nodes_list = []
        serialize_tree_rec(tree, nodes_list)
        all_trees_nodes.append(nodes_list)
    
    # Write weights.bin
    buf = bytearray()
    # Header: magic, n_trees, n_features, n_classes
    buf += struct.pack("<4i", 0x52465354, N_TREES, d, C)
    for nodes in all_trees_nodes:
        buf += struct.pack("<i", len(nodes))
        for node in nodes:
            if node["leaf"]:
                buf += b'\x01'
                for c in node["counts"]:
                    buf += struct.pack("<I", int(c))
            else:
                buf += b'\x00'
                buf += struct.pack("<BfII", node["feat"], node["thresh"], node["left"], node["right"])
    open(sys.argv[4], "wb").write(buf)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    uint8_t is_leaf;
    uint8_t feat;
    float thresh;
    uint32_t left;
    uint32_t right;
    uint32_t counts[10];
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    if (hd[0] != 0x52465354) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int n_trees = hd[1];
    int n_features = hd[2];
    int n_classes = hd[3];
    if (n_features != 64 || n_classes != 10 || n_trees <= 0) { fprintf(stderr, "bad weights: header\n"); return 3; }
    
    unsigned char *ptr = w + 16;
    long w_end = nw;
    
    Node **trees = malloc(n_trees * sizeof(Node*));
    int *tree_nnodes = malloc(n_trees * sizeof(int));
    
    for (int t = 0; t < n_trees; t++) {
        if (ptr + 4 > w + w_end) { fprintf(stderr, "bad weights: tree header\n"); return 3; }
        int nnodes = *(int32_t*)ptr; ptr += 4;
        if (nnodes <= 0) { fprintf(stderr, "bad weights: zero nodes\n"); return 3; }
        tree_nnodes[t] = nnodes;
        trees[t] = malloc(nnodes * sizeof(Node));
        for (int i = 0; i < nnodes; i++) {
            if (ptr + 1 > w + w_end) { fprintf(stderr, "bad weights: node is_leaf\n"); return 3; }
            uint8_t is_leaf = *ptr++; 
            trees[t][i].is_leaf = is_leaf;
            if (is_leaf) {
                if (ptr + 10*4 > w + w_end) { fprintf(stderr, "bad weights: leaf counts\n"); return 3; }
                for (int c = 0; c < 10; c++) {
                    trees[t][i].counts[c] = *(uint32_t*)ptr; ptr += 4;
                }
                trees[t][i].feat = 0; trees[t][i].thresh = 0; trees[t][i].left = 0; trees[t][i].right = 0;
            } else {
                if (ptr + 1 + 4 + 4 + 4 > w + w_end) { fprintf(stderr, "bad weights: internal node\n"); return 3; }
                trees[t][i].feat = *ptr++;
                trees[t][i].thresh = *(float*)ptr; ptr += 4;
                trees[t][i].left = *(uint32_t*)ptr; ptr += 4;
                trees[t][i].right = *(uint32_t*)ptr; ptr += 4;
                for (int c = 0; c < 10; c++) trees[t][i].counts[c] = 0;
            }
        }
    }
    if (ptr != w + w_end) { fprintf(stderr, "bad weights: extra bytes\n"); return 3; }
    
    uint32_t acc[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        memset(acc, 0, sizeof(acc));
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *node = &trees[t][node_idx];
                if (node->is_leaf) {
                    for (int c = 0; c < 10; c++) acc[c] += node->counts[c];
                    break;
                } else {
                    float val = xi[node->feat];
                    if (val <= node->thresh) node_idx = node->left;
                    else node_idx = node->right;
                }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```