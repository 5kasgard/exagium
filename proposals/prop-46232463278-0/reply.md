```hypothesis
Family: label-rf (Random Forest on raw byte features).  
Why: The adult task has mixed ordinal/categorical features already quantized to 0–255. A random forest of shallow trees can capture non‑linear interactions that a linear model misses, while remaining extremely fast at inference (only a few dozen integer comparisons per tree). Training is deterministic (fixed seeds, bootstrap sampling) and fits easily in the time/memory budget.  
Failure signal: If dev accuracy ≤ 0.8524 (label‑linear) or inference cost exceeds label‑linear by >2×, the family does not meet its goal.
```

```python
"""label-rf: Random Forest for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports a forest of binary decision trees that split on raw byte values (feature <= threshold)."""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on the tuning split: last 20% of train.in)
N_TREES = 20
MAX_DEPTH = 10
MIN_SAMPLES_LEAF = 5
MIN_SAMPLES_SPLIT = 10
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini_impurity(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)

def build_tree(X, y, indices, rng, depth=0):
    n = len(indices)
    n_classes = 2
    # Leaf statistics
    class_counts = np.bincount(y[indices], minlength=n_classes)
    best_gini = gini_impurity(class_counts)
    best_feature = -1
    best_threshold = -1
    best_left = None
    best_right = None

    if depth < MAX_DEPTH and n >= MIN_SAMPLES_SPLIT:
        # Try all features and thresholds
        for feat in range(X.shape[1]):
            # Histogram of class counts per value (0..255)
            hist = np.zeros((256, n_classes), dtype=np.int32)
            vals = X[indices, feat]
            for v, c in zip(vals, y[indices]):
                hist[v, c] += 1
            # Cumulative sums for thresholds 0..254
            left_counts = np.zeros(n_classes, dtype=np.int32)
            right_counts = class_counts.copy()
            for thresh in range(255):
                left_counts += hist[thresh]
                right_counts -= hist[thresh]
                left_total = left_counts.sum()
                right_total = right_counts.sum()
                if left_total < MIN_SAMPLES_LEAF or right_total < MIN_SAMPLES_LEAF:
                    continue
                gini = (left_total * gini_impurity(left_counts) +
                        right_total * gini_impurity(right_counts)) / n
                if gini < best_gini:
                    best_gini = gini
                    best_feature = feat
                    best_threshold = thresh
    if best_feature == -1:
        # Leaf node
        probs = class_counts.astype(np.float32) / max(1, n)
        return {'leaf': True, 'probs': probs, 'n': n}
    else:
        # Split
        left_idx = indices[X[indices, best_feature] <= best_threshold]
        right_idx = indices[X[indices, best_feature] > best_threshold]
        left = build_tree(X, y, left_idx, rng, depth + 1)
        right = build_tree(X, y, right_idx, rng, depth + 1)
        return {'leaf': False, 'feature': best_feature, 'threshold': best_threshold,
                'left': left, 'right': right}

def serialize_tree(node, nodes_list):
    """Flattens tree into a list of nodes in BFS order, returns index of root."""
    # We'll do BFS to assign indices
    queue = [(node, -1, -1)]  # (node, parent_idx, is_left)
    while queue:
        node, parent_idx, is_left = queue.pop(0)
        idx = len(nodes_list)
        if parent_idx >= 0:
            if is_left:
                nodes_list[parent_idx]['left_idx'] = idx
            else:
                nodes_list[parent_idx]['right_idx'] = idx
        if node['leaf']:
            nodes_list.append({'leaf': True, 'probs': node['probs']})
        else:
            nodes_list.append({'leaf': False, 'feature': node['feature'],
                               'threshold': node['threshold'], 'left_idx': -1, 'right_idx': -1})
            queue.append((node['left'], idx, True))
            queue.append((node['right'], idx, False))
    return 0  # root is always at index 0

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n, d = X.shape
    assert d == 14
    assert card["classes"] == 2

    rng = np.random.default_rng(SEED)
    all_trees_nodes = []
    tree_node_counts = []

    for t in range(N_TREES):
        # Bootstrap sample
        tree_rng = np.random.default_rng(SEED + t + 1)
        boot_idx = tree_rng.choice(n, size=n, replace=True)
        tree = build_tree(X, y, boot_idx, tree_rng)
        nodes = []
        serialize_tree(tree, nodes)
        all_trees_nodes.append(nodes)
        tree_node_counts.append(len(nodes))

    # Write weights.bin
    # Magic: 0x52463100 ('RF10')
    # Header: n_trees (i4), max_depth (i4), n_features (i4), n_classes (i4)
    # Then for each tree: n_nodes (i4), then each node:
    #   leaf (u1), if leaf: prob0 (f4), prob1 (f4)
    #   else: feature (u1), threshold (u1), left_idx (i4), right_idx (i4)
    out = bytearray()
    out += struct.pack("<Iiiii", 0x52463100, N_TREES, MAX_DEPTH, d, 2)
    for nodes in all_trees_nodes:
        out += struct.pack("<i", len(nodes))
        for node in nodes:
            if node['leaf']:
                out += struct.pack("<Bff", 1, node['probs'][0], node['probs'][1])
            else:
                out += struct.pack("<BBii", 0, node['feature'], node['threshold'],
                                   node['left_idx'], node['right_idx'])
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Each input record is 14 bytes; output is one byte (class index). */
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
    uint8_t leaf;
    union {
        struct { float prob0, prob1; } leaf;
        struct { uint8_t feature, threshold; int32_t left, right; } split;
    } u;
} Node;

typedef struct {
    int32_t n_nodes;
    Node *nodes;
} Tree;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x52463100) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int n_trees = hd[0], max_depth = hd[1], n_features = hd[2], n_classes = hd[3];
    if (n_trees <= 0 || n_features != 14 || n_classes != 2) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *p = wb + 20;
    long remaining = nw - 20;
    Tree *trees = malloc(n_trees * sizeof(Tree));
    for (int t = 0; t < n_trees; t++) {
        if (remaining < 4) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t n_nodes = *(int32_t *)p; p += 4; remaining -= 4;
        if (remaining < (long)n_nodes * 11) { fprintf(stderr, "truncated weights\n"); return 3; } // max node size 11
        trees[t].n_nodes = n_nodes;
        trees[t].nodes = malloc(n_nodes * sizeof(Node));
        for (int i = 0; i < n_nodes; i++) {
            uint8_t leaf = *p++; remaining--;
            trees[t].nodes[i].leaf = leaf;
            if (leaf) {
                if (remaining < 8) { fprintf(stderr, "truncated weights\n"); return 3; }
                trees[t].nodes[i].u.leaf.prob0 = *(float *)p; p += 4;
                trees[t].nodes[i].u.leaf.prob1 = *(float *)p; p += 4;
                remaining -= 8;
            } else {
                if (remaining < 10) { fprintf(stderr, "truncated weights\n"); return 3; }
                trees[t].nodes[i].u.split.feature = *p++;
                trees[t].nodes[i].u.split.threshold = *p++;
                trees[t].nodes[i].u.split.left = *(int32_t *)p; p += 4;
                trees[t].nodes[i].u.split.right = *(int32_t *)p; p += 4;
                remaining -= 10;
            }
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float prob[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        prob[0] = prob[1] = 0.0f;
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *nd = &trees[t].nodes[node_idx];
                if (nd->leaf) {
                    prob[0] += nd->u.leaf.prob0;
                    prob[1] += nd->u.leaf.prob1;
                    break;
                } else {
                    uint8_t feat = nd->u.split.feature;
                    uint8_t thresh = nd->u.split.threshold;
                    if (xi[feat] <= thresh) node_idx = nd->u.split.left;
                    else node_idx = nd->u.split.right;
                }
            }
        }
        unsigned char best = (prob[1] > prob[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```