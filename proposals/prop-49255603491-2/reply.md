```hypothesis
Family: label-rf (tiny Random Forest with histogram splitting on pre-binned bytes).
Why: Adult's 14 features are already quantized to 256 bins (ordinal=quantiles, categorical=indices), ideal for histogram-based tree splitting. A small forest (10 trees, depth≤10, √d features/split) captures non-linear interactions that linear models miss, while inference is just ~100 byte comparisons — faster than label-linear's 719 Ir/item. Deterministic via fixed seeds; no bootstrap (random subspace only) for simplicity and reproducibility.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference Ir/item ≥ 719.
```

```python
"""label-rf: Tiny Random Forest with histogram splitting on pre-binned byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only. Exports flat node arrays per tree."""
import json, math, struct, sys

import numpy as np

N_TREES = 10
MAX_DEPTH = 10
MIN_LEAF = 5
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(c0, c1):
    n = c0 + c1
    if n == 0:
        return 0.0
    p0 = c0 / n
    return 2.0 * p0 * (1.0 - p0)


def best_split(X_idx, y, feat_idx, n_classes=2):
    """Return (threshold, left_idx, right_idx, best_gini_gain) or None."""
    n = len(X_idx)
    if n < 2 * MIN_LEAF:
        return None
    parent_c = np.bincount(y[X_idx], minlength=n_classes)
    parent_gini = gini_impurity(parent_c[0], parent_c[1])
    # histogram: 256 bins x 2 classes
    hist = np.zeros((256, n_classes), dtype=np.int32)
    for idx in X_idx:
        hist[X[idx, feat_idx], y[idx]] += 1
    best_gain = 0.0
    best_thresh = 0
    left_c0 = left_c1 = 0
    for t in range(255):  # split: <= t goes left
        left_c0 += hist[t, 0]
        left_c1 += hist[t, 1]
        right_c0 = parent_c[0] - left_c0
        right_c1 = parent_c[1] - left_c1
        n_left = left_c0 + left_c1
        n_right = right_c0 + right_c1
        if n_left < MIN_LEAF or n_right < MIN_LEAF:
            continue
        g_left = gini_impurity(left_c0, left_c1)
        g_right = gini_impurity(right_c0, right_c1)
        gain = parent_gini - (n_left * g_left + n_right * g_right) / n
        if gain > best_gain:
            best_gain = gain
            best_thresh = t
    if best_gain <= 1e-9:
        return None
    # partition indices
    left_mask = X[X_idx, feat_idx] <= best_thresh
    left_idx = X_idx[left_mask]
    right_idx = X_idx[~left_mask]
    return best_thresh, left_idx, right_idx, best_gain


def build_tree(X, y, idx, depth, rng, feat_sub):
    n = len(idx)
    c = np.bincount(y[idx], minlength=2)
    # leaf?
    if depth >= MAX_DEPTH or n < MIN_LEAF or c[0] == 0 or c[1] == 0:
        return {"leaf": True, "c0": int(c[0]), "c1": int(c[1])}
    # choose random feature subset
    feats = rng.choice(feat_sub, size=min(len(feat_sub), 4), replace=False)
    best = None
    for f in feats:
        res = best_split(idx, y, f)
        if res and (best is None or res[3] > best[3]):
            best = (f,) + res
    if best is None:
        return {"leaf": True, "c0": int(c[0]), "c1": int(c[1])}
    feat, thresh, left_idx, right_idx, _ = best
    return {
        "leaf": False,
        "feat": int(feat),
        "thresh": int(thresh),
        "left": build_tree(X, y, left_idx, depth + 1, rng, feat_sub),
        "right": build_tree(X, y, right_idx, depth + 1, rng, feat_sub),
    }


def flatten_tree(node, nodes):
    """DFS flatten; returns node index."""
    idx = len(nodes)
    if node["leaf"]:
        nodes.append((1, 0, 0, -1, -1, node["c0"], node["c1"]))
    else:
        left_idx = flatten_tree(node["left"], nodes)
        right_idx = flatten_tree(node["right"], nodes)
        nodes.append((0, node["feat"], node["thresh"], left_idx, right_idx, 0, 0))
    return idx


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 14
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    feat_sub = np.arange(d)
    all_trees_nodes = []
    tree_roots = []

    for t in range(N_TREES):
        # deterministic per-tree seed for feature sampling (no bootstrap)
        tree_rng = np.random.default_rng(SEED + t + 1)
        root = build_tree(X, y, np.arange(n), 0, tree_rng, feat_sub)
        nodes = []
        root_idx = flatten_tree(root, nodes)
        assert root_idx == 0  # root at 0
        tree_roots.append(len(all_trees_nodes))  # offset in flat array
        all_trees_nodes.extend(nodes)

    # serialize: magic, n_trees, d, C, max_depth, min_leaf, then per-tree: n_nodes, then nodes
    # node: is_leaf(u8), feat(u8), thresh(u8), pad(u8), left(i32), right(i32), c0(i32), c1(i32) = 20 bytes
    magic = 0x52463130  # "RF10"
    header = struct.pack("<6I", magic, N_TREES, d, C, MAX_DEPTH, MIN_LEAF)
    body = bytearray()
    for offset in tree_roots:
        # count nodes for this tree (until next tree or end)
        # we stored trees sequentially, so find next tree's offset or end
        pass
    # simpler: store each tree's node count then its nodes
    body = bytearray()
    tree_starts = [0]
    for nodes in []:
        pass
    # Rebuild: we have all_trees_nodes flat but need per-tree boundaries
    # Let's re-flatten per tree
    all_trees_nodes = []
    tree_node_counts = []
    for t in range(N_TREES):
        tree_rng = np.random.default_rng(SEED + t + 1)
        root = build_tree(X, y, np.arange(n), 0, tree_rng, feat_sub)
        nodes = []
        flatten_tree(root, nodes)
        tree_node_counts.append(len(nodes))
        all_trees_nodes.extend(nodes)

    for cnt in tree_node_counts:
        body += struct.pack("<I", cnt)
        for _ in range(cnt):
            pass
    # actually pack nodes
    body = bytearray()
    for cnt in tree_node_counts:
        body += struct.pack("<I", cnt)
    for node in all_trees_nodes:
        is_leaf, feat, thresh, left, right, c0, c1 = node
        body += struct.pack("<BBBbiIII", is_leaf, feat, thresh, 0, left, right, c0, c1)

    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Input: d=14 bytes per record. Output: 1 byte class (0/1). */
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
    uint8_t is_leaf;
    uint8_t feat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
    uint32_t c0;
    uint32_t c1;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52463130) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1], d = hdr[2], C = hdr[3], max_depth = hdr[4], min_leaf = hdr[5];
    if (d != 14 || C != 2 || n_trees == 0 || n_trees > 100) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    uint32_t *p = hdr + 6;  // after header
    uint32_t *tree_node_counts = p;
    p += n_trees;
    Node *nodes = (Node *)p;
    long expected_nodes = 0;
    for (uint32_t t = 0; t < n_trees; t++) expected_nodes += tree_node_counts[t];
    long expected_bytes = 24 + n_trees * 4 + expected_nodes * 20;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    uint32_t tree_start = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        uint32_t votes[2] = {0, 0};
        for (uint32_t t = 0; t < n_trees; t++) {
            uint32_t node_idx = tree_start;
            while (1) {
                Node *nd = &nodes[node_idx];
                if (nd->is_leaf) {
                    if (nd->c0 >= nd->c1) votes[0]++; else votes[1]++;
                    break;
                }
                uint8_t val = xi[nd->feat];
                node_idx = (val <= nd->thresh) ? nd->left : nd->right;
            }
            tree_start += tree_node_counts[t];
        }
        unsigned char best = (votes[1] > votes[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
        tree_start = 0;  // reset for next item
    }
    return 0;
}
```