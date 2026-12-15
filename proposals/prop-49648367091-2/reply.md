```hypothesis
Family: label-dtree (deterministic decision tree ensemble). The Adult dataset has 14 features (6 ordinal, 8 categorical) already binned to 0-255. A small ensemble of shallow trees (depth ≤ 10) with bootstrap sampling and deterministic split selection (feature order, threshold order) should capture non-linear interactions better than linear models while keeping inference extremely fast (a few dozen integer comparisons per tree). We expect dev accuracy ≥ 0.855 (beating label-linear's 0.8524) with Ir/item well below label-gbdt's 7570. Failure would be dev accuracy ≤ 0.852 or Ir/item > 2000.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
N_TREES = 5
MAX_DEPTH = 10
MIN_LEAF = 10
SAMPLES_PER_TREE = 1.0  # bootstrap fraction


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
    best_gain = -1.0
    best_feat = 0
    best_thresh = 0
    parent_gini = gini(y)
    for feat in range(d):
        vals = X[:, feat]
        # thresholds from 0 to 254 (split <= thresh vs > thresh)
        for thresh in range(255):
            left = vals <= thresh
            right = ~left
            if left.sum() < MIN_LEAF or right.sum() < MIN_LEAF:
                continue
            gain = parent_gini - (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gain


def build_tree(X, y, depth, rng):
    n = len(y)
    if depth >= MAX_DEPTH or n < MIN_LEAF or len(np.unique(y)) == 1:
        # leaf: store class probabilities
        counts = np.bincount(y, minlength=2)
        prob = counts.astype(np.float32) / n
        return {'leaf': True, 'prob': prob}
    feat, thresh, gain = best_split(X, y, rng)
    if gain <= 1e-12:
        counts = np.bincount(y, minlength=2)
        prob = counts.astype(np.float32) / n
        return {'leaf': True, 'prob': prob}
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth + 1, rng)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, rng)
    return {'leaf': False, 'feat': feat, 'thresh': thresh, 'left': left, 'right': right}


def tree_to_arrays(node, nodes, feat_arr, thresh_arr, left_arr, right_arr, prob0_arr, prob1_arr):
    idx = len(nodes)
    nodes.append(node)
    if node['leaf']:
        feat_arr.append(0)
        thresh_arr.append(0)
        left_arr.append(-1)
        right_arr.append(-1)
        prob0_arr.append(node['prob'][0])
        prob1_arr.append(node['prob'][1])
    else:
        feat_arr.append(node['feat'])
        thresh_arr.append(node['thresh'])
        left_idx = tree_to_arrays(node['left'], nodes, feat_arr, thresh_arr, left_arr, right_arr, prob0_arr, prob1_arr)
        right_idx = tree_to_arrays(node['right'], nodes, feat_arr, thresh_arr, left_arr, right_arr, prob0_arr, prob1_arr)
        left_arr.append(left_idx)
        right_arr.append(right_idx)
        prob0_arr.append(0.0)
        prob1_arr.append(0.0)
    return idx


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 14

    rng = np.random.default_rng(SEED)
    all_trees = []
    for t in range(N_TREES):
        # bootstrap sample
        tree_rng = np.random.default_rng(SEED + t + 1)
        idx = tree_rng.choice(n, size=int(n * SAMPLES_PER_TREE), replace=True)
        Xb, yb = X[idx], y[idx]
        tree = build_tree(Xb, yb, 0, tree_rng)
        all_trees.append(tree)

    # serialize
    # magic: 0x44545245 ('DTRE'), version=1, n_trees, n_features, max_depth, min_leaf
    header = struct.pack("<6I", 0x44545245, 1, N_TREES, d, MAX_DEPTH, MIN_LEAF)
    out = bytearray(header)
    for tree in all_trees:
        nodes, feats, threshs, lefts, rights, prob0s, prob1s = [], [], [], [], [], [], []
        tree_to_arrays(tree, nodes, feats, threshs, lefts, rights, prob0s, prob1s)
        n_nodes = len(nodes)
        out += struct.pack("<I", n_nodes)
        for i in range(n_nodes):
            out += struct.pack("<BBBbii", 1 if nodes[i].get('leaf', False) else 0,
                               feats[i], threshs[i], 0, lefts[i], rights[i])
            out += struct.pack("<ff", prob0s[i], prob1s[i])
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
    int8_t pad;
    int32_t left;
    int32_t right;
    float prob0;
    float prob1;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x44545245) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t version = hdr[1], n_trees = hdr[2], n_feats = hdr[3], max_depth = hdr[4], min_leaf = hdr[5];
    if (version != 1 || n_feats != 14 || n_trees == 0) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const unsigned char *ptr = wb + 24;
    const unsigned char *end = wb + nw;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_feats) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_feats); return 3; }

        float sum0 = 0.0f, sum1 = 0.0f;
        for (uint32_t t = 0; t < n_trees; t++) {
            if (ptr + 4 > end) { fprintf(stderr, "truncated tree count\n"); return 3; }
            uint32_t n_nodes = *(const uint32_t *)ptr; ptr += 4;
            const Node *nodes = (const Node *)ptr; ptr += n_nodes * sizeof(Node);
            if (ptr > end) { fprintf(stderr, "truncated tree nodes\n"); return 3; }

            int idx = 0;
            while (1) {
                const Node *nd = &nodes[idx];
                if (nd->is_leaf) {
                    sum0 += nd->prob0;
                    sum1 += nd->prob1;
                    break;
                }
                uint8_t val = xi[nd->feat];
                idx = (val <= nd->thresh) ? nd->left : nd->right;
                if (idx < 0 || idx >= (int)n_nodes) { fprintf(stderr, "bad child index\n"); return 3; }
            }
        }
        unsigned char best = (sum1 > sum0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```