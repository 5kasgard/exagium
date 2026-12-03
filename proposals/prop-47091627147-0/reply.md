```hypothesis
Family: label-rf (random forest). The 8x8 optdigits pixels have local spatial structure that linear models miss; a small forest of shallow trees captures pairwise interactions with minimal overhead. Training uses bootstrap samples and random feature subsets (sqrt(64)=8) for diversity, deterministic via fixed seeds. Expect dev accuracy > 0.97 (beating label-linear's 0.9613) at ~15k Ir/item. If accuracy ≤ 0.96, the forest is too weak to justify its cost.
```
```python
"""Random forest for label tasks with fixed-size ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Preprocessing: per-feature z-score (mean, std) on training data.
Forest: n_trees=10, max_depth=10, min_samples_leaf=2, min_samples_split=5,
feature_subsample=8 (sqrt(64)). Bootstrap sampling with replacement.
Exported weights.bin format (little-endian):
  magic (uint32): 0x52464C31 ('RFL1')
  n_features (uint32): 64
  n_classes (uint32): 10
  n_trees (uint32): 10
  per-feature mean (float32[n_features])
  per-feature std  (float32[n_features])
  For each tree:
    n_nodes (uint32)
    For each node (packed as 53 bytes):
      uint8  feature_idx  (0..63 for split, 255 for leaf)
      float32 threshold   (split threshold, 0 for leaf)
      int32   left_child  (index in node array, 0 for leaf)
      int32   right_child (index in node array, 0 for leaf)
      float32 probs[10]   (class probabilities, only used if leaf)
"""
import json, struct, sys
import numpy as np

SEED = 1
N_TREES = 10
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 5
MIN_SAMPLES_LEAF = 2
FEATURE_SUBSAMPLE = 8  # sqrt(64)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)


def best_split(X, y, feature_idxs, n_classes, rng):
    best_gain = -1.0
    best_feat = -1
    best_thresh = 0.0
    parent_gini = gini_impurity(y, n_classes)
    n_samples = len(y)
    for feat in feature_idxs:
        vals = X[:, feat]
        # candidate thresholds: midpoints between unique sorted values
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) * 0.5
        for thresh in thresholds:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            n_left, n_right = left_mask.sum(), right_mask.sum()
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            gain = parent_gini - (n_left / n_samples) * gini_impurity(y[left_mask], n_classes) \
                            - (n_right / n_samples) * gini_impurity(y[right_mask], n_classes)
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gain


def build_tree(X, y, n_classes, depth, rng):
    n_samples = len(y)
    # stopping criteria
    if depth >= MAX_DEPTH or n_samples < MIN_SAMPLES_SPLIT or gini_impurity(y, n_classes) == 0.0:
        probs = np.bincount(y, minlength=n_classes).astype(np.float32) / n_samples
        return [(255, 0.0, 0, 0, probs)]  # leaf node

    # random feature subset
    feature_idxs = rng.choice(X.shape[1], size=FEATURE_SUBSAMPLE, replace=False)
    feat, thresh, gain = best_split(X, y, feature_idxs, n_classes, rng)
    if gain <= 0 or feat == -1:
        probs = np.bincount(y, minlength=n_classes).astype(np.float32) / n_samples
        return [(255, 0.0, 0, 0, probs)]

    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_nodes = build_tree(X[left_mask], y[left_mask], n_classes, depth + 1, rng)
    right_nodes = build_tree(X[right_mask], y[right_mask], n_classes, depth + 1, rng)

    # current node: feature_idx, threshold, left_child_index, right_child_index, dummy probs
    left_child_idx = 1  # next node in flat list
    right_child_idx = 1 + len(left_nodes)
    node = [(feat, thresh, left_child_idx, right_child_idx, np.zeros(n_classes, np.float32))]
    return node + left_nodes + right_nodes


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_samples, n_features = X.shape
    n_classes = card["classes"]

    # z-score per feature
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xz = (X.astype(np.float32) - mean) / std

    rng = np.random.default_rng(SEED)
    trees = []
    for t in range(N_TREES):
        # bootstrap sample
        boot_idx = rng.integers(0, n_samples, n_samples)
        X_boot = Xz[boot_idx]
        y_boot = y[boot_idx]
        # deterministic per-tree seed
        tree_rng = np.random.default_rng(SEED + t + 1)
        tree_nodes = build_tree(X_boot, y_boot, n_classes, 0, tree_rng)
        trees.append(tree_nodes)

    # write weights.bin
    magic = 0x52464C31
    out = struct.pack("<4I", magic, n_features, n_classes, N_TREES)
    out += mean.tobytes() + std.tobytes()
    for tree in trees:
        out += struct.pack("<I", len(tree))
        for node in tree:
            feat, thresh, left, right, probs = node
            out += struct.pack("<Bfii", feat, thresh, left, right)
            out += probs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Random forest inference for label tasks: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8 pixels). Output: one byte class index (0..9).
 * Weights format: see train.py. */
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
    uint8_t feature_idx;   // 0..63 split, 255 leaf
    float threshold;
    int32_t left;
    int32_t right;
    float probs[10];
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hdr = (uint32_t *)wb;
    if (nw < 16 || hdr[0] != 0x52464C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hdr[1], n_classes = hdr[2], n_trees = hdr[3];
    if (n_features != 64 || n_classes != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    float *mean = (float *)(hdr + 4);
    float *std  = mean + n_features;
    unsigned char *p = (unsigned char *)(std + n_features);

    // read trees
    Node **trees = malloc(n_trees * sizeof(Node *));
    int *tree_nnodes = malloc(n_trees * sizeof(int));
    for (int t = 0; t < n_trees; t++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t nn = *(uint32_t *)p; p += 4;
        tree_nnodes[t] = nn;
        trees[t] = (Node *)p;
        p += nn * sizeof(Node);
        if (p > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(n_features * sizeof(float));
    float *probs = calloc(n_classes, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, n_features); return 3; }
        for (int j = 0; j < n_features; j++) feat[j] = (xi[j] - mean[j]) / std[j];

        memset(probs, 0, n_classes * sizeof(float));
        for (int t = 0; t < n_trees; t++) {
            Node *nodes = trees[t];
            int idx = 0;
            while (1) {
                Node *nd = &nodes[idx];
                if (nd->feature_idx == 255) { // leaf
                    for (int c = 0; c < n_classes; c++) probs[c] += nd->probs[c];
                    break;
                }
                if (feat[nd->feature_idx] <= nd->threshold) idx = nd->left;
                else idx = nd->right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) if (probs[c] > probs[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```