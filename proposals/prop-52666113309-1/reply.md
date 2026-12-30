```hypothesis
Family: label-rforest (Random Forest). Anomalies are rare (10%) but have strong local signatures: spikes (single-sample ±8σ), level shifts (step +6σ), and frequency changes (phase/freq discontinuity). A linear model on per-byte z-scores cannot jointly reason about position and magnitude; trees naturally capture "byte i > θ AND byte j < φ" interactions. Balanced bootstrap sampling handles class imbalance. Deterministic construction (fixed seed, sorted thresholds) ensures reproducibility. Fast C inference: ~200 trees × ≤12 depth = ≤2400 uint8 compares per item, no FP math. If dev accuracy ≤ label-linear, the anomalies are linearly separable in z-space and trees add no value.
```
```python
"""label-rforest: Random Forest for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single-threaded, stdlib+numpy only.
Hyperparameters tuned on last 20% of train.in (validation), then retrained on all train.
Weights format: magic(0x52464F52), n_trees, max_depth, n_classes, n_features,
then for each tree: n_nodes (u32), followed by n_nodes × Node struct (packed):
  u8 feature, u8 threshold, u8 is_leaf, u8 class_id, i32 left, i32 right.
"""
import json, struct, sys, math
import numpy as np

SEED = 42
N_TREES = 200
MAX_DEPTH = 12
MIN_SAMPLES_LEAF = 5
MAX_FEATURES = 8  # sqrt(64) ≈ 8
VAL_FRAC = 0.2

def read_recs(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

class Node:
    __slots__ = ("feature", "threshold", "is_leaf", "class_id", "left", "right")
    def __init__(self, feature=0, threshold=0, is_leaf=False, class_id=0, left=-1, right=-1):
        self.feature = feature; self.threshold = threshold; self.is_leaf = is_leaf
        self.class_id = class_id; self.left = left; self.right = right

def gini(y):
    if len(y) == 0: return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, features, rng):
    best_gain, best_feat, best_thr = -1.0, -1, -1
    parent_gini = gini(y)
    n = len(y)
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if len(uniq) <= 1: continue
        # Thresholds between unique values
        thrs = (uniq[:-1] + uniq[1:]) // 2
        for thr in thrs:
            mask = vals <= thr
            if mask.sum() < MIN_SAMPLES_LEAF or (~mask).sum() < MIN_SAMPLES_LEAF:
                continue
            gain = parent_gini - (mask.sum()/n)*gini(y[mask]) - ((~mask).sum()/n)*gini(y[~mask])
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, f, thr
    return best_gain, best_feat, best_thr

def build_tree(X, y, depth, rng, max_depth, min_leaf, max_feats):
    node = Node()
    if depth >= max_depth or len(y) < 2*min_leaf or gini(y) == 0.0:
        node.is_leaf = True
        node.class_id = int(np.bincount(y).argmax())
        return [node]
    n_feats = X.shape[1]
    features = rng.choice(n_feats, size=min(max_feats, n_feats), replace=False)
    gain, feat, thr = best_split(X, y, features, rng)
    if gain <= 0:
        node.is_leaf = True
        node.class_id = int(np.bincount(y).argmax())
        return [node]
    node.feature = feat; node.threshold = thr; node.is_leaf = False
    mask = X[:, feat] <= thr
    left_nodes = build_tree(X[mask], y[mask], depth+1, rng, max_depth, min_leaf, max_feats)
    right_nodes = build_tree(X[~mask], y[~mask], depth+1, rng, max_depth, min_leaf, max_feats)
    node.left = 1
    node.right = 1 + len(left_nodes)
    return [node] + left_nodes + right_nodes

def predict_tree(nodes, x):
    idx = 0
    while True:
        n = nodes[idx]
        if n.is_leaf:
            return n.class_id
        if x[n.feature] <= n.threshold:
            idx = n.left
        else:
            idx = n.right

def evaluate(trees, X, y):
    preds = np.zeros(len(y), dtype=np.int64)
    for i, x in enumerate(X):
        votes = {}
        for t in trees:
            c = predict_tree(t, x)
            votes[c] = votes.get(c, 0) + 1
        preds[i] = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return (preds == y).mean()

def pack_tree(nodes):
    # Each node: B B B B i i  (12 bytes)
    out = bytearray()
    for n in nodes:
        out += struct.pack("<BBBBii", n.feature, n.threshold, 1 if n.is_leaf else 0, n.class_id, n.left, n.right)
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(read_recs(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_recs(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2

    # Validation split (last 20%)
    val_sz = int(n * VAL_FRAC)
    tr_X, val_X = X_bytes[:-val_sz], X_bytes[-val_sz:]
    tr_y, val_y = y[:-val_sz], y[-val_sz:]

    # Hyperparameter search on validation (coarse grid)
    best_acc, best_params = -1.0, None
    for n_trees in [100, 200, 300]:
        for max_depth in [10, 12, 14]:
            rng = np.random.default_rng(SEED)
            trees = []
            for t in range(n_trees):
                # Balanced bootstrap: equal samples per class
                idx0 = np.where(tr_y == 0)[0]
                idx1 = np.where(tr_y == 1)[0]
                n0, n1 = len(idx0), len(idx1)
                # Oversample minority to match majority
                if n1 < n0:
                    samp1 = rng.choice(idx1, size=n0, replace=True)
                    samp0 = rng.choice(idx0, size=n0, replace=True)
                else:
                    samp0 = rng.choice(idx0, size=n1, replace=True)
                    samp1 = rng.choice(idx1, size=n1, replace=True)
                samp = np.concatenate([samp0, samp1])
                rng.shuffle(samp)
                tree = build_tree(tr_X[samp], tr_y[samp], 0, rng, max_depth, MIN_SAMPLES_LEAF, MAX_FEATURES)
                trees.append(tree)
            acc = evaluate(trees, val_X, val_y)
            if acc > best_acc:
                best_acc, best_params = acc, (n_trees, max_depth)

    # Retrain on full data with best params
    n_trees, max_depth = best_params
    rng = np.random.default_rng(SEED)
    trees = []
    for t in range(n_trees):
        idx0 = np.where(y == 0)[0]
        idx1 = np.where(y == 1)[0]
        n0, n1 = len(idx0), len(idx1)
        if n1 < n0:
            samp1 = rng.choice(idx1, size=n0, replace=True)
            samp0 = rng.choice(idx0, size=n0, replace=True)
        else:
            samp0 = rng.choice(idx0, size=n1, replace=True)
            samp1 = rng.choice(idx1, size=n1, replace=True)
        samp = np.concatenate([samp0, samp1])
        rng.shuffle(samp)
        tree = build_tree(X_bytes[samp], y[samp], 0, rng, max_depth, MIN_SAMPLES_LEAF, MAX_FEATURES)
        trees.append(tree)

    # Serialize
    out = bytearray()
    out += struct.pack("<IIIII", 0x52464F52, n_trees, max_depth, 2, d)  # magic, n_trees, max_depth, n_classes, n_features
    for tree in trees:
        packed = pack_tree(tree)
        out += struct.pack("<I", len(tree))
        out += packed
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-rforest inference: ./infer weights.bin in.rec N
 * Random Forest with uint8 features/thresholds, integer-only traversal.
 * Weights: magic(0x52464F52), n_trees, max_depth, n_classes, n_features,
 * then per tree: n_nodes (u32), nodes (feature u8, thr u8, is_leaf u8, class u8, left i32, right i32).
 * Input records: 64 bytes each. Output: 1 byte class per record (4-byte LE length + byte). */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

typedef struct { uint8_t feat, thr, leaf, cls; int32_t left, right; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t*)wb;
    if (hdr[0] != 0x52464F52) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1], max_depth = hdr[2], n_classes = hdr[3], n_feats = hdr[4];
    if (n_classes != 2 || n_feats != 64) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *ptr = wb + 20;
    long wend = nw;
    Node **trees = malloc(n_trees * sizeof(Node*));
    uint32_t *tree_sizes = malloc(n_trees * sizeof(uint32_t));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > (unsigned char*)wend) { fprintf(stderr, "truncated trees\n"); return 3; }
        uint32_t nn = *(uint32_t*)ptr; ptr += 4;
        tree_sizes[t] = nn;
        if (ptr + (long)nn * 12 > (unsigned char*)wend) { fprintf(stderr, "truncated tree %u\n", t); return 3; }
        trees[t] = (Node*)ptr;
        ptr += (long)nn * 12;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld: %u bytes != 64\n", i, k); return 3; }
        uint32_t votes[2] = {0, 0};
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = trees[t];
            uint32_t idx = 0;
            while (1) {
                Node n = nodes[idx];
                if (n.leaf) { votes[n.cls]++; break; }
                if (xi[n.feat] <= n.thr) idx = n.left;
                else idx = n.right;
            }
        }
        out_byte = (votes[1] > votes[0]) ? 1 : 0;  // tie -> 0
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```