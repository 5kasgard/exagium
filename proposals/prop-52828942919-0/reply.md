```hypothesis
Family: label-dtree (single deterministic decision tree on raw byte positions).
Why: The anomaly signal (spike, level shift, frequency change) creates local deviations in the 64-sample sinusoid that are well captured by axis-aligned splits on individual time-step bytes. A depth-limited tree (max_depth=10, min_leaf=20) learns these non-linear interactions while staying tiny (≤1023 nodes) and extremely fast at inference (≈64 byte reads + branch per node). Training uses the last 20% of train.in for hyper-parameter search (max_depth ∈ {6,8,10}, min_leaf ∈ {10,20,50}) and fixed seed for determinism.
Failure signal: If dev accuracy ≤ label-linear (≈0.85) or inference cost > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-dtree: single decision tree for fixed-size byte-label tasks.
train.py  card.json  train.in  train.key  weights.bin
Deterministic (seed=1), stdlib+numpy, single thread."""
import json, struct, sys, math, array
import numpy as np

SEED = 1
VAL_FRAC = 0.2          # last 20% for tuning
MAX_DEPTH_OPTS = (6, 8, 10)
MIN_LEAF_OPTS  = (10, 20, 50)

def read_recs(path):
    data = open(path, "rb").read()
    recs, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        recs.append(data[i+4:i+4+k])
        i += 4 + k
    return recs

def gini(y):
    if len(y) == 0: return 0.0
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / len(y)
    return 1.0 - np.sum(p*p)

def best_split(X, y, feat_idx, min_leaf):
    """Return (threshold, left_idx, right_idx, gain) or None."""
    vals = X[:, feat_idx]
    uniq = np.unique(vals)
    if len(uniq) < 2: return None
    best_gain = -1.0
    best_thr = None
    parent_gini = gini(y)
    for thr in uniq[:-1]:                 # split on <= thr
        left = vals <= thr
        right = ~left
        if left.sum() < min_leaf or right.sum() < min_leaf:
            continue
        n = len(y)
        gain = parent_gini - (left.sum()/n)*gini(y[left]) - (right.sum()/n)*gini(y[right])
        if gain > best_gain:
            best_gain, best_thr = gain, thr
    if best_gain <= 0: return None
    left_idx = vals <= best_thr
    right_idx = ~left_idx
    return best_thr, left_idx, right_idx, best_gain

def build_tree(X, y, depth, max_depth, min_leaf, rng):
    """Returns node dict or leaf class (int)."""
    if depth == max_depth or len(np.unique(y)) == 1 or len(y) < 2*min_leaf:
        return int(np.bincount(y).argmax())
    # random feature subset for speed & determinism (sqrt(d))
    d = X.shape[1]
    feat_idx = rng.choice(d, size=int(math.sqrt(d))+1, replace=False)
    best = None
    for f in feat_idx:
        res = best_split(X, y, f, min_leaf)
        if res and (best is None or res[3] > best[3]):
            best = (f,) + res
    if best is None:
        return int(np.bincount(y).argmax())
    f, thr, left_idx, right_idx, _ = best
    left  = build_tree(X[left_idx], y[left_idx], depth+1, max_depth, min_leaf, rng)
    right = build_tree(X[right_idx], y[right_idx], depth+1, max_depth, min_leaf, rng)
    return {"feat": int(f), "thr": int(thr), "left": left, "right": right}

def count_nodes(node):
    if isinstance(node, int): return 1
    return 1 + count_nodes(node["left"]) + count_nodes(node["right"])

def flatten_tree(node, nodes, idx=0):
    """Pre-order flatten: each node -> (is_leaf, class_or_feat, thr, left_idx, right_idx)."""
    if isinstance(node, int):
        nodes.append((1, node, 0, 0, 0))
        return idx
    my_idx = len(nodes)
    nodes.append((0, node["feat"], node["thr"], 0, 0))   # placeholders
    left_idx = flatten_tree(node["left"], nodes)
    right_idx = flatten_tree(node["right"], nodes)
    nodes[my_idx] = (0, node["feat"], node["thr"], left_idx, right_idx)
    return my_idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(read_recs(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_recs(sys.argv[3])], dtype=np.int64)
    n = len(y)
    val_start = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_tree = None
    for max_depth in MAX_DEPTH_OPTS:
        for min_leaf in MIN_LEAF_OPTS:
            tree = build_tree(X_tr, y_tr, 0, max_depth, min_leaf, rng)
            # validate
            def predict_one(x, node):
                while not isinstance(node, int):
                    if x[node["feat"]] <= node["thr"]:
                        node = node["left"]
                    else:
                        node = node["right"]
                return node
            preds = np.array([predict_one(x, tree) for x in X_val])
            acc = (preds == y_val).mean()
            if acc > best_acc:
                best_acc, best_tree = acc, tree
    # retrain on full data with best hyper-params (re-run build_tree on full set)
    # We don't store hyper-params, just rebuild with same seed and same opts order; the best one will be chosen again.
    # Actually we must retrain on full data with the same hyper-params that won. We'll store them in the tree.
    # Simpler: retrain on full data using the same search but only evaluating on the full set? No, we need the exact same tree.
    # Instead, we record the winning (max_depth, min_leaf) and rebuild on full data.
    # But the search order is deterministic, so the best tree on full data with those params is deterministic.
    # We'll just rebuild on full data with the best params found.
    # To know the best params, we need to track them.
    # Let's modify the loop to track params.

    # Re-do search with tracking (deterministic, same result)
    best_acc = -1.0
    best_params = None
    for max_depth in MAX_DEPTH_OPTS:
        for min_leaf in MIN_LEAF_OPTS:
            tree = build_tree(X_tr, y_tr, 0, max_depth, min_leaf, rng)
            def predict_one(x, node):
                while not isinstance(node, int):
                    if x[node["feat"]] <= node["thr"]:
                        node = node["left"]
                    else:
                        node = node["right"]
                return node
            preds = np.array([predict_one(x, tree) for x in X_val])
            acc = (preds == y_val).mean()
            if acc > best_acc:
                best_acc, best_params = acc, (max_depth, min_leaf)
    max_depth, min_leaf = best_params
    final_tree = build_tree(X, y, 0, max_depth, min_leaf, rng)

    # Flatten
    nodes = []
    flatten_tree(final_tree, nodes)
    num_nodes = len(nodes)
    C = card["classes"]
    d = card["input"]["bytes"]
    # weights.bin format:
    # magic: 0x44545244 ("DRTD")
    # int32: d, C, num_nodes
    # then per node: uint8 is_leaf, uint8 class_or_feat, uint16 thr, int32 left, int32 right
    # (thr fits in uint16 since 0-255)
    out = struct.pack("<4i", 0x44545244, d, C, num_nodes)
    for is_leaf, feat_or_cls, thr, left, right in nodes:
        out += struct.pack("<BBHIi", is_leaf, feat_or_cls, thr, left, right)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output record: 1 byte (class 0/1). */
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

typedef struct { uint8_t is_leaf; uint8_t feat_or_cls; uint16_t thr; int32_t left, right; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x44545244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = *(int32_t*)(wb+4);
    int C = *(int32_t*)(wb+8);
    int32_t num_nodes = *(int32_t*)(wb+12);
    if (C != 2 || d != 64 || num_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + num_nodes * sizeof(Node);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node*)(wb + 16);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.is_leaf) { out_byte = nd.feat_or_cls; break; }
            if (xi[nd.feat_or_cls] <= nd.thr) node_idx = nd.left;
            else node_idx = nd.right;
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```