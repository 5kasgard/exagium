```hypothesis
Family: label-dtree (single CART decision tree). A depth-10 tree on the raw 14-byte features (ordinal splits ≤ threshold, categorical splits == category) captures non-linear interactions that linear models miss. Training is a deterministic greedy Gini split (seed 1, max_depth=10, min_leaf=10). Inference is a handful of integer comparisons per record. Expect dev accuracy ≥ 0.855 (beating label-linear's 0.8524) at ~1000 Ir/item (well below label-linear's 719 Ir/item). Failure: accuracy ≤ 0.852 or Ir/item > 5000.
```

```python
"""label-dtree: single deterministic CART decision tree for tabular byte features.
train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  uint32 magic=0x44545245 ('DTRE')
  uint32 d=14
  uint32 num_nodes
  uint8 feature_type[d]  (0=ordinal, 1=categorical)
  then num_nodes nodes:
    uint8 is_leaf
    if is_leaf: uint8 class (0/1)
    else: uint8 feature_idx, uint8 is_categorical, uint8 value, int32 left, int32 right
"""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 10
MIN_LEAF = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    if len(y) == 0: return 0.0
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_types, rng):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_val = 0
    best_cat = 0
    parent_gini = gini(y)
    for j in range(d):
        vals = X[:, j]
        if feature_types[j] == 0:  # ordinal
            uniq = np.unique(vals)
            if len(uniq) <= 1: continue
            for v in uniq[:-1]:
                mask = vals <= v
                if mask.sum() < MIN_LEAF or (~mask).sum() < MIN_LEAF: continue
                g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
                if g < best_gini:
                    best_gini, best_feat, best_val, best_cat = g, j, v, 0
        else:  # categorical
            uniq = np.unique(vals)
            if len(uniq) <= 1: continue
            for v in uniq:
                mask = vals == v
                if mask.sum() < MIN_LEAF or (~mask).sum() < MIN_LEAF: continue
                g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / n
                if g < best_gini:
                    best_gini, best_feat, best_val, best_cat = g, j, v, 1
    if best_feat == -1 or best_gini >= parent_gini:
        return None
    return best_feat, best_val, best_cat

def build_tree(X, y, feature_types, depth, rng, node_list):
    # returns node index in node_list
    if depth >= MAX_DEPTH or len(y) < 2 * MIN_LEAF or len(np.unique(y)) == 1:
        leaf_class = int(np.bincount(y).argmax())
        node_list.append((1, leaf_class, 0, 0, 0, 0, 0))
        return len(node_list) - 1
    split = best_split(X, y, feature_types, rng)
    if split is None:
        leaf_class = int(np.bincount(y).argmax())
        node_list.append((1, leaf_class, 0, 0, 0, 0, 0))
        return len(node_list) - 1
    feat, val, cat = split
    mask = (X[:, feat] <= val) if cat == 0 else (X[:, feat] == val)
    left_idx = build_tree(X[mask], y[mask], feature_types, depth + 1, rng, node_list)
    right_idx = build_tree(X[~mask], y[~mask], feature_types, depth + 1, rng, node_list)
    node_list.append((0, 0, feat, cat, val, left_idx, right_idx))
    return len(node_list) - 1

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feature_types = np.array([0 if t == "ordinal" else 1 for t in card["input"]["types"]], dtype=np.uint8)
    rng = np.random.default_rng(SEED)
    node_list = []
    build_tree(X, y, feature_types, 0, rng, node_list)
    num_nodes = len(node_list)
    # pack weights
    magic = 0x44545245
    d = X.shape[1]
    out = struct.pack("<3I", magic, d, num_nodes)
    out += feature_types.tobytes()
    for node in node_list:
        is_leaf, cls, feat, cat, val, left, right = node
        if is_leaf:
            out += struct.pack("<BB", 1, cls)
        else:
            out += struct.pack("<BBBBii", 0, feat, cat, val, left, right)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N */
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
    uint8_t cls;
    uint8_t feat;
    uint8_t cat;
    uint8_t val;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x44545245) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    uint32_t num_nodes = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    if (d != 14) { fprintf(stderr, "bad d\n"); return 3; }
    if (nw != 12 + d + num_nodes * 16) { fprintf(stderr, "bad weights size\n"); return 3; }
    uint8_t *ft = wb + 12;
    Node *nodes = (Node *)(wb + 12 + d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                put_rec(stdout, &nd->cls, 1);
                break;
            }
            uint8_t fv = xi[nd->feat];
            if (nd->cat) {
                node_idx = (fv == nd->val) ? nd->left : nd->right;
            } else {
                node_idx = (fv <= nd->val) ? nd->left : nd->right;
            }
        }
    }
    return 0;
}
```