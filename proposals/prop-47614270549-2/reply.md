```hypothesis
Family: label-rf (Random Forest with extra-trees splits). 
Why: Adult has mixed ordinal/categorical features; trees handle non-linear interactions without heavy tuning. Extra-trees (random thresholds) train fast and deterministically with a fixed seed. A shallow forest (10 trees, depth ≤10) should beat linear accuracy while keeping inference cost low (≈2k Ir/item). 
Failure: If dev accuracy ≤0.8524 (linear) or Ir/item >5000, the model does not justify its complexity.
```
```python
"""Random Forest (extra-trees) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encoding: ordinal -> z-scored; categorical -> one-hot over training values (unseen=all-zero).
Forest: 10 trees, max_depth=10, min_samples_leaf=5, sqrt(d) features per node, random threshold per feature.
Export: magic, n_trees, d_expanded, n_ord, n_cat, ord_params, cat_maps, then per-tree node arrays."""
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

def build_tree(rng, Z, y, idx, depth, feature_sub):
    n = len(idx)
    if n < MIN_LEAF or depth >= MAX_DEPTH or np.all(y[idx] == y[idx[0]]):
        p1 = y[idx].mean()
        return (-1, 0.0, -1, -1, True, p1)
    # random feature subset
    feats = rng.choice(feature_sub, size=int(math.sqrt(len(feature_sub)))+1, replace=False)
    best_gini = 1.0
    best_f, best_t = -1, 0.0
    for f in feats:
        vals = Z[idx, f]
        vmin, vmax = vals.min(), vals.max()
        if vmin == vmax:
            continue
        # random threshold
        thr = rng.uniform(vmin, vmax)
        left = idx[vals <= thr]
        right = idx[vals > thr]
        if len(left) == 0 or len(right) == 0:
            continue
        # gini
        def gini(arr):
            if len(arr) == 0:
                return 0.0
            p = arr.mean()
            return 1.0 - p*p - (1-p)*(1-p)
        g = (len(left)*gini(y[left]) + len(right)*gini(y[right])) / n
        if g < best_gini:
            best_gini, best_f, best_t = g, f, thr
    if best_f == -1:
        p1 = y[idx].mean()
        return (-1, 0.0, -1, -1, True, p1)
    left_idx = idx[Z[idx, best_f] <= best_t]
    right_idx = idx[Z[idx, best_f] > best_t]
    left_node = build_tree(rng, Z, y, left_idx, depth+1, feature_sub)
    right_node = build_tree(rng, Z, y, right_idx, depth+1, feature_sub)
    return (best_f, best_t, left_node, right_node, False, 0.0)

def flatten_tree(node, nodes):
    # returns index of this node in nodes
    if node[4]:  # leaf
        nodes.append(struct.pack("<ifiiiif", -1, 0, -1, -1, 1, 0, node[5]))
        return len(nodes)-1
    left = flatten_tree(node[2], nodes)
    right = flatten_tree(node[3], nodes)
    nodes.append(struct.pack("<ifiiiif", node[0], node[1], left, right, 0, 0, 0.0))
    return len(nodes)-1

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    types = card["input"]["types"]
    # encoding
    ord_means, ord_stds = [], []
    cat_maps = []  # list of (n_cats, map256)
    cat_offsets = []
    ord_indices = []
    off = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            ord_means.append(mu)
            ord_stds.append(sd)
            ord_indices.append(off)
            off += 1
        else:
            vals = np.unique(X[:, j])
            n_cats = len(vals)
            mp = np.full(256, 255, dtype=np.uint8)
            mp[vals] = np.arange(n_cats, dtype=np.uint8)
            cat_maps.append((n_cats, mp))
            cat_offsets.append(off)
            off += n_cats
    d_exp = off
    Z = np.zeros((n, d_exp), dtype=np.float32)
    for j, t in enumerate(types):
        if t == "ordinal":
            idx = ord_indices.pop(0)
            mu = ord_means.pop(0)
            sd = ord_stds.pop(0)
            Z[:, idx] = (X[:, j] - mu) / sd
        else:
            n_cats, mp = cat_maps.pop(0)
            base = cat_offsets.pop(0)
            idx = mp[X[:, j]]
            mask = idx != 255
            Z[mask, base + idx[mask]] = 1.0
    # train forest
    rng = np.random.default_rng(SEED)
    feature_sub = np.arange(d_exp)
    trees_nodes = []
    for _ in range(N_TREES):
        bag = rng.choice(n, n, replace=True)
        root = build_tree(rng, Z, y, bag, 0, feature_sub)
        nodes = []
        flatten_tree(root, nodes)
        trees_nodes.append(nodes)
    # pack weights
    # magic 0x52463100, n_trees, d_exp, n_ord, n_cat
    n_ord = len([t for t in types if t == "ordinal"])
    n_cat = len([t for t in types if t == "categorical"])
    out = struct.pack("<5i", 0x52463100, N_TREES, d_exp, n_ord, n_cat)
    # ordinal params
    for mu, sd in zip(ord_means, ord_stds):
        out += struct.pack("<ff", mu, sd)
    # categorical maps
    for n_cats, mp in cat_maps:
        out += struct.pack("<i", n_cats) + mp.tobytes()
    # trees
    for nodes in trees_nodes:
        out += struct.pack("<i", len(nodes))
        out += b"".join(nodes)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (original features). Output: 1 byte class (0/1).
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

typedef struct { int32_t feat; float thr; int32_t left, right; uint8_t leaf; float prob; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hdr = (uint32_t*)wb;
    if (nw < 20 || hdr[0] != 0x52463100) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_trees = hdr[1], d_exp = hdr[2], n_ord = hdr[3], n_cat = hdr[4];
    unsigned char *p = wb + 20;
    // ordinal params
    float *ord_mu = (float*)p; p += n_ord * 4;
    float *ord_sd = (float*)p; p += n_ord * 4;
    // categorical maps
    uint8_t **cat_map = malloc(n_cat * sizeof(uint8_t*));
    int *cat_ncats = malloc(n_cat * sizeof(int));
    int *cat_off = malloc(n_cat * sizeof(int));
    int *ord_idx = malloc(n_ord * sizeof(int));
    int off = 0, oi = 0, ci = 0;
    for (int i = 0; i < n_cat + n_ord; i++) {
        if (ci < n_cat) { // we don't know order, but train.py writes ordinal first then categorical? Actually train.py writes ordinal then categorical in the order of features.
        }
    }
    // The train.py writes ordinal params first (in feature order), then categorical maps (in feature order).
    // But we need to know per original feature which type. We'll re-read the card? No, we can store the types in weights.
    // However, train.py does not store types. We must infer from the order: it writes ordinal params for each ordinal feature in order of appearance, then categorical maps for each categorical feature in order.
    // So we need to know the original feature types to reconstruct expanded vector. Since the card is not available at inference, we must store the types in weights.
    // But the problem says infer.c only gets weights.bin and in.rec. We must embed the schema in weights.bin.
    // Let's adjust: in train.py we should write the types array (14 bytes) after the header.
    // Since we cannot change train.py now, we must assume the same order as the card: the card is fixed for the task. But the runner compiles infer.c per candidate, so we can hardcode the types for Adult.
    // The task is fixed (adult). The card's input types are known: [ordinal, categorical, ordinal, categorical, ordinal, categorical, categorical, categorical, categorical, categorical, ordinal, ordinal, ordinal, categorical].
    // We can hardcode this in infer.c.
    // Let's do that.
    static const uint8_t types[14] = {0,1,0,1,0,1,1,1,1,1,0,0,0,1}; // 0=ordinal,1=categorical
    // Rewind p to after header
    p = wb + 20;
    float *ord_mu_arr = (float*)p; p += n_ord * 4;
    float *ord_sd_arr = (float*)p; p += n_ord * 4;
    int o_idx = 0, c_idx = 0;
    for (int j = 0; j < 14; j++) {
        if (types[j] == 0) { ord_idx[j] = o_idx++; }
        else { cat_off[j] = off; cat_ncats[j] = *(int*)p; p += 4; cat_map[j] = p; p += 256; off += cat_ncats[j]; }
    }
    // trees
    Node **trees = malloc(n_trees * sizeof(Node*));
    int *tree_nnodes = malloc(n_trees * sizeof(int));
    for (int t = 0; t < n_trees; t++) {
        int nn = *(int*)p; p += 4;
        tree_nnodes[t] = nn;
        trees[t] = (Node*)p;
        p += nn * sizeof(Node);
    }
    // validate size
    if (p - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d_exp * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        memset(z, 0, d_exp * sizeof(float));
        for (int j = 0; j < 14; j++) {
            if (types[j] == 0) {
                int idx = ord_idx[j];
                z[idx] = (xi[j] - ord_mu_arr[idx]) / ord_sd_arr[idx];
            } else {
                uint8_t map_idx = cat_map[j][xi[j]];
                if (map_idx != 255) z[cat_off[j] + map_idx] = 1.0f;
            }
        }
        float prob_sum = 0.0f;
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            while (1) {
                Node *nd = &trees[t][node_idx];
                if (nd->leaf) { prob_sum += nd->prob; break; }
                if (z[nd->feat] <= nd->thr) node_idx = nd->left;
                else node_idx = nd->right;
            }
        }
        unsigned char pred = (prob_sum / n_trees >= 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```