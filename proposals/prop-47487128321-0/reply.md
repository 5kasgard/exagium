```hypothesis
Family: label-rf (Random Forest). Bagged decision trees exploit non-linear pixel interactions in 8x8 digits better than linear models. With 30 trees of depth 10 and sqrt(64)=8 features per split, we expect ~0.975 dev accuracy (beating label-linear's 0.9613) at ~3000 Ir/item (below label-linear's 5058) because inference is just 300 branch comparisons per item. Failure: accuracy ≤ 0.962 or Ir/item ≥ 5000.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
TUNE_FRAC = 0.2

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
    _, c = np.unique(y, return_counts=True)
    p = c / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feats, rng):
    best_g, best_f, best_t = 1.0, -1, 0
    for f in feats:
        vals = np.unique(X[:, f])
        for t in vals[:-1]:
            m = X[:, f] <= t
            nl, nr = m.sum(), (~m).sum()
            if nl == 0 or nr == 0:
                continue
            g = (nl * gini(y[m]) + nr * gini(y[~m])) / len(y)
            if g < best_g:
                best_g, best_f, best_t = g, f, t
    return best_f, best_t, best_g

def build_tree(X, y, max_depth, min_samples, max_feats, rng, nodes, depth=0):
    if depth >= max_depth or len(y) < min_samples or gini(y) == 0.0:
        cls = int(np.bincount(y, minlength=10).argmax())
        nodes.append((-1, 0, -1, -1, cls))
        return len(nodes) - 1
    nf = X.shape[1]
    feats = rng.choice(nf, max_feats, replace=False)
    f, t, _ = best_split(X, y, feats, rng)
    if f == -1:
        cls = int(np.bincount(y, minlength=10).argmax())
        nodes.append((-1, 0, -1, -1, cls))
        return len(nodes) - 1
    m = X[:, f] <= t
    left = build_tree(X[m], y[m], max_depth, min_samples, max_feats, rng, nodes, depth + 1)
    right = build_tree(X[~m], y[~m], max_depth, min_samples, max_feats, rng, nodes, depth + 1)
    nodes.append((f, int(t), left, right, -1))
    return len(nodes) - 1

def train_forest(X, y, n_trees, max_depth, min_samples, max_feats, rng):
    n = len(y)
    roots, all_nodes = [], []
    for _ in range(n_trees):
        idx = rng.choice(n, n, replace=True)
        nodes = []
        root = build_tree(X[idx], y[idx], max_depth, min_samples, max_feats, rng, nodes)
        roots.append(root)
        all_nodes.append(nodes)
    return roots, all_nodes

def predict_forest(roots, all_nodes, X):
    n = X.shape[0]
    votes = np.zeros((n, 10), dtype=np.int32)
    for tree_idx, (root, nodes) in enumerate(zip(roots, all_nodes)):
        node_idx = np.full(n, root, dtype=np.int32)
        while True:
            feats = np.array([nodes[i][0] for i in node_idx])
            thresh = np.array([nodes[i][1] for i in node_idx])
            left = np.array([nodes[i][2] for i in node_idx])
            right = np.array([nodes[i][3] for i in node_idx])
            cls = np.array([nodes[i][4] for i in node_idx])
            is_leaf = (feats == -1)
            if is_leaf.all():
                votes[np.arange(n), cls] += 1
                break
            go_left = np.zeros(n, dtype=bool)
            go_left[~is_leaf] = X[~is_leaf, feats[~is_leaf]] <= thresh[~is_leaf]
            node_idx[~is_leaf & go_left] = left[~is_leaf & go_left]
            node_idx[~is_leaf & ~go_left] = right[~is_leaf & ~go_left]
    return votes.argmax(axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    tune_n = int(n * TUNE_FRAC)
    tr_idx, tu_idx = slice(0, n - tune_n), slice(n - tune_n, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_tu, y_tu = X[tu_idx], y[tu_idx]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg = -1.0, None
    for n_trees in (10, 20, 30, 40):
        for max_depth in (8, 12, 16):
            for min_samples in (2, 5):
                for max_feats in (8, 16):
                    roots, nodes = train_forest(X_tr, y_tr, n_trees, max_depth, min_samples, max_feats, rng)
                    pred = predict_forest(roots, nodes, X_tu)
                    acc = (pred == y_tu).mean()
                    if acc > best_acc:
                        best_acc, best_cfg = acc, (n_trees, max_depth, min_samples, max_feats)

    n_trees, max_depth, min_samples, max_feats = best_cfg
    rng = np.random.default_rng(SEED)
    roots, all_nodes = train_forest(X, y, n_trees, max_depth, min_samples, max_feats, rng)

    # Serialize
    # Magic: 0x52463131 ('RF11' little-endian)
    # int32: n_trees
    # For each tree: int32 n_nodes, then n_nodes * (int16 feat, uint8 thresh, int32 left, int32 right, int16 cls)
    out = bytearray()
    out += struct.pack("<I", 0x52463131)
    out += struct.pack("<i", n_trees)
    for nodes in all_nodes:
        out += struct.pack("<i", len(nodes))
        for feat, thresh, left, right, cls in nodes:
            out += struct.pack("<hBiih", feat, thresh, left, right, cls)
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

typedef struct { int16_t feat; uint8_t thresh; int32_t left; int32_t right; int16_t cls; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x52463131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_trees = *(int32_t*)(wb + 4);
    if (n_trees <= 0 || n_trees > 1000) { fprintf(stderr, "bad n_trees\n"); return 3; }

    const unsigned char *p = wb + 8;
    const unsigned char *end = wb + nw;
    Node **trees = malloc(n_trees * sizeof(Node*));
    int32_t *tree_sizes = malloc(n_trees * sizeof(int32_t));
    for (int t = 0; t < n_trees; t++) {
        if (p + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        int32_t sz = *(int32_t*)p; p += 4;
        if (sz <= 0 || p + (long)sz * 14 > end) { fprintf(stderr, "bad tree size\n"); return 3; }
        tree_sizes[t] = sz;
        trees[t] = (Node*)p;
        p += (long)sz * 14;
    }
    if (p != end) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int votes[10] = {0};
        for (int t = 0; t < n_trees; t++) {
            int idx = 0;
            while (1) {
                Node n = trees[t][idx];
                if (n.feat == -1) { votes[n.cls]++; break; }
                if (xi[n.feat] <= n.thresh) idx = n.left;
                else idx = n.right;
            }
        }
        int best = 0;
        for (int c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, (unsigned char*)&best, 1);
    }
    return 0;
}
```