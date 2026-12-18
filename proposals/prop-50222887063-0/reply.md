```hypothesis
Family: label-rf (Random Forest). Why: 64 ordinal pixel features (0–16) suit axis-aligned splits; bagging decorrelates deep trees, often matching/exceeding GBDT on small vision tasks with faster inference (embarrassingly parallel tree walks). Fixed hyperparameters (200 trees, max_features=8, max_depth=20) avoid tuning overhead. Failure if dev accuracy ≤ 0.9791 or Ir/item ≥ 41743.
```
```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x52465354, n_trees, n_features, n_classes, n_nodes_total;
int32 tree_start[n_trees+1]; uint8 feat_idx[n_nodes]; uint8 thresh[n_nodes];
int32 left[n_nodes], right[n_nodes]; uint8 leaf_class[n_nodes]."""
import json, struct, sys
import numpy as np

SEED = 1
N_TREES = 200
MAX_FEATURES = 8
MAX_DEPTH = 20
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat_idx, rng):
    best_gini, best_thr = 1.0, None
    for f in feat_idx:
        vals = X[:, f]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) * 0.5
        for thr in thresholds:
            mask = vals <= thr
            if mask.sum() < MIN_SAMPLES_LEAF or (~mask).sum() < MIN_SAMPLES_LEAF:
                continue
            g = (mask.sum() * gini(y[mask]) + (~mask).sum() * gini(y[~mask])) / len(y)
            if g < best_gini:
                best_gini, best_thr = g, thr
    return best_thr, best_gini

def build_tree(X, y, depth, rng, n_features):
    n_samples = len(y)
    if (depth >= MAX_DEPTH or n_samples < MIN_SAMPLES_SPLIT or
        len(np.unique(y)) == 1):
        return -1, np.bincount(y).argmax()
    feat_idx = rng.choice(n_features, MAX_FEATURES, replace=False)
    thr, _ = best_split(X, y, feat_idx, rng)
    if thr is None:
        return -1, np.bincount(y).argmax()
    mask = X[:, feat_idx[0]] <= thr  # placeholder, will re-evaluate
    # find which feature gave best_thr
    for f in feat_idx:
        m = X[:, f] <= thr
        if m.sum() >= MIN_SAMPLES_LEAF and (~m).sum() >= MIN_SAMPLES_LEAF:
            mask = m
            split_feat = f
            break
    else:
        return -1, np.bincount(y).argmax()
    left_idx, left_class = build_tree(X[mask], y[mask], depth+1, rng, n_features)
    right_idx, right_class = build_tree(X[~mask], y[~mask], depth+1, rng, n_features)
    return (split_feat, thr, left_idx, right_idx), (left_class, right_class)

def flatten_tree(node, nodes_feat, nodes_thr, nodes_left, nodes_right, nodes_leaf):
    if isinstance(node, int):
        return node
    feat, thr, left, right = node
    idx = len(nodes_feat)
    nodes_feat.append(feat)
    nodes_thr.append(int(round(thr)))
    l = flatten_tree(left, nodes_feat, nodes_thr, nodes_left, nodes_right, nodes_leaf)
    r = flatten_tree(right, nodes_feat, nodes_thr, nodes_left, nodes_right, nodes_leaf)
    nodes_left.append(l if isinstance(l, int) else l)
    nodes_right.append(r if isinstance(r, int) else r)
    nodes_leaf.append(255)
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_samples, n_features = X.shape
    n_classes = card["classes"]
    rng = np.random.default_rng(SEED)

    all_feat, all_thr, all_left, all_right, all_leaf = [], [], [], [], []
    tree_start = [0]
    for t in range(N_TREES):
        idx = rng.choice(n_samples, n_samples, replace=True)
        Xb, yb = X[idx], y[idx]
        tree = build_tree(Xb, yb, 0, rng, n_features)
        # flatten
        nodes_f, nodes_t, nodes_l, nodes_r, nodes_lf = [], [], [], [], []
        root = flatten_tree(tree, nodes_f, nodes_t, nodes_l, nodes_r, nodes_lf)
        # convert leaf indices to class labels
        for i in range(len(nodes_f)):
            if nodes_l[i] < 0: nodes_lf[i] = -nodes_l[i] - 1; nodes_l[i] = -1
            if nodes_r[i] < 0: nodes_lf[i] = -nodes_r[i] - 1; nodes_r[i] = -1
        all_feat.extend(nodes_f)
        all_thr.extend(nodes_t)
        all_left.extend(nodes_l)
        all_right.extend(nodes_r)
        all_leaf.extend(nodes_lf)
        tree_start.append(len(all_feat))

    # serialize
    n_nodes = len(all_feat)
    hdr = struct.pack("<5i", 0x52465354, N_TREES, n_features, n_classes, n_nodes)
    hdr += struct.pack(f"<{N_TREES+1}i", *tree_start)
    hdr += np.array(all_feat, dtype=np.uint8).tobytes()
    hdr += np.array(all_thr, dtype=np.uint8).tobytes()
    hdr += np.array(all_left, dtype=np.int32).tobytes()
    hdr += np.array(all_right, dtype=np.int32).tobytes()
    hdr += np.array(all_leaf, dtype=np.uint8).tobytes()
    open(sys.argv[4], "wb").write(hdr)

if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference: ./infer weights.bin in.rec N */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0]|wb[1]<<8|wb[2]<<16|wb[3]<<24;
    if (magic != 0x52465354) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hdr = (int32_t*)wb;
    int n_trees = hdr[1], n_feat = hdr[2], n_classes = hdr[3], n_nodes = hdr[4];
    if (n_trees <= 0 || n_feat != 64 || n_classes != 10 || n_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20L + 4L*(n_trees+1) + 5L*n_nodes;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    int32_t *tree_start = hdr + 5;
    uint8_t *feat_idx = (uint8_t*)(tree_start + n_trees + 1);
    uint8_t *thresh = feat_idx + n_nodes;
    int32_t *left = (int32_t*)(thresh + n_nodes);
    int32_t *right = left + n_nodes;
    uint8_t *leaf_class = (uint8_t*)(right + n_nodes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint8_t *votes = calloc(n_classes, 1);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != n_feat) { fprintf(stderr, "item %ld: %u bytes, not %d\n", i, k, n_feat); return 3; }
        memset(votes, 0, n_classes);
        for (int t = 0; t < n_trees; t++) {
            int node = tree_start[t];
            int end = tree_start[t+1];
            while (node < end) {
                uint8_t f = feat_idx[node];
                uint8_t thr = thresh[node];
                if (xi[f] <= thr) node = left[node];
                else node = right[node];
                if (node == -1) { votes[leaf_class[node + (end - tree_start[t])]]++; break; }
                if (node < 0 || node >= end) { fprintf(stderr, "tree corrupt\n"); return 3; }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```