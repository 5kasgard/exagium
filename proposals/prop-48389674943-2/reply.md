```hypothesis
Family: label-dectree (single CART decision tree, max depth 8, histogram splits on raw bytes).
Why: The adult data has 4 ordinal and 10 categorical features already quantized to 0–255. A single tree of depth ≤8 captures pairwise interactions that linear models miss, yet inference is just 8 branchless byte comparisons per item — cheaper than label-linear’s 14×W dot products. Training uses deterministic histogram-based CART (Gini, min leaf 10) on the full train set; no boosting, no ensembles, no randomness beyond fixed seed. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 719, the hypothesis fails.
```

```python
"""label-dectree: deterministic CART decision tree (max depth 8, histogram splits on raw bytes).
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  uint32 magic=0x44454354 ('DECT')
  uint32 d=14, max_depth=8, n_nodes, n_classes=2
  uint8  feature[n_nodes], threshold[n_nodes]
  int32  left[n_nodes], right[n_nodes]   ( -1 for leaf )
  uint8  leaf_class[n_nodes]              (only valid where left==-1)"""
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 8
MIN_LEAF = 10

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def gini(counts):
    total = counts.sum()
    if total == 0: return 0.0
    p = counts / total
    return 1.0 - (p*p).sum()

def best_split(X, y, n_classes):
    n, d = X.shape
    best_gain, best_feat, best_thr = -1.0, -1, -1
    parent_gini = gini(np.bincount(y, minlength=n_classes))
    for f in range(d):
        vals = X[:, f]
        # histogram of class counts per feature value (0..255)
        hist = np.zeros((256, n_classes), dtype=np.int32)
        np.add.at(hist, (vals, y), 1)
        # cumulative sums for thresholds 0..254
        left_counts = np.cumsum(hist[:-1], axis=0)
        right_counts = hist[1:].sum(axis=0) - left_counts.sum(axis=0, keepdims=True)  # wrong, fix below
        # Actually compute right counts as total - left_counts for each threshold
        total_counts = hist.sum(axis=0)
        left_totals = left_counts.sum(axis=1)
        right_totals = n - left_totals
        # Avoid empty splits
        mask = (left_totals >= MIN_LEAF) & (right_totals >= MIN_LEAF)
        if not mask.any(): continue
        left_gini = np.apply_along_axis(gini, 1, left_counts)
        right_gini = np.apply_along_axis(gini, 1, right_counts)
        gain = parent_gini - (left_totals * left_gini + right_totals * right_gini) / n
        gain[~mask] = -1.0
        idx = np.argmax(gain)
        if gain[idx] > best_gain:
            best_gain, best_feat, best_thr = gain[idx], f, idx
    return best_feat, best_thr, best_gain

def build_tree(X, y, depth, n_classes, rng):
    n = X.shape[0]
    if depth >= MAX_DEPTH or n < 2*MIN_LEAF:
        return -1, -1, -1, -1, np.argmax(np.bincount(y, minlength=n_classes))
    feat, thr, gain = best_split(X, y, n_classes)
    if gain <= 0:
        return -1, -1, -1, -1, np.argmax(np.bincount(y, minlength=n_classes))
    mask = X[:, feat] <= thr
    left_idx, right_idx = np.where(mask)[0], np.where(~mask)[0]
    if len(left_idx) < MIN_LEAF or len(right_idx) < MIN_LEAF:
        return -1, -1, -1, -1, np.argmax(np.bincount(y, minlength=n_classes))
    left = build_tree(X[left_idx], y[left_idx], depth+1, n_classes, rng)
    right = build_tree(X[right_idx], y[right_idx], depth+1, n_classes, rng)
    return feat, thr, left, right, -1

def flatten_tree(node, nodes, leaf_classes):
    feat, thr, left, right, leaf = node
    idx = len(nodes)
    nodes.append((feat, thr, 0, 0))  # left/right will be filled later
    if leaf >= 0:
        leaf_classes.append(leaf)
        nodes[idx] = (feat, thr, -1, -1)
    else:
        l_idx = flatten_tree(left, nodes, leaf_classes)
        r_idx = flatten_tree(right, nodes, leaf_classes)
        nodes[idx] = (feat, thr, l_idx, r_idx)
    return idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)
    root = build_tree(X, y, 0, C, rng)
    nodes, leaf_classes = [], []
    flatten_tree(root, nodes, leaf_classes)
    n_nodes = len(nodes)
    # pack
    feat_arr = np.array([n[0] for n in nodes], dtype=np.uint8)
    thr_arr  = np.array([n[1] for n in nodes], dtype=np.uint8)
    left_arr = np.array([n[2] for n in nodes], dtype=np.int32)
    right_arr= np.array([n[3] for n in nodes], dtype=np.int32)
    leaf_arr = np.array(leaf_classes, dtype=np.uint8)
    magic = 0x44454354
    out = struct.pack("<4I", magic, d, MAX_DEPTH, n_nodes)
    out += feat_arr.tobytes() + thr_arr.tobytes()
    out += left_arr.tobytes() + right_arr.tobytes()
    out += leaf_arr.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dectree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output record: 1 byte (class 0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x44454354) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], max_depth = hdr[2], n_nodes = hdr[3];
    if (d != 14) { fprintf(stderr, "expected 14 features\n"); return 3; }
    size_t expected = 16 + n_nodes * (1 + 1 + 4 + 4); /* feat,thr,left,right */
    /* leaf_class array follows, size = number of leaves (nodes with left==-1) */
    if (nw < (long)expected) { fprintf(stderr, "weights too small\n"); return 3; }
    uint8_t  *feat    = wb + 16;
    uint8_t  *thr     = feat + n_nodes;
    int32_t  *left    = (int32_t *)(thr + n_nodes);
    int32_t  *right   = left + n_nodes;
    uint8_t  *leaf_cls = (uint8_t *)(right + n_nodes);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld: %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (left[node] != -1) {
            uint8_t v = xi[feat[node]];
            node = (v <= thr[node]) ? left[node] : right[node];
        }
        unsigned char pred = leaf_cls[node];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```