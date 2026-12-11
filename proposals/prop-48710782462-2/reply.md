```hypothesis
Family: label-dtree (single decision tree on the label-linear encoding).  
Why: The Adult dataset has mixed ordinal/categorical features; a tree can capture non-linear interactions that linear models miss, while remaining extremely fast at inference (no matrix multiplies).  
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear, the family does not improve the frontier.
```

```python
"""label-dtree: single decision tree on the label-linear encoding.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Weights format:
  magic 0x44545231 ('DTR1'), d, total_dim, n_nodes
  per-feature encoding params (ordinal: mean,std; categorical: n_cat, categories[256] as int16)
  nodes: is_leaf(u8), if leaf: class(u8) else: feat_idx(i16), threshold(f32), left(i32), right(i32)"""
import json, math, struct, sys
import numpy as np

SEED = 1
TUNE_FRAC = 0.2
MAX_DEPTH_GRID = [5, 8, 10, 12]
MIN_LEAF_GRID = [5, 10, 20]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_encoding(X, types):
    """Return (encoders, total_dim) where encoders[j] = (type, params).
    type 0=ordinal: params=(mean, std)
    type 1=categorical: params=(n_cat, cat_list, map256) where map256[int] -> index or -1"""
    encoders = []
    total_dim = 0
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mu = col.mean()
            sd = col.std()
            if sd == 0:
                sd = 1.0
            encoders.append((0, (np.float32(mu), np.float32(sd))))
            total_dim += 1
        else:
            vals = np.unique(col)
            n_cat = len(vals)
            # mapping from byte value to index in vals, -1 for unseen
            map256 = np.full(256, -1, dtype=np.int16)
            map256[vals] = np.arange(n_cat, dtype=np.int16)
            encoders.append((1, (np.uint16(n_cat), vals.astype(np.uint8), map256)))
            total_dim += n_cat
    return encoders, total_dim

def encode_batch(X, encoders, total_dim):
    """X (n, d) uint8 -> Z (n, total_dim) float32"""
    n, d = X.shape
    Z = np.zeros((n, total_dim), dtype=np.float32)
    off = 0
    for j, (typ, params) in enumerate(encoders):
        if typ == 0:
            mu, sd = params
            Z[:, off] = (X[:, j].astype(np.float32) - mu) / sd
            off += 1
        else:
            n_cat, _, map256 = params
            idx = map256[X[:, j]]
            # vectorized one-hot
            rows = np.arange(n)
            valid = idx != -1
            Z[rows[valid], off + idx[valid]] = 1.0
            off += n_cat
    return Z

class TreeNode:
    __slots__ = ('is_leaf', 'class_label', 'feat_idx', 'threshold', 'left', 'right')
    def __init__(self):
        self.is_leaf = False
        self.class_label = 0
        self.feat_idx = -1
        self.threshold = 0.0
        self.left = -1
        self.right = -1

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat_indices, min_leaf):
    n, m = X.shape
    best_gain = -1.0
    best_feat = -1
    best_thresh = 0.0
    parent_gini = gini(y)
    for f in feat_indices:
        xf = X[:, f]
        # unique sorted values
        uniq = np.unique(xf)
        if len(uniq) <= 1:
            continue
        # candidate thresholds: midpoints
        threshes = (uniq[:-1] + uniq[1:]) * 0.5
        # vectorized evaluation
        for th in threshes:
            left_mask = xf <= th
            right_mask = ~left_mask
            nl, nr = left_mask.sum(), right_mask.sum()
            if nl < min_leaf or nr < min_leaf:
                continue
            gain = parent_gini - (nl * gini(y[left_mask]) + nr * gini(y[right_mask])) / n
            if gain > best_gain:
                best_gain = gain
                best_feat = f
                best_thresh = th
    return best_feat, best_thresh, best_gain

def build_tree(X, y, max_depth, min_leaf, depth=0, node_list=None, feat_indices=None):
    if node_list is None:
        node_list = []
    if feat_indices is None:
        feat_indices = list(range(X.shape[1]))
    node = TreeNode()
    node_idx = len(node_list)
    node_list.append(node)
    # stopping criteria
    if depth >= max_depth or len(y) < 2 * min_leaf or gini(y) == 0.0:
        node.is_leaf = True
        node.class_label = np.bincount(y).argmax()
        return node_idx
    # find best split
    best_feat, best_thresh, best_gain = best_split(X, y, feat_indices, min_leaf)
    if best_gain <= 0:
        node.is_leaf = True
        node.class_label = np.bincount(y).argmax()
        return node_idx
    node.is_leaf = False
    node.feat_idx = best_feat
    node.threshold = best_thresh
    left_mask = X[:, best_feat] <= best_thresh
    right_mask = ~left_mask
    node.left = build_tree(X[left_mask], y[left_mask], max_depth, min_leaf, depth+1, node_list, feat_indices)
    node.right = build_tree(X[right_mask], y[right_mask], max_depth, min_leaf, depth+1, node_list, feat_indices)
    return node_idx

def train_tree(X, y, max_depth, min_leaf):
    nodes = []
    build_tree(X, y, max_depth, min_leaf, 0, nodes)
    return nodes

def evaluate_tree(nodes, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node.is_leaf:
                if node.class_label == y[i]:
                    correct += 1
                break
            if X[i, node.feat_idx] <= node.threshold:
                node_idx = node.left
            else:
                node_idx = node.right
    return correct / n

def flatten_nodes(nodes):
    """Convert list of TreeNode to flat arrays for serialization."""
    n_nodes = len(nodes)
    is_leaf = np.zeros(n_nodes, dtype=np.uint8)
    class_label = np.zeros(n_nodes, dtype=np.uint8)
    feat_idx = np.zeros(n_nodes, dtype=np.int16)
    threshold = np.zeros(n_nodes, dtype=np.float32)
    left = np.zeros(n_nodes, dtype=np.int32)
    right = np.zeros(n_nodes, dtype=np.int32)
    for i, node in enumerate(nodes):
        is_leaf[i] = 1 if node.is_leaf else 0
        if node.is_leaf:
            class_label[i] = node.class_label
        else:
            feat_idx[i] = node.feat_idx
            threshold[i] = node.threshold
            left[i] = node.left
            right[i] = node.right
    return is_leaf, class_label, feat_idx, threshold, left, right

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # split tuning set (last 20%)
    tune_size = int(n * TUNE_FRAC)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # compute encoding on training portion
    encoders, total_dim = compute_encoding(X_train, types)
    Z_train = encode_batch(X_train, encoders, total_dim)
    Z_tune = encode_batch(X_tune, encoders, total_dim)

    # grid search
    best_acc = -1.0
    best_params = None
    rng = np.random.default_rng(SEED)
    for max_depth in MAX_DEPTH_GRID:
        for min_leaf in MIN_LEAF_GRID:
            nodes = train_tree(Z_train, y_train, max_depth, min_leaf)
            acc = evaluate_tree(nodes, Z_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
    print(f"Tuned: max_depth={best_params[0]}, min_leaf={best_params[1]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best params, using encoding from all data
    encoders_full, total_dim_full = compute_encoding(X, types)
    Z_full = encode_batch(X, encoders_full, total_dim_full)
    nodes = train_tree(Z_full, y, best_params[0], best_params[1])
    is_leaf, class_label, feat_idx, threshold, left, right = flatten_nodes(nodes)

    # serialize weights.bin
    # header: magic, d, total_dim, n_nodes
    magic = 0x44545231  # 'DTR1'
    n_nodes = len(nodes)
    header = struct.pack("<4i", magic, d, total_dim_full, n_nodes)
    # per-feature encoding
    enc_bytes = bytearray()
    for typ, params in encoders_full:
        enc_bytes.append(typ)
        if typ == 0:  # ordinal
            mu, sd = params
            enc_bytes += struct.pack("<2f", mu, sd)
        else:  # categorical
            n_cat, cat_list, map256 = params
            enc_bytes += struct.pack("<H", n_cat)
            enc_bytes += cat_list.tobytes()  # n_cat bytes
            enc_bytes += map256.tobytes()    # 256 * int16 = 512 bytes
    # nodes
    node_bytes = bytearray()
    node_bytes += is_leaf.tobytes()
    node_bytes += class_label.tobytes()
    node_bytes += feat_idx.tobytes()
    node_bytes += threshold.tobytes()
    node_bytes += left.tobytes()
    node_bytes += right.tobytes()

    out = header + enc_bytes + node_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dtree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output record: 1 byte class.
 * Weights format matches train.py. */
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

/* encoding parameters per feature */
typedef struct {
    uint8_t type;          // 0 ordinal, 1 categorical
    float mean, std;       // ordinal
    uint16_t n_cat;        // categorical
    const uint8_t *cats;   // categorical: list of seen categories (length n_cat)
    const int16_t *map256; // categorical: 256 entries mapping byte->index or -1
    int offset;            // starting column in feature vector
} FeatureEnc;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x44545231) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hdr[1];
    int total_dim = hdr[2];
    int n_nodes = hdr[3];
    unsigned char *p = wb + 16;

    /* read feature encodings */
    FeatureEnc *fenc = calloc(d, sizeof(FeatureEnc));
    int feat_off = 0;
    for (int j = 0; j < d; j++) {
        fenc[j].type = *p++;
        if (fenc[j].type == 0) {
            fenc[j].mean = *(float *)p; p += 4;
            fenc[j].std  = *(float *)p; p += 4;
            fenc[j].offset = feat_off++;
        } else {
            fenc[j].n_cat = *(uint16_t *)p; p += 2;
            fenc[j].cats = p; p += fenc[j].n_cat;
            fenc[j].map256 = (int16_t *)p; p += 256 * sizeof(int16_t);
            fenc[j].offset = feat_off;
            feat_off += fenc[j].n_cat;
        }
    }
    if (feat_off != total_dim) { fprintf(stderr, "encoding dimension mismatch\n"); return 3; }

    /* read nodes */
    uint8_t *is_leaf = p; p += n_nodes;
    uint8_t *class_label = p; p += n_nodes;
    int16_t *feat_idx = (int16_t *)p; p += n_nodes * sizeof(int16_t);
    float *threshold = (float *)p; p += n_nodes * sizeof(float);
    int32_t *left = (int32_t *)p; p += n_nodes * sizeof(int32_t);
    int32_t *right = (int32_t *)p; p += n_nodes * sizeof(int32_t);

    /* input records */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(total_dim * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(features, 0, total_dim * sizeof(float));
        for (int j = 0; j < d; j++) {
            if (fenc[j].type == 0) {
                features[fenc[j].offset] = (xi[j] - fenc[j].mean) / fenc[j].std;
            } else {
                int16_t idx = fenc[j].map256[xi[j]];
                if (idx != -1) features[fenc[j].offset + idx] = 1.0f;
            }
        }
        int node = 0;
        while (1) {
            if (is_leaf[node]) {
                unsigned char cls = class_label[node];
                put_rec(stdout, &cls, 1);
                break;
            }
            float val = features[feat_idx[node]];
            if (val <= threshold[node]) node = left[node];
            else node = right[node];
        }
    }
    return 0;
}
```