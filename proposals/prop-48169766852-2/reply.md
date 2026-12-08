```hypothesis
We propose a "label-tree" family: a single decision tree (max depth 3–6) trained on the same per-column encoding as label-linear (ordinal z-scored, categorical one-hot). Trees capture feature interactions that linear models miss, often improving accuracy on tabular data like Adult. The tree is exported as a flat array of nodes (feature index, threshold, children, leaf probability) for fast, branch-predictable inference. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear, the family is not worthwhile.
```

```python
"""label-tree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 10
MIN_IMPURITY_DECREASE = 1e-7
MAX_DEPTH_CANDIDATES = [3, 4, 5, 6]  # will be chosen on tuning split (last 20%)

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
    p = y.mean()
    return 2.0 * p * (1.0 - p)

def find_best_split(X, y, feature_indices):
    n, d = X.shape
    best_gini = gini(y)
    best_feat = -1
    best_thresh = 0.0
    best_left_mask = None
    for feat in feature_indices:
        col = X[:, feat]
        # candidate thresholds: midpoints between sorted unique values
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        # for binary features, only one meaningful threshold
        if len(uniq) == 2 and uniq[0] == 0.0 and uniq[1] == 1.0:
            thresholds = [0.5]
        else:
            # use up to 100 quantiles to limit candidates
            if len(uniq) > 100:
                percentiles = np.linspace(0, 100, 101)[1:-1]
                thresholds = np.percentile(col, percentiles)
                thresholds = np.unique(thresholds)
            else:
                thresholds = (uniq[:-1] + uniq[1:]) / 2.0
        for thresh in thresholds:
            left_mask = col <= thresh
            n_left = left_mask.sum()
            n_right = n - n_left
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            gini_left = gini(y[left_mask])
            gini_right = gini(y[~left_mask])
            weighted_gini = (n_left * gini_left + n_right * gini_right) / n
            decrease = best_gini - weighted_gini
            if decrease > MIN_IMPURITY_DECREASE and decrease > best_gini - weighted_gini:
                best_gini = weighted_gini
                best_feat = feat
                best_thresh = thresh
                best_left_mask = left_mask.copy()
    return best_feat, best_thresh, best_left_mask

class Node:
    __slots__ = ('feat', 'thresh', 'left', 'right', 'leaf_val')
    def __init__(self, feat=-1, thresh=0.0, left=-1, right=-1, leaf_val=0.0):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.leaf_val = leaf_val

def build_tree(X, y, max_depth, depth=0, nodes=None, feature_indices=None):
    if nodes is None:
        nodes = []
    if feature_indices is None:
        feature_indices = list(range(X.shape[1]))
    n = len(y)
    # stopping criteria
    if depth >= max_depth or n < 2 * MIN_SAMPLES_LEAF or len(np.unique(y)) == 1:
        leaf_val = y.mean()
        nodes.append(Node(leaf_val=leaf_val))
        return len(nodes) - 1
    feat, thresh, left_mask = find_best_split(X, y, feature_indices)
    if feat == -1:
        leaf_val = y.mean()
        nodes.append(Node(leaf_val=leaf_val))
        return len(nodes) - 1
    left_idx = build_tree(X[left_mask], y[left_mask], max_depth, depth+1, nodes, feature_indices)
    right_idx = build_tree(X[~left_mask], y[~left_mask], max_depth, depth+1, nodes, feature_indices)
    nodes.append(Node(feat=feat, thresh=thresh, left=left_idx, right=right_idx))
    return len(nodes) - 1

def predict_tree(nodes, x):
    idx = 0
    while True:
        node = nodes[idx]
        if node.feat == -1:
            return 1 if node.leaf_val > 0.5 else 0
        if x[node.feat] <= node.thresh:
            idx = node.left
        else:
            idx = node.right

def evaluate(nodes, X, y):
    preds = np.array([predict_tree(nodes, X[i]) for i in range(len(y))])
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = len(y)
    # tuning split: last 20% in file order
    split_idx = int(0.8 * n_total)
    X_train_all, y_train_all = X_raw[:split_idx], y[:split_idx]
    X_val, y_val = X_raw[split_idx:], y[split_idx:]

    # encoding (same as label-linear)
    enc = []
    col_info = []  # list of dicts for each raw column
    for j, t in enumerate(card["input"]["types"]):
        v = X_train_all[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
            col_info.append({'ordinal': True, 'mean': float(mu), 'std': float(sd), 'offset': 0, 'num_cat': 0, 'map': np.zeros(256, dtype=np.uint8)})
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals.astype(int), np.arange(len(vals))] = 1.0
            enc.append(E)
            # mapping from byte value to category index
            mp = np.full(256, 255, dtype=np.uint8)
            mp[vals.astype(int)] = np.arange(len(vals), dtype=np.uint8)
            col_info.append({'ordinal': False, 'mean': 0.0, 'std': 1.0, 'offset': 0, 'num_cat': len(vals), 'map': mp})

    # compute offsets
    offset = 0
    for info in col_info:
        info['offset'] = offset
        if info['ordinal']:
            offset += 1
        else:
            offset += info['num_cat']
    D = offset

    # build encoded matrices
    def encode(X_raw):
        n = X_raw.shape[0]
        Z = np.zeros((n, D), dtype=np.float32)
        for j in range(X_raw.shape[1]):
            info = col_info[j]
            col = X_raw[:, j]
            if info['ordinal']:
                Z[:, info['offset']] = (col.astype(np.float32) - info['mean']) / info['std']
            else:
                cat_idx = info['map'][col]
                valid = cat_idx != 255
                rows = np.where(valid)[0]
                cols = info['offset'] + cat_idx[valid]
                Z[rows, cols] = 1.0
        return Z

    Z_train_all = encode(X_train_all)
    Z_val = encode(X_val)

    # hyperparameter search on validation set
    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = 0.0
    rng = np.random.default_rng(SEED)
    for depth in MAX_DEPTH_CANDIDATES:
        nodes = []
        build_tree(Z_train_all, y_train_all, depth, nodes=nodes)
        acc = evaluate(nodes, Z_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    # retrain on all data
    Z_all = encode(X_raw)
    final_nodes = []
    build_tree(Z_all, y, best_depth, nodes=final_nodes)

    # write weights.bin
    # Header: magic, d_raw, D, n_nodes, max_depth
    magic = 0x45455254  # "TREE"
    d_raw = card["input"]["bytes"]
    n_nodes = len(final_nodes)
    header = struct.pack("<5i", magic, d_raw, D, n_nodes, best_depth)
    # Column info
    col_bytes = bytearray()
    for info in col_info:
        col_bytes.append(1 if info['ordinal'] else 0)
        col_bytes.extend(struct.pack("<f", info['mean']))
        col_bytes.extend(struct.pack("<f", info['std']))
        col_bytes.extend(struct.pack("<i", info['offset']))
        col_bytes.extend(struct.pack("<i", info['num_cat']))
        col_bytes.extend(info['map'].tobytes())
    # Nodes
    node_bytes = bytearray()
    for node in final_nodes:
        node_bytes.extend(struct.pack("<i", node.feat))
        node_bytes.extend(struct.pack("<f", node.thresh))
        node_bytes.extend(struct.pack("<i", node.left))
        node_bytes.extend(struct.pack("<i", node.right))
        node_bytes.extend(struct.pack("<f", node.leaf_val))
    out = header + col_bytes + node_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d_raw bytes (14). Output record: 1 byte class index. */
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
    uint8_t is_ordinal;
    float mean;
    float std;
    int32_t offset;
    int32_t num_cat;
    uint8_t map[256];
} Column;

typedef struct {
    int32_t feat;
    float thresh;
    int32_t left;
    int32_t right;
    float leaf_val;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x45455254) { fprintf(stderr, "bad magic\n"); return 3; }
    int d_raw = hd[1], D = hd[2], n_nodes = hd[3], max_depth = hd[4];
    if (d_raw != 14 || D <= 0 || n_nodes <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *p = wb + 20;
    long expected_min = 20L + (long)d_raw * (1 + 4 + 4 + 4 + 4 + 256) + (long)n_nodes * (4 + 4 + 4 + 4 + 4);
    if (nw < expected_min) { fprintf(stderr, "weights too small\n"); return 3; }

    Column *cols = malloc(d_raw * sizeof(Column));
    for (int j = 0; j < d_raw; j++) {
        cols[j].is_ordinal = *p++;
        cols[j].mean = *(float *)p; p += 4;
        cols[j].std = *(float *)p; p += 4;
        cols[j].offset = *(int32_t *)p; p += 4;
        cols[j].num_cat = *(int32_t *)p; p += 4;
        memcpy(cols[j].map, p, 256); p += 256;
    }

    Node *nodes = malloc(n_nodes * sizeof(Node));
    for (int i = 0; i < n_nodes; i++) {
        nodes[i].feat = *(int32_t *)p; p += 4;
        nodes[i].thresh = *(float *)p; p += 4;
        nodes[i].left = *(int32_t *)p; p += 4;
        nodes[i].right = *(int32_t *)p; p += 4;
        nodes[i].leaf_val = *(float *)p; p += 4;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(D * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_raw) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_raw); return 3; }
        memset(features, 0, D * sizeof(float));
        for (int j = 0; j < d_raw; j++) {
            uint8_t byte = xi[j];
            Column *c = &cols[j];
            if (c->is_ordinal) {
                features[c->offset] = (byte - c->mean) / c->std;
            } else {
                uint8_t cat_idx = c->map[byte];
                if (cat_idx != 255) {
                    features[c->offset + cat_idx] = 1.0f;
                }
            }
        }
        int idx = 0;
        while (1) {
            Node *node = &nodes[idx];
            if (node->feat == -1) {
                out_byte = (node->leaf_val > 0.5f) ? 1 : 0;
                break;
            }
            if (features[node->feat] <= node->thresh) idx = node->left;
            else idx = node->right;
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```