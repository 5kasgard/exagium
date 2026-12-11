```hypothesis
We propose a shallow decision tree (max depth 5) on the same one-hot/z-scored encoding as label-linear.
Decision trees capture non-linear feature interactions and should improve accuracy over the linear model
while remaining extremely fast at inference (only a few comparisons per record).
If dev accuracy does not exceed label-linear's 0.8524, the hypothesis fails.
```

```python
"""label-tree: shallow decision tree on one-hot/z-scored tabular features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH = 5
MIN_SAMPLES_SPLIT = 10
MIN_SAMPLES_LEAF = 5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(y):
    """Gini impurity for 1D array of class labels (0/1)."""
    if len(y) == 0:
        return 0.0
    p1 = np.mean(y)
    p0 = 1.0 - p1
    return 1.0 - p0 * p0 - p1 * p1


def best_split(X, y, feature_idx, parent_gini, n_classes):
    """Find best threshold for a single continuous feature.
    Returns (threshold, left_idx, right_idx, gain) or (None, None, None, 0)."""
    vals = X[:, feature_idx]
    # Sort unique values
    uniq = np.unique(vals)
    if len(uniq) <= 1:
        return None, None, None, 0.0
    best_gain = 0.0
    best_thresh = None
    best_left = best_right = None
    n = len(y)
    for i in range(len(uniq) - 1):
        thresh = (uniq[i] + uniq[i + 1]) * 0.5
        left_mask = vals <= thresh
        right_mask = ~left_mask
        n_left = np.sum(left_mask)
        n_right = np.sum(right_mask)
        if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
            continue
        gini_left = gini(y[left_mask])
        gini_right = gini(y[right_mask])
        gain = parent_gini - (n_left * gini_left + n_right * gini_right) / n
        if gain > best_gain:
            best_gain = gain
            best_thresh = thresh
            best_left = left_mask
            best_right = right_mask
    return best_thresh, best_left, best_right, best_gain


def build_tree(X, y, depth, node_list, feature_indices):
    """Recursively build tree, appending nodes to node_list.
    Returns index of created node."""
    n_samples = len(y)
    # Stopping criteria
    if depth >= MAX_DEPTH or n_samples < MIN_SAMPLES_SPLIT or gini(y) == 0.0:
        # Leaf: majority class
        leaf_class = 1 if np.sum(y) > n_samples / 2 else 0
        node_list.append((-1, 0.0, leaf_class, 0))
        return len(node_list) - 1

    parent_gini = gini(y)
    best_gain = 0.0
    best_feat = None
    best_thresh = None
    best_left_mask = best_right_mask = None

    for feat in feature_indices:
        thresh, left_mask, right_mask, gain = best_split(X, y, feat, parent_gini, 2)
        if gain > best_gain:
            best_gain = gain
            best_feat = feat
            best_thresh = thresh
            best_left_mask = left_mask
            best_right_mask = right_mask

    if best_gain <= 0.0:
        leaf_class = 1 if np.sum(y) > n_samples / 2 else 0
        node_list.append((-1, 0.0, leaf_class, 0))
        return len(node_list) - 1

    # Recurse
    left_idx = build_tree(X[best_left_mask], y[best_left_mask], depth + 1, node_list, feature_indices)
    right_idx = build_tree(X[best_right_mask], y[best_right_mask], depth + 1, node_list, feature_indices)
    node_list.append((best_feat, best_thresh, left_idx, right_idx))
    return len(node_list) - 1


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    types = card["input"]["types"]
    C = card["classes"]

    # Build encoding: ordinal -> z-scored, categorical -> one-hot
    rng = np.random.default_rng(SEED)
    enc_info = []  # list of dict per column
    feature_start = 0
    for j, t in enumerate(types):
        col = X_bytes[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = col.mean(), col.std() or 1.0
            enc_info.append({
                "type": 0, "mean": float(mu), "std": float(sd),
                "feat_idx": feature_start, "n_feat": 1
            })
            feature_start += 1
        else:
            vals = np.unique(col)
            mapping = np.full(256, -1, dtype=np.int16)
            mapping[vals.astype(int)] = np.arange(len(vals), dtype=np.int16)
            enc_info.append({
                "type": 1, "mapping": mapping,
                "feat_idx": feature_start, "n_feat": len(vals)
            })
            feature_start += len(vals)
    D = feature_start

    # Build dense feature matrix Z (n x D) float32
    Z = np.zeros((n, D), dtype=np.float32)
    for j, info in enumerate(enc_info):
        col = X_bytes[:, j]
        if info["type"] == 0:
            idx = info["feat_idx"]
            Z[:, idx] = (col.astype(np.float32) - info["mean"]) / info["std"]
        else:
            base = info["feat_idx"]
            for val in range(256):
                fidx = info["mapping"][val]
                if fidx != -1:
                    Z[col == val, base + fidx] = 1.0

    # Train tree
    node_list = []  # each node: (feature_idx, threshold, left, right)  feature_idx=-1 for leaf
    feature_indices = np.arange(D, dtype=np.int32)
    build_tree(Z, y, 0, node_list, feature_indices)

    # Write weights.bin
    # Header: magic, version, d, D, C, n_nodes
    magic = 0x45455254  # "TREE" little-endian
    version = 1
    n_nodes = len(node_list)
    header = struct.pack("<6i", magic, version, d, D, C, n_nodes)
    out = bytearray(header)

    # Column encoding info
    for info in enc_info:
        out += struct.pack("<b", info["type"])
        if info["type"] == 0:
            out += struct.pack("<2f", info["mean"], info["std"])
        else:
            # 256 int16
            out += info["mapping"].astype("<i2").tobytes()

    # Nodes
    for node in node_list:
        feat_idx, thresh, left, right = node
        out += struct.pack("<i f 2i", feat_idx, thresh, left, right)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output record: 1 byte class (0/1). */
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
    int32_t feat_idx;   // -1 for leaf
    float threshold;
    int32_t left;
    int32_t right;
} Node;

typedef struct {
    int8_t type;        // 0 ordinal, 1 categorical
    union {
        struct { float mean, std; } ord;
        int16_t mapping[256];
    } u;
    int32_t feat_idx;
    int32_t n_feat;
} ColInfo;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x45455254) { fprintf(stderr, "bad magic\n"); return 3; }
    int version = hd[1];
    int d = hd[2];
    int D = hd[3];
    int C = hd[4];
    int n_nodes = hd[5];
    if (d != 14 || C != 2 || version != 1) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *p = wbuf + 24;
    ColInfo *cols = malloc(d * sizeof(ColInfo));
    for (int j = 0; j < d; j++) {
        cols[j].type = *((int8_t *)p); p += 1;
        if (cols[j].type == 0) {
            cols[j].u.ord.mean = *((float *)p); p += 4;
            cols[j].u.ord.std = *((float *)p); p += 4;
        } else {
            memcpy(cols[j].u.mapping, p, 256 * sizeof(int16_t)); p += 256 * sizeof(int16_t);
        }
        // feat_idx and n_feat not stored in file; we reconstruct by scanning
    }
    // Reconstruct feat_idx and n_feat by scanning cols in order
    int feat_counter = 0;
    for (int j = 0; j < d; j++) {
        cols[j].feat_idx = feat_counter;
        if (cols[j].type == 0) cols[j].n_feat = 1;
        else {
            int max_idx = -1;
            for (int v = 0; v < 256; v++) if (cols[j].u.mapping[v] > max_idx) max_idx = cols[j].u.mapping[v];
            cols[j].n_feat = max_idx + 1;
        }
        feat_counter += cols[j].n_feat;
    }
    if (feat_counter != D) { fprintf(stderr, "feature count mismatch\n"); return 3; }

    Node *nodes = malloc(n_nodes * sizeof(Node));
    memcpy(nodes, p, n_nodes * sizeof(Node));
    p += n_nodes * sizeof(Node);
    if (p != wbuf + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(D * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(features, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            ColInfo *ci = &cols[j];
            if (ci->type == 0) {
                features[ci->feat_idx] = (val - ci->u.ord.mean) / ci->u.ord.std;
            } else {
                int16_t fidx = ci->u.mapping[val];
                if (fidx != -1) features[ci->feat_idx + fidx] = 1.0f;
            }
        }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->feat_idx == -1) {
                out_byte = (unsigned char)nd->left;
                break;
            }
            if (features[nd->feat_idx] <= nd->threshold) node_idx = nd->left;
            else node_idx = nd->right;
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```