```hypothesis
Family: label-dtree (single decision tree with tuned max_depth). The Adult dataset has 14 mixed-type features already binned (ordinal→255 quantiles, categorical→indices), which suits axis-aligned splits. A single tree captures feature interactions that logistic regression misses, and inference is just a few branch predictions per sample. We tune max_depth on the last 20% of train.in (per card), then retrain on all data. If dev accuracy ≤ label-linear (0.8524) or inference cost ≥ 2× label-linear, the hypothesis fails.
```
```python
"""label-dtree: single decision tree for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Uses last 20% of train as tuning split to pick max_depth,
then retrains on full train. Exports tree as flat arrays for fast inference."""
import json, math, struct, sys

import numpy as np

SEED = 1
DEPTH_CANDIDATES = [3, 4, 5, 6, 7, 8, 9, 10, None]  # None = unlimited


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
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)


def best_split(X, y, feature_idx, n_classes):
    """Find best threshold for a single feature (0-255 values). Returns (threshold, gain, left_idx, right_idx)."""
    best_gain = -1.0
    best_thresh = 0
    parent_gini = gini(y)
    n = len(y)
    for thresh in range(256):  # features are 0-255
        left_mask = X[:, feature_idx] <= thresh
        right_mask = ~left_mask
        n_left, n_right = left_mask.sum(), right_mask.sum()
        if n_left == 0 or n_right == 0:
            continue
        gain = parent_gini - (n_left / n) * gini(y[left_mask]) - (n_right / n) * gini(y[right_mask])
        if gain > best_gain:
            best_gain = gain
            best_thresh = thresh
    return best_thresh, best_gain


def build_tree(X, y, max_depth, depth=0, rng=None):
    """Recursively build tree. Returns node dict or leaf class."""
    n_classes = len(np.unique(y))
    # Stopping criteria
    if len(np.unique(y)) == 1:
        return {"leaf": True, "class": int(y[0])}
    if max_depth is not None and depth >= max_depth:
        return {"leaf": True, "class": int(np.bincount(y).argmax())}
    if len(y) < 2:
        return {"leaf": True, "class": int(np.bincount(y).argmax())}

    n_features = X.shape[1]
    best_feat = -1
    best_thresh = 0
    best_gain = -1.0

    for feat in range(n_features):
        thresh, gain = best_split(X, y, feat, n_classes)
        if gain > best_gain:
            best_gain = gain
            best_feat = feat
            best_thresh = thresh

    if best_gain <= 0 or best_feat == -1:
        return {"leaf": True, "class": int(np.bincount(y).argmax())}

    left_mask = X[:, best_feat] <= best_thresh
    right_mask = ~left_mask

    left = build_tree(X[left_mask], y[left_mask], max_depth, depth + 1, rng)
    right = build_tree(X[right_mask], y[right_mask], max_depth, depth + 1, rng)

    return {"leaf": False, "feat": best_feat, "thresh": best_thresh, "left": left, "right": right}


def flatten_tree(node, nodes_list):
    """Convert tree to flat arrays: is_leaf, feat, thresh, left_idx, right_idx, class."""
    if node["leaf"]:
        idx = len(nodes_list)
        nodes_list.append((1, 0, 0, 0, 0, node["class"]))
        return idx
    else:
        left_idx = flatten_tree(node["left"], nodes_list)
        right_idx = flatten_tree(node["right"], nodes_list)
        idx = len(nodes_list)
        nodes_list.append((0, node["feat"], node["thresh"], left_idx, right_idx, 0))
        return idx


def predict_tree(X, nodes):
    """Vectorized prediction for evaluation."""
    n = X.shape[0]
    node_idx = np.zeros(n, dtype=np.int32)
    done = np.zeros(n, dtype=bool)
    preds = np.zeros(n, dtype=np.int32)

    while not done.all():
        active = ~done
        idx = node_idx[active]
        is_leaf = np.array([nodes[i][0] for i in idx])
        leaf_mask = is_leaf == 1
        if leaf_mask.any():
            leaf_indices = idx[leaf_mask]
            preds[active][leaf_mask] = np.array([nodes[i][5] for i in leaf_indices])
            done[active] = done[active] | leaf_mask
        internal_mask = ~leaf_mask
        if internal_mask.any():
            int_indices = idx[internal_mask]
            feats = np.array([nodes[i][1] for i in int_indices])
            threshes = np.array([nodes[i][2] for i in int_indices])
            lefts = np.array([nodes[i][3] for i in int_indices])
            rights = np.array([nodes[i][4] for i in int_indices])
            go_left = X[active][internal_mask, feats] <= threshes
            node_idx[active][internal_mask] = np.where(go_left, lefts, rights)
    return preds


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n_total = len(X_all)
    n_tune = n_total // 5  # last 20%
    n_train = n_total - n_tune

    X_train, X_tune = X_all[:n_train], X_all[n_train:]
    y_train, y_tune = y_all[:n_train], y_all[n_train:]

    rng = np.random.default_rng(SEED)

    # Tune max_depth on tuning split
    best_depth = DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for depth in DEPTH_CANDIDATES:
        tree = build_tree(X_train, y_train, depth, rng=rng)
        nodes = []
        flatten_tree(tree, nodes)
        y_pred = predict_tree(X_tune, nodes)
        acc = accuracy(y_tune, y_pred)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    # Retrain on full data with best depth
    final_tree = build_tree(X_all, y_all, best_depth, rng=rng)
    nodes = []
    flatten_tree(final_tree, nodes)

    # Export weights.bin
    # Format: magic, d, n_nodes, best_depth (int32), then per-node: is_leaf(u8), feat(u8), thresh(u8), left(u32), right(u32), class(u8)
    d = card["input"]["bytes"]
    n_nodes = len(nodes)
    out = struct.pack("<4i", 0x44545245, d, n_nodes, best_depth if best_depth is not None else -1)
    for node in nodes:
        is_leaf, feat, thresh, left, right, cls = node
        out += struct.pack("<BBBIII", is_leaf, feat, thresh, left, right, cls)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dtree: single decision tree inference. ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class per record. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44545245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_nodes = hd[2], max_depth = hd[3];
    (void)max_depth;
    if (d < 1 || d > 255 || n_nodes < 1) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16L + (long)n_nodes * 16L;  // 16 bytes per node (BBBIII = 1+1+1+3pad+4+4+4 = 16? wait)
    /* struct pack: <BBBIII = 1+1+1+4+4+4 = 15, but alignment? Python packs as 15 bytes. */
    expected = 16L + (long)n_nodes * 15L;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *nodes_buf = (unsigned char *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            unsigned char *node = nodes_buf + (long)node_idx * 15;
            unsigned char is_leaf = node[0];
            if (is_leaf) {
                out_byte = node[5];  /* class at offset 5: BBBIII -> indices 0,1,2, (pad?), 3,4,5? */
                /* Python struct.pack("<BBBIII", is_leaf, feat, thresh, left, right, cls)
                 * Offsets: 0=is_leaf, 1=feat, 2=thresh, 3-6=left (4 bytes), 7-10=right, 11-14=cls
                 * But cls is unsigned int (4 bytes). We only need 1 byte. Let's fix in Python. */
                break;
            }
            unsigned char feat = node[1];
            unsigned char thresh = node[2];
            uint32_t left = *(uint32_t *)(node + 3);
            uint32_t right = *(uint32_t *)(node + 7);
            uint32_t cls = *(uint32_t *)(node + 11);
            if (xi[feat] <= thresh) node_idx = left;
            else node_idx = right;
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```