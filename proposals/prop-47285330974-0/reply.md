```hypothesis
Family: label-rf (Random Forest). Bagged decision trees capture pixel interactions non-linearly without sequential boosting overhead. Expect >0.97 dev accuracy at <15k Ir/item (vs label-linear 0.9613/5k, label-gbdt 0.9791/42k). Fails if dev accuracy ≤0.965 or Ir/item >15k.
```
```python
"""Random Forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic 0x52463100, n_trees, max_depth, n_classes, n_features;
then per tree: nodes_count, then arrays of int32 feature_idx, int16 threshold, int32 left, int32 right, uint8 leaf_class."""
import json, struct, sys
import numpy as np

SEED = 1
N_TREES = 30
MAX_DEPTH = 12
MIN_SAMPLES_SPLIT = 5
MIN_SAMPLES_LEAF = 2
MAX_FEATURES = 8  # sqrt(64) = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_impurity(y, n_classes):
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y, minlength=n_classes)
    probs = counts / len(y)
    return 1.0 - np.sum(probs * probs)


def best_split(X, y, feature_indices, n_classes, rng):
    best_gain = -1.0
    best_feat = -1
    best_thresh = 0
    parent_imp = gini_impurity(y, n_classes)
    n_samples = len(y)
    for feat in feature_indices:
        vals = X[:, feat]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) / 2.0
        for thresh in thresholds:
            left_mask = vals <= thresh
            right_mask = ~left_mask
            n_left, n_right = left_mask.sum(), right_mask.sum()
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            gain = parent_imp - (n_left / n_samples) * gini_impurity(y[left_mask], n_classes) \
                                - (n_right / n_samples) * gini_impurity(y[right_mask], n_classes)
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
    return best_feat, best_thresh, best_gain


def build_tree(X, y, n_classes, n_features, depth, rng):
    n_samples = len(y)
    if depth >= MAX_DEPTH or n_samples < MIN_SAMPLES_SPLIT or len(np.unique(y)) == 1:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        return {'leaf': True, 'class': leaf_class}
    feat_indices = rng.choice(n_features, MAX_FEATURES, replace=False)
    feat, thresh, gain = best_split(X, y, feat_indices, n_classes, rng)
    if gain <= 0:
        leaf_class = np.bincount(y, minlength=n_classes).argmax()
        return {'leaf': True, 'class': leaf_class}
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], n_classes, n_features, depth + 1, rng)
    right = build_tree(X[right_mask], y[right_mask], n_classes, n_features, depth + 1, rng)
    return {'leaf': False, 'feat': feat, 'thresh': thresh, 'left': left, 'right': right}


def flatten_tree(node, nodes_list):
    """Pre-order traversal, returns node index."""
    idx = len(nodes_list)
    if node['leaf']:
        nodes_list.append((0, 0, -1, -1, node['class']))
    else:
        # placeholder, will fill after children
        left_idx = flatten_tree(node['left'], nodes_list)
        right_idx = flatten_tree(node['right'], nodes_list)
        # threshold scaled to int16 (values 0-16, so *100 fits)
        thresh_int = int(round(node['thresh'] * 100))
        nodes_list.append((node['feat'], thresh_int, left_idx, right_idx, 0))
        # update current node's entry
        nodes_list[idx] = (node['feat'], thresh_int, left_idx, right_idx, 0)
    return idx


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_samples, n_features = X.shape
    n_classes = card["classes"]

    rng = np.random.default_rng(SEED)
    trees_nodes = []

    for t in range(N_TREES):
        # bootstrap sample
        idx = rng.choice(n_samples, n_samples, replace=True)
        X_boot, y_boot = X[idx], y[idx]
        tree = build_tree(X_boot, y_boot, n_classes, n_features, 0, rng)
        nodes = []
        flatten_tree(tree, nodes)
        trees_nodes.append(nodes)

    # Serialize
    # Header: magic, n_trees, max_depth, n_classes, n_features
    out = struct.pack("<5I", 0x52463100, N_TREES, MAX_DEPTH, n_classes, n_features)
    for nodes in trees_nodes:
        out += struct.pack("<I", len(nodes))
        for feat, thresh, left, right, leaf_class in nodes:
            out += struct.pack("<I h i i B", feat, thresh, left, right, leaf_class)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Random Forest inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (majority vote). */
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

typedef struct { uint32_t feat; int16_t thresh; int32_t left; int32_t right; uint8_t leaf_class; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x52463100) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t n_trees = hdr[1], max_depth = hdr[2], n_classes = hdr[3], n_features = hdr[4];
    if (n_classes < 1 || n_classes > 256 || n_features == 0) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t *votes = calloc(n_classes, sizeof(uint32_t));

    const unsigned char *p = wb + 20;
    const unsigned char *end = wb + nw;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(uint32_t));

        for (uint32_t t = 0; t < n_trees; t++) {
            if (p + 4 > end) { fprintf(stderr, "truncated tree count\n"); return 3; }
            uint32_t n_nodes = *(uint32_t *)p; p += 4;
            if (p + n_nodes * 16 > end) { fprintf(stderr, "truncated tree nodes\n"); return 3; }
            Node *nodes = (Node *)p; p += n_nodes * 16;
            uint32_t node_idx = 0;
            while (1) {
                Node nd = nodes[node_idx];
                if (nd.left == -1 && nd.right == -1) { votes[nd.leaf_class]++; break; }
                uint8_t val = xi[nd.feat];
                int16_t thresh = nd.thresh;
                if ((int)val * 100 <= thresh) node_idx = nd.left;
                else node_idx = nd.right;
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < n_classes; c++) if (votes[c] > votes[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```