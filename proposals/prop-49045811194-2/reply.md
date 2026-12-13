```hypothesis
We propose a single decision tree (label-tree) that treats all 14 features as ordinal and splits on feature <= threshold. The data is already quantized (255 bins), making threshold splits natural. A shallow tree captures non-linear interactions that logistic regression misses, potentially beating label-linear's 0.8524 accuracy. Inference is just a few integer comparisons per item, so CPU cost should be lower than label-linear's 719 Ir/item. If the tuned tree cannot exceed label-linear on dev, it would indicate that linear models are already near-optimal for this dataset.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH_CANDIDATES = list(range(1, 11))  # 1..10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_tree(X, y, max_depth, d):
    n = X.shape[0]
    # node storage
    features = []
    thresholds = []
    lefts = []
    rights = []
    leaf_classes = []

    def new_node():
        features.append(-1)
        thresholds.append(0)
        lefts.append(-1)
        rights.append(-1)
        leaf_classes.append(-1)
        return len(features) - 1

    root = new_node()
    stack = [(root, np.arange(n), 0)]

    while stack:
        node_idx, indices, depth = stack.pop()
        if depth == max_depth or len(np.unique(y[indices])) == 1:
            majority = 1 if np.sum(y[indices]) > len(indices) / 2 else 0
            features[node_idx] = -1
            thresholds[node_idx] = 0
            lefts[node_idx] = -1
            rights[node_idx] = -1
            leaf_classes[node_idx] = majority
            continue

        total = len(indices)
        p1 = np.sum(y[indices]) / total
        parent_gini = 1 - p1 * p1 - (1 - p1) * (1 - p1)

        best_gain = -1.0
        best_feature = -1
        best_threshold = -1

        for f in range(d):
            col = X[indices, f]
            mask0 = (y[indices] == 0)
            mask1 = (y[indices] == 1)
            hist0 = np.bincount(col[mask0], minlength=256)
            hist1 = np.bincount(col[mask1], minlength=256)
            cum0 = np.cumsum(hist0)
            cum1 = np.cumsum(hist1)
            cum_total = cum0 + cum1
            total0 = cum0[-1]
            total1 = cum1[-1]

            left_total = cum_total[:-1]          # thresholds 0..254
            right_total = total - left_total
            valid = (left_total > 0) & (right_total > 0)
            if not np.any(valid):
                continue

            left_p1 = cum1[:-1] / left_total
            right_p1 = (total1 - cum1[:-1]) / right_total
            left_gini = 1 - left_p1 * left_p1 - (1 - left_p1) * (1 - left_p1)
            right_gini = 1 - right_p1 * right_p1 - (1 - right_p1) * (1 - right_p1)
            weighted_gini = (left_total * left_gini + right_total * right_gini) / total
            gain = parent_gini - weighted_gini

            gain_valid = gain[valid]
            if len(gain_valid) == 0:
                continue
            best_t_idx = np.argmax(gain_valid)
            valid_thresholds = np.where(valid)[0]
            best_t = valid_thresholds[best_t_idx]
            best_gain_f = gain_valid[best_t_idx]

            if (best_gain_f > best_gain or
                (best_gain_f == best_gain and (f < best_feature or (f == best_feature and best_t < best_threshold)))):
                best_gain = best_gain_f
                best_feature = f
                best_threshold = best_t

        if best_gain <= 0:
            majority = 1 if np.sum(y[indices]) > len(indices) / 2 else 0
            features[node_idx] = -1
            thresholds[node_idx] = 0
            lefts[node_idx] = -1
            rights[node_idx] = -1
            leaf_classes[node_idx] = majority
            continue

        left_mask = X[indices, best_feature] <= best_threshold
        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        left_idx = new_node()
        right_idx = new_node()

        features[node_idx] = best_feature
        thresholds[node_idx] = best_threshold
        lefts[node_idx] = left_idx
        rights[node_idx] = right_idx
        leaf_classes[node_idx] = -1

        stack.append((right_idx, right_indices, depth + 1))
        stack.append((left_idx, left_indices, depth + 1))

    return features, thresholds, lefts, rights, leaf_classes

def predict_tree(X, features, thresholds, lefts, rights, leaf_classes):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        node = 0
        while leaf_classes[node] == -1:
            f = features[node]
            t = thresholds[node]
            if X[i, f] <= t:
                node = lefts[node]
            else:
                node = rights[node]
        preds[i] = leaf_classes[node]
    return preds

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X.shape[0]

    # tuning split: last 20%
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_depth = 1
    best_acc = -1.0
    for depth in MAX_DEPTH_CANDIDATES:
        feats, thresh, lefts, rights, leafs = build_tree(X_train, y_train, depth, d)
        preds = predict_tree(X_tune, feats, thresh, lefts, rights, leafs)
        acc = np.mean(preds == y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    # retrain on full data
    feats, thresh, lefts, rights, leafs = build_tree(X, y, best_depth, d)
    n_nodes = len(feats)

    # write weights.bin
    magic = 0x54524545  # 'TREE'
    out = struct.pack("<IIIII", magic, d, best_depth, n_nodes, 2)
    for i in range(n_nodes):
        out += struct.pack("<i B i i b", feats[i], thresh[i], lefts[i], rights[i], leafs[i])
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    np.random.seed(SEED)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }

    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int max_depth = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int n_nodes = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    int n_classes = wb[16] | wb[17] << 8 | wb[18] << 16 | wb[19] << 24;
    if (n_classes != 2 || d != 14 || n_nodes <= 0) { fprintf(stderr, "bad weights header\n"); return 3; }

    long expected = 20 + (long)n_nodes * 14;  // 4+1+4+4+1 = 14 bytes per node
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    int32_t *features = malloc(n_nodes * sizeof(int32_t));
    uint8_t *thresholds = malloc(n_nodes * sizeof(uint8_t));
    int32_t *lefts = malloc(n_nodes * sizeof(int32_t));
    int32_t *rights = malloc(n_nodes * sizeof(int32_t));
    int8_t *leaf_classes = malloc(n_nodes * sizeof(int8_t));

    unsigned char *p = wb + 20;
    for (int i = 0; i < n_nodes; i++) {
        features[i] = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
        thresholds[i] = p[0]; p += 1;
        lefts[i] = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
        rights[i] = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
        leaf_classes[i] = (int8_t)p[0]; p += 1;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (leaf_classes[node] == -1) {
            int f = features[node];
            uint8_t t = thresholds[node];
            if (xi[f] <= t) node = lefts[node];
            else node = rights[node];
        }
        unsigned char best = (unsigned char)leaf_classes[node];
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```