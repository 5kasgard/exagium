```hypothesis
A shallow decision tree (max depth 5) on the same one-hot/z-scored encoding as label-linear will capture non-linear feature interactions and beat linear accuracy (0.8524) with similar or lower inference cost (tree inference is a few comparisons). If it fails to beat linear, the task is predominantly linear or the tree overfits without boosting.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)

# hyperparameter grid for tuning split
MAX_DEPTH_OPTS = [3, 4, 5, 6]
MIN_LEAF_OPTS = [5, 10, 20]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoding(X, types):
    """Return encoding_info list and encoded matrix Z (float32)."""
    n, d = X.shape
    enc_info = []
    Z_parts = []
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mu = col.mean()
            sd = col.std()
            if sd == 0:
                sd = 1.0
            enc_info.append({"type": 0, "mean": float(mu), "std": float(sd)})
            Z_parts.append(((col - mu) / sd).astype(np.float32)[:, None])
        else:
            vals = np.unique(col)
            mapping = np.full(256, 255, dtype=np.uint8)
            mapping[vals] = np.arange(len(vals), dtype=np.uint8)
            enc_info.append({"type": 1, "num_cat": int(len(vals)), "mapping": mapping})
            # one-hot
            oh = np.zeros((n, len(vals)), dtype=np.float32)
            oh[np.arange(n), mapping[col]] = 1.0
            Z_parts.append(oh)
    Z = np.concatenate(Z_parts, axis=1)
    return enc_info, Z

class DecisionTree:
    def __init__(self, max_depth=5, min_samples_leaf=10):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.nodes = []  # list of dicts
        self.n_features = 0
        self.is_binary = None

    def gini(self, y, idx):
        if len(idx) == 0:
            return 0.0
        _, counts = np.unique(y[idx], return_counts=True)
        p = counts / len(idx)
        return 1.0 - np.sum(p * p)

    def best_split(self, X, y, idx, is_binary):
        n = len(idx)
        if n < 2 * self.min_samples_leaf:
            return None, None, None, None
        best_gini = 1.0
        best_feat = -1
        best_thresh = 0.0
        parent_gini = self.gini(y, idx)
        for f in range(self.n_features):
            vals = X[idx, f]
            if is_binary[f]:
                # binary feature: split at 0.5
                left = idx[vals <= 0.5]
                right = idx[vals > 0.5]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                g = (len(left) * self.gini(y, left) + len(right) * self.gini(y, right)) / n
                if g < best_gini:
                    best_gini = g
                    best_feat = f
                    best_thresh = 0.5
            else:
                # continuous: try unique values
                uniq = np.unique(vals)
                if len(uniq) <= 1:
                    continue
                # midpoints
                threshes = (uniq[:-1] + uniq[1:]) / 2.0
                for th in threshes:
                    left = idx[vals <= th]
                    right = idx[vals > th]
                    if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                        continue
                    g = (len(left) * self.gini(y, left) + len(right) * self.gini(y, right)) / n
                    if g < best_gini:
                        best_gini = g
                        best_feat = f
                        best_thresh = th
        if best_feat == -1:
            return None, None, None, None
        left_idx = idx[X[idx, best_feat] <= best_thresh]
        right_idx = idx[X[idx, best_feat] > best_thresh]
        return best_feat, best_thresh, left_idx, right_idx

    def build(self, X, y, idx, depth):
        node_idx = len(self.nodes)
        self.nodes.append({})  # placeholder
        # stopping criteria
        if depth >= self.max_depth or len(idx) < self.min_samples_leaf:
            # leaf
            classes, counts = np.unique(y[idx], return_counts=True)
            leaf_class = int(classes[np.argmax(counts)])
            self.nodes[node_idx] = {"leaf": True, "class": leaf_class}
            return node_idx
        # check purity
        if len(np.unique(y[idx])) == 1:
            leaf_class = int(y[idx[0]])
            self.nodes[node_idx] = {"leaf": True, "class": leaf_class}
            return node_idx
        # find split
        feat, thresh, left_idx, right_idx = self.best_split(X, y, idx, self.is_binary)
        if feat is None:
            classes, counts = np.unique(y[idx], return_counts=True)
            leaf_class = int(classes[np.argmax(counts)])
            self.nodes[node_idx] = {"leaf": True, "class": leaf_class}
            return node_idx
        left_child = self.build(X, y, left_idx, depth + 1)
        right_child = self.build(X, y, right_idx, depth + 1)
        self.nodes[node_idx] = {
            "leaf": False,
            "feat": int(feat),
            "thresh": float(thresh),
            "left": left_child,
            "right": right_child
        }
        return node_idx

    def fit(self, X, y):
        self.n_features = X.shape[1]
        # determine binary features: those with only 0/1 values
        self.is_binary = np.all((X == 0) | (X == 1), axis=0)
        self.nodes = []
        idx = np.arange(X.shape[0], dtype=np.int32)
        self.build(X, y, idx, 0)

    def predict_one(self, x):
        node = 0
        while True:
            n = self.nodes[node]
            if n["leaf"]:
                return n["class"]
            if x[n["feat"]] <= n["thresh"]:
                node = n["left"]
            else:
                node = n["right"]

    def evaluate(self, X, y):
        preds = np.array([self.predict_one(X[i]) for i in range(X.shape[0])])
        return np.mean(preds == y)

def write_weights(card, enc_info, tree, path):
    d = card["input"]["bytes"]
    C = card["classes"]
    # compute num_features and offsets
    num_features = 0
    offsets = []
    for info in enc_info:
        offsets.append(num_features)
        if info["type"] == 0:
            num_features += 1
        else:
            num_features += info["num_cat"]
    # count nodes
    num_nodes = len(tree.nodes)
    # header
    out = bytearray()
    out += struct.pack("<IIII", 0x44545245, d, num_features, num_nodes)
    # per-column encoding
    for info in enc_info:
        if info["type"] == 0:
            out += struct.pack("<Bff", 0, info["mean"], info["std"])
        else:
            out += struct.pack("<BH", 1, info["num_cat"])
            out += info["mapping"].tobytes()  # 256 bytes
    # nodes
    for n in tree.nodes:
        if n["leaf"]:
            out += struct.pack("<BBHIfII", 1, n["class"], 0, 0, 0.0, 0, 0)
        else:
            out += struct.pack("<BBHIfII", 0, 0, 0, n["feat"], n["thresh"], n["left"], n["right"])
    open(path, "wb").write(out)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    n = X.shape[0]
    split = int(0.8 * n)
    # tuning split: last 20%
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    # build encoding on training portion for tuning
    enc_info_train, Z_train = build_encoding(X_train, types)
    _, Z_tune = build_encoding(X_tune, types)  # uses same encoding? Need to apply train encoding to tune.
    # Actually, we must apply the encoding derived from X_train to X_tune.
    # So we need a function that encodes given enc_info.
    def encode_with_info(X, enc_info):
        n, d = X.shape
        parts = []
        for j, info in enumerate(enc_info):
            col = X[:, j]
            if info["type"] == 0:
                parts.append(((col - info["mean"]) / info["std"]).astype(np.float32)[:, None])
            else:
                mapping = info["mapping"]
                num_cat = info["num_cat"]
                oh = np.zeros((n, num_cat), dtype=np.float32)
                idx = mapping[col]
                valid = idx != 255
                oh[valid, idx[valid]] = 1.0
                parts.append(oh)
        return np.concatenate(parts, axis=1)

    Z_tune = encode_with_info(X_tune, enc_info_train)

    best_acc = -1.0
    best_params = None
    best_tree = None
    for max_depth in MAX_DEPTH_OPTS:
        for min_leaf in MIN_LEAF_OPTS:
            tree = DecisionTree(max_depth=max_depth, min_samples_leaf=min_leaf)
            tree.fit(Z_train, y_train)
            acc = tree.evaluate(Z_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_leaf)
                best_tree = tree
    print(f"Best params: depth={best_params[0]}, min_leaf={best_params[1]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # final training on all data
    enc_info_full, Z_full = build_encoding(X, types)
    final_tree = DecisionTree(max_depth=best_params[0], min_samples_leaf=best_params[1])
    final_tree.fit(Z_full, y)
    write_weights(card, enc_info_full, final_tree, sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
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
    uint8_t type;        // 0 ordinal, 1 categorical
    float mean, std;     // ordinal
    uint16_t num_cat;    // categorical
    uint8_t mapping[256]; // categorical
    uint32_t offset;     // start index in feature vector
} ColumnEnc;

typedef struct {
    uint8_t is_leaf;
    uint8_t class_label;
    uint16_t pad;
    uint32_t feat;
    float thresh;
    uint32_t left, right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    uint32_t *hdr = (uint32_t *)wbuf;
    if (nw < 16 || hdr[0] != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1];
    uint32_t num_features = hdr[2];
    uint32_t num_nodes = hdr[3];
    if (d != 14) { fprintf(stderr, "unexpected d=%d\n", d); return 3; }

    unsigned char *p = wbuf + 16;
    ColumnEnc cols[14];
    uint32_t feature_count = 0;
    for (int j = 0; j < 14; j++) {
        cols[j].type = *p++;
        if (cols[j].type == 0) {
            cols[j].mean = *(float *)p; p += 4;
            cols[j].std = *(float *)p; p += 4;
            cols[j].offset = feature_count;
            feature_count += 1;
        } else {
            cols[j].num_cat = *(uint16_t *)p; p += 2;
            memcpy(cols[j].mapping, p, 256); p += 256;
            cols[j].offset = feature_count;
            feature_count += cols[j].num_cat;
        }
    }
    if (feature_count != num_features) { fprintf(stderr, "feature count mismatch\n"); return 3; }

    Node *nodes = (Node *)p;
    // verify we have enough data
    if (wbuf + nw < (unsigned char *)(nodes + num_nodes)) { fprintf(stderr, "weights truncated\n"); return 3; }

    float *features = malloc(sizeof(float) * num_features);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // zero features
        memset(features, 0, sizeof(float) * num_features);
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            ColumnEnc *c = &cols[j];
            if (c->type == 0) {
                features[c->offset] = (v - c->mean) / c->std;
            } else {
                uint8_t idx = c->mapping[v];
                if (idx != 255) {
                    features[c->offset + idx] = 1.0f;
                }
            }
        }
        uint32_t node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                unsigned char cls = nd->class_label;
                put_rec(stdout, &cls, 1);
                break;
            }
            if (features[nd->feat] <= nd->thresh)
                node_idx = nd->left;
            else
                node_idx = nd->right;
        }
    }
    free(wbuf); free(xbuf); free(features);
    return 0;
}
```