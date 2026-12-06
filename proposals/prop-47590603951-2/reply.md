```hypothesis
Family: label-dtree (decision tree). The Adult dataset has non-linear feature interactions (e.g., capital-gain/loss with education) that a linear model cannot capture. A binary decision tree with depth tuned on the last 20% of training data should exceed label-linear's 0.8524 accuracy. If the tree overfits despite tuning, or if the greedy split search misses good splits, accuracy may stay at or below linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH_OPTIONS = [3, 4, 5, 6, 7, 8, 9, 10]
MIN_SAMPLES_LEAF_OPTIONS = [1, 5, 10, 20, 50]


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


def best_split(X, y, feature_types, rng):
    n, d = X.shape
    best_gini = gini(y)
    best_feature = -1
    best_threshold = 0
    best_is_categorical = 0
    for j in range(d):
        vals = X[:, j]
        if feature_types[j] == "ordinal":
            hist0 = np.bincount(vals[y == 0], minlength=256)
            hist1 = np.bincount(vals[y == 1], minlength=256)
            cum0 = np.cumsum(hist0)
            cum1 = np.cumsum(hist1)
            left0 = cum0[:-1]
            left1 = cum1[:-1]
            left_n = left0 + left1
            right0 = cum0[-1] - left0
            right1 = cum1[-1] - left1
            right_n = n - left_n
            mask = (left_n > 0) & (right_n > 0)
            if not np.any(mask):
                continue
            gini_left = 1.0 - (left0[mask] / left_n[mask]) ** 2 - (left1[mask] / left_n[mask]) ** 2
            gini_right = 1.0 - (right0[mask] / right_n[mask]) ** 2 - (right1[mask] / right_n[mask]) ** 2
            weighted_gini = (left_n[mask] * gini_left + right_n[mask] * gini_right) / n
            idx = np.argmin(weighted_gini)
            if weighted_gini[idx] < best_gini:
                best_gini = weighted_gini[idx]
                best_feature = j
                best_threshold = int(np.where(mask)[0][idx])
                best_is_categorical = 0
        else:
            hist0 = np.bincount(vals[y == 0], minlength=256)
            hist1 = np.bincount(vals[y == 1], minlength=256)
            left0 = hist0
            left1 = hist1
            left_n = left0 + left1
            right0 = np.sum(hist0) - left0
            right1 = np.sum(hist1) - left1
            right_n = n - left_n
            mask = (left_n > 0) & (right_n > 0)
            if not np.any(mask):
                continue
            gini_left = 1.0 - (left0[mask] / left_n[mask]) ** 2 - (left1[mask] / left_n[mask]) ** 2
            gini_right = 1.0 - (right0[mask] / right_n[mask]) ** 2 - (right1[mask] / right_n[mask]) ** 2
            weighted_gini = (left_n[mask] * gini_left + right_n[mask] * gini_right) / n
            idx = np.argmin(weighted_gini)
            if weighted_gini[idx] < best_gini:
                best_gini = weighted_gini[idx]
                best_feature = j
                best_threshold = int(np.where(mask)[0][idx])
                best_is_categorical = 1
    if best_feature == -1:
        return None
    return best_feature, best_threshold, best_is_categorical, best_gini


def build_tree(X, y, feature_types, max_depth, min_samples_leaf, depth, rng):
    if depth >= max_depth or len(y) < min_samples_leaf or gini(y) == 0.0:
        leaf_class = int(np.argmax(np.bincount(y))) if len(y) > 0 else 0
        return {"is_leaf": True, "leaf_class": leaf_class}
    split = best_split(X, y, feature_types, rng)
    if split is None:
        leaf_class = int(np.argmax(np.bincount(y)))
        return {"is_leaf": True, "leaf_class": leaf_class}
    feature, threshold, is_categorical, _ = split
    if is_categorical:
        left_mask = (X[:, feature] == threshold)
    else:
        left_mask = (X[:, feature] <= threshold)
    right_mask = ~left_mask
    if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
        leaf_class = int(np.argmax(np.bincount(y)))
        return {"is_leaf": True, "leaf_class": leaf_class}
    left_tree = build_tree(X[left_mask], y[left_mask], feature_types, max_depth, min_samples_leaf, depth + 1, rng)
    right_tree = build_tree(X[right_mask], y[right_mask], feature_types, max_depth, min_samples_leaf, depth + 1, rng)
    return {
        "is_leaf": False,
        "feature": feature,
        "threshold": threshold,
        "is_categorical": is_categorical,
        "left": left_tree,
        "right": right_tree
    }


def count_nodes(tree):
    if tree["is_leaf"]:
        return 1
    return 1 + count_nodes(tree["left"]) + count_nodes(tree["right"])


def serialize_tree(tree):
    magic = 0x44545245  # 'DTRE'
    d = 14
    C = 2
    num_nodes = count_nodes(tree)
    header = struct.pack("<4I", magic, d, C, num_nodes)
    body = bytearray()
    def write_node(node):
        if node["is_leaf"]:
            body += struct.pack("<BBBBIIB", 1, 0, 0, 0, 0, 0, node["leaf_class"])
        else:
            left_size = count_nodes(node["left"])
            left_idx = len(body) // 13 + 1
            right_idx = left_idx + left_size
            body += struct.pack("<BBBBIIB", 0, node["feature"], 1 if node["is_categorical"] else 0, node["threshold"], left_idx, right_idx, 0)
            write_node(node["left"])
            write_node(node["right"])
    write_node(tree)
    return header + body


def evaluate_tree(tree, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        node = tree
        while not node["is_leaf"]:
            if node["is_categorical"]:
                if X[i, node["feature"]] == node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            else:
                if X[i, node["feature"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
        if node["leaf_class"] == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feature_types = card["input"]["types"]
    n = X.shape[0]
    split_idx = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split_idx], idx[split_idx:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_tree = None
    for max_depth in MAX_DEPTH_OPTIONS:
        for min_samples_leaf in MIN_SAMPLES_LEAF_OPTIONS:
            tree = build_tree(X_train, y_train, feature_types, max_depth, min_samples_leaf, 0, rng)
            acc = evaluate_tree(tree, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_tree = tree

    # Retrain on full data with best params
    max_depth, min_samples_leaf = best_params
    final_tree = build_tree(X, y, feature_types, max_depth, min_samples_leaf, 0, rng)
    weights = serialize_tree(final_tree)
    open(sys.argv[4], "wb").write(weights)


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

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t d;
    uint32_t C;
    uint32_t num_nodes;
} Header;

typedef struct __attribute__((packed)) {
    uint8_t is_leaf;
    uint8_t feature;
    uint8_t split_type;
    uint8_t threshold;
    uint32_t left;
    uint32_t right;
    uint8_t leaf_class;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < (long)sizeof(Header)) { fprintf(stderr, "bad weights\n"); return 3; }
    Header *hd = (Header *)wb;
    if (hd->magic != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd->d, C = hd->C, num_nodes = hd->num_nodes;
    if (C != 2 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = sizeof(Header) + (long)num_nodes * (long)sizeof(Node);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + sizeof(Header));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                unsigned char cls = nd->leaf_class;
                put_rec(stdout, &cls, 1);
                break;
            }
            uint8_t feat_val = xi[nd->feature];
            if (nd->split_type) { /* categorical: == threshold */
                if (feat_val == nd->threshold) node_idx = nd->left;
                else node_idx = nd->right;
            } else { /* ordinal: <= threshold */
                if (feat_val <= nd->threshold) node_idx = nd->left;
                else node_idx = nd->right;
            }
        }
    }
    return 0;
}
```