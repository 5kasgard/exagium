```hypothesis
Family: label-tree (decision tree with max depth 6, tuned on last 20% of train).
Why: Adult is a tabular dataset with mixed ordinal/categorical features; a shallow tree captures non-linear interactions that linear models miss, while inference is just a few byte comparisons per record (extremely low CPU cost). The grid search over depth and min_samples_leaf on the tuning split should yield a model that beats label-linear (0.8524) at a fraction of its instruction count.
Failure: If dev accuracy <= 0.8524 or instructions per item >= label-linear's 719, the hypothesis is disproved.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
np.random.seed(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p * p)


def gini_gain(parent_counts, left_counts, right_counts):
    total = parent_counts.sum()
    if total == 0:
        return 0.0
    left_total = left_counts.sum()
    right_total = right_counts.sum()
    return gini(parent_counts) - (left_total / total) * gini(left_counts) - (right_total / total) * gini(right_counts)


def build_tree(X, y, feature_types, max_depth, min_samples_leaf, depth=0):
    n = X.shape[0]
    classes = np.bincount(y, minlength=2).astype(np.float64)
    if depth == max_depth or n < min_samples_leaf or classes[0] == 0 or classes[1] == 0:
        leaf_class = 0 if classes[0] >= classes[1] else 1
        return {"leaf": True, "class": int(leaf_class)}

    best_gain = 0.0
    best_feature = -1
    best_split_type = -1
    best_split_value = -1

    parent_counts = classes

    for j in range(X.shape[1]):
        vals = X[:, j]
        if feature_types[j] == "ordinal":
            hist0 = np.bincount(vals[y == 0], minlength=256).astype(np.float64)
            hist1 = np.bincount(vals[y == 1], minlength=256).astype(np.float64)
            left0 = left1 = 0.0
            right0, right1 = hist0.sum(), hist1.sum()
            for t in range(255):
                left0 += hist0[t]
                left1 += hist1[t]
                right0 -= hist0[t]
                right1 -= hist1[t]
                if left0 + left1 == 0 or right0 + right1 == 0:
                    continue
                left_counts = np.array([left0, left1])
                right_counts = np.array([right0, right1])
                gain = gini_gain(parent_counts, left_counts, right_counts)
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feature = j
                    best_split_type = 0
                    best_split_value = t
        else:
            hist0 = np.bincount(vals[y == 0], minlength=256).astype(np.float64)
            hist1 = np.bincount(vals[y == 1], minlength=256).astype(np.float64)
            total0, total1 = hist0.sum(), hist1.sum()
            for v in range(256):
                if hist0[v] + hist1[v] == 0:
                    continue
                left0, left1 = hist0[v], hist1[v]
                right0, right1 = total0 - left0, total1 - left1
                if left0 + left1 == 0 or right0 + right1 == 0:
                    continue
                left_counts = np.array([left0, left1])
                right_counts = np.array([right0, right1])
                gain = gini_gain(parent_counts, left_counts, right_counts)
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feature = j
                    best_split_type = 1
                    best_split_value = v

    if best_gain <= 1e-12:
        leaf_class = 0 if classes[0] >= classes[1] else 1
        return {"leaf": True, "class": int(leaf_class)}

    if best_split_type == 0:
        left_mask = X[:, best_feature] <= best_split_value
    else:
        left_mask = X[:, best_feature] == best_split_value
    right_mask = ~left_mask

    left_tree = build_tree(X[left_mask], y[left_mask], feature_types, max_depth, min_samples_leaf, depth + 1)
    right_tree = build_tree(X[right_mask], y[right_mask], feature_types, max_depth, min_samples_leaf, depth + 1)

    return {"leaf": False, "feature": best_feature, "split_type": best_split_type,
            "split_value": best_split_value, "left": left_tree, "right": right_tree}


def tree_to_nodes(tree):
    nodes = []

    def traverse(node):
        if node["leaf"]:
            idx = len(nodes)
            nodes.append((1, node["class"], 0, 0, 0, 0))
            return idx
        else:
            idx = len(nodes)
            nodes.append((0, node["feature"], node["split_type"], node["split_value"], 0, 0))
            left_idx = traverse(node["left"])
            right_idx = traverse(node["right"])
            nodes[idx] = (0, node["feature"], node["split_type"], node["split_value"], left_idx, right_idx)
            return idx

    traverse(tree)
    return nodes


def evaluate_tree(nodes, X):
    preds = []
    for x in X:
        node_idx = 0
        while True:
            node = nodes[node_idx]
            if node[0] == 1:
                preds.append(node[1])
                break
            feat = node[2]
            split_type = node[3]
            split_val = node[4]
            left = node[5]
            right = node[6]
            val = x[feat]
            if split_type == 0:
                node_idx = left if val <= split_val else right
            else:
                node_idx = left if val == split_val else right
    return np.array(preds, dtype=np.int64)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feature_types = card["input"]["types"]

    n = X.shape[0]
    split_idx = int(0.8 * n)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_tune, y_tune = X[split_idx:], y[split_idx:]

    best_acc = -1.0
    best_params = None
    best_tree = None

    for max_depth in [4, 5, 6, 7]:
        for min_samples_leaf in [5, 10, 20]:
            tree = build_tree(X_train, y_train, feature_types, max_depth, min_samples_leaf)
            nodes = tree_to_nodes(tree)
            preds = evaluate_tree(nodes, X_tune)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (max_depth, min_samples_leaf)
                best_tree = tree

    print(f"Best params: depth={best_params[0]}, min_leaf={best_params[1]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    final_tree = build_tree(X, y, feature_types, best_params[0], best_params[1])
    final_nodes = tree_to_nodes(final_tree)

    magic = 0x54524545  # "TREE"
    version = 1
    num_nodes = len(final_nodes)
    out = struct.pack("<IIi", magic, version, num_nodes)
    for node in final_nodes:
        out += struct.pack("<BBBBii", *node)

    open(sys.argv[4], "wb").write(out)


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

typedef struct {
    uint8_t is_leaf;
    uint8_t class_or_feature;
    uint8_t split_type;
    uint8_t split_value;
    int32_t left;
    int32_t right;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    uint32_t version = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    int32_t num_nodes = wb[8] | wb[9]<<8 | wb[10]<<16 | (int32_t)wb[11]<<24;
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (version != 1) { fprintf(stderr, "bad weights version\n"); return 3; }
    if (num_nodes <= 0) { fprintf(stderr, "bad weights: no nodes\n"); return 3; }
    long expected = 12 + (long)num_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    Node *nodes = malloc(num_nodes * sizeof(Node));
    const unsigned char *ptr = wb + 12;
    for (int i = 0; i < num_nodes; i++) {
        nodes[i].is_leaf = ptr[0];
        nodes[i].class_or_feature = ptr[1];
        nodes[i].split_type = ptr[2];
        nodes[i].split_value = ptr[3];
        nodes[i].left = ptr[4] | ptr[5]<<8 | ptr[6]<<16 | (int32_t)ptr[7]<<24;
        nodes[i].right = ptr[8] | ptr[9]<<8 | ptr[10]<<16 | (int32_t)ptr[11]<<24;
        ptr += 12;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        int node_idx = 0;
        while (1) {
            Node *nd = &nodes[node_idx];
            if (nd->is_leaf) {
                out_byte = nd->class_or_feature;
                break;
            }
            uint8_t feat = nd->class_or_feature;
            uint8_t val = xi[feat];
            if (nd->split_type == 0) {
                node_idx = (val <= nd->split_value) ? nd->left : nd->right;
            } else {
                node_idx = (val == nd->split_value) ? nd->left : nd->right;
            }
        }
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```