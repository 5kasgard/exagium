```hypothesis
We propose label-tree: a single decision tree that splits on raw byte features using feature-type-aware thresholds (<= for ordinal, == for categorical). It should capture non-linear interactions missed by linear models while keeping inference extremely fast (tens of branches per item). If it does not beat label-linear on dev accuracy, it suggests the task's decision boundary is nearly linear or a single tree is insufficient.
```

```python
"""label-tree: single decision tree for tabular byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
MIN_SAMPLES_LEAF = 10
MAX_DEPTH_CANDIDATES = [4, 5, 6, 7, 8]
TUNING_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini(counts):
    # counts: [c0, c1]
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - (p * p).sum()


def best_split(X, y, feat_types):
    n, d = X.shape
    best_gain = -1.0
    best_j = -1
    best_t = -1
    best_type = -1  # 0 for <=, 1 for ==
    total_counts = np.bincount(y, minlength=2)
    total_gini = gini(total_counts)

    for j in range(d):
        vals = X[:, j]
        if feat_types[j] == 0:  # ordinal: split <= t
            # compute class counts per bin
            bin_counts = np.zeros((256, 2), dtype=np.int64)
            np.add.at(bin_counts, vals, np.eye(2, dtype=np.int64)[y])
            # cumulative from 0 to 255
            cum = np.cumsum(bin_counts, axis=0)
            for t in range(255):  # split at t: left <= t, right > t
                left_counts = cum[t]
                right_counts = total_counts - left_counts
                if left_counts.sum() < MIN_SAMPLES_LEAF or right_counts.sum() < MIN_SAMPLES_LEAF:
                    continue
                gain = total_gini - (left_counts.sum() * gini(left_counts) + right_counts.sum() * gini(right_counts)) / n
                if gain > best_gain:
                    best_gain = gain
                    best_j = j
                    best_t = t
                    best_type = 0
        else:  # categorical: split == t
            bin_counts = np.zeros((256, 2), dtype=np.int64)
            np.add.at(bin_counts, vals, np.eye(2, dtype=np.int64)[y])
            for t in range(256):
                left_counts = bin_counts[t]
                right_counts = total_counts - left_counts
                if left_counts.sum() < MIN_SAMPLES_LEAF or right_counts.sum() < MIN_SAMPLES_LEAF:
                    continue
                gain = total_gini - (left_counts.sum() * gini(left_counts) + right_counts.sum() * gini(right_counts)) / n
                if gain > best_gain:
                    best_gain = gain
                    best_j = j
                    best_t = t
                    best_type = 1
    return best_j, best_t, best_type, best_gain


class Node:
    __slots__ = ("feat", "thresh", "stype", "left", "right", "leaf_class", "depth")
    def __init__(self, depth):
        self.feat = -1
        self.thresh = -1
        self.stype = -1
        self.left = None
        self.right = None
        self.leaf_class = -1
        self.depth = depth


def build_tree(X, y, feat_types, max_depth):
    root = Node(0)
    stack = [(root, np.arange(len(y)))]
    while stack:
        node, idx = stack.pop()
        if node.depth >= max_depth:
            node.leaf_class = int(np.bincount(y[idx], minlength=2).argmax())
            continue
        if len(idx) < 2 * MIN_SAMPLES_LEAF:
            node.leaf_class = int(np.bincount(y[idx], minlength=2).argmax())
            continue
        if np.all(y[idx] == y[idx[0]]):
            node.leaf_class = int(y[idx[0]])
            continue
        j, t, stype, gain = best_split(X[idx], y[idx], feat_types)
        if gain <= 0 or j == -1:
            node.leaf_class = int(np.bincount(y[idx], minlength=2).argmax())
            continue
        node.feat = j
        node.thresh = t
        node.stype = stype
        if stype == 0:
            left_mask = X[idx, j] <= t
        else:
            left_mask = X[idx, j] == t
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]
        if len(left_idx) == 0 or len(right_idx) == 0:
            node.leaf_class = int(np.bincount(y[idx], minlength=2).argmax())
            continue
        node.left = Node(node.depth + 1)
        node.right = Node(node.depth + 1)
        stack.append((node.right, right_idx))
        stack.append((node.left, left_idx))
    return root


def flatten_tree(root):
    nodes = []
    def dfs(node):
        idx = len(nodes)
        nodes.append(node)
        if node.left is not None:
            node.left_idx = dfs(node.left)
            node.right_idx = dfs(node.right)
        else:
            node.left_idx = -1
            node.right_idx = -1
        return idx
    dfs(root)
    return nodes


def evaluate(root, X, y):
    n = X.shape[0]
    preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        node = root
        while node.leaf_class == -1:
            v = X[i, node.feat]
            if node.stype == 0:
                node = node.left if v <= node.thresh else node.right
            else:
                node = node.left if v == node.thresh else node.right
        preds[i] = node.leaf_class
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feat_types = np.array([0 if t == "ordinal" else 1 for t in card["input"]["types"]], dtype=np.uint8)

    n = X.shape[0]
    split = int(n * (1 - TUNING_FRAC))
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_depth = MAX_DEPTH_CANDIDATES[0]
    best_acc = -1.0
    for d in MAX_DEPTH_CANDIDATES:
        root = build_tree(X_train, y_train, feat_types, d)
        acc = evaluate(root, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = d

    # retrain on all data
    root = build_tree(X, y, feat_types, best_depth)
    nodes = flatten_tree(root)

    # serialize
    magic = 0x54524545  # 'TREE'
    num_nodes = len(nodes)
    # header: magic, num_nodes, feat_types (14 bytes), best_depth (uint8), classes (uint8)
    header = struct.pack("<I I 14s B B", magic, num_nodes, feat_types.tobytes(), best_depth, 2)
    body = bytearray()
    for node in nodes:
        if node.leaf_class != -1:
            feat = 255
            thresh = 255
            stype = 255
            left = -1
            right = -1
            leaf = node.leaf_class
        else:
            feat = node.feat
            thresh = node.thresh
            stype = node.stype
            left = node.left_idx
            right = node.right_idx
            leaf = 255
        body += struct.pack("<B B B i i B", feat, thresh, stype, left, right, leaf)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tree inference: ./infer weights.bin in.rec N */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16 + 14 + 2) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = w[0] | w[1] << 8 | w[2] << 16 | (uint32_t)w[3] << 24;
    if (magic != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t num_nodes = w[4] | w[5] << 8 | w[6] << 16 | (int32_t)w[7] << 24;
    unsigned char feat_types[14];
    memcpy(feat_types, w + 8, 14);
    uint8_t max_depth = w[22];
    uint8_t classes = w[23];
    if (classes != 2) { fprintf(stderr, "unexpected classes %d\n", classes); return 3; }

    long expected = 24 + (long)num_nodes * (1 + 1 + 1 + 4 + 4 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *feat = malloc(num_nodes);
    unsigned char *thresh = malloc(num_nodes);
    unsigned char *stype = malloc(num_nodes);
    int32_t *left = malloc(num_nodes * sizeof(int32_t));
    int32_t *right = malloc(num_nodes * sizeof(int32_t));
    unsigned char *leaf = malloc(num_nodes);
    unsigned char *p = w + 24;
    for (int i = 0; i < num_nodes; i++) {
        feat[i] = *p++;
        thresh[i] = *p++;
        stype[i] = *p++;
        left[i] = p[0] | p[1] << 8 | p[2] << 16 | (int32_t)p[3] << 24; p += 4;
        right[i] = p[0] | p[1] << 8 | p[2] << 16 | (int32_t)p[3] << 24; p += 4;
        leaf[i] = *p++;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        int node = 0;
        while (leaf[node] == 255) {
            unsigned char v = xi[feat[node]];
            if (stype[node] == 0) {
                node = (v <= thresh[node]) ? left[node] : right[node];
            } else {
                node = (v == thresh[node]) ? left[node] : right[node];
            }
        }
        put_rec(stdout, &leaf[node], 1);
    }
    return 0;
}
```