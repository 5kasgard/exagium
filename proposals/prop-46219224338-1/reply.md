```hypothesis
Family: label-tree (single CART decision tree with max depth tuned on the last 20% of train.in).
Why: optdigits has 64 ordinal pixel-count features (0..16) with local spatial interactions that axis-aligned splits can capture well. A tuned-depth tree is deterministic, has no iterative training, and inference requires only a few integer comparisons per item, so it should beat label-linear's 96.1% accuracy at lower CPU cost.
Failure: If dev accuracy ≤ 0.9613 or instructions/item ≥ label-linear's 5059, the hypothesis is not supported.
```

```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feature_indices):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = 0.0
    for j in feature_indices:
        vals = X[:, j]
        unique = np.unique(vals)
        if len(unique) <= 1:
            continue
        thresholds = (unique[:-1] + unique[1:]) / 2.0
        for t in thresholds:
            left = vals <= t
            right = ~left
            if left.sum() == 0 or right.sum() == 0:
                continue
            g = (left.sum() * gini(y[left]) + right.sum() * gini(y[right])) / n
            if g < best_gini:
                best_gini = g
                best_feat = j
                best_thresh = t
    return best_feat, best_thresh, best_gini

def build_tree(X, y, depth, max_depth, nodes, feature_indices):
    if len(np.unique(y)) == 1 or depth == max_depth:
        leaf_class = int(np.bincount(y).argmax())
        nodes.append((-1, 0.0, -1, -1, leaf_class))
        return len(nodes) - 1
    feat, thresh, _ = best_split(X, y, feature_indices)
    if feat == -1:
        leaf_class = int(np.bincount(y).argmax())
        nodes.append((-1, 0.0, -1, -1, leaf_class))
        return len(nodes) - 1
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_idx = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, nodes, feature_indices)
    right_idx = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, nodes, feature_indices)
    nodes.append((feat, float(thresh), left_idx, right_idx, -1))
    return len(nodes) - 1

def flatten_tree(nodes, root_idx):
    from collections import deque
    new_nodes = []
    queue = deque([root_idx])
    old_to_new = {}
    while queue:
        old = queue.popleft()
        if old in old_to_new:
            continue
        new_idx = len(new_nodes)
        old_to_new[old] = new_idx
        node = nodes[old]
        feat, thresh, left, right, leaf = node
        if feat == -1:
            new_nodes.append((feat, thresh, -1, -1, leaf))
        else:
            new_nodes.append((feat, thresh, left, right, leaf))
            if left != -1:
                queue.append(left)
            if right != -1:
                queue.append(right)
    for i, node in enumerate(new_nodes):
        feat, thresh, left, right, leaf = node
        if feat != -1:
            new_nodes[i] = (feat, thresh, old_to_new[left], old_to_new[right], leaf)
    return new_nodes, 0

def evaluate_tree(nodes, root_idx, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        xi = X[i]
        node_idx = root_idx
        while True:
            feat, thresh, left, right, leaf = nodes[node_idx]
            if feat == -1:
                pred = leaf
                break
            if xi[feat] <= thresh:
                node_idx = left
            else:
                node_idx = right
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    best_depth = 5
    best_acc = 0.0
    for depth in [5, 10, 15, 20, 25, 30]:
        nodes, root = build_tree(X_train, y_train, 0, depth, [], list(range(X.shape[1])))
        nodes_flat, root_flat = flatten_tree(nodes, root)
        acc = evaluate_tree(nodes_flat, root_flat, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_depth = depth

    nodes, root = build_tree(X, y, 0, best_depth, [], list(range(X.shape[1])))
    nodes_flat, root_flat = flatten_tree(nodes, root)

    num_nodes = len(nodes_flat)
    header = struct.pack("<4i", 0x54524545, num_nodes, root_flat, 0)
    out = bytearray(header)
    for node in nodes_flat:
        feat, thresh, left, right, leaf = node
        out += struct.pack("<i f i i i", feat, thresh, left, right, leaf)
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
    int32_t feat;
    float thresh;
    int32_t left;
    int32_t right;
    int32_t leaf;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    uint32_t magic = hd[0];
    if (magic != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t num_nodes = hd[1];
    int32_t root_idx = hd[2];
    if (nw != 16 + (long)num_nodes * 20) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int32_t node_idx = root_idx;
        while (1) {
            Node nd = nodes[node_idx];
            if (nd.feat == -1) {
                unsigned char pred = (unsigned char)nd.leaf;
                put_rec(stdout, &pred, 1);
                break;
            }
            float val = (float)xi[nd.feat];
            if (val <= nd.thresh) node_idx = nd.left;
            else node_idx = nd.right;
        }
    }
    return 0;
}
```