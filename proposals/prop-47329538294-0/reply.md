```hypothesis
Family: label-tree (single pruned CART decision tree). The 8x8 optdigits pixels have strong local spatial interactions (strokes, loops) that axis-aligned splits capture efficiently with few nodes. A depth-limited tree (~10-15) yields a non-linear decision boundary surpassing linear models, while inference requires only ~12 integer comparisons (vs 640 multiply-adds for linear), cutting instruction count. Hyperparameters (max_depth, min_samples_leaf) are chosen on the 20% tuning split, then the tree is retrained on all data. Failure: dev accuracy ≤ 0.9613 or Ir/item ≥ 5000.
```

```python
import json, struct, sys

import numpy as np

SEED = 1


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


def best_split(X, y, min_samples_leaf):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)

    for feat in range(d):
        vals = X[:, feat]
        for thresh in range(16):  # split: <= thresh vs > thresh
            left_mask = vals <= thresh
            right_mask = ~left_mask
            n_left = np.sum(left_mask)
            n_right = np.sum(right_mask)
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            gini_left = gini(y[left_mask])
            gini_right = gini(y[right_mask])
            weighted_gini = (n_left * gini_left + n_right * gini_right) / n
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feat = feat
                best_thresh = thresh
    if best_feat == -1 or best_gini >= parent_gini - 1e-9:
        return None, None, None
    return best_feat, best_thresh, best_gini


def build_tree(X, y, depth, max_depth, min_samples_split, min_samples_leaf):
    n = len(y)
    if depth >= max_depth or n < min_samples_split or gini(y) == 0.0:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}

    feat, thresh, _ = best_split(X, y, min_samples_leaf)
    if feat is None:
        return {'leaf': True, 'class': int(np.bincount(y).argmax())}

    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_split, min_samples_leaf)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, max_depth, min_samples_split, min_samples_leaf)
    return {'leaf': False, 'feature': feat, 'threshold': thresh, 'left': left, 'right': right}


def predict_tree(tree, x):
    while not tree['leaf']:
        if x[tree['feature']] <= tree['threshold']:
            tree = tree['left']
        else:
            tree = tree['right']
    return tree['class']


def evaluate_tree(tree, X, y):
    correct = 0
    for i in range(len(X)):
        if predict_tree(tree, X[i]) == y[i]:
            correct += 1
    return correct / len(y)


def tree_to_nodes(tree):
    nodes = []

    def traverse(t):
        idx = len(nodes)
        if t['leaf']:
            nodes.append({'kind': 1, 'feature': 0, 'threshold': 0, 'class': t['class'], 'left': 0, 'right': 0})
        else:
            nodes.append({'kind': 0, 'feature': t['feature'], 'threshold': t['threshold'], 'class': 0, 'left': 0, 'right': 0})
            left_idx = traverse(t['left'])
            right_idx = traverse(t['right'])
            nodes[idx]['left'] = left_idx
            nodes[idx]['right'] = right_idx
        return idx

    traverse(tree)
    return nodes


def nodes_to_bytes(nodes):
    out = bytearray()
    for n in nodes:
        out += struct.pack("<BBBBii", n['kind'], n['feature'], n['threshold'], n['class'], n['left'], n['right'])
    return bytes(out)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = len(X)
    split = int(0.8 * n)
    train_X, train_y = X[:split], y[:split]
    tune_X, tune_y = X[split:], y[split:]

    best_acc = -1.0
    best_params = None

    for max_depth in [5, 8, 10, 12, 15, 20]:
        for min_samples_leaf in [1, 2, 5, 10]:
            for min_samples_split in [2, 5, 10, 20]:
                tree = build_tree(train_X, train_y, 0, max_depth, min_samples_split, min_samples_leaf)
                acc = evaluate_tree(tree, tune_X, tune_y)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (max_depth, min_samples_split, min_samples_leaf)

    max_depth, min_samples_split, min_samples_leaf = best_params
    final_tree = build_tree(X, y, 0, max_depth, min_samples_split, min_samples_leaf)

    nodes = tree_to_nodes(final_tree)
    num_nodes = len(nodes)
    d = card["input"]["bytes"]
    magic = 0x54524545  # "TREE"
    header = struct.pack("<III", magic, d, num_nodes)
    body = nodes_to_bytes(nodes)

    with open(sys.argv[4], "wb") as f:
        f.write(header + body)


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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54524545) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int num_nodes = hd[2];
    long expected = 12 + (long)num_nodes * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *nodes = (const unsigned char *)(hd + 3);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int node_idx = 0;
        while (1) {
            const unsigned char *node = nodes + node_idx * 12;
            uint8_t kind = node[0];
            if (kind == 1) {
                unsigned char best = node[3];
                put_rec(stdout, &best, 1);
                break;
            } else {
                uint8_t feature = node[1];
                uint8_t threshold = node[2];
                int32_t left = *(const int32_t*)(node + 4);
                int32_t right = *(const int32_t*)(node + 8);
                if (xi[feature] <= threshold) {
                    node_idx = left;
                } else {
                    node_idx = right;
                }
            }
        }
    }
    return 0;
}
```