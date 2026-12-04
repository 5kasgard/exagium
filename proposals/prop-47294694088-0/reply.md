```hypothesis
label-cart: A single CART decision tree on the 64 ordinal pixel features (0–16).
Digits have axis-aligned structure (strokes activate contiguous pixel regions), so a tree
with depth ~15 captures non-linear boundaries that linear models miss.
Inference is just integer comparisons (~depth steps), so Ir/item should stay near label-linear.
Failure: dev accuracy < 0.96 or Ir/item > 10000.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 18
MIN_SAMPLES_LEAF = 4
MIN_SAMPLES_SPLIT = 8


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


def best_split(X, y, rng):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)
    for feat in range(d):
        vals = X[:, feat]
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # thresholds between unique values
        threshs = (uniq[:-1] + uniq[1:]) / 2.0
        for th in threshs:
            left = vals <= th
            right = ~left
            if left.sum() < MIN_SAMPLES_LEAF or right.sum() < MIN_SAMPLES_LEAF:
                continue
            w_left = left.sum() / n
            w_right = right.sum() / n
            g = w_left * gini(y[left]) + w_right * gini(y[right])
            if g < best_gini:
                best_gini = g
                best_feat = feat
                best_thresh = th
    if best_feat == -1 or best_gini >= parent_gini - 1e-12:
        return -1, -1
    return best_feat, best_thresh


def build_tree(X, y, depth, rng):
    n = len(y)
    if n < MIN_SAMPLES_SPLIT or depth >= MAX_DEPTH or len(np.unique(y)) == 1:
        leaf_class = np.bincount(y).argmax()
        return {'leaf': True, 'class': int(leaf_class)}
    feat, thresh = best_split(X, y, rng)
    if feat == -1:
        leaf_class = np.bincount(y).argmax()
        return {'leaf': True, 'class': int(leaf_class)}
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left = build_tree(X[left_mask], y[left_mask], depth + 1, rng)
    right = build_tree(X[right_mask], y[right_mask], depth + 1, rng)
    return {'leaf': False, 'feat': int(feat), 'thresh': float(thresh), 'left': left, 'right': right}


def flatten_tree(node, nodes):
    idx = len(nodes)
    if node['leaf']:
        nodes.append((255, 0, -1, -1, node['class']))
    else:
        # placeholder for children indices
        nodes.append((node['feat'], int(node['thresh'] * 256), -1, -1, 255))
        left_idx = flatten_tree(node['left'], nodes)
        right_idx = flatten_tree(node['right'], nodes)
        nodes[idx] = (node['feat'], int(node['thresh'] * 256), left_idx, right_idx, 255)
    return idx


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    tree = build_tree(X, y, 0, rng)
    nodes = []
    flatten_tree(tree, nodes)
    # magic 'CART' = 0x54524143
    magic = 0x54524143
    n_nodes = len(nodes)
    out = struct.pack("<2i", magic, n_nodes)
    for feat, thresh, left, right, cls in nodes:
        out += struct.pack("<BBiiiB3x", feat, thresh & 0xFF, left, right, cls)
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
    uint8_t feat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
    uint8_t cls;
    uint8_t pad[3];
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54524143) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t n_nodes = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    long expected = 8 + (long)n_nodes * 16;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Node *nodes = (Node *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int idx = 0;
        while (1) {
            Node nd = nodes[idx];
            if (nd.feat == 255) {
                put_rec(stdout, &nd.cls, 1);
                break;
            }
            uint8_t val = xi[nd.feat];
            uint8_t th = nd.thresh;
            idx = (val <= th) ? nd.left : nd.right;
        }
    }
    return 0;
}
```