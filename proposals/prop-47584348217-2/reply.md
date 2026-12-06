```hypothesis
label-dtree: a single CART decision tree (max_depth 3-15, min_samples_leaf 1-20) with threshold splits on all 14 byte features, tuned on the last 20% of train.in. Trees model non-linear feature interactions that linear models miss, while inference requires only a few integer comparisons per record. Success: dev accuracy > 0.8524 (label-linear) with similar or lower CPU cost. Failure: accuracy ≤ 0.8524 or instructions/item ≥ 719.
```

```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_tree(X, y, max_depth, min_samples_leaf, depth=0):
    n = X.shape[0]
    classes, counts = np.unique(y, return_counts=True)
    majority = int(classes[np.argmax(counts)])
    if len(classes) == 1 or depth == max_depth or n < min_samples_leaf:
        return [(-1, 0, 0, 0, majority)]
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    best_left_mask = None
    best_right_mask = None
    for feat in range(X.shape[1]):
        vals = X[:, feat]
        for thresh in range(255):  # 0..254
            left_mask = vals <= thresh
            right_mask = ~left_mask
            n_left = left_mask.sum()
            n_right = right_mask.sum()
            if n_left == 0 or n_right == 0:
                continue
            p_left = y[left_mask].mean()
            gini_left = 2.0 * p_left * (1.0 - p_left)
            p_right = y[right_mask].mean()
            gini_right = 2.0 * p_right * (1.0 - p_right)
            weighted_gini = (n_left * gini_left + n_right * gini_right) / n
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feat = feat
                best_thresh = thresh
                best_left_mask = left_mask
                best_right_mask = right_mask
    if best_feat == -1:
        return [(-1, 0, 0, 0, majority)]
    left_tree = build_tree(X[best_left_mask], y[best_left_mask], max_depth, min_samples_leaf, depth+1)
    right_tree = build_tree(X[best_right_mask], y[best_right_mask], max_depth, min_samples_leaf, depth+1)
    left_size = len(left_tree)
    node = (best_feat, best_thresh, 1, 1 + left_size, -1)
    return [node] + left_tree + right_tree

def evaluate_tree(tree, X, y):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        idx = 0
        while True:
            feat, thresh, left, right, leaf = tree[idx]
            if feat == -1:
                if leaf == y[i]:
                    correct += 1
                break
            if X[i, feat] <= thresh:
                idx = left
            else:
                idx = right
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    best_acc = -1.0
    best_depth = 3
    best_min_leaf = 10
    for max_depth in range(3, 16):
        for min_samples_leaf in (1, 5, 10, 20):
            tree = build_tree(X_train, y_train, max_depth, min_samples_leaf)
            acc = evaluate_tree(tree, X_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_depth = max_depth
                best_min_leaf = min_samples_leaf
    tree = build_tree(X, y, best_depth, best_min_leaf)
    magic = 0x44545245
    n_nodes = len(tree)
    out = struct.pack("<3i", magic, d, n_nodes)
    for node in tree:
        out += struct.pack("<5i", *node)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    int32_t magic = hdr[0];
    int32_t d = hdr[1];
    int32_t n_nodes = hdr[2];
    if (magic != 0x44545245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (d != 14) { fprintf(stderr, "unexpected d=%d\n", d); return 3; }
    long expected = 12 + (long)n_nodes * 20;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *node_data = (int32_t *)(wb + 12);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int32_t idx = 0;
        while (1) {
            int32_t feat = node_data[idx * 5];
            int32_t thresh = node_data[idx * 5 + 1];
            int32_t left = node_data[idx * 5 + 2];
            int32_t right = node_data[idx * 5 + 3];
            int32_t leaf = node_data[idx * 5 + 4];
            if (feat == -1) {
                unsigned char out = (unsigned char)leaf;
                put_rec(stdout, &out, 1);
                break;
            }
            if (xi[feat] <= thresh) idx = left;
            else idx = right;
        }
    }
    return 0;
}
```