```hypothesis
Random Forest (bagged decision trees) exploits local pixel interactions in 8x8 digits that linear models miss.
With 50 trees of depth ≤15 and √64=8 features per split, it should surpass label-linear's 96.1% dev accuracy
while keeping inference cost ~10k Ir/item (well below k-NN's 2.2M).
Failure: dev accuracy ≤96.5% or inference >20k Ir/item.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
N_TREES = 50
MAX_DEPTH = 15
MIN_SAMPLES_LEAF = 5
MAX_FEATURES = 8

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

def best_split(X, y, features, rng):
    best_gain = -1.0
    best_feat = -1
    best_thresh = -1
    parent_gini = gini(y)
    n = len(y)
    for f in features:
        vals = X[:, f]
        unique_vals = np.unique(vals)
        if len(unique_vals) <= 1:
            continue
        thresholds = (unique_vals[:-1] + unique_vals[1:]) * 0.5
        for t in thresholds:
            left_mask = vals <= t
            right_mask = ~left_mask
            n_left, n_right = np.sum(left_mask), np.sum(right_mask)
            if n_left == 0 or n_right == 0:
                continue
            gain = parent_gini - (n_left/n * gini(y[left_mask]) + n_right/n * gini(y[right_mask]))
            if gain > best_gain:
                best_gain = gain
                best_feat = f
                best_thresh = t
    return best_feat, best_thresh, best_gain

def build_tree(X, y, depth, rng, n_classes):
    n_samples = len(y)
    if depth >= MAX_DEPTH or n_samples < MIN_SAMPLES_LEAF:
        counts = np.bincount(y, minlength=n_classes)
        pred_class = int(np.argmax(counts))
        return [(-pred_class - 1, 0, 0, 0, 0)]
    if np.all(y == y[0]):
        pred_class = int(y[0])
        return [(-pred_class - 1, 0, 0, 0, 0)]
    features = rng.choice(64, size=MAX_FEATURES, replace=False)
    feat, thresh, gain = best_split(X, y, features, rng)
    if feat == -1 or gain <= 0:
        counts = np.bincount(y, minlength=n_classes)
        pred_class = int(np.argmax(counts))
        return [(-pred_class - 1, 0, 0, 0, 0)]
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_nodes = build_tree(X[left_mask], y[left_mask], depth+1, rng, n_classes)
    right_nodes = build_tree(X[right_mask], y[right_mask], depth+1, rng, n_classes)
    left_idx = 1
    right_idx = 1 + len(left_nodes)
    thresh_int = int(thresh)
    node = (left_idx, right_idx, feat, thresh_int, 0)
    return [node] + left_nodes + right_nodes

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n_features = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    all_trees = []
    n_samples = len(X)
    for _ in range(N_TREES):
        boot_idx = rng.integers(0, n_samples, size=n_samples)
        X_boot = X[boot_idx]
        y_boot = y[boot_idx]
        tree_nodes = build_tree(X_boot, y_boot, 0, rng, n_classes)
        all_trees.append(tree_nodes)
    out = struct.pack("<4I", 0x52465354, N_TREES, n_classes, n_features)
    for tree in all_trees:
        out += struct.pack("<I", len(tree))
        for node in tree:
            left, right, feat, thresh, pad = node
            out += struct.pack("<iiBBH", left, right, feat, thresh, pad)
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

typedef struct __attribute__((packed)) {
    int32_t left;
    int32_t right;
    uint8_t feature;
    uint8_t threshold;
    uint16_t pad;
} Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x52465354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t n_trees = hd[1];
    uint32_t n_classes = hd[2];
    uint32_t n_features = hd[3];
    if (n_classes != 10 || n_features != 64) { fprintf(stderr, "bad weights config\n"); return 3; }
    unsigned char *ptr = wb + 16;
    unsigned char *end = wb + nw;
    uint32_t *tree_node_counts = malloc(n_trees * sizeof(uint32_t));
    Node **tree_nodes = malloc(n_trees * sizeof(Node*));
    for (uint32_t t = 0; t < n_trees; t++) {
        if (ptr + 4 > end) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t n_nodes = *(uint32_t*)ptr;
        ptr += 4;
        tree_node_counts[t] = n_nodes;
        tree_nodes[t] = (Node*)ptr;
        ptr += n_nodes * sizeof(Node);
        if (ptr > end) { fprintf(stderr, "truncated weights\n"); return 3; }
    }
    if (ptr != end) { fprintf(stderr, "weights size mismatch\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint16_t *votes = calloc(n_classes, sizeof(uint16_t));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }
        memset(votes, 0, n_classes * sizeof(uint16_t));
        for (uint32_t t = 0; t < n_trees; t++) {
            Node *nodes = tree_nodes[t];
            uint32_t n_nodes = tree_node_counts[t];
            uint32_t node_idx = 0;
            while (1) {
                if (node_idx >= n_nodes) { fprintf(stderr, "invalid node index\n"); return 3; }
                Node *node = &nodes[node_idx];
                if (node->left < 0) {
                    uint32_t class_idx = (uint32_t)(-node->left - 1);
                    if (class_idx < n_classes) votes[class_idx]++;
                    break;
                } else {
                    uint8_t feat_val = xi[node->feature];
                    node_idx = (feat_val <= node->threshold) ? node->left : node->right;
                }
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < n_classes; c++)
            if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```