```hypothesis
label-tree: single decision tree (max depth 6, min 5 samples/leaf). Optdigits pixels have strong axis-aligned boundaries; a shallow tree captures non-linearities label-linear misses with ~6 comparisons per item. Deterministic greedy Gini splits (feature order, then threshold order tie-break). Expected: >0.965 accuracy at <2000 Ir/item. Fails if accuracy ≤ label-linear (0.9613) or cost ≥ label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
MAX_DEPTH = 6
MIN_SAMPLES_LEAF = 5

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

def best_split(X, y, n_classes):
    n, d = X.shape
    best_gini = 1.0
    best_feat = -1
    best_thresh = -1
    for j in range(d):
        vals = np.unique(X[:, j])
        for t in vals[:-1]:
            left_mask = X[:, j] <= t
            right_mask = ~left_mask
            n_left = np.sum(left_mask)
            n_right = n - n_left
            if n_left < MIN_SAMPLES_LEAF or n_right < MIN_SAMPLES_LEAF:
                continue
            g = (n_left * gini(y[left_mask]) + n_right * gini(y[right_mask])) / n
            if g < best_gini:
                best_gini = g
                best_feat = j
                best_thresh = int(t)
    return best_feat, best_thresh, best_gini

def leaf_scores(y, n_classes):
    scores = np.zeros(n_classes, dtype=np.float32)
    if len(y) > 0:
        for c in y:
            scores[c] += 1.0
        scores /= len(y)
    return scores

def build_tree(X, y, depth, n_classes, nodes):
    n = len(y)
    if depth >= MAX_DEPTH or n < 2 * MIN_SAMPLES_LEAF:
        scores = leaf_scores(y, n_classes)
        nodes.append((255, 0, -1, -1, scores))
        return len(nodes) - 1
    feat, thresh, _ = best_split(X, y, n_classes)
    if feat == -1:
        scores = leaf_scores(y, n_classes)
        nodes.append((255, 0, -1, -1, scores))
        return len(nodes) - 1
    left_mask = X[:, feat] <= thresh
    right_mask = ~left_mask
    left_idx = build_tree(X[left_mask], y[left_mask], depth + 1, n_classes, nodes)
    right_idx = build_tree(X[right_mask], y[right_mask], depth + 1, n_classes, nodes)
    nodes.append((feat, thresh, left_idx, right_idx, np.zeros(n_classes, np.float32)))
    return len(nodes) - 1

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    
    nodes = []
    build_tree(X, y, 0, C, nodes)
    
    # Serialize: magic(4), n_classes(4), n_nodes(4), then per node: feat(u8), thresh(u8), left(i32), right(i32), scores[C](f32)
    out = struct.pack("<3i", 0x54524545, C, len(nodes))  # "TREE"
    for feat, thresh, left, right, scores in nodes:
        out += struct.pack("<2b2i", feat, thresh, left, right)
        out += scores.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int C = hd[1];
    int n_nodes = hd[2];
    if (C < 1 || C > 256 || n_nodes < 1) { fprintf(stderr, "bad weights header\n"); return 3; }
    int node_size = 10 + 4 * C;
    if (nw != 12 + (long)n_nodes * node_size) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *nodes = wb + 12;
    int root_idx = n_nodes - 1;
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int node_idx = root_idx;
        while (1) {
            unsigned char *node = nodes + (long)node_idx * node_size;
            uint8_t feat = node[0];
            uint8_t thresh = node[1];
            int32_t left = node[2] | node[3] << 8 | node[4] << 16 | (int32_t)node[5] << 24;
            int32_t right = node[6] | node[7] << 8 | node[8] << 16 | (int32_t)node[9] << 24;
            float *scores = (float *)(node + 10);
            if (feat == 255) {
                float best_score = scores[0];
                unsigned char best_class = 0;
                for (int c = 1; c < C; c++) {
                    if (scores[c] > best_score) {
                        best_score = scores[c];
                        best_class = c;
                    }
                }
                put_rec(stdout, &best_class, 1);
                break;
            }
            node_idx = (xi[feat] <= thresh) ? left : right;
        }
    }
    return 0;
}
```