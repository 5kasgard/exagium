```hypothesis
Family: label-tree (single CART on the same one-hot/z-scored features as label-linear).
Why: Adult has mixed ordinal/categorical features with non-linear interactions; a depth-5 tree captures them with ~30 nodes, adding only a few comparisons per item over the linear encoding cost.
Failure signal: dev accuracy ≤ label-linear (0.8524) or instructions/item ≥ 2× label-linear (~1500 Ir/item).
```
```python
"""label-tree: single CART on one-hot/z-scored byte features (deterministic, seed=1).
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x54524545, d, k, num_nodes, max_depth; per-feature tables E_j[256][k_j]; nodes[feature_idx, threshold, left, right, is_leaf, class]."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH = 5
MIN_SAMPLES_LEAF = 10
FEATURE_FRACTION = 0.7  # sqrt heuristic fraction


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Build per-feature encoding matrices E_j (256 x k_j) and offsets
    E_list = []
    k_list = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        E_list.append(E)
        k_list.append(E.shape[1])
    k = sum(k_list)

    # Expanded feature matrix Z (n x k)
    Z = np.concatenate([E_list[j][X[:, j]] for j in range(d)], axis=1)
    n = Z.shape[0]

    # CART training
    nodes = []  # each node: (feat, thresh, left, right, is_leaf, class)
    idx_all = np.arange(n)

    def gini(counts):
        p = counts / counts.sum()
        return 1.0 - np.sum(p * p)

    def build(idx, depth):
        cls_counts = np.bincount(y[idx], minlength=card["classes"])
        best_cls = int(cls_counts.argmax())
        if depth == MAX_DEPTH or len(idx) < 2 * MIN_SAMPLES_LEAF or (cls_counts.max() == len(idx)):
            nodes.append((-1, 0.0, -1, -1, 1, best_cls))
            return len(nodes) - 1

        # Random feature subset (deterministic per node via depth and idx hash)
        node_seed = (SEED * 1000003 + depth * 10007 + hash(tuple(idx[:10]))) & 0xFFFFFFFF
        node_rng = np.random.default_rng(node_seed)
        n_feats = max(1, int(k * FEATURE_FRACTION))
        feat_subset = node_rng.choice(k, n_feats, replace=False)

        parent_gini = gini(cls_counts)
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0

        for feat in feat_subset:
            col = Z[idx, feat]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) * 0.5
            # Vectorized evaluation
            for th in thresholds:
                left_mask = col < th
                if not left_mask.any() or left_mask.all():
                    continue
                left_idx = idx[left_mask]
                right_idx = idx[~left_mask]
                if len(left_idx) < MIN_SAMPLES_LEAF or len(right_idx) < MIN_SAMPLES_LEAF:
                    continue
                left_counts = np.bincount(y[left_idx], minlength=card["classes"])
                right_counts = np.bincount(y[right_idx], minlength=card["classes"])
                gain = parent_gini - (len(left_idx) * gini(left_counts) + len(right_idx) * gini(right_counts)) / len(idx)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = th

        if best_feat == -1:
            nodes.append((-1, 0.0, -1, -1, 1, best_cls))
            return len(nodes) - 1

        left_mask = Z[idx, best_feat] < best_thresh
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]
        left_child = build(left_idx, depth + 1)
        right_child = build(right_idx, depth + 1)
        nodes.append((best_feat, best_thresh, left_child, right_child, 0, 0))
        return len(nodes) - 1

    build(idx_all, 0)

    # Serialize
    magic = 0x54524545  # "TREE"
    num_nodes = len(nodes)
    out = struct.pack("<5i", magic, d, k, num_nodes, MAX_DEPTH)
    for j in range(d):
        Ej = E_list[j]
        kj = k_list[j]
        out += struct.pack("<i", kj)
        out += Ej.astype("<f4").tobytes()
    for feat, thresh, left, right, is_leaf, cls in nodes:
        out += struct.pack("<ifiiib", feat, thresh, left, right, is_leaf, cls)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tree inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class.
 * Weights format: magic, d, k, num_nodes, max_depth; per-feature: kj, E_j[256*kj]; nodes: feat, thresh, left, right, is_leaf, class. */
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

typedef struct { int feat; float thresh; int left; int right; unsigned char is_leaf; unsigned char cls; } Node;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], num_nodes = hd[3], max_depth = hd[4];
    unsigned char *p = wb + 20;

    // Per-feature tables
    float **E = malloc(d * sizeof(float *));
    int *kj = malloc(d * sizeof(int));
    int *offset = malloc(d * sizeof(int));
    int off = 0;
    for (int j = 0; j < d; j++) {
        if (p + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        kj[j] = *(int32_t *)p; p += 4;
        if (kj[j] < 0 || kj[j] > 256) { fprintf(stderr, "bad kj\n"); return 3; }
        long need = 256L * kj[j] * 4;
        if (p + need > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        E[j] = (float *)p; p += need;
        offset[j] = off; off += kj[j];
    }
    if (off != k) { fprintf(stderr, "k mismatch\n"); return 3; }

    // Nodes
    long need_nodes = num_nodes * (4 + 4 + 4 + 4 + 1 + 1);
    if (p + need_nodes > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
    Node *nodes = malloc(num_nodes * sizeof(Node));
    for (int i = 0; i < num_nodes; i++) {
        nodes[i].feat = *(int32_t *)p; p += 4;
        nodes[i].thresh = *(float *)p; p += 4;
        nodes[i].left = *(int32_t *)p; p += 4;
        nodes[i].right = *(int32_t *)p; p += 4;
        nodes[i].is_leaf = *p++; nodes[i].cls = *p++;
    }
    if (p != wb + nw) { fprintf(stderr, "extra bytes in weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fvec = malloc(k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, d); return 3; }
        // Build expanded feature vector
        for (int j = 0; j < d; j++) {
            const float *src = E[j] + xi[j] * kj[j];
            memcpy(fvec + offset[j], src, kj[j] * sizeof(float));
        }
        // Traverse tree
        int node = 0;
        while (!nodes[node].is_leaf) {
            if (fvec[nodes[node].feat] < nodes[node].thresh) node = nodes[node].left;
            else node = nodes[node].right;
        }
        unsigned char out = nodes[node].cls;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```