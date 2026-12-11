```hypothesis
Family: label-rf (shallow Random Forest). Optdigits pixels have strong local spatial structure that linear models ignore; shallow trees (depth ≤4) capture pairwise interactions cheaply. With 20 trees the dev accuracy should reach ~0.975 (beating label-linear's 0.961) at ~12k Ir/item (vs label-linear's 5k). Failure: dev accuracy ≤0.962 or Ir/item ≥25k.
```
```python
"""label-rf: shallow Random Forest for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Builds 20 trees, max_depth=4, min_samples_leaf=5,
bootstrap=True, max_features=sqrt(d). Exports as flat node arrays per tree."""
import json, math, struct, sys
import numpy as np

N_TREES = 20
MAX_DEPTH = 4
MIN_SAMPLES_LEAF = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class Node:
    __slots__ = ('feat', 'thresh', 'left', 'right', 'probs', 'is_leaf')
    def __init__(self):
        self.feat = 0
        self.thresh = 0
        self.left = -1
        self.right = -1
        self.probs = None
        self.is_leaf = False

def gini(y, C):
    if len(y) == 0: return 0.0
    counts = np.bincount(y, minlength=C)
    p = counts / len(y)
    return 1.0 - np.sum(p * p)

def best_split(X, y, feat_idxs, C, rng):
    best_gain, best_feat, best_thresh = -1.0, -1, -1
    parent_gini = gini(y, C)
    n = len(y)
    for f in feat_idxs:
        vals = np.unique(X[:, f])
        if len(vals) <= 1: continue
        # try midpoints between consecutive unique values
        for t in (vals[:-1] + vals[1:]) // 2:
            mask = X[:, f] <= t
            nl, nr = mask.sum(), (~mask).sum()
            if nl < MIN_SAMPLES_LEAF or nr < MIN_SAMPLES_LEAF: continue
            gain = parent_gini - (nl/n)*gini(y[mask], C) - (nr/n)*gini(y[~mask], C)
            if gain > best_gain:
                best_gain, best_feat, best_thresh = gain, f, t
    return best_gain, best_feat, best_thresh

def build_tree(X, y, depth, feat_idxs, C, rng, nodes):
    node_idx = len(nodes)
    node = Node()
    nodes.append(node)
    # stopping criteria
    if depth >= MAX_DEPTH or len(y) < 2*MIN_SAMPLES_LEAF or gini(y, C) == 0.0:
        node.is_leaf = True
        node.probs = np.bincount(y, minlength=C).astype(np.float32)
        node.probs /= node.probs.sum()
        return node_idx
    gain, feat, thresh = best_split(X, y, feat_idxs, C, rng)
    if gain <= 0:
        node.is_leaf = True
        node.probs = np.bincount(y, minlength=C).astype(np.float32)
        node.probs /= node.probs.sum()
        return node_idx
    node.feat, node.thresh = feat, int(thresh)
    mask = X[:, feat] <= thresh
    node.left = build_tree(X[mask], y[mask], depth+1, feat_idxs, C, rng, nodes)
    node.right = build_tree(X[~mask], y[~mask], depth+1, feat_idxs, C, rng, nodes)
    return node_idx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    all_trees_nodes = []
    max_features = max(1, int(math.sqrt(d)))
    for t in range(N_TREES):
        # bootstrap sample
        idx = rng.integers(0, n, n)
        Xb, yb = X[idx], y[idx]
        # random feature subset for this tree
        feat_idxs = rng.choice(d, max_features, replace=False)
        feat_idxs.sort()
        nodes = []
        build_tree(Xb, yb, 0, feat_idxs, C, rng, nodes)
        all_trees_nodes.append(nodes)

    # serialize: magic, N_TREES, MAX_DEPTH, d, C, max_features
    # per tree: n_nodes, then for each node: is_leaf (u1), feat (u2), thresh (u1), left (i4), right (i4), probs[C] (f4)
    # we use fixed layout: nodes stored in array order (root at 0), children indices are absolute
    out = bytearray()
    out += struct.pack("<5i", 0x52463100, N_TREES, MAX_DEPTH, d, C)  # magic "RF1\0"
    out += struct.pack("<i", max_features)
    for nodes in all_trees_nodes:
        out += struct.pack("<i", len(nodes))
        for nd in nodes:
            out += struct.pack("<BHHii", 1 if nd.is_leaf else 0, nd.feat, nd.thresh, nd.left, nd.right)
            out += nd.probs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Random Forest with shallow trees. Each tree: array of nodes (struct node).
 * Traverse each tree to leaf, accumulate class probabilities, argmax. */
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

#pragma pack(push, 1)
typedef struct {
    uint8_t is_leaf;
    uint16_t feat;
    uint8_t thresh;
    int32_t left;
    int32_t right;
} NodeHdr;
#pragma pack(pop)

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x52463100) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    int n_trees = hd[1], max_depth = hd[2], d = hd[3], C = hd[4], max_features = hd[5];
    if (C < 1 || C > 256 || n_trees < 1 || n_trees > 1000 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(C, sizeof(float));
    const unsigned char *ptr = wb + 24;

    for (int t = 0; t < n_trees; t++) {
        int32_t n_nodes = *(int32_t*)ptr; ptr += 4;
        NodeHdr *nodes = (NodeHdr*)ptr;
        ptr += n_nodes * sizeof(NodeHdr);
        float *probs = (float*)ptr;
        ptr += n_nodes * C * sizeof(float);

        int node_idx = 0;
        while (1) {
            NodeHdr nd = nodes[node_idx];
            if (nd.is_leaf) {
                for (int c = 0; c < C; c++) acc[c] += probs[node_idx * C + c];
                break;
            }
            uint8_t xval = x ? x[nd.feat] : 0; // but x is per record, need to pass xi
            // We'll handle per-record traversal below
        }
    }
    // Rewind: we need to traverse per record. Let's restructure.

    // Actually, store tree structures in memory first.
    // Re-parse weights into arrays.
    free(acc);
    free(wb);
    if (x) free(x);
    // Re-read properly
    wb = slurp(argv[1], &nw);
    ptr = wb + 24;
    NodeHdr **all_nodes = malloc(n_trees * sizeof(NodeHdr*));
    float **all_probs = malloc(n_trees * sizeof(float*));
    int *all_nnodes = malloc(n_trees * sizeof(int));
    for (int t = 0; t < n_trees; t++) {
        int32_t n_nodes = *(int32_t*)ptr; ptr += 4;
        all_nnodes[t] = n_nodes;
        all_nodes[t] = (NodeHdr*)ptr;
        ptr += n_nodes * sizeof(NodeHdr);
        all_probs[t] = (float*)ptr;
        ptr += n_nodes * C * sizeof(float);
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, C * sizeof(float));
        for (int t = 0; t < n_trees; t++) {
            int node_idx = 0;
            NodeHdr *nodes = all_nodes[t];
            float *probs = all_probs[t];
            while (1) {
                NodeHdr nd = nodes[node_idx];
                if (nd.is_leaf) {
                    for (int c = 0; c < C; c++) acc[c] += probs[node_idx * C + c];
                    break;
                }
                if (xi[nd.feat] <= nd.thresh) node_idx = nd.left;
                else node_idx = nd.right;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(all_nodes); free(all_probs); free(all_nnodes);
    free(acc); free(wb); if (x) free(x);
    return 0;
}
```