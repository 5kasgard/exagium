```hypothesis
Family: label-tree-linear (depth-3 decision tree with logistic-regression leaves).
Why: The adult task mixes ordinal and categorical features; a shallow tree captures low-order interactions that a single linear model misses, while leaf-wise linear models retain the strong per-feature calibration of label-linear. With max depth 3 (≤8 leaves) the tree adds only a few comparisons per item, keeping inference cost near label-linear.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item exceeds ~1000, the model does not justify its complexity.
```

```python
"""label-tree-linear: depth-3 decision tree with logistic-regression leaves.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x54524545, d, H=0, C, num_leaves, num_nodes; then nodes (BFS), then per-leaf linear model (same layout as label-linear)."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_DEPTH = 3
MIN_LEAF = 100
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    _, cnt = np.unique(y, return_counts=True)
    p = cnt / len(y)
    return 1.0 - np.sum(p * p)


def build_tree(X, y, rng):
    n, d = X.shape
    nodes = []  # each node: (is_leaf, leaf_idx, feat, thresh, left, right)
    leaf_samples = []  # list of index arrays per leaf

    def recurse(idx_arr, depth):
        if depth == MAX_DEPTH or len(idx_arr) < MIN_LEAF or len(np.unique(y[idx_arr])) == 1:
            leaf_idx = len(leaf_samples)
            leaf_samples.append(idx_arr)
            nodes.append((1, leaf_idx, 0, 0, 0, 0))
            return len(nodes) - 1

        best_gini = 1.0
        best_feat = 0
        best_thresh = 0
        for f in range(d):
            vals = X[idx_arr, f]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            # try thresholds between unique values
            for t in uniq[:-1]:
                left = idx_arr[vals <= t]
                right = idx_arr[vals > t]
                if len(left) == 0 or len(right) == 0:
                    continue
                g = (len(left) * gini(y[left]) + len(right) * gini(y[right])) / len(idx_arr)
                if g < best_gini or (g == best_gini and (f < best_feat or (f == best_feat and t < best_thresh))):
                    best_gini = g
                    best_feat = f
                    best_thresh = t

        if best_gini >= 1.0:  # no good split
            leaf_idx = len(leaf_samples)
            leaf_samples.append(idx_arr)
            nodes.append((1, leaf_idx, 0, 0, 0, 0))
            return len(nodes) - 1

        left_idx = idx_arr[X[idx_arr, best_feat] <= best_thresh]
        right_idx = idx_arr[X[idx_arr, best_feat] > best_thresh]
        left_node = recurse(left_idx, depth + 1)
        right_node = recurse(right_idx, depth + 1)
        nodes.append((0, 0, best_feat, best_thresh, left_node, right_node))
        return len(nodes) - 1

    root = recurse(np.arange(n), 0)
    # reorder nodes so root is at 0 (BFS)
    # simple: we built in post-order; convert to BFS
    from collections import deque
    q = deque([root])
    bfs = []
    while q:
        u = q.popleft()
        bfs.append(u)
        if nodes[u][0] == 0:  # internal
            q.append(nodes[u][4])
            q.append(nodes[u][5])
    # map old index -> new index
    old2new = {old: new for new, old in enumerate(bfs)}
    new_nodes = []
    for old in bfs:
        nd = nodes[old]
        if nd[0] == 1:
            new_nodes.append((1, nd[1], 0, 0, 0, 0))
        else:
            new_nodes.append((0, 0, nd[2], nd[3], old2new[nd[4]], old2new[nd[5]]))
    # leaf_samples order must match leaf_idx in new_nodes
    # leaf_idx in new_nodes is the original leaf index; we need to reorder leaf_samples accordingly
    leaf_order = [nd[1] for nd in new_nodes if nd[0] == 1]
    leaf_samples = [leaf_samples[i] for i in leaf_order]
    return new_nodes, leaf_samples


def train_linear(Z, y, C, rng):
    n, k = Z.shape
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W1, b1


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # global encoding (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z_all = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    # build tree on raw bytes
    nodes, leaf_samples = build_tree(X, y, rng)
    num_leaves = len(leaf_samples)

    # train linear model per leaf
    leaf_models = []
    for leaf_idx, idx_arr in enumerate(leaf_samples):
        leaf_rng = np.random.default_rng(SEED + leaf_idx + 1)
        if len(idx_arr) == 0:
            # fallback: global majority
            W1 = np.zeros((Z_all.shape[1], C), np.float32)
            b1 = np.zeros(C, np.float32)
        else:
            W1, b1 = train_linear(Z_all[idx_arr], y[idx_arr], C, leaf_rng)
        leaf_models.append((W1, b1))

    # convert each leaf model to lookup tables (T, b1) as in label-linear
    # T shape: d x 256 x C
    leaf_tables = []
    for W1, b1 in leaf_models:
        off = 0
        T_leaf = np.zeros((d, 256, C), np.float32)
        for j, E in enumerate(enc):
            T_leaf[j] = (E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32)
            off += E.shape[1]
        leaf_tables.append((T_leaf, b1.astype(np.float32)))

    # write weights
    magic = 0x54524545  # 'TREE'
    H = 0
    W = C  # since H=0
    num_nodes = len(nodes)
    # header
    out = struct.pack("<6i", magic, d, H, C, num_leaves, num_nodes)
    # nodes
    for nd in nodes:
        if nd[0] == 1:
            out += struct.pack("<6i", 1, nd[1], 0, 0, 0, 0)
        else:
            out += struct.pack("<6i", 0, 0, nd[2], nd[3], nd[4], nd[5])
    # leaf models
    for T_leaf, b1_leaf in leaf_tables:
        out += T_leaf.astype("<f4").tobytes()
        out += b1_leaf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tree-linear inference: ./infer weights.bin in.rec N
 * Weights: magic 0x54524545, d, H=0, C, num_leaves, num_nodes; nodes (BFS); per-leaf T[d][256][C], b1[C].
 * Each input record is d bytes; output one byte (argmax class). */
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
    int32_t is_leaf;
    int32_t leaf_idx;
    int32_t feat;
    int32_t thresh;
    int32_t left;
    int32_t right;
} Node;

typedef struct {
    const float *T;  // size d*256*C
    const float *b1; // size C
} LeafModel;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54524545) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], num_leaves = hd[4], num_nodes = hd[5];
    if (H != 0 || C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }
    int W = C;
    long expected = 24L + 24L * num_nodes + (long)num_leaves * (4L * d * 256 * W + 4L * W);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    Node *nodes = (Node *)(wb + 24);
    LeafModel *leaves = malloc(num_leaves * sizeof(LeafModel));
    const float *ptr = (const float *)(wb + 24 + 24L * num_nodes);
    for (int l = 0; l < num_leaves; l++) {
        leaves[l].T = ptr;
        ptr += (long)d * 256 * W;
        leaves[l].b1 = ptr;
        ptr += W;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int node = 0;
        while (!nodes[node].is_leaf) {
            if (xi[nodes[node].feat] <= nodes[node].thresh) node = nodes[node].left;
            else node = nodes[node].right;
        }
        const LeafModel *lm = &leaves[nodes[node].leaf_idx];
        for (int w = 0; w < W; w++) acc[w] = lm->b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = lm->T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```