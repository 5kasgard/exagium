```hypothesis
Family: label-oblivious (oblivious decision tree with same split per level).
Why: Adult has non-linear feature interactions (e.g., education×occupation) that linear models miss; oblivious trees capture these with fixed-depth hierarchical splits while maintaining O(depth) inference via simple threshold comparisons and a leaf lookup table.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1000 Ir/item, the greedy level-wise split strategy is insufficient for this dataset.
```
```python
"""label-oblivious: Oblivious decision tree (same split per level) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic 0x4F424C31, d, depth, C; per-level (uint8 feat, uint8 thresh); leaf logits [2^depth][C] float32."""
import json, math, struct, sys

import numpy as np

SEED = 1
MIN_DEPTH, MAX_DEPTH = 4, 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gini_gain(hist0, hist1):
    """hist0, hist1: (nodes, 256) class counts per feature value.
    Returns best (feat, thresh, gain) for this feature."""
    nodes, _ = hist0.shape
    cum0 = np.cumsum(hist0, axis=1, dtype=np.int64)
    cum1 = np.cumsum(hist1, axis=1, dtype=np.int64)
    tot0 = cum0[:, -1:]
    tot1 = cum1[:, -1:]
    tot = tot0 + tot1
    # parent gini
    p0 = tot0 / tot
    p1 = tot1 / tot
    gini_par = 1.0 - p0 * p0 - p1 * p1
    best_gain = -1.0
    best_t = 0
    # thresholds 0..254 (split <= t vs > t)
    for t in range(255):
        l0 = cum0[:, t]
        l1 = cum1[:, t]
        lt = l0 + l1
        r0 = tot0 - l0
        r1 = tot1 - l1
        rt = r0 + r1
        # avoid empty splits
        mask = (lt > 0) & (rt > 0)
        if not mask.any():
            continue
        lg0 = np.zeros(nodes); lg1 = np.zeros(nodes)
        rg0 = np.zeros(nodes); rg1 = np.zeros(nodes)
        lg0[mask] = l0[mask] / lt[mask]
        lg1[mask] = l1[mask] / lt[mask]
        rg0[mask] = r0[mask] / rt[mask]
        rg1[mask] = r1[mask] / rt[mask]
        gini_l = 1.0 - lg0 * lg0 - lg1 * lg1
        gini_r = 1.0 - rg0 * rg0 - rg1 * rg1
        gain = gini_par - (lt / tot) * gini_l - (rt / tot) * gini_r
        idx = np.argmax(gain)
        if gain[idx] > best_gain:
            best_gain = gain[idx]
            best_t = t
    return best_gain, best_t


def build_tree(X, y, depth, d, C):
    n = X.shape[0]
    node_ids = np.zeros(n, dtype=np.uint32)
    splits = []
    for level in range(depth):
        num_nodes = 1 << level
        best_gain = -1.0
        best_feat = 0
        best_thresh = 0
        for feat in range(d):
            # histograms per node per class
            hist0 = np.zeros((num_nodes, 256), dtype=np.int64)
            hist1 = np.zeros((num_nodes, 256), dtype=np.int64)
            vals = X[:, feat]
            m0 = (y == 0)
            m1 = (y == 1)
            if m0.any():
                idx = node_ids[m0] * 256 + vals[m0]
                np.add.at(hist0.ravel(), idx, 1)
            if m1.any():
                idx = node_ids[m1] * 256 + vals[m1]
                np.add.at(hist1.ravel(), idx, 1)
            gain, thresh = gini_gain(hist0, hist1)
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
        splits.append((best_feat, best_thresh))
        # update node_ids
        node_ids = (node_ids << 1) | (X[:, best_feat] > best_thresh).astype(np.uint32)
    # compute leaf logits
    num_leaves = 1 << depth
    leaf_counts = np.zeros((num_leaves, C), dtype=np.int64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            np.add.at(leaf_counts[:, c], node_ids[mask], 1)
    # logits = log(count + 1) - log(total + C)  (smoothed log-prob)
    leaf_tot = leaf_counts.sum(axis=1, keepdims=True)
    leaf_logits = np.log(leaf_counts + 1.0) - np.log(leaf_tot + C)
    return splits, leaf_logits.astype(np.float32)


def predict(X, splits, leaf_logits, depth, C):
    n = X.shape[0]
    node_ids = np.zeros(n, dtype=np.uint32)
    for feat, thresh in splits:
        node_ids = (node_ids << 1) | (X[:, feat] > thresh).astype(np.uint32)
    scores = leaf_logits[node_ids]
    return np.argmax(scores, axis=1).astype(np.uint8)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # tuning split: last 20%
    n_val = n // 5
    n_tr = n - n_val
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_val, y_val = X[n_tr:], y[n_tr:]
    best_depth = MIN_DEPTH
    best_acc = -1.0
    for depth in range(MIN_DEPTH, MAX_DEPTH + 1):
        splits, leaf_logits = build_tree(X_tr, y_tr, depth, d, C)
        pred = predict(X_val, splits, leaf_logits, depth, C)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_depth = depth
    # retrain on full data
    splits, leaf_logits = build_tree(X, y, best_depth, d, C)
    # export
    num_leaves = 1 << best_depth
    magic = 0x4F424C31  # "OBL1"
    hdr = struct.pack("<4I", magic, d, best_depth, C)
    splits_bytes = b"".join(struct.pack("<BBxx", f, t) for f, t in splits)
    out = hdr + splits_bytes + leaf_logits.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-oblivious inference: ./infer weights.bin in.rec N
 * Oblivious decision tree (same split per level). Each input record is d bytes; output 1 byte class. */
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
    if (nw < 16 || hd[0] != 0x4F424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], depth = hd[2], C = hd[3];
    if (C != 2 || depth < 1 || depth > 16 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }
    int num_leaves = 1 << depth;
    long expected = 16 + (long)depth * 4 + (long)num_leaves * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *splits = (unsigned char *)(hd + 4);           /* depth * 4 bytes (feat,thresh,pad,pad) */
    const float *leaf_logits = (const float *)(splits + depth * 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int leaf = 0;
        for (int l = 0; l < depth; l++) {
            int feat = splits[l * 4];
            int thresh = splits[l * 4 + 1];
            leaf = (leaf << 1) | (xi[feat] > thresh);
        }
        const float *sc = leaf_logits + (long)leaf * C;
        unsigned char best = sc[1] > sc[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```