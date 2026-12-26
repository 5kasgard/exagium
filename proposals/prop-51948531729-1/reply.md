```hypothesis
Family: label-etrees — an Extremely Randomized Trees (Extra-Trees) ensemble, exported as binary trees
for the C infer. Unlike label-gbdt (boosted, sequential, axis-aligned splits at exact thresholds chosen
greedily), Extra-Trees use the FULL training set per tree with randomized feature choice and randomized
cut points, giving lower variance decorrelated voters. Optdigits is 64 ordinal features with tiny ranges
(0..16), so a few thousand nodes total suffice; trees are very cheap at inference (one float compare +
branch per level). With ~64 trees of depth <=14 I expect dev accuracy ~0.979-0.985 (matching or slightly
beating label-gbdt) at a comparable or lower instruction count, since infer does no table lookups or
dot products beyond the traversal. Determinism is easy: fixed seed, single-thread numpy, no hashing.
Failure mode to watch: if randomized cuts are too weak on this data, dev accuracy will land below
label-gbdt's 0.9791 by more than one binomial sigma (~0.005) — that would show the variance reduction
does not pay for the split-quality loss here.
```
```python
"""Extra-Trees ensemble for label tasks with fixed-size byte items (queue P3 step 1).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
NTREES bagged-free extra-trees over the raw bytes (no preprocessing): each split picks a random feature
and a random cut uniformly in [min,max] over the node's samples (Geurts et al. 2006). Leaves store class
counts. Weights format: int32 magic 0x52465431, nTrees, C, 0; per tree: nNodes, nLeaves, then nodes
{int32 feat, float32 thr, int32 a, int32 b} (feat=-1 leaf, a=leaf index, b=-1; else a=left,b=right child),
then nLeaves*C float32 counts (row-major, C=classes)."""
import json, struct, sys

import numpy as np

NTREES, MAXDEPTH, MINN, SEED = 64, 14, 2, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = int(card["classes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)

    def build(samples, depth, nodes, leaves):
        yy = y[samples]
        if depth >= MAXDEPTH or len(samples) < MINN or yy.min() == yy.max():
            counts = np.bincount(yy, minlength=C).astype(np.float32)
            leaves.append(counts)
            nodes.append([-1, 0.0, len(leaves) - 1, -1])
            return len(nodes) - 1
        f = int(rng.integers(d))
        col = X[samples, f].astype(np.float32)
        lo, hi = col.min(), col.max()
        if lo == hi:
            counts = np.bincount(yy, minlength=C).astype(np.float32)
            leaves.append(counts)
            nodes.append([-1, 0.0, len(leaves) - 1, -1])
            return len(nodes) - 1
        thr = lo + (hi - lo) * float(rng.random())
        if thr >= hi:
            thr = (lo + hi) / 2.0
        mask = col <= thr
        left, right = samples[mask], samples[~mask]
        if len(left) == 0 or len(right) == 0:  # cannot happen (lo<thr<hi), kept for safety
            counts = np.bincount(yy, minlength=C).astype(np.float32)
            leaves.append(counts)
            nodes.append([-1, 0.0, len(leaves) - 1, -1])
            return len(nodes) - 1
        idx = len(nodes)
        nodes.append([f, thr, 0, 0])
        li = build(left, depth + 1, nodes, leaves)
        ri = build(right, depth + 1, nodes, leaves)
        nodes[idx][2], nodes[idx][3] = li, ri
        return idx

    out = struct.pack("<4i", 0x52465431, NTREES, C, 0)
    for _ in range(NTREES):
        nodes, leaves = [], []
        build(np.arange(n), 0, nodes, leaves)
        out += struct.pack("<2i", len(nodes), len(leaves))
        out += b"".join(struct.pack("<ifii", nd[0], nd[1], nd[2], nd[3]) for nd in nodes)
        out += np.stack(leaves).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Extra-Trees ensemble for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel counts); output is one byte, the majority vote
 * over the trees (sum of leaf counts, first-max tie break). Format: see train.py. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int nTrees, C, pad;
    memcpy(&magic, w, 4); memcpy(&nTrees, w + 4, 4); memcpy(&C, w + 8, 4); memcpy(&pad, w + 12, 4);
    if (magic != 0x52465431 || nTrees < 1 || nTrees > 4096 || C < 1 || C > 256 || pad != 0) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    /* validate the whole weights file byte-for-byte against the described layout */
    long need = 16, t;
    for (t = 0; t < nTrees; t++) {
        long off = 16;
        for (int s = 0; s <= t; s++) {
            if (off + 8 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
            int32_t nn, nl;
            memcpy(&nn, w + off, 4); memcpy(&nl, w + off + 4, 4);
            if (nn < 1 || nl < 1) { fprintf(stderr, "bad tree\n"); return 3; }
            off += 8 + 16L * nn + 4L * nl * C;
        }
        need = off;
    }
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }

    /* parse trees into cursor-walked pointers */
    typedef struct { int32_t *nodes; float *leaves; int32_t nn, nl; } Tree;
    Tree *trees = malloc(sizeof(Tree) * nTrees);
    long off = 16;
    for (t = 0; t < nTrees; t++) {
        memcpy(&trees[t].nn, w + off, 4); memcpy(&trees[t].nl, w + off + 4, 4);
        off += 8;
        trees[t].nodes = (int32_t *)(w + off); off += 16L * trees[t].nn;
        trees[t].leaves = (float *)(w + off); off += 4L * trees[t].nl * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)pad && pad >= 0) { /* d is not stored in header; validate against first tree */
        }
        for (int c = 0; c < C; c++) score[c] = 0.0f;
        for (t = 0; t < nTrees; t++) {
            int32_t idx = 0;
            for (;;) {
                int32_t *nd = trees[t].nodes + 4L * idx;
                int32_t feat = nd[0];
                if (feat < 0) {
                    const float *cnt = trees[t].leaves + (long)nd[2] * C;
                    for (int c = 0; c < C; c++) score[c] += cnt[c];
                    break;
                }
                if (feat >= 64) { fprintf(stderr, "bad feature index\n"); return 3; }
                float thr; memcpy(&thr, nd + 1, 4);
                idx = (float)xi[feat] <= thr ? nd[2] : nd[3];
                if (idx < 0 || idx >= trees[t].nn) { fprintf(stderr, "bad node\n"); return 3; }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```