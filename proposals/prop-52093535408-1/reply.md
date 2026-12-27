```hypothesis
Family: label-rf — a bagged random forest of axis-aligned CART trees on the raw 0..16 pixel
counts (Breiman 2001), a different family from the existing gradient-boosted trees.
Why it should do well: optdigits is nearly axis-aligned separable; decorrelated votes from
120 bootstrap trees on sqrt(d)=8 random features per split typically reach or beat a single
boosted ensemble on small clean data, while inference is only ~120 root-to-leaf descents
(depth<=13), i.e. far fewer instructions per item than label-gbdt's 41743 Ir/item, and much
cheaper than label-knn. Failure signature: dev accuracy clearly below 0.979 (gbdt) would show
bagging underperforms boosting here and the family does not earn its place.
```

```python
"""Random forest family for label tasks with fixed-size byte items (queue P3 step 1).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
120 bootstrap CART trees, sqrt(d) random features per split, all integer thresholds 1..16 per
feature chosen by minimum weighted Gini (ties: lowest threshold, then feature order), max depth
13, majority vote (first-max ties). Weights: int32 magic 0x52463131, ntree, d, C; then per tree
int32 nNodes and nodes of 4 int32: feature (-1 = leaf), threshold (leaf: class), left child, right child."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x52463131
NTREES, MAX_DEPTH, SEED = 120, 13, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build(X, y, idx, rng, F, C, D):
    nodes = []

    def grow(idx, depth):
        node = len(nodes)
        nodes.append([-1, 0, 0, 0])
        cnt = np.bincount(y[idx], minlength=C)
        cls = int(np.argmax(cnt))
        if depth >= D or idx.size < 2 or cnt[cls] == idx.size:
            nodes[node] = [-1, cls, 0, 0]
            return node
        best = (1e18, 0, 0)
        for f in rng.choice(X.shape[1], F, replace=False):
            v = X[idx, f].astype(np.int64)
            hist = np.bincount(v * C + y[idx], minlength=17 * C).reshape(17, C)
            cs = np.cumsum(hist, axis=0)
            left = cs[:-1]                      # thresholds t=1..16: values < t
            nl = left.sum(1)
            nr = idx.size - nl
            ok = (nl > 0) & (nr > 0)
            if not ok.any():
                continue
            pl = left / np.maximum(nl, 1)[:, None]
            gl = 1.0 - (pl * pl).sum(1)
            rt = cs[-1] - left
            pr = rt / np.maximum(nr, 1)[:, None]
            gr = 1.0 - (pr * pr).sum(1)
            score = (nl * gl + nr * gr) / idx.size
            score[~ok] = 1e18
            t = int(np.argmin(score))
            if score[t] < best[0]:
                best = (float(score[t]), int(f), t + 1)
        s, f, thr = best
        if s >= 1e18:
            nodes[node] = [-1, cls, 0, 0]
            return node
        mask = X[idx, f] < thr
        li = grow(idx[mask], depth + 1)
        ri = grow(idx[~mask], depth + 1)
        nodes[node] = [f, thr, li, ri]
        return node

    grow(idx, 0)
    return nodes


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, n, d = card["classes"], X.shape[0], X.shape[1]
    F = max(1, int(round(math.sqrt(d))))
    rng = np.random.default_rng(SEED)
    out = struct.pack("<4i", MAGIC, NTREES, d, C)
    for _ in range(NTREES):
        idx = rng.integers(0, n, n)
        nodes = build(X, y, idx, rng, F, C, MAX_DEPTH)
        arr = np.array(nodes, dtype=np.int32).reshape(len(nodes), 4)
        out += struct.pack("<i", len(nodes)) + arr.astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random forest family: ./infer weights.bin in.rec N
 * Each input record is d bytes of pixel counts; output is one byte, the majority-vote class
 * (first max wins). Format: see train.py. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52463131) { fprintf(stderr, "bad weights\n"); return 3; }
    long ntree = hd[1], d = hd[2], C = hd[3];
    if (ntree < 1 || ntree > 100000 || d < 1 || d > 65536 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int32_t **trees = malloc(sizeof(int32_t *) * ntree);
    long *tnn = malloc(sizeof(long) * ntree);
    long expect = 16, off = 4;
    for (long t = 0; t < ntree; t++) {
        if (off + 1 > nw / 4) { fprintf(stderr, "bad weights size\n"); return 3; }
        long nn = hd[off];
        if (nn < 1 || off + 1 + 4 * nn > nw / 4) { fprintf(stderr, "bad weights size\n"); return 3; }
        tnn[t] = nn; trees[t] = hd + off + 1; off += 1 + 4 * nn;
        expect += 4 + 16 * nn;
    }
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t *votes = malloc(sizeof(uint32_t) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(uint32_t) * C);
        for (long t = 0; t < ntree; t++) {
            const int32_t *nd = trees[t];
            long node = 0;
            while (nd[4 * node] >= 0) {
                long f = nd[4 * node], thr = nd[4 * node + 1];
                node = xi[f] < (unsigned char)thr ? nd[4 * node + 2] : nd[4 * node + 3];
                if (node < 0 || node >= tnn[t]) { fprintf(stderr, "corrupt tree\n"); return 3; }
            }
            long cls = nd[4 * node + 1];
            if (cls >= 0 && cls < C) votes[cls]++;
        }
        unsigned char best = 0;
        for (long c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```