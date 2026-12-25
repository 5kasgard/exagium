```hypothesis
Family: label-rf — a bagged random forest (Breiman 2001) for fixed-size byte label tasks, distinct from
gradient boosting (label-gbdt) and from all existing families.
Per-feature quantile byte thresholds (≤15 per feature) bin the inputs once; each tree greedily optimizes
gini over a random sqrt(d)=8-feature subset with all binned cuts scored in one vectorized cumsum, so
training 160 depth-12 trees fits easily in the 20-min/single-core budget with a fixed seed (reproducible bytes).
Why it should do well: optdigits is near-linearly-separable per pixel-region, and a decorrelated ensemble of
shallow trees typically matches boosted trees here (~0.97–0.98) while inference is only ~160 shallow
root-to-leaf walks (~15–25k Ir/item), at or below label-gbdt's 41743 Ir/item; the per-feature binning also
makes each node test a single byte compare.
Failure signal: if dev accuracy lands below ~0.975 (i.e. clearly under label-gbdt/label-mlp16) or per-item
cost exceeds label-gbdt's, the ensemble approach does not transfer and the family should be dropped.
```

```python
"""Random forest family for label tasks with fixed-size byte items (label-rf).
Binned multiclass random forest: per-feature quantile byte thresholds (<=15 per feature), sqrt(d) random
features per split, gini criterion over all binned cuts (one cumsum per feature), majority-class leaves,
majority vote over trees (ties: smallest class index). Deterministic: seed 1, single process/thread.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format: int32 magic 0x52544631, ntree, d, C; int32 nodes-per-tree [ntree]; then int32 arrays
feat[nnode] (-1 = leaf), thr[nnode] (byte threshold, 0 for leaves), left[nnode], right[nnode], cls[nnode].
Trees are stored sequentially; the root of tree t is the sum of the preceding nodes-per-tree counts."""
import json, struct, sys

import numpy as np

NTREE, MAXDEPTH, MINLEAF, NFEAT, SEED = 160, 12, 8, 8, 1
MAGIC = 0x52544631  # 'RFT1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)

    edges = []
    B = np.zeros((n, d), dtype=np.int64)
    for j in range(d):
        col = X[:, j].astype(np.float64)
        q = np.quantile(col, np.linspace(0, 1, 17)[1:-1])
        e = np.unique(np.round(q).astype(np.int64))
        e = e[(e > col.min()) & (e < col.max())] if len(e) else e
        edges.append(e)
        B[:, j] = np.searchsorted(e, X[:, j], side="right")

    featA, thrA, lA, rA, clsA, per_tree = [], [], [], [], [], []
    for _ in range(NTREE):
        tf, tt, tl_, tr_, tc = [], [], [], [], []

        def new_node():
            tf.append(-2); tt.append(0); tl_.append(0); tr_.append(0); tc.append(0)
            return len(tf) - 1

        root = new_node()
        stack = [(root, np.arange(n), 0)]
        while stack:
            me, idx, dep = stack.pop()
            yc = y[idx]
            cnt = np.bincount(yc, minlength=C)
            m = idx.size
            if dep >= MAXDEPTH or m < 2 * MINLEAF or cnt.max() == m:
                tf[me] = -1
                tc[me] = int(cnt.argmax())
                continue
            best, bf, bc = -1.0, -1, -1
            for f in rng.choice(d, NFEAT, replace=False):
                code = B[idx, f] * C + yc
                cc = np.bincount(code, minlength=16 * C).reshape(16, C)
                L = np.cumsum(cc, axis=0)[:-1].astype(np.float64)
                sl = L.sum(1); sr = m - sl
                ok = (sl >= MINLEAF) & (sr >= MINLEAF)
                if not ok.any():
                    continue
                sc = (L * L).sum(1) / np.maximum(sl, 1) + ((m - L) ** 2).sum(1) / np.maximum(sr, 1)
                sc[~ok] = -1.0
                i = int(np.argmax(sc))
                if sc[i] > best:
                    best, bf, bc = sc[i], int(f), i + 1
            if best < 0:
                tf[me] = -1
                tc[me] = int(cnt.argmax())
                continue
            tf[me] = bf
            tt[me] = int(edges[bf][bc - 1])
            go_left = B[idx, bf] < bc
            for side, sidx in ((0, idx[go_left]), (1, idx[~go_left])):
                ci = new_node()
                if side == 0:
                    tl_[me] = ci
                else:
                    tr_[me] = ci
                stack.append((ci, sidx, dep + 1))
        base = len(featA)
        featA += tf; thrA += tt; lA += tl_; rA += tr_; clsA += tc
        per_tree.append(len(featA) - base)

    out = struct.pack("<4i", MAGIC, NTREE, d, C)
    out += np.array(per_tree, dtype="<i4").tobytes()
    for a in (featA, thrA, lA, rA, clsA):
        out += np.array(a, dtype="<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random forest family (label-rf): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority vote over trees
 * (per tree: walk to a leaf, vote its class; ties between classes: smallest index).
 * Weights format: see train.py. All multi-byte fields are int32 little-endian. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int32_t *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    int32_t *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *w = slurp(argv[1], &nw);
    if (nw < 16 || w[0] != 0x52544631) { fprintf(stderr, "bad weights\n"); return 3; }
    long ntree = w[1], d = w[2], C = w[3];
    if (ntree < 1 || ntree > 8192 || d < 1 || d > 1024 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    const int32_t *cnt = w + 4;
    long nnode = 0;
    for (long t = 0; t < ntree; t++) {
        if (cnt[t] < 1) { fprintf(stderr, "bad tree size\n"); return 3; }
        nnode += cnt[t];
    }
    if (nnode > 100000000L || nw != 16 + 4L * ntree + 20L * nnode) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int32_t *feat = cnt + ntree, *thr = feat + nnode, *lc = thr + nnode,
                  *rc = lc + nnode, *cl = rc + nnode;
    for (long i = 0; i < nnode; i++) {
        if (feat[i] < -1 || feat[i] >= d) { fprintf(stderr, "bad node %ld\n", i); return 3; }
        if (feat[i] >= 0) {
            if (thr[i] < 0 || thr[i] > 255 || lc[i] < 0 || lc[i] >= nnode ||
                rc[i] < 0 || rc[i] >= nnode || cl[i] != 0) { fprintf(stderr, "bad node %ld\n", i); return 3; }
        } else if (cl[i] < 0 || cl[i] >= C) { fprintf(stderr, "bad leaf %ld\n", i); return 3; }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = calloc(C, sizeof(int));
    if (!votes) { fprintf(stderr, "oom\n"); return 3; }
    long off = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int) * C);
        long base = off;
        for (long t = 0; t < ntree; t++) {
            long node = base;
            while (feat[node] >= 0)
                node = xi[feat[node]] <= (unsigned char)thr[node] ? lc[node] : rc[node];
            votes[cl[node]]++;
            base += cnt[t];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```