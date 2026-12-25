```hypothesis
Family: label-extrees — an Extremely Randomized Trees ensemble (Geurts et al. 2006) for fixed-size
byte-record label tasks, distinct from boosting (label-gbdt): fully independent, unweighted trees with
random feature subsets and random cut points (no bootstrap, no gradient fitting), which is a strong
off-the-shelf winner on mixed ordinal/categorical tabular data like Adult.
Why it should do well: random cut points on the 255-bin ordinal columns avoid greedy overfitting and
the variance reduction from 64 independent trees typically matches or beats a boosted-trees baseline
on Adult (~0.865-0.87 dev); inference is one shallow root-to-leaf walk per tree (~5k Ir/item).
Falsification: if dev accuracy stays below label-gbdt's 0.8664 (or cost per item exceeds it without
an accuracy gain), the family does not pay for itself on this task.
```
```python
"""label-extrees: Extremely Randomized Trees for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Ordinal columns split at random integer thresholds in [min,max]; categorical columns split on a random
single category. Per node: MFEAT random features x few random cuts, best Gini score wins. No bootstrap.
Weights: int32 magic 0x54524531, d, n_trees; per tree: n_nodes, nodes int32[4*nn] = (feat,thr,left,right)
where feat<0 = leaf, feat>=100 means categorical column (feat-100) split on equality with thr;
then leaf values float32[nn] = P(y=1)."""
import json, struct, sys

import numpy as np

NTREES, MFEAT, MAXDEPTH, MINSPLIT, SEED, NCUTS, NCATS = 64, 4, 12, 16, 1, 3, 3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X2, y, idx, types, rng, d):
    feat, thr, left, right, val = [], [], [], [], []
    stack = [(idx, 0)]
    while stack:
        idx, dep = stack.pop()
        n = len(idx)
        ys = y[idx]
        p1 = ys.mean() if n else 0.0
        best_score, bf, bt, bcat = -1.0, -1, 0, False
        if dep < MAXDEPTH and n >= MINSPLIT and 0.0 < p1 < 1.0:
            feats = rng.choice(d, size=min(MFEAT, d), replace=False)
            for f in feats:
                col = X2[idx, f] >> 1
                c = np.bincount(X2[idx, f] + ys, minlength=512).reshape(256, 2).astype(np.float64)
                tot = c.sum(0)
                gp = (tot[0] * tot[0] + tot[1] * tot[1]) / n
                if types[f] == "ordinal":
                    lo, hi = int(col.min()), int(col.max())
                    if lo == hi:
                        continue
                    for t in rng.integers(lo, hi, size=NCUTS):
                        Ln = int(t - lo + 1)
                        L = c[lo:t + 1].sum(0)
                        R = tot - L
                        s = ((L[0] * L[0] + L[1] * L[1]) / Ln + (R[0] * R[0] + R[1] * R[1]) / (n - Ln)) - gp
                        if s > best_score:
                            best_score, bf, bt, bcat = s, f, int(t), False
                else:
                    vals = np.unique(col)
                    vs = rng.choice(vals, size=min(NCATS, len(vals)), replace=False)
                    for v in vs:
                        Ln = int(c[v].sum())
                        if Ln == 0 or Ln == n:
                            continue
                        L = c[v]
                        R = tot - L
                        s = ((L[0] * L[0] + L[1] * L[1]) / Ln + (R[0] * R[0] + R[1] * R[1]) / (n - Ln)) - gp
                        if s > best_score:
                            best_score, bf, bt, bcat = s, f, int(v), True
        if best_score > 1e-12:
            col = X2[idx, bf]
            if bcat:
                fm = col == (bt << 1)
                fstore = 100 + bf
            else:
                fm = col <= (bt << 1) + 1
                fstore = bf
            node = len(feat)
            feat.append(fstore); thr.append(bt); left.append(0); right.append(0); val.append(0.0)
            l_idx, r_idx = idx[fm], idx[~fm]
            li = len(feat)
            feat.append(-2); thr.append(0); left.append(0); right.append(0); val.append(0.0)
            stack.append((r_idx, dep + 1)); stack.append((l_idx, dep + 1))
            left[node], right[node] = li, li + 1
        else:
            feat.append(-1); thr.append(0); left.append(0); right.append(0); val.append(float(p1))
    return feat, thr, left, right, val


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    X2 = (X.astype(np.int64) << 1)
    rng = np.random.default_rng(SEED)
    all_idx = np.arange(n)
    trees = [build_tree(X2, y, all_idx, types, rng, d) for _ in range(NTREES)]
    out = struct.pack("<3i", 0x54524531, d, NTREES)
    for feat, thr, left, right, val in trees:
        nn = len(feat)
        nodes = np.empty((nn, 4), dtype="<i4")
        nodes[:, 0] = feat; nodes[:, 1] = thr; nodes[:, 2] = left; nodes[:, 3] = right
        out += struct.pack("<i", nn) + nodes.tobytes() + np.asarray(val, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-extrees: ./infer weights.bin in.rec N — sum leaf P(y=1) over all trees; >0.5 => class 1.
 * Weights: int32 magic 0x54524531, d, n_trees; per tree: nn, int32[nn][4] (feat,thr,left,right),
 * float32[nn] leaf P(y=1). feat<0 leaf; feat>=100: categorical column feat-100, left if x==thr;
 * else ordinal column feat, left if x<=thr. */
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
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, nt;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nt, wb + 8, 4);
    if (magic != 0x54524531 || d < 1 || d > 4096 || nt < 1 || nt > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    /* validate full weights layout before use */
    long off = 12, ntrees = nt;
    for (long t = 0; t < ntrees; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, wb + off, 4); off += 4;
        if (nn < 1 || off + 4L * 4 * nn + 4L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        const int32_t *nd = (const int32_t *)(wb + off); off += 4L * 4 * nn;
        for (int32_t u = 0; u < nn; u++) {
            int32_t ft = nd[4 * u], th = nd[4 * u + 1], l = nd[4 * u + 2], r = nd[4 * u + 3];
            int col = ft >= 100 ? ft - 100 : ft;
            if ((ft < 0 && (ft != -1 || th != 0 || l != 0 || r != 0)) ||
                (ft >= 0 && (col < 0 || col >= d || th < 0 || th > 255 || l < 0 || l >= nn || r < 0 || r >= nn))) {
                fprintf(stderr, "bad node\n"); return 3;
            }
        }
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float s = 0.0f;
        long roff = 12;
        for (long t = 0; t < ntrees; t++) {
            int32_t nn; memcpy(&nn, wb + roff, 4); roff += 4;
            const int32_t *nd = (const int32_t *)(wb + roff); roff += 4L * 4 * nn;
            const float *vl = (const float *)(wb + roff); roff += 4L * nn;
            int32_t u = 0;
            while (nd[4 * u] >= 0) {
                int32_t ft = nd[4 * u], th = nd[4 * u + 1];
                int col = ft >= 100 ? ft - 100 : ft;
                int goleft = ft >= 100 ? (xi[col] == (unsigned char)th) : (xi[col] <= (unsigned char)th);
                u = goleft ? nd[4 * u + 2] : nd[4 * u + 3];
            }
            s += vl[u];
        }
        unsigned char out = (s > 0.5f * (float)ntrees) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```