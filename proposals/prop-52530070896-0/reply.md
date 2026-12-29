```hypothesis
Family: label-forest — a bagged extremely-randomized tree ensemble (ExtraTrees) for fixed-size
byte label tasks. Unlike label-gbdt (sequential boosting), it trains 200 decorrelated trees in
parallel with random per-node feature subsets and random thresholds on pixel values, voting by
averaged leaf class counts. Pixel histograms make axis-aligned threshold splits near-optimal
here, and averaging many low-bias/high-variance trees on 2867 samples should land near GBDT
accuracy while inference is a fixed ~200 short root-to-leaf walks (pure integer compares plus
one count add per leaf), i.e. well under GBDT's 41743 Ir/item. All hyperparameters are fixed
constants (no tuning split needed); training is deterministic (seed 1) and vectorized in numpy.
Falsifier: if dev accuracy drops below ~0.965 (clearly worse than mlp16/gbdt) or per-item cost
exceeds GBDT's, the variance-reduction premise fails on this task and the family is not worth
keeping.
```

```python
"""label-forest: extremely-randomized tree ensemble (ExtraTrees) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread, numpy only)
Each of NTREES trees is grown greedily: at each node KFEAT random features are tried with the best
(class-gini) threshold among distinct value boundaries; leaves stop on purity, depth, or no positive gain.
Weights format: int32 magic 0x52464531, d, C, T; then per tree int32 nNodes followed by nodes in DFS order:
internal node = int32 feature, int32 threshold, int32 left index, int32 right index (16 bytes);
leaf node = int32 -1, int32 0, then C int32 class counts (8 + 4*C bytes). Root is node 0."""
import json, struct, sys

import numpy as np

NTREES, MAX_DEPTH, KFEAT, SEED = 200, 14, 8, 1
MAGIC = 0x52464531


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, idx, rng, C, d):
    nodes = []

    def rec(ids, depth):
        m = len(ids)
        cnt = np.bincount(y[ids], minlength=C).astype(np.int64)
        if depth >= MAX_DEPTH or m < 2 or cnt.max() == m:
            nodes.append((-1, 0, cnt, 0))
            return len(nodes) - 1
        feats = rng.choice(d, KFEAT, replace=False) if d > KFEAT else np.arange(d)
        onehot = np.zeros((m, C))
        onehot[np.arange(m), y[ids]] = 1.0
        Xn = X[ids][:, feats]
        best = None
        for fi in range(KFEAT):
            col = Xn[:, fi]
            o = np.argsort(col, kind="stable")
            xs = col[o]
            boundaries = np.nonzero(np.diff(xs))[0]
            if boundaries.size == 0:
                continue
            gl = np.cumsum(onehot[o], axis=0)[boundaries]
            gr = cnt - gl
            nl = boundaries + 1.0
            nr = m - nl
            gl_ = 1.0 - (gl * gl).sum(1) / (nl * nl)
            gr_ = 1.0 - (gr * gr).sum(1) / (nr * nr)
            score = -(nl * gl_ + nr * gr_)
            b = int(np.argmax(score))
            pos = int(boundaries[b])
            cand = (float(score[b]), int(feats[fi]), int(xs[pos]),
                    ids[o[:pos + 1]].copy(), ids[o[pos + 1:]].copy())
            if best is None or cand[0] > best[0]:
                best = cand
        if best is None or best[0] <= 0.0:
            nodes.append((-1, 0, cnt, 0))
            return len(nodes) - 1
        _, feat, thr, li, ri = best
        nodes.append(None)
        me = len(nodes) - 1
        l = rec(li, depth + 1)
        r = rec(ri, depth + 1)
        nodes[me] = (feat, thr, None, (l, r))
        return me

    rec(idx, 0)
    return nodes


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    out = [struct.pack("<4i", MAGIC, d, C, NTREES)]
    for _ in range(NTREES):
        idx = rng.permutation(n)  # bootstrap not used; permutation keeps order deterministic
        nodes = build_tree(X, y, idx, rng, C, d)
        body = []
        for nd in nodes:
            if nd[0] < 0:
                body.append(struct.pack("<2i", -1, 0) + nd[2].astype("<i4").tobytes())
            else:
                l, r = nd[3]
                body.append(struct.pack("<4i", nd[0], nd[1], l, r))
        out.append(struct.pack("<i", len(nodes)))
        out.extend(body)
    open(sys.argv[4], "wb").write(b"".join(out))


if __name__ == "__main__":
    main()
```

```c
/* label-forest inference: ./infer weights.bin in.rec N
 * Traverses every tree from its root, adds leaf class counts into a per-class accumulator,
 * outputs the argmax class (first max wins) as one byte per item. Format: see train.py. */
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

static int32_t rd_i32(const unsigned char *p) {
    return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16 || rd_i32(w) != 0x52464531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = rd_i32(w + 4), C = rd_i32(w + 8);
    long T = rd_i32(w + 12);
    if (d < 1 || C < 1 || C > 256 || T < 1) { fprintf(stderr, "bad weights\n"); return 3; }
    /* validate layout, record each tree's node-offset table */
    long off = 16;
    long **nod = malloc(sizeof(long *) * (size_t)T);
    long *nn = malloc(sizeof(long) * (size_t)T);
    if (!nod || !nn) { fprintf(stderr, "oom\n"); return 3; }
    for (long t = 0; t < T; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        long k = rd_i32(w + off); off += 4;
        nn[t] = k;
        nod[t] = malloc(sizeof(long) * (size_t)(k > 0 ? k : 1));
        if (!nod[t]) { fprintf(stderr, "oom\n"); return 3; }
        for (long i = 0; i < k; i++) {
            if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
            nod[t][i] = off;
            int32_t feat = rd_i32(w + off);
            off += feat < 0 ? 8 + 4L * C : 16;
        }
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *acc = malloc(sizeof(double) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0;
        for (long t = 0; t < T; t++) {
            long cur = 0;
            for (;;) {
                const unsigned char *nd = w + nod[t][cur];
                int32_t feat = rd_i32(nd);
                if (feat < 0) {
                    const unsigned char *cnt = nd + 8;
                    for (int c = 0; c < C; c++) acc[c] += (double)rd_i32(cnt + 4L * c);
                    break;
                }
                cur = xi[feat] <= (unsigned char)rd_i32(nd + 4) ? rd_i32(nd + 8) : rd_i32(nd + 12);
                if (cur < 0 || cur >= nn[t]) { fprintf(stderr, "bad tree\n"); return 3; }
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```