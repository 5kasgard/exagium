```hypothesis
Family: label-rf — a bagged random forest of shallow decision trees over the card's per-byte bins
(ordinal quantile bins / categorical indices), exported as flat node arrays.
Why it should do well: Adult is tabular with strong feature interactions and noisy categoricals; bagged
axis-aligned trees average out variance instead of sequentially fitting residuals, so they typically land
at or slightly above a single-gradient-boost ensemble on this dataset while being trivially cheap at
inference: each item is just a few pointer chases per tree over LUT bins (no float math except leaf
averaging). 64 trees of depth 10 with 3 random features per split should cost ~3-6k instructions/item,
comparable to or cheaper than label-gbdt's 7570, with accuracy in the 0.86-0.87 range.
Cost/accuracy knobs (trees, depth, features) are fixed constants, not tuned, so no tuning-split choice is
needed; training is seeded numpy and byte-deterministic.
Falsification: if dev accuracy stays below label-gbdt's 0.8664 at similar or higher Ir/item, the family
adds nothing over boosting here and should be dropped.
```
```python
"""label-rf: random forest (bagged axis-aligned trees) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each byte column is used as-is (card already bins ordinals into 255 quantile bins / category indices,
255 = unseen). Trees: bootstrap + 3 random features per node, gini splits on cumulative bin histograms.
Weights: int32 magic 0x31534652, ntrees, C; per tree: int32 nnodes, int32 feat[nn] (-1 leaf),
int32 left[nn], int32 right[nn], uint8 thr[nn], float32 prob[nn*C]. Split: bin <= thr goes left."""
import json, struct, sys

import numpy as np

MAGIC = 0x31534652  # "RFS1"
SEED, NTREES, DEPTH, MINLEAF, NFEAT = 1, 64, 10, 10, 3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def choose_split(Xb, y, idx, feats, C):
    n = len(idx)
    yi = y[idx]
    best = None  # (weighted impurity, feat, thr)
    for f in feats:
        bb = Xb[idx, f]
        nz = np.bincount(bb, minlength=256).astype(np.float64)
        cls = np.empty((256, C))
        for c in range(C):
            cls[:, c] = np.bincount(bb[yi == c], minlength=256)
        cl = np.cumsum(cls, axis=0)
        nl = np.cumsum(nz)
        valid = np.zeros(256, bool)
        valid[:-1] = (nl[:-1] >= MINLEAF) & ((n - nl[:-1]) >= MINLEAF) & (nz[:-1] > 0)
        if not valid.any():
            continue
        gl = 1.0 - (cl ** 2).sum(axis=1) / np.maximum(nl, 1.0) ** 2
        tot = cls.sum(axis=0)
        gr = 1.0 - ((tot - cl) ** 2).sum(axis=1) / np.maximum(n - nl, 1.0) ** 2
        imp = (nl / n) * gl + ((n - nl) / n) * gr
        imp[~valid] = np.inf
        t = int(np.argmin(imp))
        if best is None or imp[t] < best[0]:
            best = (float(imp[t]), int(f), t)
    return None if best is None else (best[1], best[2])


def build_tree(Xb, y, rng, C):
    feat, thr, left, right, prob = [], [], [], [], []

    def rec(idx, depth):
        cnt = np.bincount(y[idx], minlength=C).astype(np.float64)
        if depth >= DEPTH or len(idx) < 2 * MINLEAF or cnt.max() == len(idx):
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            prob.append((cnt + 1e-3) / (len(idx) + 1e-3 * C))
            return
        best = choose_split(Xb, y, idx, rng.choice(Xb.shape[1], NFEAT, replace=False), C)
        if best is None:
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            prob.append((cnt + 1e-3) / (len(idx) + 1e-3 * C))
            return
        f, t = best
        nid = len(feat)
        feat.append(-2); thr.append(0); left.append(-2); right.append(-2); prob.append(None)
        mask = Xb[idx, f] <= t
        li = rec(idx[mask], depth + 1)
        ri = rec(idx[~mask], depth + 1)
        feat[nid], thr[nid], left[nid], right[nid] = f, t, li, ri

    rec(np.arange(len(y)), 0)
    return (np.array(feat, np.int32), np.array(left, np.int32), np.array(right, np.int32),
            np.array(thr, np.uint8), np.stack(prob).astype(np.float32))


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NTREES):
        boot = rng.integers(0, n, n)
        trees.append(build_tree(X, y[boot], rng, C))
    out = struct.pack("<3i", MAGIC, NTREES, C)
    for feat, left, right, thr, prob in trees:
        nn = len(feat)
        out += struct.pack("<i", nn)
        out += feat.astype("<i4").tobytes() + left.astype("<i4").tobytes() + right.astype("<i4").tobytes()
        out += thr.astype(np.uint8).tobytes() + prob.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rf: bagged decision trees, ./infer weights.bin in.rec N
 * Input records: d bytes. Output record: one byte, the argmax class (averaged leaf probs, first max wins).
 * Format: int32 magic 0x31534652, int32 ntrees, int32 C; per tree: int32 nnodes, int32 feat[nn] (-1 leaf),
 * int32 left[nn], int32 right[nn], uint8 thr[nn], float32 prob[nn*C]. Split: bin <= thr goes left. */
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

static int32_t rd_i32(const unsigned char *p) { int32_t v; memcpy(&v, p, 4); return v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 12 || rd_i32(w) != 0x31534652) { fprintf(stderr, "bad weights\n"); return 3; }
    int nt = rd_i32(w + 4), C = rd_i32(w + 8);
    if (nt < 1 || nt > 65536 || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    /* validate full layout; record per-tree node bases */
    long *base = malloc(sizeof(long) * (size_t)nt);
    long *nnode = malloc(sizeof(long) * (size_t)nt);
    long off = 12;
    for (int t = 0; t < nt; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        long nn = rd_i32(w + off); off += 4;
        long need = 12L * nn + nn + 4L * nn * C; /* feat+left+right, thr, prob */
        if (nn < 1 || off + need > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        base[t] = off; nnode[t] = nn; off += need;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int t = 0; t < nt; t++) {
            const unsigned char *fp = w + base[t];
            const unsigned char *lp = fp + 4L * nnode[t];
            const unsigned char *rp = lp + 4L * nnode[t];
            const unsigned char *tp = rp + 4L * nnode[t];
            const float *pp = (const float *)(tp + nnode[t]);
            long node = 0;
            while (1) {
                int32_t f;
                memcpy(&f, fp + 4L * node, 4);
                if (f < 0) break;
                if (f >= (int32_t)k) { fprintf(stderr, "item %ld too short for feature %d\n", i, f); return 3; }
                int32_t nxt;
                memcpy(&nxt, (xi[f] <= tp[node]) ? lp + 4L * node : rp + 4L * node, 4);
                node = nxt;
                if (node < 0 || node >= nnode[t]) { fprintf(stderr, "bad tree\n"); return 3; }
            }
            const float *pr = pp + (long)node * C;
            for (int c = 0; c < C; c++) acc[c] += pr[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```