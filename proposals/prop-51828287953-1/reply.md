```hypothesis
Family: label-rf — a bootstrap-aggregated random forest of CART trees on the raw bytes (the card already
discretizes ordinals into quantile bins, so byte thresholds are meaningful split points). Unlike the existing
gradient-boosted trees, it averages decorrelated deep trees via majority vote, which is robust on Adult's
noisy categorical features and should land in the same 0.86–0.87 band as label-gbdt. Inference is a single
root-to-leaf descent per tree (32 trees, depth 10), roughly one pointer-chase per tree, so ~300-400 node
visits per item vs GBDT's heavier per-item work — target ≈3500 Ir/item at ≈0.865 dev accuracy (match
label-gbdt's accuracy at under half its cost). Falsified if dev accuracy < 0.855 or Ir/item ≥ 7570.
```

```python
"""Random forest family for label tasks with fixed-size byte items (label-rf).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are used raw: the card already quantile-bins ordinals and indexes categories, so byte values are
meaningful split thresholds. NTREES CART trees, bootstrap resampling, random feature subset per node,
Gini impurity, majority-vote leaves, tree-level majority vote at inference.
Weights: int32 magic 0x52463131, d, ntrees; per tree: int32 nnodes, then nnodes rows of
int32 feat, thr, left, right (feat = -1 for leaf, left = class index, thr in 0..255)."""
import json, os, struct, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

NTREES, MAXDEPTH, MINLEAF, MTRY, SEED = 32, 10, 16, 4, 1
MAGIC = 0x52463131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def grow(X, y, ids, depth, rng, F, T, L, R):
    ys = y[ids]
    pos = int(ys.sum())
    n = len(ids)
    me = len(F)
    if depth >= MAXDEPTH or n < 2 * MINLEAF or pos == 0 or pos == n:
        F.append(-1); T.append(0); L.append(1 if 2 * pos > n else 0); R.append(0)
        return me
    best, best_gain = None, 1e-12
    for f in rng.choice(X.shape[1], size=MTRY, replace=False):
        o = np.argsort(X[ids, f], kind="stable")
        xs = X[ids[o], f]
        cut = np.nonzero(np.diff(xs))[0]
        if cut.size == 0:
            continue
        c = np.cumsum(ys[o])
        cl = c[cut].astype(np.float64)
        nl = (cut + 1).astype(np.float64)
        nr = n - nl
        cr = pos - cl
        parent = 2.0 * pos * (n - pos) / n
        # gini*n for a child: 2p - 2p^2/nchild
        gain = parent - (2 * cl - 2 * cl * cl / nl) - (2 * cr - 2 * cr * cr / nr)
        j = int(np.argmax(gain))
        if gain[j] > best_gain:
            best_gain = float(gain[j])
            best = (int(f), int(xs[cut[j]]), o[:cut[j] + 1])
    if best is None:
        F.append(-1); T.append(0); L.append(1 if 2 * pos > n else 0); R.append(0)
        return me
    f, thr, left_o = best
    mask = np.ones(n, bool)
    mask[left_o] = False
    F.append(f); T.append(thr); L.append(0); R.append(0)
    li = grow(X, y, ids[left_o], depth + 1, rng, F, T, L, R)
    ri = grow(X, y, ids[mask], depth + 1, rng, F, T, L, R)
    L[me] = li
    R[me] = ri
    return me


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NTREES):
        boot = rng.integers(0, len(y), size=len(y))
        F, T, L, R = [], [], [], []
        grow(X, y, boot, 0, rng, F, T, L, R)
        trees.append((F, T, L, R))
    out = struct.pack("<3i", MAGIC, X.shape[1], NTREES)
    for F, T, L, R in trees:
        out += struct.pack("<i", len(F))
        out += np.stack([np.array(F, np.int64), np.array(T, np.int64),
                         np.array(L, np.int64), np.array(R, np.int64)], axis=1).astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random forest for label tasks with fixed-size byte items: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority vote over trees (first max wins).
 * Weights format (see train.py): int32 magic 0x52463131, d, ntrees; per tree: int32 nnodes then
 * nnodes rows of int32 feat, thr, left, right (feat = -1 leaf, left = class). */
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
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x52463131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nt = hd[2];
    if (d < 1 || d > 65536 || nt < 1 || nt > 65536) { fprintf(stderr, "bad weights\n"); return 3; }
    long iw = nw / 4;
    if (nw % 4 != 0 || iw < 3) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t **bases = malloc(sizeof(int32_t *) * nt);
    int maxclass = 1;
    long idx = 3;
    for (int t = 0; t < nt; t++) {
        if (idx >= iw) { fprintf(stderr, "bad weights size\n"); return 3; }
        long nn = hd[idx++];
        if (nn < 1 || nn > (1L << 22) || idx + 4 * nn > iw) { fprintf(stderr, "bad weights size\n"); return 3; }
        const int32_t *b = hd + idx;
        for (long u = 0; u < nn; u++) {
            int32_t ft = b[4 * u];
            if (ft < -1 || ft >= d) { fprintf(stderr, "bad weights\n"); return 3; }
            if (ft == -1) {
                if (b[4 * u + 2] < 0 || b[4 * u + 2] > 255) { fprintf(stderr, "bad weights\n"); return 3; }
                if (b[4 * u + 2] > maxclass) maxclass = b[4 * u + 2];
            } else {
                if (b[4 * u + 1] < 0 || b[4 * u + 1] > 255 || b[4 * u + 2] < 0 ||
                    b[4 * u + 2] >= nn || b[4 * u + 3] < 0 || b[4 * u + 3] >= nn) {
                    fprintf(stderr, "bad weights\n"); return 3;
                }
            }
        }
        bases[t] = b;
        idx += 4 * nn;
    }
    if (idx != iw) { fprintf(stderr, "bad weights size\n"); return 3; }
    int nc = maxclass + 1;
    int *votes = malloc(sizeof(int) * nc);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int) * nc);
        for (int t = 0; t < nt; t++) {
            const int32_t *b = bases[t];
            long node = 0;
            while (b[4 * node] >= 0) {
                uint32_t thr = (uint32_t)b[4 * node + 1];
                node = xi[b[4 * node]] <= thr ? b[4 * node + 2] : b[4 * node + 3];
            }
            votes[b[4 * node + 2]]++;
        }
        unsigned char best = 0;
        for (int c = 1; c < nc; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```