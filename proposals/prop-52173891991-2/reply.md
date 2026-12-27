```hypothesis
Family: label-rf — a bagged random forest for fixed-size byte label tasks (different from label-gbdt:
variance-reduction bagging + random per-tree feature subsets instead of boosting, and integer vote
aggregation instead of additive float scores). Pixel thresholds are raw byte values (0..16), so trees
capture axis-aligned nonlinear pixel interactions like gbdt but the ensemble averages away noise; on
optdigits, forests historically land near 0.97–0.98, comparable to gbdt, while inference is pure
integer tree walks with no float math. Export: int32 magic 0x52464331, ntree, C; per tree nnodes,
nleaves, feat/thr/left/right arrays, and per-leaf int32 class counts. Deterministic: seed 1, numpy
RNG only. Result that would show it fails: dev accuracy below ~0.975 (does not match gbdt's 0.9791)
or inference cost above 41743 Ir/item (does not match at lower cost).
```

```python
"""Random-forest family for label tasks with fixed-size byte items (label-rf).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Bagged axis-aligned trees over raw byte values (thresholds are byte values, no feature encoding), with a
random subset of features per tree (sqrt(d)) and bootstrap resampling; leaves store class vote counts.
Weights: int32 magic 0x52464331, ntree, C; then per tree: nnodes, nleaves, feat[nnodes], thr[nnodes],
left[nnodes], right[nnodes], leafcnt[nleaves*C]. feat == -1 marks a leaf and left is the leaf index;
otherwise left/right are child node indices and the test is byte[feat] <= thr."""
import json, struct, sys

import numpy as np

NTREES, MAXDEPTH, MINLEAF, NFEAT, SEED = 200, 16, 2, 8, 1
MAGIC = 0x52464331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build(X, y, idx, feat, C):
    feats, thrs, lefts, rights, leafcnt = [], [], [], [], []

    def new_leaf(cnt):
        feats.append(-1); thrs.append(0); lefts.append(len(leafcnt)); rights.append(0)
        leafcnt.append(cnt.astype(np.int64).copy())
        return len(feats) - 1

    def grow(idx, depth):
        cnt = np.bincount(y[idx], minlength=C)
        m = len(idx)
        if depth >= MAXDEPTH or m < 2 * MINLEAF or cnt.max() == m:
            return new_leaf(cnt)
        Xn = X[idx][:, feat]
        best_score, best_f, best_thr = -1.0, -1, -1
        for f in range(len(feat)):
            order = np.argsort(Xn[:, f], kind="stable")
            vs = Xn[order, f]
            cc = np.zeros((m, C), np.int64)
            cc[np.arange(m), y[idx][order]] = 1
            cc = cc.cumsum(0)
            p = np.arange(MINLEAF, m - MINLEAF + 1)
            if len(p) == 0:
                continue
            ok = vs[p - 1] != vs[p]
            pp = p[ok]
            if len(pp) == 0:
                continue
            L, R = cc[pp - 1], cc[-1] - cc[pp - 1]
            sc = (L * L).sum(1) / pp + (R * R).sum(1) / (m - pp)
            i = int(np.argmax(sc))
            if sc[i] > best_score:
                best_score, best_f, best_thr = float(sc[i]), f, int(vs[pp[i] - 1])
        if best_f < 0:
            return new_leaf(cnt)
        fg = int(feat[best_f])
        mask = X[idx, fg] <= best_thr
        if mask.all() or (~mask).all():
            return new_leaf(cnt)
        node = len(feats)
        feats.append(fg); thrs.append(best_thr); lefts.append(0); rights.append(0)
        lefts[node] = grow(idx[mask], depth + 1)
        rights[node] = grow(idx[~mask], depth + 1)
        return node

    grow(idx, 0)
    return feats, thrs, lefts, rights, leafcnt


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NTREES):
        feat = np.sort(rng.choice(d, min(NFEAT, d), replace=False))
        boot = rng.integers(0, n, n)
        trees.append(build(X, y, boot, feat, C))
    out = struct.pack("<3i", MAGIC, NTREES, C)
    for feats, thrs, lefts, rights, leafcnt in trees:
        nn, nl = len(feats), len(leafcnt)
        lc = np.zeros((nl, C), np.int64)
        for i, c in enumerate(leafcnt):
            lc[i] = c
        out += struct.pack("<2i", nn, nl)
        for arr in (feats, thrs, lefts, rights):
            out += np.array(arr, np.int32).astype("<i4").tobytes()
        out += lc.astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random-forest family for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class with the most votes (first max wins).
 * Format (int32 units): magic 0x52464331, ntree, C; per tree: nnodes, nleaves, feat[nn], thr[nn],
 * left[nn], right[nn], leafcnt[nl*C]. feat == -1 => leaf (left = leaf index); else child indices,
 * test byte[feat] <= thr. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw % 4 || nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *w = (int32_t *)wb;
    long ni = nw / 4;
    if (w[0] != 0x52464331) { fprintf(stderr, "bad weights\n"); return 3; }
    long ntree = w[1], C = w[2];
    if (ntree < 1 || ntree > 100000 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long *nodeoff = malloc(sizeof(long) * ntree), *nnodes = malloc(sizeof(long) * ntree);
    long *leafoff = malloc(sizeof(long) * ntree), *nleaves = malloc(sizeof(long) * ntree);
    long p = 3;
    for (long t = 0; t < ntree; t++) {
        if (p + 2 > ni) { fprintf(stderr, "bad weights size\n"); return 3; }
        long nn = w[p], nl = w[p + 1];
        if (nn < 1 || nn > 10000000 || nl < 1 || nl > 10000000) { fprintf(stderr, "bad weights\n"); return 3; }
        if (p + 2 + 4 * nn + (long)nl * C > ni) { fprintf(stderr, "bad weights size\n"); return 3; }
        const int32_t *F = w + p + 2, *L = F + nn, *R = L + nn;
        for (long i = 0; i < nn; i++) {
            if (F[i] < -1) { fprintf(stderr, "bad weights\n"); return 3; }
            if (F[i] == -1) { if (L[i] < 0 || L[i] >= nl || R[i] != 0) { fprintf(stderr, "bad weights\n"); return 3; } }
            else if (L[i] < 0 || L[i] >= nn || R[i] < 0 || R[i] >= nn) { fprintf(stderr, "bad weights\n"); return 3; }
        }
        nodeoff[t] = p + 2; nnodes[t] = nn;
        leafoff[t] = p + 2 + 4 * nn; nleaves[t] = nl;
        p += 2 + 4 * nn + nl * C;
    }
    if (p != ni) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long long acc[256];
    unsigned char best_buf[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k == 0 || k > 0x100000u) { fprintf(stderr, "item %ld bad length\n", i); return 3; }
        memset(acc, 0, sizeof(long long) * C);
        for (long t = 0; t < ntree; t++) {
            const int32_t *F = w + nodeoff[t], *T = F + nnodes[t], *L = T + nnodes[t], *R = L + nnodes[t];
            long node = 0;
            while (F[node] != -1) {
                int32_t f = F[node];
                if (f >= (int32_t)k) { fprintf(stderr, "item %ld is %u bytes, tree wants %d\n", i, k, f); return 3; }
                node = xi[f] <= T[node] ? L[node] : R[node];
                if (node < 0 || node >= nnodes[t]) { fprintf(stderr, "bad tree walk\n"); return 3; }
            }
            const int32_t *lc = w + leafoff[t] + (long)L[node] * C;
            for (long c = 0; c < C; c++) acc[c] += lc[c];
        }
        unsigned char best = 0;
        for (long c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        best_buf[0] = best;
        put_rec(stdout, best_buf, 1);
    }
    return 0;
}
```