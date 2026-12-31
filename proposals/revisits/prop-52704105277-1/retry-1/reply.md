```hypothesis
Local pairwise pixel interactions (right/down neighbors) capture stroke topology in 8x8 digits better than global linear models. A ridge-regressed linear model on 176 features (64 linear + 112 quadratic) should reach >0.979 accuracy at ~3k Ir/item. Failure to beat label-gbdt would indicate longer-range or higher-order interactions are necessary.
```
```python
"""label-poly2-local: ridge regression on linear + local quadratic pixel features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single-threaded, stdlib+numpy only."""
import json, struct, sys
import numpy as np

SEED = 0
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# 8x8 grid, row-major. Pairs: right (c<7) and down (r<7). 56+56=112 pairs.
PAIRS = []
for r in range(8):
    for c in range(8):
        idx = r * 8 + c
        if c < 7:
            PAIRS.append((idx, idx + 1))      # right
        if r < 7:
            PAIRS.append((idx, idx + 8))      # down
NPAIRS = len(PAIRS)          # 112
NFEAT = 64 + NPAIRS          # 176
MAGIC = 0x504F4C59           # 'POLY'

def featurize(X):            # X: (n, 64) float64
    n = X.shape[0]
    F = np.empty((n, NFEAT), dtype=np.float64)
    F[:, :64] = X
    for k, (i, j) in enumerate(PAIRS):
        F[:, 64 + k] = X[:, i] * X[:, j]
    return F

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    F = featurize(X)
    # split: last 20% for tuning
    split = int(n * 0.8)
    F_tr, F_tune = F[:split], F[split:]
    y_tr, y_tune = y[:split], y[split:]

    # standardize on training portion
    mean = F_tr.mean(axis=0)
    std = F_tr.std(axis=0) + 1e-8
    F_tr = (F_tr - mean) / std
    F_tune = (F_tune - mean) / std

    # one-hot
    Y_tr = np.zeros((split, C), np.float64)
    Y_tr[np.arange(split), y_tr] = 1.0
    Y_tune = np.zeros((n - split, C), np.float64)
    Y_tune[np.arange(n - split), y_tune] = 1.0

    best_lam, best_acc = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        # solve (F^T F + lam I) W = F^T Y
        A = F_tr.T @ F_tr
        np.fill_diagonal(A, A.diagonal() + lam)
        B = F_tr.T @ Y_tr
        W = np.linalg.solve(A, B)                     # (NFEAT, C)
        pred = (F_tune @ W).argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    # retrain on all data with best_lam
    F_all = (F - mean) / std
    Y_all = np.zeros((n, C), np.float64)
    Y_all[np.arange(n), y] = 1.0
    A = F_all.T @ F_all
    np.fill_diagonal(A, A.diagonal() + best_lam)
    B = F_all.T @ Y_all
    W = np.linalg.solve(A, B).astype(np.float32)      # (NFEAT, C)
    bias = np.zeros(C, np.float32)                    # no separate bias; included in features? We'll add explicit bias for safety.
    # Actually ridge regression above has no bias term. Add bias by augmenting feature with 1.0? Simpler: keep as is, bias=0.
    # But we can add a bias feature. Let's do it properly: augment F with column of 1s.
    # Re-do with bias feature for cleaner inference.
    # We'll re-train with an extra constant feature.
    F_all_b = np.hstack([F_all, np.ones((n, 1), np.float64)])   # (n, NFEAT+1)
    Y_all = np.zeros((n, C), np.float64)
    Y_all[np.arange(n), y] = 1.0
    A = F_all_b.T @ F_all_b
    np.fill_diagonal(A, A.diagonal() + best_lam)
    B = F_all_b.T @ Y_all
    Wb = np.linalg.solve(A, B).astype(np.float32)       # (NFEAT+1, C)
    W = Wb[:-1]                                         # (NFEAT, C)
    bias = Wb[-1]                                       # (C,)

    # save: magic, d, nfeat, C, mean[nfeat], std[nfeat], weights[nfeat*C], bias[C]
    out = struct.pack("<4i", MAGIC, 64, NFEAT, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()        # row-major: feat major, class minor
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-poly2-local inference: ./infer weights.bin in.rec N
 * Input: 64 bytes (pixels 0..16). Features: 64 linear + 112 quadratic (right/down).
 * Output: one byte class 0..9 per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

/* 112 pairs: right (c<7) and down (r<7) on 8x8 grid, row-major. */
static const int PAIRS[112][2] = {
    {0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},
    {8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},
    {16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},
    {24,25},{25,26},{26,27},{27,28},{28,29},{29,30},{30,31},
    {32,33},{33,34},{34,35},{35,36},{36,37},{37,38},{38,39},
    {40,41},{41,42},{42,43},{43,44},{44,45},{45,46},{46,47},
    {48,49},{49,50},{50,51},{51,52},{52,53},{53,54},{54,55},
    {56,57},{57,58},{58,59},{59,60},{60,61},{61,62},{62,63},
    {0,8},{1,9},{2,10},{3,11},{4,12},{5,13},{6,14},{7,15},
    {8,16},{9,17},{10,18},{11,19},{12,20},{13,21},{14,22},{15,23},
    {16,24},{17,25},{18,26},{19,27},{20,28},{21,29},{22,30},{23,31},
    {24,32},{25,33},{26,34},{27,35},{28,36},{29,37},{30,38},{31,39},
    {32,40},{33,41},{34,42},{35,43},{36,44},{37,45},{38,46},{39,47},
    {40,48},{41,49},{42,50},{43,51},{44,52},{45,53},{46,54},{47,55},
    {48,56},{49,57},{50,58},{51,59},{52,60},{53,61},{54,62},{55,63}
};

#define NFEAT 176
#define NPAIRS 112
#define D 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != D || nfeat != NFEAT || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * nfeat + (long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + nfeat;
    const float *W    = std + nfeat;      // [nfeat][C] row-major
    const float *bias = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[NFEAT];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* linear features */
        for (int j = 0; j < D; j++) feat[j] = (float)xi[j];
        /* quadratic features */
        for (int p = 0; p < NPAIRS; p++) {
            int a = PAIRS[p][0], b = PAIRS[p][1];
            feat[D + p] = feat[a] * feat[b];
        }
        /* standardize */
        for (int f = 0; f < NFEAT; f++) feat[f] = (feat[f] - mean[f]) / std[f];

        /* scores = bias + feat^T W */
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < NFEAT; f++) {
            float fv = feat[f];
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```