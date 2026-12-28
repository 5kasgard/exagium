```hypothesis
Family: label-quad2 — multinomial logistic regression on pixel values plus data-selected
second-order interactions (pixel-pair products), exported as pure lookup tables.
Why here: optdigits is 64 ordinal pixels where digit identity depends strongly on joint
pixel evidence (stroke crossings), which plain label-linear (0.9613) cannot express; a
quadratic softmax typically lands near boosted trees on this dataset while inference is
only ~64 + K table lookups/adds (no trees, no distances).
Pair selection (between-class variance of the product) and the number of pairs K are
chosen on the card's tuning split (last 20% of train.in, file order), then pairs are
reselected and the model retrained on all of train. Training is full-batch Adam with a
zero init: no RNG at all, so byte-identical weights across runs are trivial.
Success: dev accuracy > 0.9791 (label-gbdt) or >= ~0.977 (label-mlp16) at fewer than
~8700 instructions/item. Failure signal: tuned-K quad softmax stays below 0.977 dev
accuracy, showing pair interactions add nothing over the linear table baseline here.
```

```python
"""label-quad2: multinomial logistic regression on pixels + selected pixel-pair products,
exported as lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: no RNG)
Pixels are 0..16. Features: z-scored pixels (linear tables T[d][256][C]) plus the top-K
pixel-pair products by between-class variance (tables P[K][17][17][C], indices are raw
pixel values 0..16). K and pair selection are chosen on the tuning split (last 20% of
train.in in file order), then pairs are reselected and the model retrained on all data.
Full-batch Adam from a zero init => fully deterministic bytes.
Format: int32 magic 0x514F4C32, d, C, K; float32 T[d][256][C], b[C]; int32 pairs[2K];
float32 P[K][17][17][C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x514F4C32
KS = (64, 256, 512)
EPOCHS, LR, L2 = 1000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def select_pairs(X, y, K):
    n, d = X.shape
    C = int(y.max()) + 1
    F = X.astype(np.float32) / 16.0
    us, vs = np.triu_indices(d, 1)
    prod = F[:, us] * F[:, vs]
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    M = np.zeros((n, C), np.float64)
    M[np.arange(n), y] = 1.0
    means = (prod.T.astype(np.float64) @ M) / cnt
    gm = prod.mean(axis=0, dtype=np.float64)
    var = prod.astype(np.float64).multiply if False else (prod.astype(np.float64) ** 2).mean(axis=0) - gm ** 2
    score = ((cnt * (means - gm) ** 2).sum(axis=1)) / (var + 1e-9)
    order = np.lexsort((vs, us, -score))[:K]
    return [(int(us[i]), int(vs[i])) for i in order]


def build(X, pairs, mus, sds):
    n, d = X.shape
    Z = [(X[:, j].astype(np.float32) / 16.0 - mus[j]) / sds[j] for j in range(d)]
    cols = [np.stack(Z, axis=1)]
    pmus, psds = [], []
    for (u, v) in pairs:
        p = (X[:, u].astype(np.float32) / 16.0) * (X[:, v].astype(np.float32) / 16.0)
        mu, sd = float(p.mean()), float(p.std()) or 1.0
        pmus.append(mu); psds.append(sd)
        cols.append(((p - mu) / sd)[:, None])
    return np.concatenate(cols, axis=1), np.array(pmus, np.float64), np.array(psds, np.float64)


def fit(F, y, C, epochs, lr, l2):
    n, k = F.shape
    W = np.zeros((k, C), np.float32); b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C), np.float32); Y[np.arange(n), y] = 1.0
    for t in range(1, epochs + 1):
        S = F @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = ((P - Y) / n).astype(np.float32)
        gW = F.T @ G + np.float32(l2) * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def stats(X):
    v = X.astype(np.float64) / 16.0
    return v.mean(axis=0), np.where(v.std(axis=0) == 0, 1.0, v.std(axis=0))


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 10
    n = len(X)
    ntr = n - n // 5  # tuning split = last 20% in file order
    Xa, ya, Xt, yt = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    best_K, best_acc = KS[0], -1.0
    for K in KS:
        pairs = select_pairs(Xa, ya, min(K, 64 * 63 // 2))
        mus, sds = stats(Xa)
        Ftr, _, _ = build(Xa, pairs, mus, sds)
        Fte, _, _ = build(Xt, pairs, mus, sds)
        W, b = fit(Ftr, ya, C, EPOCHS, LR, L2)
        acc = float((((Fte @ W + b).argmax(axis=1)) == yt).mean())
        if acc > best_acc:
            best_K, best_acc = K, acc
    pairs = select_pairs(X, y, min(best_K, 64 * 63 // 2))
    K = len(pairs)
    mus, sds = stats(X)
    F, pmus, psds = build(X, pairs, mus, sds)
    W, b = fit(F, y, C, EPOCHS, LR, L2)
    T = np.zeros((64, 256, C), np.float32)
    vv = np.arange(256, dtype=np.float64) / 16.0
    for j in range(64):
        T[j, :, :] = (W[j] * ((vv - mus[j]) / sds[j])[:, None]).astype(np.float32)
    P = np.zeros((K, 17, 17, C), np.float32)
    a = np.arange(17, dtype=np.float64) / 16.0
    grid = a[:, None] * a[None, :]
    for k in range(K):
        P[k, :, :, :] = (W[64 + k] * ((grid - pmus[k]) / psds[k])[:, :, None]).astype(np.float32)
    out = struct.pack("<5i", MAGIC, 64, C, K, 17)
    out += T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    out += np.array(pairs, dtype="<i4").tobytes() + P.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-quad2 inference: ./infer weights.bin in.rec N
 * Score = b[c] + sum_j T[j][x_j][c] + sum_k P[k][x_u][x_v][c]; argmax, first max wins.
 * Format (see train.py): 5x int32 header, float32 T[d][256][C], b[C], int32 pairs[2K],
 * float32 P[K][17][17][C]. Pair indices are raw pixel values 0..16. */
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
    if (nw < 20 || hd[0] != 0x514F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], pix = hd[4];
    if (d != 64 || pix != 17 || C < 1 || C > 256 || K < 0 || K > 64 * 63 / 2 ||
        nw != 20 + 4L * ((long)d * 256 * C + C + 2L * K + 17L * 17 * K * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 5), *b1 = T + (long)d * 256 * C;
    const int32_t *pr = (const int32_t *)(b1 + C);
    const float *P = (const float *)(pr + 2L * K);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) if (xi[j] >= 256) { fprintf(stderr, "bad pixel\n"); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        for (int q = 0; q < K; q++) {
            int u = xi[pr[2 * q]], v = xi[pr[2 * q + 1]];
            if (u >= pix || v >= pix) { fprintf(stderr, "bad pixel\n"); return 3; }
            const float *t = P + (((long)q * pix + u) * pix + v) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```