```hypothesis
Family: label-quadtable — multinomial logistic regression whose score is a per-byte table
(one learned univariate response per pixel value, so inference is 64 table lookups) plus a
sparse set of K selected pixel-pair product terms. Pair selection ranks all 2016 pairs by
|linear weights| of a first-stage fit; K is chosen on the card's tuning split (last 20% of
train.in) from {0, 64, 128, 256, 512}, then the model is retrained on all of train.
Why it should do well: digit classes are separable largely by pixel co-occurrence; quadratic
logistic features historically reach ~0.98+ on optdigits (poly tries: 0.9895), while inference
stays table-dominated and sparse products (p==0 skipped) keep Ir/item well under label-gbdt's
41743, hopefully beating 0.9791 outright or matching label-mlp16 at comparable/lower cost.
Falsified if tuning-split selection picks K=0 or dev accuracy stays at/below label-linear.
```
```python
"""label-quadtable: per-byte table logistic regression + sparse pixel-pair product terms.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Score model: s[c] = B[c] + sum_j T[j][x_j][c] + sum_k U[k][c] * x_jk * x_lk.
Pair set ranked by |first-stage linear weights| (M.T @ M); K chosen on the tuning split
(last 20% of train.in, file order) from GRID, then retrained on all of train.
Weights: int32 magic 0x54514C31, d, K, C; float32 T[d][256][C]; float32 B[C];
uint16 pairs[K][2]; float32 U[K][C]. Z-scored pair terms are folded into T and B exactly."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GRID = (0, 64, 128, 256, 512)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(Xf, y, C, rng, epochs):
    n, k = Xf.shape
    W = np.zeros((k, C), np.float32); b = np.zeros(C, np.float32)
    m, v = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros(C, np.float32), np.zeros(C, np.float32)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Xf[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            gW = (z.T @ P / len(yy) + L2 * W).astype(np.float32)
            gb = (P.sum(0) / len(yy)).astype(np.float32)
            t += 1
            m *= 0.9; m += 0.1 * gW; v *= 0.999; v += 0.001 * gW * gW
            W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def rank_pairs(Z, y, C, rng, epochs):
    W, _ = fit(Z, y, C, rng, epochs)
    M = np.abs(W.astype(np.float64))           # C x d
    S = M.T @ M                                # d x d
    iu = np.triu_indices(S.shape[0], 1)
    sc = S[iu]
    order = np.argsort(-sc, kind="stable")
    return [(int(iu[0][o]), int(iu[1][o])) for o in order]


def products(Z, pairs):
    if not pairs:
        return np.zeros((Z.shape[0], 0), np.float32)
    js = np.array([p[0] for p in pairs]); ls = np.array([p[1] for p in pairs])
    return (Z[:, js] * Z[:, ls]).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)

    ntr = n - n // 5                            # tuning split: last 20%, file order
    mu_t = X[:ntr].astype(np.float64).mean(0)
    sd_t = X[:ntr].astype(np.float64).std(0); sd_t[sd_t == 0] = 1.0
    Ztr = ((X[:ntr] - mu_t) / sd_t).astype(np.float32)
    Ztu = ((X[ntr:] - mu_t) / sd_t).astype(np.float32)
    ytr, ytu = y[:ntr], y[ntr:]

    pairs_all = rank_pairs(Ztr, ytr, C, np.random.default_rng(SEED), epochs)
    best_K, best_acc = 0, -1.0
    for K in GRID:
        if K > len(pairs_all):
            break
        rng_k = np.random.default_rng(SEED)
        P = products(Ztr, pairs_all[:K])
        W, b = fit(np.concatenate([Ztr, P], axis=1), ytr, C, rng_k, epochs)
        S = Ztu @ W[:d] + products(Ztu, pairs_all[:K]) @ W[d:] + b
        acc = float((S.argmax(1) == ytu).mean())
        if acc > best_acc:
            best_K, best_acc = K, acc

    # final: rank on all data, train on all data with the chosen K
    mu = X.astype(np.float64).mean(0)
    sd = X.astype(np.float64).std(0); sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    pairs = rank_pairs(Z, y, C, np.random.default_rng(SEED), epochs)[:best_K]
    rng_f = np.random.default_rng(SEED)
    W, b = fit(np.concatenate([Z, products(Z, pairs)], axis=1), y, C, rng_f, epochs)

    Wl = W[:d].astype(np.float64)              # d x C
    V = W[d:].astype(np.float64)               # K x C
    A = Wl.copy()                              # coefficient on raw x_j for class c
    K = len(pairs)
    for k, (j, l) in enumerate(pairs):
        A[j] -= V[k] * mu[l] / (sd[j] * sd[l])
        A[l] -= V[k] * mu[j] / (sd[j] * sd[l])
    B = b.astype(np.float64).copy()
    B -= (Wl * (mu / sd)[:, None]).sum(0)
    for k, (j, l) in enumerate(pairs):
        B += V[k] * mu[j] * mu[l] / (sd[j] * sd[l])
    T = np.zeros((d, 256, C), np.float64)
    xs = np.arange(256, dtype=np.float64)
    for j in range(d):
        T[j] = A[j][None, :] * xs[:, None]
    U = np.zeros((K, C), np.float64)
    for k, (j, l) in enumerate(pairs):
        U[k] = V[k] / (sd[j] * sd[l])

    out = struct.pack("<4i", 0x54514C31, d, K, C)
    out += T.astype("<f4").tobytes()
    out += B.astype("<f4").tobytes()
    pr = np.zeros((K, 2), dtype="<u2")
    for k, (j, l) in enumerate(pairs):
        pr[k, 0] = j; pr[k, 1] = l
    out += pr.tobytes()
    out += U.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-quadtable: per-byte table softmax + sparse pixel-pair product terms.
 * ./infer weights.bin in.rec N  -> N one-byte class records on stdout.
 * Weights (see train.py): int32 magic 0x54514C31, d, K, C; float32 T[d][256][C];
 * float32 B[C]; uint16 pairs[K][2]; float32 U[K][C]. Size is validated; ties: first max. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4]; memcpy(hd, wb, 16);
    if (hd[0] != 0x54514C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || K < 0 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expect = 16 + 4L * d * 256 * C + 4L * C + 4L * K + 4L * (long)C * K;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(wb + 16);
    const float *B = T + (long)d * 256 * C;
    const uint16_t *pr = (const uint16_t *)(B + C);
    const float *U = (const float *)(pr + 2L * K);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = B[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        for (int q = 0; q < K; q++) {
            int p = (int)xi[pr[2 * q]] * (int)xi[pr[2 * q + 1]];
            if (p) {
                const float *u = U + (long)q * C;
                for (int c = 0; c < C; c++) acc[c] += u[c] * (float)p;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```