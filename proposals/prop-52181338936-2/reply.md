```hypothesis
Family: label-rbf-nystrom — kernel ridge regression with an RBF kernel evaluated by Nyström centers, exported so inference is a per-byte lookup-table product.
Key trick: exp(-gamma*||x-c||^2) factorizes over bytes, so infer.c multiplies 64 table entries per center: cost ~64*K + K*C float ops, no transcendentals at run time.
Why good here: RBF-kernel ridge was the top-accuracy family ever tried on this task (krr 0.9916) but at 1.6M Ir/item because it used all training points; Nyström with K=96 deterministic farthest-point centers keeps most of the accuracy while dropping cost to ~7k Ir/item, near the mlp cost point but with a different (kernel) bias, so it should beat label-gbdt (0.9791) or match the mlp front (~0.985 at ~6-9k Ir).
Gamma is tuned only on the last 20% of train.in (file order), then retrained on all of train. Training is closed-form ridge: deterministic, fast, byte-identical across runs.
Failure mode: if kernel-ridge accuracy collapses below label-gbdt (say < 0.979) at this K, the Nyström approximation is too coarse and the family is not worth pursuing at this cost.
```
```python
"""label-rbf-nystrom: RBF-kernel ridge classifier, Nyström centers, product-of-tables inference.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-free closed form)
Centers: deterministic farthest-point sampling over training pixels (scaled to [0,1]). Gamma tuned on the
last 20% of train.in (file order), trained on the first 80% for tuning, then retrained on all of train.
Weights: int32 magic 0x52424631, d, K, C; float32 P[d][256][K] with P[j][v][k]=exp(-g*(v/16-c[j,k])^2);
float32 W2[C][K] ridge readout. infer.c multiplies 64 table rows per center, then takes argmax of h@W2."""
import json, struct, sys

import numpy as np

K, LAM = 96, 1e-2
GAMMAS = (0.05, 0.15, 0.45, 1.35)
MAGIC = 0x52424631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def farthest_points(F, K):
    n = len(F)
    d2 = ((F - F.mean(axis=0)) ** 2).sum(axis=1)
    idx = [int(np.argmax(d2))]
    mind = ((F - F[idx[0]]) ** 2).sum(axis=1)
    for _ in range(K - 1):
        i = int(np.argmax(mind))
        idx.append(i)
        mind = np.minimum(mind, ((F - F[i]) ** 2).sum(axis=1))
    return F[np.array(idx)]


def phi(F, Cen, gamma):
    d2 = (F * F).sum(axis=1)[:, None] - 2.0 * (F @ Cen.T) + (Cen * Cen).sum(axis=1)[None, :]
    return np.exp(-gamma * np.maximum(d2, 0.0))


def ridge(Ph, Y):
    A = Ph.T @ Ph + LAM * np.eye(Ph.shape[1])
    return np.linalg.solve(A, Ph.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = X.astype(np.float64) / 16.0
    n = len(F)
    nt = n - n // 5  # tuning split = last 20% in file order
    Cen = farthest_points(F, K)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    best_g, best_acc = GAMMAS[0], -1.0
    for g in GAMMAS:
        W = ridge(phi(F[:nt], Cen, g), Y[:nt])
        pred = np.argmax(phi(F[nt:], Cen, g) @ W, axis=1)
        acc = float((pred == y[nt:]).mean())
        if acc > best_acc:
            best_g, best_acc = g, acc
    W = ridge(phi(F, Cen, best_g), Y)
    P = np.empty((d, 256, K), dtype=np.float32)
    v = np.arange(256, dtype=np.float64) / 16.0
    for j in range(d):
        diff = v[:, None] - Cen[None, :, j]
        P[j] = np.exp(-best_g * diff * diff).astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += P.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes()  # W2[C][K]
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf-nystrom: ./infer weights.bin in.rec N
 * weights: int32 magic 0x52424631, d, K, C; float32 P[d][256][K]; float32 W2[C][K].
 * Per item: h[k] = prod_j P[j][x_j][k] (exp factorizes over bytes), score[c] = sum_k h[k]*W2[c][k],
 * output argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || K < 1 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * K + (long)C * K)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *P = (const float *)(hd + 4), *W2 = P + (long)d * 256 * K;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * (size_t)K);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int a = 0; a < K; a++) h[a] = 1.0f;
        for (int j = 0; j < d; j++) {
            const float *t = P + ((long)j * 256 + xi[j]) * K;
            for (int a = 0; a < K; a++) h[a] *= t[a];
        }
        for (int c = 0; c < C; c++) {
            float v = 0.0f;
            const float *w = W2 + (long)c * K;
            for (int a = 0; a < K; a++) v += h[a] * w[a];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```