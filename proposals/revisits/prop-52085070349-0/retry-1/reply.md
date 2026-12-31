```hypothesis
Family: label-krr — kernel ridge regression with an RBF kernel evaluated on a small set of k-means landmark centers (Nyström-style). Optdigits is near-linearly separable in RBF space; kernel methods on 8x8 digits typically reach SVM-level accuracy (~0.97-0.98), above label-linear and near/above label-gbdt. Training is an exact ridge solve (deterministic, no SGD), so byte-identical reproducibility is trivial. M (landmarks), gamma, and lambda are tuned only on the card's last-20% tuning split, then refit on all of train. Inference costs M*64 multiply-adds + M exps per item, so with M≈384-768 it should land near label-gbdt's 41.7k Ir/item while matching or beating 0.9791. Failure mode: if tuned dev accuracy < ~0.975 (RBF landmarks underfit the stroke variability) or Ir/item exceeds ~2x gbdt without an accuracy gain, the family does not earn its place.
```

```python
"""label-krr: kernel ridge regression (RBF) on k-means landmarks for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are bytes scaled to [0,1]. Landmark centers are k-means centroids (seed 1). We solve exact ridge
(K^T K + lam*n I) A = K^T Y with a bias column. M, gamma, lambda are chosen on the tuning split (last 20% of
train.in in file order), then refit on all of train. Weights: int32 magic 0x3152524B ('KRR1'), M, C, float32
gamma, then M*64 uint8 centers (original 0..16 scale), then (M+1)*C float32 A (last row is the bias)."""
import json, struct, sys

import numpy as np

SEED = 1
KMEANS_ITERS = 12
M_GRID = (384, 768)
GAMMA_GRID = (0.25, 0.5, 1.0)
LAM_GRID = (0.1, 1.0, 10.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sqdist(A, B):
    a2 = (A * A).sum(1)[:, None]
    c2 = (B * B).sum(1)[None, :]
    d = a2 + c2 - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def kmeans(Xf, M, seed):
    rng = np.random.default_rng(seed)
    n = len(Xf)
    Cc = Xf[rng.choice(n, M, replace=False)].copy()
    a2 = (Xf * Xf).sum(1)
    for _ in range(KMEANS_ITERS):
        d = a2[:, None] + (Cc * Cc).sum(1)[None, :] - 2.0 * (Xf @ Cc.T)
        lab = d.argmin(1)
        new = Cc.copy()
        for m in range(M):
            mask = lab == m
            if mask.any():
                new[m] = Xf[mask].mean(0)
            else:
                new[m] = Xf[rng.integers(n)]
        Cc = new
    return Cc


def fit_eval(Xf, y, Cc, gamma, lam_rel, C):
    K = np.exp(-gamma * sqdist(Xf, Cc))
    K1 = np.concatenate([K, np.ones((len(K), 1))], axis=1)
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    lam = lam_rel * len(Xf)
    A = np.linalg.solve(K1.T @ K1 + lam * np.eye(K1.shape[1]), K1.T @ Y)
    pred = (K1 @ A).argmax(1)
    return A, float((pred == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = X.astype(np.float64) / 16.0
    n = len(X)

    # tuning split: last 20% in file order
    ntr = int(n * 0.8)
    Xt, yt = Xf[:ntr], y[:ntr]
    Xv, yv = Xf[ntr:], y[ntr:]

    best = None  # (acc, M, gamma, lam)
    for M in M_GRID:
        Cc = kmeans(Xt, M, SEED)
        for gamma in GAMMA_GRID:
            for lam in LAM_GRID:
                _, acc = fit_eval(Xt, yt, Cc, gamma, lam, C)
                cand = (acc, M, gamma, lam)
                if best is None or cand > best:
                    best = cand
    _, M, gamma, lam = best
    sys.stderr.write("tuned: acc=%.4f M=%d gamma=%g lam=%g\n" % (best[0], M, gamma, lam))

    # refit on all of train
    Cc = kmeans(Xf, M, SEED)
    A, _ = fit_eval(Xf, y, Cc, gamma, lam, C)

    centers = np.clip(np.rint(Cc * 16.0), 0, 16).astype(np.uint8)
    out = (struct.pack("<4sIIf", b"KRR1", M, C, np.float32(gamma))
           + centers.tobytes()
           + A.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-krr inference: ./infer weights.bin in.rec N
 * RBF kernel ridge on k-means landmarks. Weights: int32 magic 0x3152524B, int32 M, int32 C, float32 gamma,
 * M*64 uint8 centers (0..16), (M+1)*C float32 A (last row = bias). Output: one byte per record, the argmax
 * class (first max wins). Validates the weights file size; never reads past buffers. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(w, "KRR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t M, C; float gamma;
    memcpy(&M, w + 4, 4); memcpy(&C, w + 8, 4); memcpy(&gamma, w + 12, 4);
    if (M < 1 || M > 100000 || C < 1 || C > 256 || nw != 16L + (long)M * 64 + 4L * (M + 1) * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *ctr = w + 16;
    const float *A = (const float *)(w + 16 + (long)M * 64);
    const float *bias = A + (long)M * C;
    float *c2 = malloc(sizeof(float) * M);
    if (!c2) { fprintf(stderr, "oom\n"); return 3; }
    for (long m = 0; m < M; m++) {
        double s = 0.0;
        for (int j = 0; j < 64; j++) { double v = ctr[m * 64 + j] / 16.0; s += v * v; }
        c2[m] = (float)s;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *k = malloc(sizeof(float) * M), *s = malloc(sizeof(float) * C);
    if (!k || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        double a2 = 0.0;
        for (int j = 0; j < 64; j++) { double v = xi[j] / 16.0; a2 += v * v; }
        for (int m = 0; m < M; m++) {
            const unsigned char *c = ctr + (long)m * 64;
            double dot = 0.0;
            for (int j = 0; j < 64; j++) dot += xi[j] * c[j];
            dot /= 256.0;
            double d2 = a2 + c2[m] - 2.0 * dot;
            if (d2 < 0.0) d2 = 0.0;
            k[m] = (float)exp(-gamma * d2);
        }
        for (int c = 0; c < C; c++) {
            double v = bias[c];
            for (int m = 0; m < M; m++) v += (double)k[m] * A[(long)m * C + c];
            s[c] = (float)v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```