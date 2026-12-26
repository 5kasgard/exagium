```hypothesis
Family: label-krr — kernel ridge regression (RBF kernel on byte counts /16, all training points as landmarks), closed-form deterministic solve, no RNG, no epochs.
Why: optdigits is small (2867 items, 64 dims) and RBF-kernel ridge classifiers typically reach 98.5%+ on it, above label-gbdt's 0.9791; training is one linear solve (fully deterministic, trivially reproducible), and inference is n dot products + exps (~200k flops/item), far under label-gbdt's 41k instructions... actually comparable, and we can report accuracy first.
Hyperparameters (gamma, lambda) chosen on the card's tuning split (last 20% of train.in in file order), then refit on all of train.
Falsification: if tuning-split-selected RBF-KRR lands at or below 0.9791 on dev (within 1 SE), or the closed-form fit is unstable/non-reproducible, the family does not beat GBDT and should be dropped.
```
```python
"""label-krr: kernel ridge regression with an RBF kernel for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG at all)
Features: bytes /16. Kernel k(a,b)=exp(-gamma*||a-b||^2). Centered kernel ridge: (HKH + n*lam*I) alpha = H Y.
Hyperparameters (gamma, lam) chosen by accuracy on the card's tuning split (last 20% of train.in, file order),
then refit on all of train. Weights: int32 magic 0x534C524B, d, C, n; float32 gamma, tot; float32 colmean[n],
protos[n][d], alpha[n][C]."""
import json, struct, sys

import numpy as np

GAMMAS = [0.25, 0.5, 1.0, 2.0, 4.0]
LAMS = [1e-5, 1e-4, 1e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sqdists(A, B):
    na = (A * A).sum(1)[:, None]
    nb = (B * B).sum(1)[None, :]
    D = na + nb - 2.0 * (A @ B.T)
    return np.maximum(D, 0.0)


def fit(Dtr, Ytr, gamma, lam):
    n = Dtr.shape[0]
    K = np.exp(-gamma * Dtr)
    rm = K.mean(1); cm = K.mean(0); tot = K.mean()
    Kc = K - rm[:, None] - cm[None, :] + tot
    H = np.eye(n) - np.full((n, n), 1.0 / n)
    Yc = H @ Ytr
    alpha = np.linalg.solve(Kc + (n * lam) * np.eye(n), Yc)
    return alpha.astype(np.float64), cm, tot


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = (X.astype(np.float64) / 16.0)

    n = len(Xf)
    ntune = n // 5                      # tuning split: last 20%, file order
    ntr = n - ntune
    Dall = sqdists(Xf, Xf)
    Dtr_t, Dtu = Dall[:ntr, :ntr], Dall[ntr:, :ntr]
    ytr_t, ytu = y[:ntr], y[ntr:]

    def onehot(yy):
        Y = np.zeros((len(yy), C)); Y[np.arange(len(yy)), yy] = 1.0
        return Y

    best, bg, bl = -1.0, GAMMAS[0], LAMS[0]
    for g in GAMMAS:
        for lam in LAMS:
            alpha, cm, tot = fit(Dtr_t, onehot(ytr_t), g, lam)
            k = np.exp(-g * Dtu)
            Kt = k - cm[None, :] - k.mean(1)[:, None] + tot
            pred = np.argmax(Kt @ alpha, axis=1)
            acc = float((pred == ytu).mean())
            if acc > best + 1e-12:
                best, bg, bl = acc, g, lam

    # refit on all of train with chosen hyperparameters
    Dfull = sqdists(Xf, Xf)
    alpha, cm, tot = fit(Dfull, onehot(y), bg, bl)
    alpha = alpha.astype(np.float32)

    out = struct.pack("<4i", 0x534C524B, d, C, n)
    out += struct.pack("<2f", bg, tot)
    out += cm.astype("<f4").tobytes()
    out += Xf.astype("<f4").tobytes()
    out += alpha.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-krr inference: ./infer weights.bin in.rec N
 * RBF kernel ridge over n training landmarks. For each item: k_i = exp(-gamma*||x-p_i||^2),
 * centered with train column means; score_c = sum_i alpha[i][C+c]*kc_i; argmax, first max wins.
 * Weights: int32 magic 0x534C524B, d, C, n; float32 gamma, tot; float32 colmean[n], protos[n][d], alpha[n][C]. */
#include <math.h>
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
    if (nw < 24 || memcmp(wb, "KRLS", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, C, n;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&n, wb + 12, 4);
    float gamma, tot;
    memcpy(&gamma, wb + 16, 4); memcpy(&tot, wb + 20, 4);
    if (d < 1 || d > 65536 || C < 1 || C > 256 || n < 1 || gamma <= 0.0f || gamma != gamma || tot != tot) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw != 24 + 4L * ((long)n * (1 + d + C))) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *colmean = (const float *)(wb + 24);
    const float *protos = colmean + n;
    const float *alpha = protos + (long)n * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *k = malloc(sizeof(float) * (size_t)n);
    float *sc = malloc(sizeof(float) * (size_t)C);
    float *px = malloc(sizeof(float) * (size_t)d);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j = 0; j < d; j++) px[j] = (float)xi[j] / 16.0f;
        float rm = 0.0f;
        for (int a = 0; a < n; a++) {
            const float *p = protos + (long)a * d;
            float dd = 0.0f;
            for (int j = 0; j < d; j++) { float e = px[j] - p[j]; dd += e * e; }
            k[a] = expf(-gamma * dd);
            rm += k[a];
        }
        rm /= (float)n;
        for (int c = 0; c < C; c++) sc[c] = 0.0f;
        for (int a = 0; a < n; a++) {
            float kc = k[a] - colmean[a] - rm + tot;
            const float *al = alpha + (long)a * C;
            for (int c = 0; c < C; c++) sc[c] += al[c] * kc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```