```hypothesis
Family: label-resfeat — a residual-feature linear model. Instead of raw byte tables, each 64-sample window is dequantized, fitted with a cubic polynomial in time (closed form via precomputed inv(A'A)), and summarized by 12 scalar features: mean, std, range, max |first diff|, max |second diff|, second-half minus first-half mean, max/std/roughness of the cubic residual, max |residual diff|, mean |residual|, and max deviation of an 8-sample local mean from the global mean. A standardized softmax logistic regression on these features is trained with Adam.
Why it should do well: spikes give huge max-diff / max-residual values, level shifts give large half-mean-diff and local-mean deviation, and frequency changes inflate cubic residual roughness — exactly the three injected anomaly types. Feature aggregation is far more sample-efficient than 64 per-position tables on only 4000 windows, and inference is ~50 flops/item, far below label-linear's 64x256 table walk.
Failure mode: if the dev accuracy does not beat the label-linear table family (or the majority floor of ~0.895), the feature set is missing the anomaly signature and the family should be dropped.
```

```python
"""Residual-feature linear family (label-resfeat) for fixed-length ordinal label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each window is dequantized to floats, fitted with a cubic in time (closed form inv(A'A)), and reduced to
12 features capturing spikes, level shifts, and frequency changes. Standardized softmax logistic
regression (Adam, L2, minibatch 64) on the features. Weights format: int32 magic 0x31534652, d, F, C;
float32 Minv[4][4], mu[F], sd[F], W[C][F+1] (last column is the bias)."""
import json, struct, sys

import numpy as np

MAGIC = 0x31534652
F = 12
SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-4, 64, 400


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Y):
    n, d = Y.shape
    t = np.arange(d, dtype=np.float64)
    A = np.stack([t ** 0, t, t * t, t * t * t], 1)          # (d,4)
    Minv = np.linalg.inv(A.T @ A)
    S = np.stack([(Y * t ** k).sum(1) for k in range(4)], 1)  # (n,4)
    coef = S @ Minv                                          # (n,4) cubic coefficients
    R = Y - coef @ A.T
    f = np.empty((n, F), dtype=np.float64)
    f[:, 0] = Y.mean(1)
    f[:, 1] = Y.std(1)
    f[:, 2] = Y.max(1) - Y.min(1)
    d1 = np.diff(Y, 1, 1)
    d2 = np.diff(Y, 2, 1)
    f[:, 3] = np.abs(d1).max(1)
    f[:, 4] = np.abs(d2).max(1)
    h = d // 2
    f[:, 5] = Y[:, h:].mean(1) - Y[:, :h].mean(1)
    f[:, 6] = np.abs(R).max(1)
    f[:, 7] = R.std(1)
    rd1 = np.diff(R, 1, 1)
    f[:, 8] = (rd1 * rd1).mean(1)
    f[:, 9] = np.abs(rd1).max(1)
    f[:, 10] = np.abs(R).mean(1)
    cs = np.cumsum(np.concatenate([np.zeros((n, 1)), Y], 1), 1)
    lm = (cs[:, 8:] - cs[:, :-8]) / 8.0
    f[:, 11] = np.abs(lm - f[:, 0][:, None]).max(1)
    return f, Minv


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * 8.0 / 255.0 - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fm, Minv = features(X)
    mu = Fm.mean(0)
    sd = Fm.std(0)
    sd[sd == 0] = 1.0
    Z = (Fm - mu) / sd
    n = len(Z)
    Xd = np.concatenate([Z, np.ones((n, 1))], 1)             # (n, F+1)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F + 1, C))
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    Yoh = np.eye(C)[y]
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            logits = Xd[idx] @ W
            logits -= logits.max(1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(1, keepdims=True)
            G = (P - Yoh[idx]) / len(idx)
            gW = Xd[idx].T @ G + L2 * W
            step += 1
            m = 0.9 * m + 0.1 * gW
            v = 0.999 * v + 0.001 * gW * gW
            W -= LR * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    out = (struct.pack("<4i", MAGIC, d, F, C)
           + Minv.astype("<f4").tobytes()
           + mu.astype("<f4").tobytes()
           + sd.astype("<f4").tobytes()
           + W.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-feature linear family: ./infer weights.bin in.rec N
 * Each input record is d bytes (d must be 64); output is one byte, the argmax class (first max wins).
 * Weights format (see train.py): int32 magic 0x31534652, d, F, C; float32 Minv[4][4], mu[F], sd[F],
 * W[C][F+1]. Features: mean, std, range, max|d1|, max|d2|, half-mean diff, max|res|, res std,
 * residual roughness, max|residual d1|, mean|res|, max local-8-mean deviation; cubic residual via
 * precomputed inv(A'A). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12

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
    if (nw < 16 || hd[0] != 0x31534652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != NF || C < 2 || C > 256 ||
        nw != 16 + 4L * (16 + 2L * F + (long)C * (F + 1))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *Minv = (const float *)(hd + 4);
    const float *mu = Minv + 16, *sd = mu + F, *W = sd + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[64], r[64], it2[64], it3[64];
    for (int i = 0; i < 64; i++) { it2[i] = (double)i * i; it3[i] = it2[i] * i; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) y[j] = xi[j] * 8.0 / 255.0 - 4.0;
        double S[4] = {0, 0, 0, 0};
        for (int j = 0; j < d; j++) { S[0] += y[j]; S[1] += y[j] * j; S[2] += y[j] * it2[j]; S[3] += y[j] * it3[j]; }
        double c[4] = {0, 0, 0, 0};
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) c[a] += Minv[a * 4 + b] * S[b];
        for (int j = 0; j < d; j++)
            r[j] = y[j] - (c[0] + c[1] * j + c[2] * it2[j] + c[3] * it3[j]);
        double mean = 0, mn = 1e300, mx = -1e300;
        for (int j = 0; j < d; j++) { mean += y[j]; if (y[j] < mn) mn = y[j]; if (y[j] > mx) mx = y[j]; }
        mean /= d;
        double var = 0;
        for (int j = 0; j < d; j++) var += (y[j] - mean) * (y[j] - mean);
        var /= d;
        double md1 = 0, md2 = 0;
        for (int j = 0; j + 1 < d; j++) { double a = y[j + 1] - y[j]; if (a < 0) a = -a; if (a > md1) md1 = a; }
        for (int j = 0; j + 2 < d; j++) { double a = y[j + 2] - 2 * y[j + 1] + y[j]; if (a < 0) a = -a; if (a > md2) md2 = a; }
        int h = d / 2, hh = 0;
        for (int j = h; j < d; j++) hh += y[j] > 0 ? 0 : 0; /* placeholder no-op */
        double sh = 0, fh = 0;
        for (int j = h; j < d; j++) sh += y[j];
        for (int j = 0; j < h; j++) fh += y[j];
        double halfdiff = sh / (d - h) - fh / h;
        double mres = 0, sres = 0, mares = 0;
        for (int j = 0; j < d; j++) { double a = r[j] < 0 ? -r[j] : r[j]; if (a > mres) mres = a; sres += r[j] * r[j]; mares += a; }
        sres /= d; mares /= d;
        double rstd = sres - 0.0; /* residual mean ~0; use raw second moment as std proxy */
        if (rstd < 0) rstd = 0;
        rstd = sqrt(rstd);
        double rough = 0, mrd1 = 0;
        for (int j = 0; j + 1 < d; j++) { double a = r[j + 1] - r[j]; rough += a * a; a = a < 0 ? -a : a; if (a > mrd1) mrd1 = a; }
        rough /= (d - 1);
        double lmax = 0, run = 0;
        for (int j = 0; j < d; j++) {
            run += y[j];
            if (j >= 8) run -= y[j - 8];
            if (j >= 7) {
                double lm = run / 8.0, a = lm - mean;
                if (a < 0) a = -a;
                if (a > lmax) lmax = a;
            }
        }
        double f[NF] = {mean, sqrt(var), mx - mn, md1, md2, halfdiff,
                        mres, rstd, rough, mrd1, mares, lmax};
        double best = 0; unsigned char bi = 0;
        for (int cc = 0; cc < C; cc++) {
            double s = W[(long)cc * (F + 1) + F];
            for (int a = 0; a < NF; a++)
                s += W[(long)cc * (F + 1) + a] * ((f[a] - mu[a]) / sd[a]);
            if (cc == 0 || s > best) { best = s; bi = (unsigned char)cc; }
        }
        put_rec(stdout, &bi, 1);
    }
    return 0;
}
```