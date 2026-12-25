```hypothesis
Family: label-feats — hand-crafted anomaly features + logistic regression (MAGIC_FEA1).
The three injected anomaly types have direct statistical signatures: spikes show up in
max |1st/2nd difference| and deviation from a 5-sample moving average; level shifts show
up in the max |mean(prefix) - mean(suffix)| over all split points; frequency changes show
up as a change of the dominant DFT bin between the two window halves. A linear model on
these ~13 informative, nearly noise-invariant features should separate the classes far
better than a per-byte linear table, which must learn such statistics implicitly from
quantized bytes. Training is deterministic full-batch gradient descent (no RNG), so
reproduce passes trivially. Failure mode: if the dev accuracy does not exceed the
label-linear baseline (or features like the spectral peak are too noisy at scale 2),
the family does not help and should be dropped.
```

```python
"""Feature-engineered logistic regression for byte-window anomaly label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free)
Features (on x = (b-127.5)*8/255): mean, std, mean|diff|, max|diff|, max|2nd diff|,
max prefix/suffix mean gap (level shift), max |x - movavg5| (spike), dominant DFT bin
and magnitude per half, their difference (frequency change), |a1-a2|.
Weights file: int32 magic 0x46454131, F, C, d; float64 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x46454131
EPOCHS, LR, L2, WPOS = 4000, 0.5, 1e-4, 2.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = (Xb.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = X.shape
    dif = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    c = np.cumsum(X, axis=1)
    tot = c[:, -1:]
    ks = np.arange(1, d, dtype=np.float64)
    shift = np.abs(c[:, :-1] / ks - (tot - c[:, :-1]) / (d - ks)).max(1)
    pad = np.concatenate([np.repeat(X[:, :1], 2, 1), X, np.repeat(X[:, -1:], 2, 1)], axis=1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(pad, axis=1)], axis=1)
    mov = (cs[:, 5:] - cs[:, :-5]) / 5.0
    mres = np.abs(X - mov).max(1)
    h = d // 2
    t = np.arange(h, dtype=np.float64)
    pk = [None, None]; am = [None, None]
    for i, sl in ((0, slice(0, h)), (1, slice(h, 2 * h))):
        Y = X[:, sl]
        A = np.stack([np.hypot((Y * np.cos(2 * np.pi * k * t / h)).sum(1),
                               (Y * np.sin(2 * np.pi * k * t / h)).sum(1))
                      for k in range(1, 8)], axis=1)
        pk[i] = A.argmax(1) + 1.0
        am[i] = A.max(1)
    return np.stack([X.mean(1), X.std(1), np.abs(dif).mean(1), np.abs(dif).max(1),
                     np.abs(d2).max(1), shift, mres, pk[0], pk[1], np.abs(pk[0] - pk[1]),
                     am[0], am[1], np.abs(am[0] - am[1])], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], Xb.shape[1]
    F = features(Xb)
    n, nf = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w = np.where(y == 1, WPOS, 1.0)
    Y = np.eye(C)[y]
    W = np.zeros((nf, C))
    b = np.zeros(C)
    for _ in range(EPOCHS):
        z = np.clip(Z @ W + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - Y) * w[:, None]
        W -= LR * (Z.T @ g / n + L2 * W)
        b -= LR * g.sum(0) / n
    out = struct.pack("<4i", MAGIC, nf, C, d)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feats: ./infer weights.bin in.rec N
 * Header: int32 magic 0x46454131, F, C, d; then float64 mu[F], sd[F], W[F*C], b[C].
 * One output byte per record: argmax class (first max wins). Requires record length == d. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 13
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static void features(const unsigned char *bb, int d, double *f) {
    double *X = malloc(sizeof(double) * d);
    double mean = 0, var = 0, smad = 0, mx1 = 0, mx2 = 0, mshift = 0, mres = 0, tot = 0, run = 0;
    int i, k, t, half;
    for (i = 0; i < d; i++) { X[i] = ((double)bb[i] - 127.5) * (8.0 / 255.0); mean += X[i]; tot += X[i]; }
    mean /= d;
    for (i = 0; i < d; i++) { double v = X[i] - mean; var += v * v; }
    for (i = 0; i + 1 < d; i++) {
        double a = fabs(X[i + 1] - X[i]);
        smad += a; if (a > mx1) mx1 = a;
    }
    smad /= d > 1 ? d - 1 : 1;
    for (i = 0; i + 2 < d; i++) {
        double a = fabs(X[i + 2] - 2.0 * X[i + 1] + X[i]);
        if (a > mx2) mx2 = a;
    }
    for (k = 1; k < d; k++) {
        double left, right, gap;
        run += X[k - 1];
        left = run / k; right = (tot - run) / (d - k);
        gap = fabs(left - right); if (gap > mshift) mshift = gap;
    }
    for (t = 0; t < d; t++) {
        double s = 0; int cnt = 0, s0 = t - 2 > 0 ? t - 2 : 0, s1 = t + 2 < d - 1 ? t + 2 : d - 1, j;
        for (j = s0; j <= s1; j++) { s += X[j]; cnt++; }
        double r = fabs(X[t] - s / cnt); if (r > mres) mres = r;
    }
    int h = d / 2;
    double pk[2] = {0, 0}, am[2] = {0, 0};
    for (half = 0; half < 2; half++) {
        double bestk = 1, besta = -1;
        for (k = 1; k <= 7 && k < h; k++) {
            double re = 0, im = 0;
            for (t = 0; t < h; t++) {
                double ang = 2.0 * M_PI * k * t / h, Y = X[half * h + t];
                re += Y * cos(ang); im -= Y * sin(ang);
            }
            double A = hypot(re, im);
            if (A > besta) { besta = A; bestk = k; }
        }
        pk[half] = bestk; am[half] = besta > 0 ? besta : 0;
    }
    f[0] = mean; f[1] = sqrt(var / d); f[2] = smad; f[3] = mx1; f[4] = mx2;
    f[5] = mshift; f[6] = mres; f[7] = pk[0]; f[8] = pk[1]; f[9] = fabs(pk[0] - pk[1]);
    f[10] = am[0]; f[11] = am[1]; f[12] = fabs(am[0] - am[1]);
    free(X);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, d;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&d, wb + 12, 4);
    if (magic != 0x46454131 || F != NF || C < 2 || C > 256 || d < 4 ||
        nw != 16L + 8L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sd = mu + F;
    const double *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * NF), *sc = malloc(sizeof(double) * C);
    unsigned char best1 = 1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(r, d, fv);
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int j = 0; j < NF; j++) z += W[(long)j * C + c] * ((fv[j] - mu[j]) / sd[j]);
            sc[c] = z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        (void)best1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```