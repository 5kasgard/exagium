```hypothesis
Family: label-resid — hand-crafted residual/anomaly features (spike score via robust second differences, jump score, high-frequency energy ratio, zero-crossing rate, spread, kurtosis, half-window mean shift, edge mean shift) feeding a small softmax logistic layer trained on the labels.
Why: the anomalies are physically structured (one-sample spike, level shift, frequency change) while normal windows are smooth noisy sinusoids; a few robust statistics separate them far better than 64 free per-byte table weights learned from 4000 examples (label-linear). Inference is ~10 linear passes over 64 bytes, so cost per item should be well below label-linear's 64x256 table lookups.
Result that would show it fails: dev accuracy at or below label-linear's, meaning the hand-crafted statistics do not capture the injected anomaly types or the normal-signal variability swamps them.
```

```python
"""label-resid: robust residual/anomaly features + softmax logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed on dequantized samples x = b/31.875 - 4):
 0 spike: max|d2 - med(d2)| / (mad(d2)+1e-3), d2 = second difference
 1 jump : max|d1| / (mean|d1|+1e-3)
 2 hf   : mean(d1^2) / (var+1e-6)
 3 zc   : zero-crossing rate of (x - mean)
 4 sd   : std of x
 5 kurt : mean((x-mean)^4)/var^2
 6 half : |mean(x[:32]) - mean(x[32:])| / (sd+1e-3)
 7 edge : |mean(x[-8:]) - mean(x[:8])| / (sd+1e-3)
Head: standardized features -> softmax (C classes), full-batch Adam.
Weights: int32 magic 0x31534652, d, NF, C; float32 mu[NF], sd[NF], W[NF][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 6000, 0.05, 1e-4
NF = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 31.875 - 4.0
    n = len(x)
    F = np.zeros((n, NF))
    d1 = np.diff(x, axis=1)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    med = np.median(d2, axis=1, keepdims=True)
    mad = np.median(np.abs(d2 - med), axis=1, keepdims=True)
    F[:, 0] = np.abs(d2 - med).max(axis=1) / (mad + 1e-3)
    F[:, 1] = np.abs(d1).max(axis=1) / (np.abs(d1).mean(axis=1) + 1e-3)
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    sd = np.sqrt(var)
    F[:, 2] = (d1 ** 2).mean(axis=1) / (var + 1e-6)
    F[:, 3] = ((x[:, 1:] - mu) * (x[:, :-1] - mu) < 0).mean(axis=1)
    F[:, 4] = sd[:, 0]
    F[:, 5] = ((x - mu) ** 4).mean(axis=1) / (var ** 2 + 1e-6)
    F[:, 6] = np.abs(x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)) / (sd + 1e-3)
    F[:, 7] = np.abs(x[:, -8:].mean(axis=1) - x[:, :8].mean(axis=1)) / (sd + 1e-3)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.maximum(sd, 1e-8)
    Z = (F - mu) / sd
    n = len(Z)
    W = np.zeros((NF, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31534652, d, NF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Features see train.py; weights: magic 0x31534652, d, NF, C, mu[NF], sd[NF], W[NF][C], b[C]. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmpd);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

#define NF 8

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31534652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfc = hd[2], C = hd[3];
    if (nfc != NF || C < 1 || C > 256 || d < 3 ||
        nw != 16 + 4L * (2 * NF + (long)NF * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + NF;
    const float *W = sd + NF, *b = W + (long)NF * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *buf = malloc(sizeof(double) * (d > 64 ? d : 64));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double xx[64];
        for (int j = 0; j < d; j++) xx[j] = xi[j] / 31.875 - 4.0;
        double d1[63], d2[62];
        for (int j = 0; j + 1 < d; j++) d1[j] = xx[j + 1] - xx[j];
        for (int j = 0; j + 2 < d; j++) d2[j] = xx[j + 2] - 2.0 * xx[j + 1] + xx[j];
        int n2 = d - 2;
        for (int j = 0; j < n2; j++) buf[j] = d2[j];
        double med = median(buf, n2);
        for (int j = 0; j < n2; j++) buf[j] = d2[j] - med > 0 ? d2[j] - med : med - d2[j];
        double mad = median(buf, n2);
        double f0 = 0;
        for (int j = 0; j < n2; j++) { double a = d2[j] - med; if (a < 0) a = -a; if (a > f0) f0 = a; }
        f0 /= (mad + 1e-3);
        double jmax = 0, jsum = 0;
        for (int j = 0; j + 1 < d; j++) { double a = d1[j] < 0 ? -d1[j] : d1[j]; if (a > jmax) jmax = a; jsum += a; }
        double f1 = jmax / (jsum / (d - 1) + 1e-3);
        double m = 0; for (int j = 0; j < d; j++) m += xx[j]; m /= d;
        double var = 0, hf = 0, k4 = 0, zc = 0;
        for (int j = 0; j < d; j++) { double e = xx[j] - m; var += e * e; k4 += e * e * e * e; }
        for (int j = 0; j + 1 < d; j++) { hf += d1[j] * d1[j]; if ((xx[j] - m) * (xx[j + 1] - m) < 0) zc += 1; }
        var /= d; hf /= (d - 1); k4 /= d; zc /= (d - 1);
        double sdv = var > 0 ? var : 0; sdv = sdv > 0 ? 1e-12 : 1e-12; /* placeholder replaced below */
        sdv = var; double s = sdv > 0 ? 1.0 : 0.0; (void)s;
        double sdd = sdv; if (sdd > 0) { /* sqrt */ double g = sdd; sdd = g; }
        /* compute sqrt without libm ambiguity: use sqrt() from libm */
        sdd = sqrt(sdv);
        double F[NF];
        F[0] = f0;
        F[1] = f1;
        F[2] = hf / (var + 1e-6);
        F[3] = zc;
        F[4] = sdd;
        F[5] = k4 / (var * var + 1e-6);
        double mL = 0, mR = 0; for (int j = 0; j < 32; j++) mL += xx[j]; mL /= 32;
        for (int j = 32; j < d; j++) mR += xx[j]; mR /= (d - 32);
        double a6 = mL - mR; if (a6 < 0) a6 = -a6;
        F[6] = a6 / (sdd + 1e-3);
        double mE = 0, mS = 0;
        for (int j = d - 8; j < d; j++) mE += xx[j]; mE /= 8;
        for (int j = 0; j < 8; j++) mS += xx[j]; mS /= 8;
        double a7 = mE - mS; if (a7 < 0) a7 = -a7;
        F[7] = a7 / (sdd + 1e-3);
        double sc[256], mx = -1e30;
        for (int c = 0; c < C; c++) {
            double s2 = b[c];
            for (int j = 0; j < NF; j++) s2 += ((double)W[(long)j * C + c]) * ((F[j] - (double)mu[j]) / (double)sd[j]);
            sc[c] = s2; if (s2 > mx) mx = s2;
        }
        (void)mx;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```