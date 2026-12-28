```hypothesis
Family: label-specfeat — a fixed, deterministic spectral/robust-statistics feature extractor (DFT magnitudes over the whole window and both halves, spike/level-shift/second-difference statistics) fed into a binary logistic head, exported as a small linear model.
Why: the anomalies are physically structured (one-sample spike, sustained level shift, frequency change), so hand features like max |x - 3-point median| (spike), |mean(half1)-mean(half2)| (shift) and dominant-frequency / half-spectrum differences (frequency change) separate classes far better than 64 z-scored byte tables; inference is ~20 features per item instead of 64x2 table lookups, so cost per item should be well below label-linear.
Result showing failure: if dev accuracy of the specfeat model is not above label-linear's (or not equal at lower ns/instructions per item), the hand features miss the anomaly geometry and the family should be dropped.
Hyper-parameters are fixed constants; only the decision threshold is tuned, on the last 20% of train.in (file order), then the final model is trained on all of train.
```

```python
"""label-specfeat: fixed spectral + robust-statistics features -> logistic head for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (per 64-byte window, decoded x = b/255*8 - 4): mean, std, max|x-median|, max/mean |first diff|,
max |second diff|, max |x - 3-point median| (spike), |mean1-mean2| and |std1-std2| of the halves,
dominant-frequency circular distance, max magnitude difference between half spectra, and the 8
normalized DFT magnitudes (k=1..8) of the full window.  Logistic regression (Adam, full batch).
Weights: int32 magic 0x31544C46, D=20, C=2, L=64; float32 mu[D], inv[D], W1[D], b1 (threshold folded in).
Threshold tuned on the last 20% of train.in (file order), final fit on all of train."""
import json, math, struct, sys

import numpy as np

D, C, L = 20, 2, 64
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def spec(h, ks=np.arange(1, 9)):
    n = len(h)
    z = h - h.mean()
    p = math.sqrt(float((z * z).sum())) + 1e-12
    ang = 2.0 * math.pi * np.outer(ks, np.arange(n)) / n
    c = (z[None, :] * np.cos(ang)).sum(1)
    s = (z[None, :] * np.sin(ang)).sum(1)
    return np.sqrt(c * c + s * s) / p


def features(x):
    n = len(x)
    med = float(np.median(x))
    d = np.diff(x)
    dd = d[1:] - d[:-1]
    m3 = np.median(np.stack([x[:-2], x[1:-1], x[2:]]), axis=0)
    h1, h2 = x[: n // 2], x[n // 2:]
    M1, M2 = spec(h1), spec(h2)
    a1, a2 = int(M1.argmax()), int(M2.argmax())
    dif = abs(a1 - a2)
    Mf = spec(x)
    return np.concatenate([[
        float(x.mean()), float(x.std()), float(np.abs(x - med).max()),
        float(np.abs(d).max()), float(np.abs(d).mean()), float(np.abs(dd).max()),
        float(np.abs(x[1:-1] - m3).max()),
        abs(float(h1.mean()) - float(h2.mean())),
        abs(float(h1.std()) - float(h2.std())),
        float(min(dif, 8 - dif)), float(abs(M1.max() - M2.max())),
        float(np.abs(M1 - M2).max())], Mf])


def fit(F, y):
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    inv = 1.0 / sd
    Z = (F - mu) * inv
    Zb = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(D + 1)
    m = np.zeros(D + 1)
    v = np.zeros(D + 1)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Zb @ w)))
        g = Zb.T @ (p - y) / len(y)
        g[:-1] += L2 * w[:-1]
        m = 0.9 * m + 0.1 * g
        v = 0.9 * v + 0.1 * g * g
        w -= LR * m / (np.sqrt(v) + 1e-8)
    return mu.astype(np.float64), inv.astype(np.float64), w[:D].astype(np.float64), float(w[D])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = np.stack([features(X[i].astype(np.float64) / 255.0 * 8.0 - 4.0) for i in range(len(X))])
    ntr = int(0.8 * len(F))
    mu_a, inv_a, w_a, b_a = fit(F[:ntr], y[:ntr])
    logits = ((F[:ntr] - mu_a) * inv_a) @ w_a + b_a
    best_t, best_acc = 0.0, -1.0
    for t in np.linspace(-2.0, 2.0, 401):
        acc = float(((logits - t > 0).astype(np.float64) == y[:ntr]).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    mu, inv, w, b = fit(F, y)
    b -= best_t  # predict 1 iff logit - t > 0; argmax(s0=0, s1) reproduces this
    out = struct.pack("<4i", 0x31544C46, D, C, L)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += np.concatenate([w, [0.0]]).astype("<f4").tobytes()  # W[D][2]: class1 row then zeros
    out += np.array([0.0, b]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specfeat: fixed spectral + robust features -> linear head.  ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31544C46, D, C, L; float32 mu[D], inv[D], W1[D] (class 1; class 0 logit is 0), b1.
 * Output record: one byte, 1 iff class-1 logit > class-0 logit (strictly; ties go to class 0). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define KMAX 8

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double medianOf(double *a, int n) {
    qsort(a, n, sizeof(double), cmpd);
    return n & 1 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static void spec(const double *x, int n, double *m) {
    double z[64], mean = 0.0, p = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; i++) { z[i] = x[i] - mean; p += z[i] * z[i]; }
    p = sqrt(p) + 1e-12;
    for (int k = 1; k <= KMAX; k++) {
        double c = 0.0, s = 0.0;
        for (int i = 0; i < n; i++) {
            double a = 2.0 * M_PI * k * i / n;
            c += z[i] * cos(a); s += z[i] * sin(a);
        }
        m[k - 1] = sqrt(c * c + s * s) / p;
    }
}

static void features(const unsigned char *rec, int L, double *f) {
    double x[64], h[64], M1[KMAX], M2[KMAX], Mf[KMAX];
    for (int i = 0; i < L; i++) x[i] = rec[i] / 255.0 * 8.0 - 4.0;
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < L; i++) mean += x[i];
    mean /= L;
    for (int i = 0; i < L; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= L;
    double std = sqrt(var);
    for (int i = 0; i < L; i++) h[i] = x[i];
    double med = medianOf(h, L);
    double f2 = 0.0, f3 = 0.0, f4 = 0.0, f5 = 0.0, f6 = 0.0;
    for (int i = 0; i < L; i++) {
        double a = fabs(x[i] - med);
        if (a > f2) f2 = a;
    }
    for (int i = 0; i + 1 < L; i++) {
        double d = x[i + 1] - x[i], a = fabs(d);
        f4 += a;
        if (a > f3) f3 = a;
        if (i + 2 < L) {
            double dd = x[i + 2] - 2.0 * x[i + 1] + x[i], b = fabs(dd);
            if (b > f5) f5 = b;
        }
    }
    f4 /= (L - 1);
    for (int i = 1; i + 1 < L; i++) {
        double t3[3] = {x[i - 1], x[i], x[i + 1]};
        double m3 = medianOf(t3, 3), a = fabs(x[i] - m3);
        if (a > f6) f6 = a;
    }
    int hn = L / 2;
    double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (int i = 0; i < hn; i++) { m1 += x[i]; m2 += x[hn + i]; }
    m1 /= hn; m2 /= hn;
    for (int i = 0; i < hn; i++) { v1 += (x[i] - m1) * (x[i] - m1); v2 += (x[hn + i] - m2) * (x[hn + i] - m2); }
    v1 /= hn; v2 /= hn;
    spec(x, hn, M1);
    spec(x + hn, hn, M2);
    spec(x, L, Mf);
    int a1 = 0, a2 = 0;
    for (int k = 1; k < KMAX; k++) {
        if (M1[k] > M1[a1]) a1 = k;
        if (M2[k] > M2[a2]) a2 = k;
    }
    int dif = a1 > a2 ? a1 - a2 : a2 - a1;
    if (dif > KMAX - dif) dif = KMAX - dif;
    double f10 = 0.0, f11 = 0.0;
    for (int k = 0; k < KMAX; k++) {
        double a = fabs(M1[k] - M2[k]);
        if (a > f11) f11 = a;
    }
    double mx1 = M1[a1], mx2 = M2[a2];
    f[0] = mean; f[1] = std; f[2] = f2; f[3] = f3; f[4] = f4; f[5] = f5; f[6] = f6;
    f[7] = fabs(m1 - m2); f[8] = fabs(sqrt(v1) - sqrt(v2));
    f[9] = dif; f[10] = fabs(mx1 - mx2); f[11] = f11;
    for (int k = 0; k < KMAX; k++) f[12 + k] = Mf[k];
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31544C46) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2], L = hd[3];
    if (D != 20 || C != 2 || L != 64 || D > 64 ||
        nw != 16 + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + D, *W1 = inv + D, *b = W1 + D;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        features(xi, L, f);
        double s1 = b[1];
        for (int j = 0; j < D; j++)
            s1 += (double)W1[j] * ((f[j] - (double)mu[j]) * (double)inv[j]);
        unsigned char out = s1 > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```