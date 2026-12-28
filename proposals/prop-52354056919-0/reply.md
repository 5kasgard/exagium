```hypothesis
Family: label-featstat — hand-crafted anomaly statistics (max z-score, best split-point mean shift, per-half DFT amplitude change, half-variance ratio, skew, kurtosis, autocorrelation change) fed to a deterministic logistic layer.
Why: the anomalies are defined generatively — a spike is a huge max|z|, a level shift is a large split mean difference, a frequency change shows as a large amplitude difference between the two halves' spectra. A linear model on these ~9 monotone detectors should separate classes far better than 64 per-byte linear table weights, at ~100x lower inference cost than any learned table.
Failure mode: if the injected anomalies are subtler than the card states (e.g. scale small relative to noise), features saturate and dev accuracy falls to the majority floor (~89.5%) — that would show the family does not work.
```
```python
"""label-featstat: hand-crafted anomaly statistics + logistic layer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (computed on raw byte values, doubles): f1 max|z|, f2 2nd max|z|, f3 max split mean-diff/sd,
f4 split argmax/64, f5 max per-half DFT amplitude diff/sd, f6 log(var2/var1), f7 skew, f8 kurtosis,
f9 lag-1 autocorr(first half) - (second half). Weighted logistic regression, full-batch GD.
Weights: int32 magic 0x31465332, int32 nf; float64 fmu[nf], fsd[nf], W[nf], b."""
import json, struct, sys

import numpy as np

NF = 9
STEPS, LR = 4000, 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    sd[sd == 0] = 1.0
    z = (x - mu) / sd
    az = np.abs(z)
    f1 = az.max(1)
    f2 = np.sort(az, axis=1)[:, -2]
    csum = np.cumsum(x, axis=1)
    tot = csum[:, -1]
    best = np.zeros(n)
    bi = np.zeros(n)
    for i in range(4, 61):
        m1 = csum[:, i - 1] / i
        m2 = (tot - csum[:, i - 1]) / (d - i)
        dv = np.abs(m1 - m2) / sd[:, 0]
        upd = dv > best
        best[upd] = dv[upd]
        bi[upd] = i
    f3, f4 = best, bi / d
    t = np.arange(32)
    amp = np.zeros((n, 2, 10))
    for h in range(2):
        seg = x[:, h * 32:(h + 1) * 32]
        for k in range(1, 11):
            a = (seg * np.cos(2 * np.pi * k * t / 32)).sum(1) * (2.0 / 32)
            b = (seg * np.sin(2 * np.pi * k * t / 32)).sum(1) * (2.0 / 32)
            amp[:, h, k - 1] = np.hypot(a, b)
    f5 = np.abs(amp[:, 0, :] - amp[:, 1, :]).max(1) / sd[:, 0]
    v0 = x[:, :32].var(1)
    v1 = x[:, 32:].var(1)
    f6 = np.log((v1 + 1.0) / (v0 + 1.0))
    f7 = (z ** 3).mean(1)
    f8 = (z ** 4).mean(1)

    def ac(seg):
        m = seg.mean(1, keepdims=True)
        c = ((seg[:, :-1] - m) * (seg[:, 1:] - m)).sum(1)
        v = ((seg - m) ** 2).sum(1)
        v[v == 0] = 1.0
        return c / v

    f9 = ac(x[:, :32]) - ac(x[:, 32:])
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = F.shape[0]
    fmu = F.mean(0)
    fsd = F.std(0)
    fsd[fsd == 0] = 1.0
    Z = (F - fmu) / fsd
    n1 = y.sum()
    w1 = n / (2.0 * max(n1, 1.0))
    w0 = n / (2.0 * max(n - n1, 1.0))
    sw = np.where(y > 0.5, w1, w0)
    W = np.zeros(NF)
    b = 0.0
    for _ in range(STEPS):
        s = Z @ W + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (sw * (p - y))
        gw = (Z.T @ g) / n
        gb = g.sum() / n
        W -= LR * gw
        b -= LR * gb
    fmu = np.ascontiguousarray(fmu)
    fsd = np.ascontiguousarray(fsd)
    out = struct.pack("<ii", 0x31465332, NF)
    out += fmu.astype("<f8").tobytes() + fsd.astype("<f8").tobytes()
    out += np.ascontiguousarray(W).astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featstat: ./infer weights.bin in.rec N — computes the same 9 anomaly statistics per 64-byte
 * record and applies a stored standardized logistic layer. Output: one byte, the class. */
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

static double f[9];

static void compute(const unsigned char *xi, int d) {
    double mu = 0, m2 = 0;
    for (int i = 0; i < d; i++) { double v = xi[i]; mu += v; }
    mu /= d;
    for (int i = 0; i < d; i++) { double v = xi[i] - mu; m2 += v * v; }
    double sd = sqrt(m2 / d); if (sd == 0) sd = 1.0;
    double zmax1 = 0, zmax2 = 0;
    double sk = 0, ku = 0;
    for (int i = 0; i < d; i++) {
        double z = (xi[i] - mu) / sd, az = fabs(z);
        if (az > zmax1) { zmax2 = zmax1; zmax1 = az; } else if (az > zmax2) zmax2 = az;
        sk += z * z * z; ku += z * z * z * z;
    }
    f[0] = zmax1; f[1] = zmax2;
    double tot = 0;
    for (int i = 0; i < d; i++) tot += xi[i];
    double best = 0, bsplit = 0;
    double csum = 0;
    for (int i = 4; i <= 60; i++) {
        csum = 0;
        for (int t = 0; t < i; t++) csum += xi[t];
        double m1 = csum / i, m2b = (tot - csum) / (d - i);
        double dv = fabs(m1 - m2b) / sd;
        if (dv > best) { best = dv; bsplit = i; }
    }
    f[2] = best; f[3] = bsplit / d;
    double amax = 0;
    for (int h = 0; h < 2; h++) {
        for (int k = 1; k <= 10; k++) {
            double a = 0, b = 0;
            for (int t = 0; t < 32; t++) {
                double v = xi[h * 32 + t];
                double ang = 2.0 * M_PI * k * t / 32.0;
                a += v * cos(ang); b += v * sin(ang);
            }
            a *= 2.0 / 32; b *= 2.0 / 32;
            double amp = sqrt(a * a + b * b);
            if (h == 0) amax = 0; /* handled below via storage */
            /* store per (h,k) temporarily: use static table */
            static double amp_h[2][10];
            amp_h[h][k - 1] = amp;
            if (h == 1) {
                double dd = fabs(amp_h[0][k - 1] - amp_h[1][k - 1]) / sd;
                if (dd > amax) amax = dd;
            }
        }
    }
    f[4] = amax;
    double v0 = 0, v1 = 0;
    for (int t = 0; t < 32; t++) { double v = xi[t] - 0; v0 += v * v; }
    for (int t = 32; t < 64; t++) { double v = xi[t] - 0; v1 += v * v; }
    (void)v0; (void)v1;
    double s0 = 0, s1 = 0;
    for (int t = 0; t < 32; t++) s0 += xi[t];
    for (int t = 32; t < 64; t++) s1 += xi[t];
    double m0 = s0 / 32, m1b = s1 / 32;
    double q0 = 0, q1 = 0, c0 = 0, c1 = 0;
    for (int t = 0; t < 31; t++) {
        double a = xi[t] - m0, b = xi[t + 1] - m0;
        c0 += a * b; q0 += a * a; q1 += (t == 0 ? 0 : 0);
    }
    q0 += (xi[31] - m0) * (xi[31] - m0);
    double q0b = 0;
    for (int t = 0; t < 32; t++) { double a = xi[t] - m0; q0b += a * a; }
    double r0 = (q0b == 0) ? 0 : c0 / q0b;
    double cc1 = 0, qq1 = 0;
    for (int t = 32; t < 63; t++) {
        double a = xi[t] - m1b, b = xi[t + 1] - m1b;
        cc1 += a * b;
    }
    for (int t = 32; t < 64; t++) { double a = xi[t] - m1b; qq1 += a * a; }
    double r1 = (qq1 == 0) ? 0 : cc1 / qq1;
    f[8] = r0 - r1;
    double var0 = 0, var1 = 0;
    for (int t = 0; t < 32; t++) { double a = xi[t] - m0; var0 += a * a; }
    for (int t = 32; t < 64; t++) { double a = xi[t] - m1b; var1 += a * a; }
    var0 /= 32; var1 /= 32;
    f[5] = log((var1 + 1.0) / (var0 + 1.0));
    f[6] = sk / d;
    f[7] = ku / d;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31465332 || nf != 9 ||
        nw != 8 + (size_t)(8 * (3 * nf + 1))) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *fmu = (const double *)(wb + 8);
    const double *fsd = fmu + nf;
    const double *W = fsd + nf;
    double b;
    memcpy(&b, W + nf, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute(xi, 64);
        double s = b;
        for (int j = 0; j < nf; j++) {
            double sd = fsd[j]; if (sd == 0) sd = 1.0;
            s += W[j] * ((f[j] - fmu[j]) / sd);
        }
        unsigned char cls = s > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```