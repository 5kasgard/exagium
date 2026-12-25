```hypothesis
Family: label-anomalyfeat — hand-crafted signal features + logistic regression.
The anomalies are defined by the generator: injected spikes, level shifts, and frequency changes on noisy sinusoids. Raw-byte linear models must discover these shapes; instead I compute, per window: peak of the residual after a 7-sample moving-average smooth (scaled by residual sd), count of >2.5sd residuals, mean|residual|, first-half vs second-half mean gap (level shift), sd of second differences (freq energy), max |first difference|, log ratio of first-difference sd between the two halves (frequency change), and max |v|. All are monotone in anomaly strength, so a linear model on them should nearly separate the classes, beating label-linear which must learn detectors from 64 raw byte tables. Failure mode: if dev accuracy of this family is not above label-linear (or cost per item not lower at parity), the features are missing the injected shapes and the family is dead.
Weights file: int32 magic 0x414E4631 ('ANF1'), int32 nf=8, then float32 wn[8] and float32 bias (standardization folded in at export). Train is full-batch GD: deterministic, seconds fast.
```
```python
"""label-anomalyfeat: hand-crafted anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no rng needed)
Weights: int32 magic 0x414E4631, int32 nf, float32 wn[nf], float32 bias (features standardized,
standardization folded into wn/bias at export)."""
import json, struct, sys

import numpy as np

NF, EPOCHS, LR, L2 = 8, 5000, 0.3, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    pad = np.pad(v, ((0, 0), (3, 3)), mode="edge")
    cs = np.zeros((n, pad.shape[1] + 1))
    cs[:, 1:] = np.cumsum(pad, axis=1)
    s = (cs[:, 7:] - cs[:, :-7]) / 7.0
    r = v - s
    rsd = r.std(axis=1); rsd = np.where(rsd < 1e-9, 1e-9, rsd)
    sd = v.std(axis=1); sd = np.where(sd < 1e-9, 1e-9, sd)
    ar = np.abs(r)
    f0 = ar.max(axis=1) / rsd
    f1 = ar.mean(axis=1) / rsd
    f2 = (ar > 2.5 * rsd[:, None]).sum(axis=1).astype(np.float64)
    f3 = np.abs(v[:, d // 2:].mean(axis=1) - v[:, :d // 2].mean(axis=1)) / sd
    d1 = np.diff(v, axis=1)
    f5 = np.abs(d1).max(axis=1) / sd
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    f4 = d2.std(axis=1) / sd
    h1, h2 = d1[:, :d1.shape[1] // 2], d1[:, d1.shape[1] // 2:]
    f6 = np.abs(np.log((h2.std(axis=1) + 1e-6) / (h1.std(axis=1) + 1e-6)))
    f7 = np.abs(v).max(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = F.shape[0]
    mu, sg = F.mean(axis=0), F.std(axis=0)
    sg = np.where(sg < 1e-9, 1e-9, sg)
    Z = (F - mu) / sg
    w = np.zeros(NF); b = 0.0
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * g
        b -= LR * gb
    wn = (w / sg)
    bn = float(b - (w * mu / sg).sum())
    out = struct.pack("<ii", 0x414E4631, NF) + wn.astype("<f4").tobytes() + struct.pack("<f", bn)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomalyfeat: ./infer weights.bin in.rec N
 * Features (see train.py) + linear score; output one byte, 1 if score > 0.
 * Weights: int32 magic 0x414E4631, int32 nf, float32 wn[nf], float32 bias. */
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

static double pstd(const double *a, int n) {
    double m = 0, v = 0;
    for (int i = 0; i < n; i++) m += a[i];
    m /= n;
    for (int i = 0; i < n; i++) v += (a[i] - m) * (a[i] - m);
    v /= n;
    return sqrt(v);
}

static void features(const unsigned char *x, double *f) {
    double v[64], s[64], r[64], d1[63], d2[62];
    for (int i = 0; i < 64; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < 64; i++) {
        double sum = 0;
        for (int j = i - 3; j <= i + 3; j++) {
            int jj = j < 0 ? 0 : (j > 63 ? 63 : j);
            sum += v[jj];
        }
        s[i] = sum / 7.0;
        r[i] = v[i] - s[i];
    }
    for (int i = 0; i < 63; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < 62; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double sd = pstd(v, 64); if (sd < 1e-9) sd = 1e-9;
    double rsd = pstd(r, 64); if (rsd < 1e-9) rsd = 1e-9;
    double mx = 0, mabs = 0, mxa = 0; int cnt = 0;
    for (int i = 0; i < 64; i++) {
        double a = fabs(r[i]);
        if (a > mx) mx = a;
        mabs += a;
        if (a > 2.5 * rsd) cnt++;
        if (fabs(v[i]) > mxa) mxa = fabs(v[i]);
    }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) m1 += v[i];
    for (int i = 32; i < 64; i++) m2 += v[i];
    m1 /= 32.0; m2 /= 32.0;
    double ha = pstd(d1, 32), hb = pstd(d1 + 32, 31);
    f[0] = mx / rsd;
    f[1] = mabs / 64.0 / rsd;
    f[2] = (double)cnt;
    f[3] = fabs(m2 - m1) / sd;
    f[4] = pstd(d2, 62) / sd;
    f[5] = (fabs(d1[0]) > 0 ? 0 : 0); /* placeholder replaced below */
    double mxd = 0;
    for (int i = 0; i < 63; i++) if (fabs(d1[i]) > mxd) mxd = fabs(d1[i]);
    f[5] = mxd / sd;
    f[6] = fabs(log((hb + 1e-6) / (ha + 1e-6)));
    f[7] = mxa;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != 8 || nw != 8L + 4L * (nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    float wn[8], bias;
    memcpy(wn, wb + 8, sizeof(float) * nf);
    memcpy(&bias, wb + 8 + sizeof(float) * nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double z = (double)bias;
        for (int j = 0; j < nf; j++) z += (double)wn[j] * f[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```