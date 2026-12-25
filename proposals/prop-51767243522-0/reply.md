```hypothesis
Family: label-segstat — a fixed statistical feature extractor + logistic head ("segment/statistics features"), new vs the listed families.
The three anomaly types have direct scalar signatures: spikes -> max |second difference| and max |x-mean|; level shifts ->
(second-half mean - first-half mean); frequency changes -> Goertzel power redistributed across cycles-per-window k=1..6
and the lag-1 autocorrelation / high-frequency energy ratio. A 20-feature linear model on these should separate the
classes far better than a linear model on raw bytes (label-linear must learn time-shift-equivariant sinusoid templates
from ~4000 examples), while inference is ~200 flops/item, cheaper than the 64xW table walk. Train is closed-form-ish
(Adam on 20 dims), trivially deterministic and fast. Failure mode: if the quantized noise hides these statistics
(e.g. anomalies expressible only jointly), dev accuracy will not beat label-linear; then this family is rejected.
```
```python
"""label-segstat: fixed statistical/spectral features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Features per window (decoded v = b*8/255 - 4): mean, std, min, max, max|v-mean|, mean|d1|, max|d1|, max|d2|,
level shift (mean second half - mean first half), std half difference, lag-1 autocorr of d1, mean d1^2,
hf ratio, normalized Goertzel powers k=1..6, log(1+max(pk,k>=4)/max(pk,k<=3)).
Weights: int32 magic 0x53454731, K, C; float32 fmu[K], finv[K], w[K], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x53454731
STEPS, LR, L2 = 500, 0.2, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n, d = V.shape
    d1 = V[:, 1:] - V[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    mu = V.mean(axis=1)
    sd = V.std(axis=1)
    etot = (V * V).sum(axis=1) + 1e-9
    half = d // 2
    shift = V[:, half:].mean(axis=1) - V[:, :half].mean(axis=1)
    stdh = V[:, half:].std(axis=1) - V[:, :half].std(axis=1)
    ac1 = (d1[:, :-1] * d1[:, 1:]).sum(axis=1) / ((d1 * d1).sum(axis=1) + 1e-9)
    hf = (d1 * d1).mean(axis=1)
    F = [mu, sd, V.min(axis=1), V.max(axis=1), np.abs(V - mu[:, None]).max(axis=1),
         np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1), np.abs(d2).max(axis=1),
         shift, stdh, ac1, hf, hf / ((V * V).mean(axis=1) + 1e-9)]
    t = np.arange(d)
    P = []
    for k in range(1, 7):
        a = V @ np.cos(2 * np.pi * k * t / d)
        b = V @ np.sin(2 * np.pi * k * t / d)
        P.append((a * a + b * b) / etot)
    F += P
    hi, lo = np.max(np.stack(P[3:]), axis=0), np.max(np.stack(P[:3]), axis=0)
    F.append(np.log1p(hi / (lo + 1e-9)))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(V)
    n, K = F.shape
    fmu, fsd = F.mean(axis=0), F.std(axis=0)
    fsd[fsd < 1e-12] = 1.0
    Z = (F - fmu) / fsd
    w = np.zeros(K)
    b = np.zeros(C)
    w1 = np.zeros(C)  # class-1 score uses w, b[1]; class 0 score is 0
    bw = 0.0
    m = np.zeros(K); v2 = np.zeros(K); mm = 0.0; vv = 0.0
    for t in range(1, STEPS + 1):
        s = Z @ w + bw
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y.astype(np.float64)
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw; v2 = 0.999 * v2 + 0.001 * gw * gw
        mm = 0.9 * mm + 0.1 * gb; vv = 0.999 * vv + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
        bw -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    b1 = float(bw)
    out = struct.pack("<4i", MAGIC, K, C, 0)
    out += fmu.astype("<f4").tobytes() + (1.0 / fsd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b1)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-segstat: ./infer weights.bin in.rec N — fixed statistical features + logistic, output = one class byte.
 * Weights: int32 magic 0x53454731, K, C, 0; float32 fmu[K], finv[K], w[K], b (class-1 bias; class-0 score 0). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAGN 0x53454731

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

static double v[D], d1v[D - 1];

static double feat(int f, const unsigned char *xi, int K) {
    /* compute on demand: f indexes the same order as train.py */
    if (f < 4) {
        double s = 0, s2 = 0, mn = 1e9, mx = -1e9;
        for (int i = 0; i < D; i++) { v[i] = xi[i] * (8.0 / 255.0) - 4.0; s += v[i]; s2 += v[i] * v[i];
            if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
        double mu = s / D;
        if (f == 0) return mu;
        if (f == 2) return mn;
        if (f == 3) return mx;
        return sqrt(s2 / D - mu * mu);
    }
    /* d1 */
    for (int i = 0; i < D; i++) v[i] = xi[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < D - 1; i++) d1v[i] = v[i + 1] - v[i];
    double mu = 0; for (int i = 0; i < D; i++) mu += v[i]; mu /= D;
    if (f == 4) { double m = 0; for (int i = 0; i < D; i++) { double a = fabs(v[i] - mu); if (a > m) m = a; } return m; }
    if (f == 5) { double s = 0; for (int i = 0; i < D - 1; i++) s += fabs(d1v[i]); return s / (D - 1); }
    if (f == 6) { double m = 0; for (int i = 0; i < D - 1; i++) if (fabs(d1v[i]) > m) m = fabs(d1v[i]); return m; }
    if (f == 7) { double m = 0; for (int i = 0; i < D - 2; i++) { double a = fabs(d1v[i + 1] - d1v[i]); if (a > m) m = a; } return m; }
    double sh = 0, sl = 0, sh2 = 0, sl2 = 0, etot = 0;
    for (int i = 0; i < D; i++) { etot += v[i] * v[i]; if (i < D / 2) { sl += v[i]; sl2 += v[i] * v[i]; } else { sh += v[i]; sh2 += v[i] * v[i]; } }
    if (f == 8) return sh / (D - D / 2) - sl / (D / 2);
    if (f == 9) { double mh = sh / (D - D / 2), ml = sl / (D / 2);
        return sqrt(sh2 / (D - D / 2) - mh * mh) - sqrt(sl2 / (D / 2) - ml * ml); }
    double sdd = 0, scc = 0;
    for (int i = 0; i < D - 1; i++) { sdd += d1v[i] * d1v[i]; if (i < D - 2) scc += d1v[i] * d1v[i + 1]; }
    if (f == 10) return scc / (sdd + 1e-9);
    if (f == 11) return sdd / (D - 1);
    if (f == 12) return (sdd / (D - 1)) / (etot / D + 1e-9);
    if (f >= 13 && f <= 18) {
        int k = f - 12; double a = 0, b = 0;
        for (int i = 0; i < D; i++) { a += v[i] * cos(2 * M_PI * k * i / D); b += v[i] * sin(2 * M_PI * k * i / D); }
        return (a * a + b * b) / (etot + 1e-9);
    }
    if (f == 19) {
        double hi = -1e30, lo = -1e30;
        for (int k = 1; k <= 6; k++) { double a = 0, b = 0;
            for (int i = 0; i < D; i++) { a += v[i] * cos(2 * M_PI * k * i / D); b += v[i] * sin(2 * M_PI * k * i / D); }
            double p = (a * a + b * b) / (etot + 1e-9);
            if (k <= 3) { if (p > lo) lo = p; } else if (p > hi) hi = p; }
        return log1p(hi / (lo + 1e-9));
    }
    return 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGN) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], C = hd[2];
    if (C != 2 || K < 1 || K > 1024 || nw != 16 + 4L * (2 * K + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fmu = (const float *)(hd + 4), *finv = fmu + K, *w = finv + K;
    float bias = *(const float *)(w + K);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double s = (double)bias;
        for (int f = 0; f < K; f++) s += (double)w[f] * ((feat(f, xi, K) - (double)fmu[f]) * (double)finv[f]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout); fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```