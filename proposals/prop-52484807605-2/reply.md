```hypothesis
Family: label-resid (robust residual-feature detector with logistic calibration).
Anomaly types here are local and structured: a single-sample spike, a level shift between halves,
and a frequency change. A per-window smooth baseline (5-point moving median) plus cheap robust
statistics (max residual over robust scale, half-mean gap, zero-crossing-rate asymmetry,
second-difference energy asymmetry) capture each injected type far more directly than a generic
per-byte linear table, which must learn the sinusoid shape from scratch. Features are computed
identically in numpy and C; logistic weights are fit by deterministic full-batch gradient descent.
Expect dev accuracy well above label-linear (which sits near the shape-agnostic baseline) at ~200
float ops per item, i.e. lower ns/item too. Falsification: if dev accuracy of the calibrated
features does not exceed the label-linear dev accuracy, the injected anomalies are not captured by
these residual statistics and the family should be dropped.
```

```python
"""label-resid: robust residual-feature anomaly detector with logistic calibration.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, numpy only)
Per window (d bytes, dequantized x = b*8/255 - 4): 5-point moving-median baseline, residuals r,
features: f1 max|r|/(1.4826*MAD), f2 |mean(right)-mean(left)|/std, f3 |zero-crossings right-left|,
f4 |log second-diff energy left/right|, f5 max|second diff|/MAD-scale.
Logistic regression on standardized features, full-batch GD, fixed iterations (seed 1).
Weights: int32 magic 0x52455331, int32 nf; float32 w[nf], b, mu[nf], sd[nf]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR = 1, 4000, 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    p = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    med = np.median(np.stack([p[:, i:i + d] for i in range(5)], axis=0), axis=0)
    r = x - med
    m = np.median(r, axis=1, keepdims=True)
    scale = 1.4826 * np.median(np.abs(r - m), axis=1) + 1e-6
    f1 = np.abs(r).max(axis=1) / scale
    mu_w = x.mean(axis=1, keepdims=True)
    sd_w = x.std(axis=1) + 1e-6
    f2 = np.abs(x[:, d // 2:].mean(axis=1) - x[:, :d // 2].mean(axis=1)) / sd_w
    xc = x - mu_w
    flip = xc[:, :-1] * xc[:, 1:] < 0
    z1, z2 = flip[:, :d // 2].sum(1), flip[:, d // 2:].sum(1)
    f3 = np.abs(z1 - z2).astype(np.float64)
    d2 = np.abs(np.diff(x, 2, axis=1))
    e1 = (d2[:, :d // 2 - 1] ** 2).sum(1) + 1e-9
    e2 = (d2[:, d // 2 - 1:] ** 2).sum(1) + 1e-9
    f4 = np.abs(np.log(e1 / e2))
    f5 = d2.max(axis=1) / scale
    return np.stack([f1, f2, f3, f4, f5], axis=1)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(Xb)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(nf + 1)
    rng = np.random.default_rng(SEED)  # unused draws kept deterministic-free; seed fixed for clarity
    for _ in range(ITERS):
        s = Z @ w
        p = 1.0 / (1.0 + np.exp(-s))
        g = Z.T @ (p - y) / len(y)
        w -= LR * g
    out = struct.pack("<2i", 0x52455331, nf)
    out += w[:nf].astype("<f4").tobytes() + struct.pack("<f", w[nf])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Features per 64-byte window: moving-median(5) residual spike score, half-mean gap,
 * zero-crossing asymmetry, second-difference energy asymmetry, max second difference.
 * score = b + sum w_k * (f_k - mu_k)/sd_k; output 1 if score > 0 else 0.
 * Weights: int32 magic 0x52455331, int32 nf; float32 w[nf], b, mu[nf], sd[nf]. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(double *a, int n) { /* sorts a[0..n-1] in place */
    qsort(a, n, sizeof(double), cmpd);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > 64 || nw != 8L + 4L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 8);
    const float *Wm = W + nf, *mu = Wm + 1, *sd = mu + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        double v[64], med[64], r[64], d2[62], tmp[64];
        for (int j = 0; j < 64; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < 64; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > 63 ? 63 : j + 2, m = 0;
            for (int t = lo; t <= hi; t++) tmp[m++] = v[t];
            med[j] = median_of(tmp, m);
            r[j] = v[j] - med[j];
        }
        memcpy(tmp, r, sizeof(r));
        double rm = median_of(tmp, 64);
        memcpy(tmp, r, sizeof(r));
        for (int j = 0; j < 64; j++) tmp[j] = tmp[j] - rm;
        double mad = median_of(tmp, 64);
        double scale = 1.4826 * (mad < 0 ? -mad : mad) + 1e-6;
        double f1 = 0;
        for (int j = 0; j < 64; j++) { double a = r[j] < 0 ? -r[j] : r[j]; if (a > f1) f1 = a; }
        f1 /= scale;
        double m1 = 0, m2 = 0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[32 + j]; }
        m1 /= 32.0; m2 /= 32.0;
        double mean = 0;
        for (int j = 0; j < 64; j++) mean += v[j];
        mean /= 64.0;
        double var = 0;
        for (int j = 0; j < 64; j++) { double dv = v[j] - mean; var += dv * dv; }
        double sdt = var / 64.0 > 0 ? var / 64.0 : 0.0;
        sdt = sdt > 0 ? sdt : 1e-12;
        double f2 = (m2 - m1) < 0 ? (m1 - m2) / sdt : (m2 - m1) / sdt;
        if (f2 < 0) f2 = -f2;
        int z1 = 0, z2 = 0;
        for (int j = 0; j < 63; j++) if (v[j] - mean < 0 && v[j + 1] - mean >= 0) { if (j < 32) z1++; else z2++; }
        else if (v[j] - mean >= 0 && v[j + 1] - mean < 0) { if (j < 32) z1++; else z2++; }
        double f3 = z1 > z2 ? z1 - z2 : z2 - z1;
        for (int j = 0; j < 62; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double e1 = 1e-9, e2 = 1e-9, f5 = 0;
        for (int j = 0; j < 31; j++) { e1 += d2[j] * d2[j]; double a = d2[j] < 0 ? -d2[j] : d2[j]; if (a > f5) f5 = a; }
        for (int j = 31; j < 62; j++) { e2 += d2[j] * d2[j]; double a = d2[j] < 0 ? -d2[j] : d2[j]; if (a > f5) f5 = a; }
        double f4 = e1 / e2;
        f4 = f4 > 1 ? f4 : 1.0 / f4;
        f4 = log(f4);
        double F[5] = {f1, f2, f3, f4, f5};
        if (nf != 5) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double score = Wm[0];
        for (int j = 0; j < nf; j++) score += W[j] * (F[j] - mu[j]) / sd[j];
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```