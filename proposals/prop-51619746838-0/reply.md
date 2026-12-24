```hypothesis
Family: label-featdet — a hand-crafted signal-feature detector (logistic regression over ~10 robust
per-window features: z-scored extremes, second-difference roughness, half-mean shift, adjacent-quarter
shift, residual energy after a 5-tap moving average, residual-energy half ratio, zero-crossing asymmetry,
first-difference energy, fitted slope). The three injected anomaly types (spike, level shift, frequency
change) each map directly onto a small subset of these features, so a linear model on them should beat
label-linear's per-byte lookup tables, which must learn the shape of a sinusoid from raw bytes. Features
are self-normalized by each window's own std, so they transfer across phase/amplitude. If dev accuracy
does not beat the label-linear score (or majority floor), or if training is not byte-reproducible, the
family fails and should be dropped.
```

```python
"""label-featdet: logistic regression on hand-crafted per-window signal features for
64-sample byte-quantized sinusoid anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (each window, decoded x = b/255*8-4, normalized by that window's own std):
  zmax, zmin, rms(2nd diff)/s, (mean2-mean1)/s, max adjacent quarter-mean diff/s,
  rms(x - movavg5)/s, log(rms resid 2nd half / rms resid 1st half), (zc2-zc1)/16,
  rms(1st diff)/s, least-squares slope.
Weights file: int32 magic 0x46454331, int32 nfeat; float32 w[nfeat], float32 bias."""
import json, struct, sys

import numpy as np

SEED = 1
EPOCHS, LR = 3000, 0.5
D = 64


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n = X.shape[0]
    F = np.zeros((n, 10))
    idx = np.arange(D)
    var_i = ((idx - idx.mean()) ** 2).sum()
    for w in range(n):
        x = X[w]
        m = x.mean()
        s = x.std()
        if s < 1e-6:
            s = 1e-6
        z = (x - m) / s
        d1 = np.diff(x)
        d2 = x[2:] - 2 * x[1:-1] + x[:-2]
        ma = np.array([x[max(0, i - 2):min(D, i + 3)].mean() for i in range(D)])
        res = x - ma
        h1, h2 = slice(0, 32), slice(32, 64)
        r1 = res[h1]; r2 = res[h2]
        e1 = np.sqrt((r1 ** 2).mean()) + 1e-9
        e2 = np.sqrt((r2 ** 2).mean()) + 1e-9
        c1 = x[h1] - x[h1].mean()
        c2 = x[h2] - x[h2].mean()
        zc1 = np.sum(c1[1:] * c1[:-1] < 0)
        zc2 = np.sum(c2[1:] * c2[:-1] < 0)
        q = [x[i * 16:(i + 1) * 16].mean() for i in range(4)]
        qd = max(abs(q[j + 1] - q[j]) for j in range(3))
        slope = ((idx - idx.mean()) * (x - m)).sum() / var_i
        F[w] = [z.max(), z.min(), np.sqrt((d2 ** 2).mean()) / s,
                (x[h2].mean() - x[h1].mean()) / s, qd / s,
                np.sqrt((res ** 2).mean()) / s, np.log(e2 / e1),
                (zc2 - zc1) / 16.0, np.sqrt((d1 ** 2).mean()) / s, slope / s * 64]
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, Z.shape[1])
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / len(y)
        w -= LR * g
    out = struct.pack("<2i", 0x46454331, 10)
    out += w[:-1].astype("<f4").tobytes() + struct.pack("<f", float(w[-1]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featdet: ./infer weights.bin in.rec N
 * Recomputes the same 10 features as train.py (double precision) and thresholds
 * sigmoid(w.f + b) at 0.5. Weights file: int32 magic 0x46454331, int32 nfeat,
 * float32 w[nfeat], float32 bias. Output record: one byte, the class (0/1). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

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

static double feats(const unsigned char *b, double *F) {
    double x[D], ma[D];
    for (int i = 0; i < D; i++) x[i] = b[i] / 255.0 * 8.0 - 4.0;
    double m = 0; for (int i = 0; i < D; i++) m += x[i]; m /= D;
    double v = 0; for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m); v /= D;
    double s = sqrt(v); if (s < 1e-6) s = 1e-6;
    double zmax = -1e30, zmin = 1e30;
    for (int i = 0; i < D; i++) {
        double z = (x[i] - m) / s;
        if (z > zmax) zmax = z;
        if (z < zmin) zmin = z;
    }
    double d1s = 0, d2s = 0;
    for (int i = 0; i + 1 < D; i++) { double d = x[i + 1] - x[i]; d1s += d * d; }
    for (int i = 0; i + 2 < D; i++) { double d = x[i + 2] - 2 * x[i + 1] + x[i]; d2s += d * d; }
    d1s = sqrt(d1s / (D - 1)) / s;
    d2s = sqrt(d2s / (D - 2)) / s;
    for (int i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > D - 1 ? D - 1 : i + 2;
        double a = 0; for (int j = lo; j <= hi; j++) a += x[j];
        ma[i] = a / (hi - lo + 1);
    }
    double res1 = 0, res2 = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { double r = x[i] - ma[i]; res1 += r * r; m1 += x[i]; }
    for (int i = 32; i < D; i++) { double r = x[i] - ma[i]; res2 += r * r; m2 += x[i]; }
    res1 = sqrt(res1 / 32) + 1e-9; res2 = sqrt(res2 / 32) + 1e-9;
    m1 /= 32; m2 /= 32;
    double e1 = res1, e2 = res2;
    double hf = 0, hfv = 0;
    for (int i = 0; i < D; i++) { double r = x[i] - ma[i]; hf += r * r; }
    hf = sqrt(hf / D) / s;
    (void)hfv;
    double c1[32], c2[32];
    for (int i = 0; i < 32; i++) c1[i] = x[i] - m1;
    for (int i = 0; i < 32; i++) c2[i] = x[i + 32] - m2;
    int zc1 = 0, zc2 = 0;
    for (int i = 1; i < 32; i++) { if (c1[i] * c1[i - 1] < 0) zc1++; if (c2[i] * c2[i - 1] < 0) zc2++; }
    double q[4], qd = 0;
    for (int j = 0; j < 4; j++) {
        double a = 0; for (int i = 0; i < 16; i++) a += x[j * 16 + i];
        q[j] = a / 16;
    }
    for (int j = 0; j < 3; j++) { double d = fabs(q[j + 1] - q[j]); if (d > qd) qd = d; }
    /* least-squares slope */
    double si = 0, sii = 0, six = 0, sx = 0;
    for (int i = 0; i < D; i++) { si += i; sii += (double)i * i; six += i * x[i]; sx += x[i]; }
    double vi = sii - si * si / D;
    double slope = (six - si * sx / D) / vi;
    F[0] = zmax; F[1] = zmin; F[2] = d2s; F[3] = (m2 - m1) / s; F[4] = qd / s;
    F[5] = hf; F[6] = log(e2 / e1); F[7] = (zc2 - zc1) / 16.0; F[8] = d1s;
    F[9] = slope / s * 64;
    return m;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x46454331 || nf != 10 || nw != 8 + 4L * nf + 4) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float w[10], bias;
    memcpy(w, wb + 8, 4L * nf);
    memcpy(&bias, wb + 8 + 4L * nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[10];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, F);
        double z = bias;
        for (int j = 0; j < nf; j++) z += (double)w[j] * F[j];
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p >= 0.5 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```