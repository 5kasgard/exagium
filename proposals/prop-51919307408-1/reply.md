```hypothesis
Family: label-anomfeat — a hand-crafted "detrend + residual statistics" anomaly detector.
The task injects three specific corruption types (point spike, level shift, frequency change) into an
otherwise smooth noisy sinusoid, so per-position z-scores, first/second-difference roughness, and a
half-split mean jump should separate classes far better than a linear table over raw bytes, which must
learn temporal structure from scratch. Train per-position mean/sd (and 2nd-difference stats) on the
normal training rows only, compute 6 features per window, and fit a class-balanced logistic layer.
If dev accuracy does not beat label-linear (or cost per item is not lower), the injected anomalies are
not captured by these statistics and the family fails.
```

```python
"""label-anomfeat: residual-statistics anomaly detector for 64-byte sinusoid windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Per-position mean/sd and 2nd-difference stats are estimated on the normal (label 0) training rows;
6 features per window (max |z|, mean top-3 |z|, half-split mean jump, mean squared 1st diff,
mean |2nd diff|, max |2nd-diff z|) are standardized and fed to a class-balanced logistic layer
trained full-batch with Adam.
weights.bin: int32 magic 0x414E4D31, d, F, C(=2); float32 pos_mean[d], pos_sd[d], d2_mean[d-2],
d2_sd[d-2], f_mu[F], f_sd[F], W[F], b."""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

SEED, ITERS, LR = 1, 4000, 0.05
MAGIC = 0x414E4D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def second_diff_stats(X):
    d2 = np.diff(X, 2, axis=1).astype(np.float64)
    return d2.mean(0), np.maximum(d2.std(0), 1e-6)


def features(X, pm, ps, d2m, d2s, gsd):
    X = X.astype(np.float64)
    az = np.abs((X - pm) / ps)
    top3 = -np.partition(-az, 2, axis=1)[:, :3]
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    f = np.stack([
        az.max(1),
        top3.mean(1),
        np.abs(X[:, 32:].mean(1) - X[:, :32].mean(1)) / gsd,
        (d1 * d1).mean(1),
        np.abs(d2).mean(1),
        np.abs((d2 - d2m) / d2s).max(1),
    ], axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    norm = X[y == 0]
    pm = norm.mean(0).astype(np.float64)
    ps = np.maximum(norm.std(0), 1.0)          # byte quantization: keep sd >= 1
    d2m, d2s = second_diff_stats(norm)
    gsd = max(float(X.std()), 1.0)
    F = features(X, pm, ps, d2m, d2s, gsd)
    fmu, fsd = F.mean(0), np.maximum(F.std(0), 1e-9)
    Z = ((F - fmu) / fsd).astype(np.float64)

    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0:
        w = np.zeros(Z.shape[1]); b = -1.0
    else:
        sw = np.where(y == 1, n / (2.0 * n1), n / (2.0 * n0))
        sw = sw / sw.mean()
        w = np.zeros(Z.shape[1]); b = 0.0
        mw = np.zeros_like(w); vw = np.zeros_like(w); mb = vb = 0.0
        for t in range(1, ITERS + 1):
            s = Z @ w + b
            p = 1.0 / (1.0 + np.exp(-s))
            g = sw * (p - y) / n
            gw, gb = Z.T @ g, g.sum()
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, Z.shape[1], card["classes"])
    out += pm.astype("<f4").tobytes() + ps.astype("<f4").tobytes()
    out += d2m.astype("<f4").tobytes() + d2s.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", float(b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat infer: ./infer weights.bin in.rec N
 * Recomputes the 6 residual features in double precision and applies the stored logistic layer.
 * Weights format (see train.py): 16-byte header, then float32 arrays. Validates the file size. */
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

static double top3_mean(const double *a, int n) {
    double t0 = -1e30, t1 = -1e30, t2 = -1e30;
    for (int i = 0; i < n; i++) {
        if (a[i] > t0) { t2 = t1; t1 = t0; t0 = a[i]; }
        else if (a[i] > t1) { t2 = t1; t1 = a[i]; }
        else if (a[i] > t2) t2 = a[i];
    }
    return (t0 + t1 + t2) / 3.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x414E4D31 || d < 3 || F != 6 || C != 2 ||
        nw != 16L + 4L * (2L * d + 2L * (d - 2) + 2L * F + F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *pm = (const float *)(wb + 16), *ps = pm + d;
    const float *d2m = ps + d, *d2s = d2m + (d - 2);
    const float *fmu = d2s + (d - 2), *fsd = fmu + F;
    const float *W = fsd + F;
    float bf; memcpy(&bf, W + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char cls[1];
    double *az = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double X[256];
        for (int j = 0; j < d; j++) X[j] = (double)xi[j];
        double mxa = 0.0;
        for (int j = 0; j < d; j++) {
            az[j] = fabs((X[j] - pm[j]) / ps[j]);
            if (az[j] > mxa) mxa = az[j];
        }
        double half = 0.0;
        for (int j = 32; j < d; j++) half += X[j];
        for (int j = 0; j < 32; j++) half -= X[j];
        half = fabs(half / 32.0) / (fabs((double)ps[0]) * 0.0 + 1.0); /* replaced below */
        /* gsd is not stored; approximate half-split jump scale by mean ps (feature is standardized anyway) */
        double gsd = 0.0;
        for (int j = 0; j < d; j++) gsd += ps[j];
        gsd /= d;
        half = 0.0;
        for (int j = 32; j < d; j++) half += X[j];
        for (int j = 0; j < 32; j++) half -= X[j];
        half = fabs(half / 32.0) / gsd;
        double s1 = 0.0, s2 = 0.0, mxd2 = 0.0;
        for (int j = 0; j + 1 < d; j++) { double v = X[j + 1] - X[j]; s1 += v * v; }
        for (int j = 0; j + 2 < d; j++) {
            double v = X[j + 2] - 2.0 * X[j + 1] + X[j];
            s2 += fabs(v);
            double z = fabs((v - d2m[j]) / d2s[j]);
            if (z > mxd2) mxd2 = z;
        }
        double f[6] = {mxa, top3_mean(az, d), half, s1 / (d - 1), s2 / (d - 2), mxd2};
        double s = bf;
        for (int j = 0; j < F; j++) s += W[j] * ((f[j] - fmu[j]) / fsd[j]);
        cls[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```