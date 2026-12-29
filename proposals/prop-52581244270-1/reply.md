```hypothesis
Family: feature-based anomaly detector (label-featanom). Instead of learning from raw bytes, train a logistic
model on 28 hand-crafted per-window features that directly target the three injected anomaly types from the
card (tasks/anomaly.py): spike = max residual from a centered 5-tap moving average, max |first difference|,
max |second difference|; level shift = difference of half-window means plus the residual peak; frequency
change = difference of mean |d1| and zero-crossing counts between halves; plus coarse shape (16 downsampled
samples) and global stats. Sinusoid normals are smooth and low-residual, so these features separate the three
anomaly types far better than a linear model on raw bytes, while staying cheap: inference is one linear pass
over 28 features. Train a plain (unweighted) logistic classifier so argmax of the calibrated posterior is
near the accuracy-optimal threshold; class rate ~10%, majority floor ~89.5%. Failure mode: if a fitted
logistic on these features cannot beat ~90% dev accuracy (i.e. the injected anomalies are not captured by
these statistics), the family does not work and should be dropped.
```

```python
"""Feature-based anomaly detector: logistic regression over 28 hand-crafted window statistics.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features target the three injected anomaly kinds (spike / level shift / frequency change) plus coarse shape.
Weights format: int32 magic 0x31454641, int32 F; float32 mu[F], sd[F], W[F], b. Score = b + W . ((f-mu)/sd)."""
import json, struct, sys

import numpy as np

STEPS, LR, L2 = 4000, 0.1, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = np.asarray(X, dtype=np.float64)
    v = X * (8.0 / 255.0) - 4.0
    n, d = v.shape
    # centered 5-tap moving average with clamped edges
    idx = np.clip(np.arange(d)[:, None] + np.arange(-2, 3)[None, :], 0, d - 1)
    cnt = np.full(d, 5.0); cnt[0] = cnt[-1] = 3.0; cnt[1] = cnt[-2] = 4.0
    m = v[:, idx].sum(axis=2) / cnt
    res = v - m
    ares = np.abs(res)
    mean = v.mean(axis=1)
    sdv = v.std(axis=1)
    d1 = np.diff(v, axis=1)                      # n x 63
    d2 = np.diff(v, 2, axis=1)                   # n x 62
    z = v - mean[:, None]
    zc1 = ((z[:, 1:32] * z[:, :31]) < 0).sum(axis=1)
    zc2 = ((z[:, 33:] * z[:, 32:63]) < 0).sum(axis=1)
    f = [
        mean,
        sdv,
        ares.max(axis=1),
        ares.argmax(axis=1) / float(d),          # first max, matches C strict >
        np.abs(d1).max(axis=1),
        d1.std(axis=1),
        v[:, 32:].mean(axis=1) - v[:, :32].mean(axis=1),
        np.abs(d1[:, :31]).mean(axis=1) - np.abs(d1[:, 32:]).mean(axis=1),
        (zc1 - zc2) / 31.0,
        np.abs(d2).max(axis=1),
        res.mean(axis=1) / (sdv + 1e-9),
        ares.max(axis=1) / (res.std(axis=1) + 1e-9),
    ]
    f.append(v[:, ::4].T)                        # 16 coarse samples -> total 28
    return np.concatenate([x[:, None] if x.ndim == 1 else x for x in f], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    w = np.zeros(Z.shape[1]); b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x31454641, Z.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b], np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-based anomaly detector: ./infer weights.bin in.rec N
 * Recomputes the 28 window statistics (see train.py) and applies a stored linear model.
 * Weights: int32 magic 0x31454641, int32 F; float32 mu[F], sd[F], W[F], b. Output: one byte per record. */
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

#define D 64
#define F 28

static void features(const unsigned char *x, double *f) {
    double v[D], m[D], res[D], d1[D - 1], d2[D - 2];
    for (int i = 0; i < D; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > D - 1 ? D - 1 : i + 2;
        double s = 0;
        for (int j = lo; j <= hi; j++) s += v[j];
        m[i] = s / (hi - lo + 1);
    }
    for (int i = 0; i < D; i++) res[i] = v[i] - m[i];
    double mean = 0; for (int i = 0; i < D; i++) mean += v[i]; mean /= D;
    double va = 0; for (int i = 0; i < D; i++) va += (v[i] - mean) * (v[i] - mean); va /= D;
    double sdv = va > 0 ? sqrt(va) : 0.0;
    double mres = 0; for (int i = 0; i < D; i++) mres += res[i]; mres /= D;
    double rva = 0; for (int i = 0; i < D; i++) rva += (res[i] - mres) * (res[i] - mres); rva /= D;
    double rsd = rva > 0 ? sqrt(rva) : 0.0;
    double maxres = 0; int imax = 0;
    for (int i = 0; i < D; i++) if (fabs(res[i]) > maxres) { maxres = fabs(res[i]); imax = i; }
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = v[i + 2] - 2 * v[i + 1] + v[i];
    double d1m = 0; for (int i = 0; i < D - 1; i++) d1m += d1[i]; d1m /= (D - 1);
    double d1va = 0; for (int i = 0; i < D - 1; i++) d1va += (d1[i] - d1m) * (d1[i] - d1m); d1va /= (D - 1);
    double d1sd = d1va > 0 ? sqrt(d1va) : 0.0;
    double maxd1 = 0, maxd2 = 0;
    for (int i = 0; i < D - 1; i++) if (fabs(d1[i]) > maxd1) maxd1 = fabs(d1[i]);
    for (int i = 0; i < D - 2; i++) if (fabs(d2[i]) > maxd2) maxd2 = fabs(d2[i]);
    double h1 = 0, h2 = 0;
    for (int i = 0; i < 32; i++) h1 += v[i]; h1 /= 32;
    for (int i = 32; i < D; i++) h2 += v[i]; h2 /= 32;
    double a1 = 0, a2 = 0;
    for (int i = 0; i < 31; i++) a1 += fabs(d1[i]); a1 /= 31;
    for (int i = 32; i < D - 1; i++) a2 += fabs(d1[i]); a2 /= 31;
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i < 31; i++) if ((v[i] - mean) * (v[i + 1] - mean) < 0) zc1++;
    for (int i = 32; i < D - 1; i++) if ((v[i] - mean) * (v[i + 1] - mean) < 0) zc2++;
    f[0] = mean; f[1] = sdv; f[2] = maxres; f[3] = (double)imax / 64.0;
    f[4] = maxd1; f[5] = d1sd; f[6] = h2 - h1; f[7] = a1 - a2;
    f[8] = (double)(zc1 - zc2) / 31.0; f[9] = maxd2;
    f[10] = mres / (sdv + 1e-9); f[11] = maxres / (rsd + 1e-9);
    for (int i = 0; i < 16; i++) f[12 + i] = v[4 * i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x46 || wb[2] != 0x45 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t f;
    memcpy(&f, wb + 4, 4);
    if (f != F || nw != 8 + 4L * (3 * f + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + f, *W = sd + f;
    float bias; memcpy(&bias, W + f, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[F];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, ft);
        double s = bias;
        for (int j = 0; j < F; j++) s += W[j] * (float)((ft[j] - mu[j]) / sd[j]);
        out = (s > 0.0) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```