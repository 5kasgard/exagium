```hypothesis
Family: resid-tpl-linear — a robust per-position template model. train.py computes the per-position
median and MAD-scaled sd of the training windows (90% are normal sinusoids, so the median is a clean
template), forms residual z-scores, and trains an L2 logistic head on z(t) plus 4 anomaly-shaped
summaries: mean|z|, first-half vs second-half mean z (level shift), |z| slope (frequency drift), and
max |second difference| (isolated spike). It should beat label-linear because the template subtracts
the shared sinusoid, so the three injected anomaly types appear as large, structured residuals that a
linear head separates easily, while inference stays O(d) table-free and very cheap (a few hundred
flops, no 64x256 table walk). Failure signature: dev accuracy at or below label-linear's (template
overfit to train positions or quantization noise dominating), or equal accuracy at higher ns/item.
```

```python
"""Residual-template linear family for fixed-size byte label tasks (anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Per-position robust template (median, MAD sd) from training windows; features are clipped residual
z-scores plus mean|z|, half-shift, |z| slope, max|second difference|; L2 logistic head (full-batch Adam).
weights.bin: int32 magic 0x54523231, d, K; float32 med[d], sd[d], fmu[K], fsd[K], w[K], b. K = d + 4."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 1500
MAGIC = 0x54523231


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, med, sd):
    d = X.shape[1]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    z = np.clip((x - med) / sd, -12.0, 12.0)
    az = np.abs(z)
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    slope = (az * tc).sum(axis=1) / (tc * tc).sum()
    half = z[:, d // 2:].mean(axis=1) - z[:, : d // 2].mean(axis=1)
    d2 = np.zeros(len(z))
    if d >= 3:
        d2 = np.abs(np.diff(z, 2, axis=1)).max(axis=1)
    return np.concatenate([z, az.mean(axis=1)[:, None], half[:, None],
                           slope[:, None], d2[:, None]], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    med = np.median(X.astype(np.float64), axis=0)
    mad = np.median(np.abs(X.astype(np.float64) - med), axis=0) * 1.4826
    sd = np.maximum(mad, 0.05)
    F = features(X, med, sd)
    fmu, fsd = F.mean(axis=0), F.std(axis=0)
    fsd = np.where(fsd < 1e-6, 1.0, fsd)
    Z = (F - fmu) / fsd
    n, K = Z.shape
    w = np.zeros(K)
    b = 0.0
    mw = np.zeros(K); vw = np.zeros(K); mb = 0.0; vb = 0.0
    for t in range(1, EPOCHS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, K)
    out += med.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b], np.float64).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-template linear family: ./infer weights.bin in.rec N
 * Each record is d bytes (quantized sinusoid samples). Score = b + w.f where f[0..d-1] are clipped
 * residual z-scores against the stored robust template and f[d..d+3] are mean|z|, half-shift,
 * |z| slope, max|second difference|. Output byte = score > 0 ? 1 : 0. Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 1024
#define MAGIC 0x54523231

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24 != MAGIC) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, K;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4);
    if (d < 3 || d > MAXD || K != d + 4 || nw != 12L + 4L * (2 * d + 3 * K + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *med = (const float *)(wb + 12);
    const float *sd = med + d;
    const float *fmu = sd + d;
    const float *fsd = fmu + K;
    const float *w = fsd + K;
    float bias;
    memcpy(&bias, w + K, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[MAXD];
    unsigned char out;
    double tc, tcden = 0.0;
    long t;
    for (t = 0; t < d; t++) { tc = (double)t - (d - 1) / 2.0; tcden += tc * tc; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double az = 0.0, half = 0.0, slope = 0.0, d2max = 0.0;
        for (int j = 0; j < d; j++) {
            double v = xi[j] * (8.0 / 255.0) - 4.0;
            double zz = (v - (double)med[j]) / (double)sd[j];
            if (zz > 12.0) zz = 12.0; if (zz < -12.0) zz = -12.0;
            z[j] = (float)zz;
            az += fabs(zz);
            tc = (double)j - (d - 1) / 2.0;
            slope += fabs(zz) * tc;
            if (j >= d / 2) half += zz; else half -= zz;
        }
        az /= (double)d;
        half /= (double)d;
        slope /= tcden;
        for (int j = 0; j + 2 < d; j++) {
            double dd = fabs((double)z[j] - 2.0 * (double)z[j + 1] + (double)z[j + 2]);
            if (dd > d2max) d2max = dd;
        }
        double f[4] = {az, half, slope, d2max};
        double s = (double)bias;
        for (int j = 0; j < d; j++) s += (double)w[j] * (((double)z[j] - (double)fmu[j]) / (double)fsd[j]);
        for (int j = 0; j < 4; j++) s += (double)w[d + j] * ((f[j] - (double)fmu[d + j]) / (double)fsd[d + j]);
        out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```