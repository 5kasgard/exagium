```hypothesis
Family: label-resfeat — a handcrafted residual-statistics detector with a small logistic head, stored as plain double weights.
Why: the anomalies are defined structurally (spike, level shift, frequency change), so features computed on the
residual after removing a per-window linear trend separate them directly: max|residual|/sd (spike), half-mean
difference (level shift), max second difference, zero-crossing rate and roughness, and residual-variance fraction
(frequency change). A linear model on 6 such features should beat a 64*256 lookup-table linear model, which must
learn the same geometry from raw bytes; and inference is O(64) scalar ops with 6 weights, far cheaper per item
than the table family's 64 table lookups plus 2-wide dot products.
Validation: tune only the decision threshold on the tuning split (last 20% of train.in, file order), then retrain
on all of train. If dev accuracy does not exceed label-linear (or match it at clearly lower ns/item), the family fails.
Determinism: no RNG (zero init), fixed iteration count, so byte-identical weights on retraining.
```

```python
"""Residual-feature logistic family for anomaly windows (label tasks with fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single process)
Each window is decoded to floats, de-trended by least-squares line; features on the residual:
max|r|/sd (spike), half-mean gap (level shift), max |2nd diff|/sd, zero-crossing rate, roughness,
residual/total sd fraction (frequency change). Standardized logistic regression (Adam, zero init).
Weights: int32 magic 0x31465241, int32 F, float64 mu[F], sd[F], w[F], b, logit(threshold)."""
import json, struct, sys

import numpy as np

MAGIC = 0x31465241
LR, ITERS, L2 = 0.05, 4000, 1e-3
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(s):
    # s: (m, 64) float64 decoded bytes
    n = s.shape[1]
    tt = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    stt = (tt * tt).sum()
    a = (s * tt).sum(1) / stt
    b = s.mean(1)
    r = s - (a[:, None] * tt + b[:, None])
    eps = 1e-6
    sd = np.sqrt((r * r).mean(1)) + eps
    d1 = np.diff(r, axis=1)
    d2 = np.diff(r, axis=1, n=2)
    half = n // 2
    f1 = np.abs(r).max(1) / sd
    f2 = np.abs(r[:, half:].mean(1) - r[:, :half].mean(1)) / sd
    f3 = np.abs(d2).max(1) / sd
    f4 = (np.diff((r > 0).astype(np.int8), axis=1) != 0).sum(1) / (n - 1.0)
    f5 = np.sqrt((d1 * d1).mean(1)) / sd
    sdraw = np.sqrt(((s - b[:, None]) ** 2).mean(1)) + eps
    f6 = np.sqrt((r * r).mean(1)) / sdraw
    return np.stack([f1, f2, f3, f4, f5, f6], axis=1)


def fit(F, y, mu, sdf):
    Z = (F - mu) / sdf
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k)
    mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        z = np.clip(Z @ w + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(s)
    n = len(y)
    n80 = (n * 4) // 5
    mu = F[:n80].mean(0)
    sdf = F[:n80].std(0)
    sdf = np.where(sdf < 1e-9, 1.0, sdf)
    # tune only the threshold on the tuning split (last 20% of train.in, file order)
    w1, b1 = fit(F[:n80], y[:n80], mu, sdf)
    p1 = 1.0 / (1.0 + np.exp(-np.clip((F[n80:] - mu) / sdf @ w1 + b1, -40.0, 40.0)))
    best_thr, best_acc = 0.5, -1.0
    for thr in THRESHOLDS:
        acc = float(((p1 >= thr).astype(np.float64) == y[n80:]).mean())
        if acc > best_acc:
            best_thr, best_acc = thr, acc
    logit_t = float(np.log(best_thr / (1.0 - best_thr)))
    # final model on all of train with the chosen settings
    w, b = fit(F, y, mu, sdf)
    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f8").tobytes()
    out += sdf.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<2d", b, logit_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-feature logistic detector: ./infer weights.bin in.rec N
 * Reads each record (n bytes, n >= 4), computes the same 6 residual features as train.py,
 * predicts class 1 iff z >= stored logit(threshold). Output: one byte per record.
 * Weights: int32 magic 0x31465241, int32 F, float64 mu[F], sd[F], w[F], b, t. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31465241
#define MAXF 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != MAGIC) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (F < 1 || F > MAXF || nw != 8 + 8L * (3L * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *sdf = mu + F;
    const double *w = sdf + F;
    double bias, thr;
    memcpy(&bias, w + F, 8);
    memcpy(&thr, w + F + 1, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[MAXF], r[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 4 || k > MAXF) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        long n = (long)k;
        double tt0 = (n - 1) / 2.0, sum = 0.0, bmean = 0.0, stt = 0.0;
        for (long j = 0; j < n; j++) {
            s[j] = xi[j] * (8.0 / 255.0) - 4.0;
            sum += s[j];
        }
        bmean = sum / n;
        double num = 0.0;
        for (long j = 0; j < n; j++) {
            double tt = j - tt0;
            stt += tt * tt;
            num += tt * s[j];
        }
        double a = num / stt;
        double sr2 = 0.0, sraw = 0.0;
        for (long j = 0; j < n; j++) {
            r[j] = s[j] - (a * (j - tt0) + bmean);
            sr2 += r[j] * r[j];
            sraw += (s[j] - bmean) * (s[j] - bmean);
        }
        double sd = sqrt(sr2 / n) + 1e-6;
        double sdraw = sqrt(sraw / n) + 1e-6;
        long half = n / 2;
        double m1 = 0.0, m2 = 0.0;
        for (long j = 0; j < half; j++) m1 += r[j];
        for (long j = half; j < n; j++) m2 += r[j];
        m1 /= half; m2 /= (n - half);
        double f1 = 0.0, f3 = 0.0, f4 = 0.0, sd1 = 0.0, amd1 = 0.0;
        long zc = 0;
        long nd1 = n - 1, nd2 = n - 2;
        for (long j = 0; j < n; j++) if (fabs(r[j]) > f1) f1 = fabs(r[j]);
        f1 /= sd;
        for (long j = 0; j < nd1; j++) {
            double d1 = r[j + 1] - r[j];
            sd1 += d1 * d1;
            amd1 += fabs(d1);
            if ((r[j] > 0) != (r[j + 1] > 0)) zc++;
        }
        sd1 = sqrt(sd1 / nd1) / sd;
        for (long j = 0; j < nd2; j++) {
            double d2 = fabs(r[j + 2] - 2.0 * r[j + 1] + r[j]) / sd;
            if (d2 > f3) f3 = d2;
        }
        double f[6];
        f[0] = f1;
        f[1] = fabs(m2 - m1) / sd;
        f[2] = f3;
        f[3] = (double)zc / (double)nd1;
        f[4] = sd1;
        f[5] = sqrt(sr2 / n) / sdraw;
        double z = bias;
        for (int j = 0; j < F; j++) z += w[j] * (f[j] - mu[j]) / sdf[j];
        unsigned char out = (z >= thr) ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```