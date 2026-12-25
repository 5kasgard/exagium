```hypothesis
Family: "residual-dft-logit" — a fixed feature extractor plus logistic regression, unlike any existing family
(no learned tables, trees, or n-grams). Each 64-sample window is unquantized to volts, the mean and the 16
lowest DFT harmonics are subtracted, and the model sees interpretable physical features: mean, signal std,
per-harmonic amplitudes, residual std, max |residual|, max |first diff|, max |second diff| (21 features).
A single injected spike gives a huge max-|residual|/max-|diff|; a level shift inflates residual std and diffs;
a frequency change shifts amplitude across harmonics. A class-weighted logistic head handles the ~10% imbalance.
If it fails to beat label-linear on dev (accuracy not higher) and is not cheaper per item, the hypothesis is refuted.
Cost should be low: ~1000 flops/item after startup, no per-item table lookups beyond 64 bytes.
Determinism: no RNG anywhere in training (full-batch Adam on a closed-form feature matrix).
```

```python
"""Residual-DFT logistic classifier for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin
Features per 64-byte window: mean, std, amplitudes of DFT harmonics 1..16 after de-meaning,
residual std and max |residual| after subtracting those harmonics, max |d1|, max |d2|.
Class-weighted full-batch Adam logistic regression, no RNG (deterministic by construction).
Weights file: int32 magic 0x414E4C31, int32 NF, then float32 mean[NF], sd[NF], w[NF], bias."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x414E4C31
HARM = 16
LR, STEPS, L2 = 0.05, 3000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    z = (X.astype(np.float64) / 255.0) * 8.0 - 4.0
    n, d = z.shape
    t = np.arange(d, dtype=np.float64)
    mu = z.mean(axis=1, keepdims=True)
    amp = np.zeros((n, HARM))
    fit = np.zeros((n, d))
    for c in range(1, HARM + 1):
        ang = 2.0 * math.pi * c * t / d
        pc = ((z - mu) * np.cos(ang)).sum(axis=1) * 2.0 / d
        ps = ((z - mu) * np.sin(ang)).sum(axis=1) * 2.0 / d
        amp[:, c - 1] = np.hypot(pc, ps)
        fit += pc[:, None] * np.cos(ang) + ps[:, None] * np.sin(ang)
    r = (z - mu) - fit
    d1 = np.abs(np.diff(z, axis=1)).max(axis=1)
    d2 = np.abs(np.diff(z, 2, axis=1)).max(axis=1)
    cols = [mu[:, 0], z.std(axis=1), amp, r.std(axis=1), np.abs(r).max(axis=1), d1, d2]
    return np.column_stack([c if c.ndim > 1 else c[:, None] for c in cols])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n, nf = F.shape
    fm, fs = F.mean(axis=0), F.std(axis=0)
    fs[fs == 0] = 1.0
    Z = (F - fm) / fs
    Z = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(nf + 1)
    cw = np.where(y > 0, (n - y.sum()) / max(y.sum(), 1.0), 1.0)
    m = np.zeros(nf + 1)
    v = np.zeros(nf + 1)
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ ((p - y) * cw) / n + L2 * np.concatenate([w[:-1], [0.0]])
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, nf)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-DFT logistic classifier: ./infer weights.bin in.rec N
 * Weight format (all little-endian): int32 magic 0x414E4C31, int32 NF,
 * float32 fm[NF], float32 fs[NF], float32 w[NF+1] (last = bias).
 * Output per record: one byte, the predicted class (1 = anomaly). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HARM 16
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

static double cs[HARM][D], sn[HARM][D];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    for (int c = 1; c <= HARM; c++)
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * c * t / D;
            cs[c - 1][t] = cos(a); sn[c - 1][t] = sin(a);
        }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x414E4C31 || nf != 2 + HARM + 5 ||
        nw != (long)8 + 4L * (2 * nf + nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fm = (const float *)(wb + 8), *fs = fm + nf, *w = fs + nf;
    double wi[64]; int NF = nf;
    for (int i = 0; i < NF + 1; i++) wi[i] = w[i];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double z[D], mean = 0, sq = 0;
        for (int t = 0; t < D; t++) { z[t] = (xi[t] / 255.0) * 8.0 - 4.0; mean += z[t]; }
        mean /= D;
        double amp[HARM], fit[D];
        for (int t = 0; t < D; t++) fit[t] = 0;
        for (int c = 1; c <= HARM; c++) {
            double pc = 0, ps = 0;
            for (int t = 0; t < D; t++) {
                double d0 = z[t] - mean;
                pc += d0 * cs[c - 1][t]; ps += d0 * sn[c - 1][t];
            }
            pc *= 2.0 / D; ps *= 2.0 / D;
            amp[c - 1] = sqrt(pc * pc + ps * ps);
            for (int t = 0; t < D; t++) fit[t] += pc * cs[c - 1][t] + ps * sn[c - 1][t];
        }
        double rstd = 0, rmax = 0, d1max = 0, d2max = 0;
        for (int t = 0; t < D; t++) {
            double r = (z[t] - mean) - fit[t];
            sq += r * r;
            double ar = fabs(r); if (ar > rmax) rmax = ar;
        }
        rstd = sqrt(sq / D);
        for (int t = 0; t + 1 < D; t++) {
            double a1 = fabs(z[t + 1] - z[t]); if (a1 > d1max) d1max = a1;
            if (t + 2 < D) {
                double a2 = fabs(z[t + 2] - 2.0 * z[t + 1] + z[t]);
                if (a2 > d2max) d2max = a2;
            }
        }
        double f[64]; int j = 0;
        f[j++] = mean; f[j++] = rstd;
        for (int c = 0; c < HARM; c++) f[j++] = amp[c];
        f[j++] = rstd; f[j++] = rmax; f[j++] = d1max; f[j++] = d2max;
        double s = wi[NF];
        for (int q = 0; q < NF; q++) {
            double sd = fs[q] > 0 ? fs[q] : 1.0f;
            s += wi[q] * ((f[q] - fm[q]) / sd);
        }
        double p = 1.0 / (1.0 + exp(-s));
        unsigned char out = p >= 0.5 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```