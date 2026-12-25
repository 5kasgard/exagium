```hypothesis
Family: label-resid — a residual/shape feature detector instead of a per-byte lookup table.
Each window is decoded to floats; per-position training mean/std give residuals r_j. Nine scalar
features capture the three injected anomaly types: max/min/mean|r| and mean r (spike, level shift),
a length-8 rolling-mean excursion (mid-window level shift), max/mean |first difference|, max |second
difference| and spikiness ratio (frequency change). A single L2-regularized logistic model on the
standardized features is trained full-batch with Adam (no RNG, so byte-reproducible). The weights
file holds only per-position mean/std + feature scaler + logistic weights, so inference is O(d) with
tiny constant cost — cheaper per item than label-linear's 64xC table walk, and it should beat it on
dev because pointwise z-scores (what a linear table sees) miss frequency changes, which live in the
difference features. Failure signature: dev accuracy at or below label-linear, meaning the injected
anomalies are already fully captured by per-byte linear evidence and the shape features add nothing.
```

```python
"""label-resid: residual-shape anomaly detector for fixed-size ordinal byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Pipeline: decode bytes to floats (b * 8/255), z-score per position with training mean/std, compute 9
shape features (residual extrema, mean|r|, mean r, max/mean |first diff|, max |second diff|, length-8
rolling-mean excursion, spikiness ratio), standardize, fit binary logistic regression full-batch Adam.
Weights format: int32 magic 0x31534552, d, F, C(=2); float64 mu[d], sd[d], fm[F], fs[F], w[F], bias."""
import json, struct, sys

import numpy as np

F = 9
MAGIC = 0x31534552
STEPS, LR, L2 = 4000, 0.05, 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v, mu, sd):
    r = (v - mu) / sd
    d1 = np.diff(v, axis=1)
    n, L = r.shape
    cs = np.zeros((n, L + 1))
    np.cumsum(r, axis=1, out=cs[:, 1:])
    roll = (cs[:, 8:] - cs[:, :-8]) / 8.0
    d2 = np.diff(v, 2, axis=1)
    f1 = r.max(axis=1)
    f2 = r.min(axis=1)
    f3 = np.abs(r).mean(axis=1)
    f4 = np.abs(d1).max(axis=1)
    f5 = np.abs(d1).mean(axis=1)
    f6 = r.mean(axis=1)
    f7 = np.abs(roll).max(axis=1)
    f8 = np.abs(d2).max(axis=1)
    f9 = f4 / (f5 + 1e-9)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["classes"] == 2, "label-resid is binary"
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    v = X.astype(np.float64) * (8.0 / 255.0)
    mu = v.mean(axis=0)
    sd = v.std(axis=0)
    sd[sd < 1e-12] = 1.0
    raw = features(v, mu, sd)
    fm = raw.mean(axis=0)
    fs = raw.std(axis=0)
    fs[fs < 1e-12] = 1.0
    zf = (raw - fm) / fs
    Z = np.concatenate([zf, np.ones((n, 1))], axis=1)
    w = np.zeros(F + 1)
    m = np.zeros(F + 1)
    s2 = np.zeros(F + 1)
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / n
        g[:-1] += L2 * w[:-1]
        m = 0.9 * m + 0.1 * g
        s2 = 0.999 * s2 + 0.001 * g * g
        w -= LR * (m / (1.0 - 0.9 ** t)) / (np.sqrt(s2 / (1.0 - 0.999 ** t)) + 1e-8)
    wf, bias = w[:-1], w[-1]
    out = struct.pack("<4i", MAGIC, d, F, 2)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += fm.astype("<f8").tobytes() + fs.astype("<f8").tobytes()
    out += wf.astype("<f8").tobytes() + struct.pack("<d", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads float64 per-position mean/std, feature scaler and logistic weights; recomputes the same
 * residual-shape features in double and emits one byte per record (1 = anomaly). Ties/negatives -> 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 9
#define MAGIC 0x31534552

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? (size_t)*n : 1);
    if (fread(b, 1, (size_t)*n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, hf, c;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&hf, wb + 8, 4); memcpy(&c, wb + 12, 4);
    if (mg != MAGIC || hf != F || c != 2 || d < 9) { fprintf(stderr, "bad weights header\n"); return 3; }
    long dbl = (long)d * 2 + F * 2 + F + 1;
    if (nw != 16 + 8L * dbl) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + d;
    const double *fm = sd + d;
    const double *fs = fm + F;
    const double *w  = fs + F;
    double bias;
    memcpy(&bias, w + F, sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char hdr[4];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double r[64], cs[65];
        cs[0] = 0.0;
        double csum = 0.0;
        double sa = 0.0, sr = 0.0;
        double maxr = -1e300, minr = 1e300, maxd1 = 0.0, sumd1 = 0.0, maxd2 = 0.0, maxroll = 0.0;
        for (int j = 0; j < d; j++) {
            double v = (double)xi[j] * (8.0 / 255.0);
            r[j] = (v - mu[j]) / sd[j];
            csum += r[j];
            cs[j + 1] = csum;
            if (r[j] > maxr) maxr = r[j];
            if (r[j] < minr) minr = r[j];
            sa += (r[j] > 0.0 ? r[j] : -r[j]);
            sr += r[j];
        }
        for (int j = 0; j + 1 < d; j++) {
            double v0 = (double)xi[j] * (8.0 / 255.0), v1 = (double)xi[j + 1] * (8.0 / 255.0);
            double a = v1 - v0; if (a < 0.0) a = -a;
            if (a > maxd1) maxd1 = a;
            sumd1 += a;
        }
        for (int j = 0; j + 2 < d; j++) {
            double a = (double)xi[j + 2] - 2.0 * (double)xi[j + 1] + (double)xi[j];
            if (a < 0.0) a = -a;
            if (a > maxd2) maxd2 = a;
        }
        for (int j = 0; j + 8 <= d; j++) {
            double m = (cs[j + 8] - cs[j]) / 8.0;
            if (m < 0.0) m = -m;
            if (m > maxroll) maxroll = m;
        }
        double meanabsr = sa / (double)d;
        double meand1 = sumd1 / (double)(d - 1);
        double f[F] = {maxr, minr, meanabsr, maxd1, meand1, sr / (double)d,
                       maxroll, maxd2, maxd1 / (meand1 + 1e-9)};
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * ((f[j] - fm[j]) / fs[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        hdr[0] = 1; hdr[1] = 0; hdr[2] = 0; hdr[3] = 0;
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```