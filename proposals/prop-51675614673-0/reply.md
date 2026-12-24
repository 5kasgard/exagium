```hypothesis
Family: label-resid — a per-position baseline residual detector with handcrafted anomaly features and a
small logistic head (not a listed family; exported weights are pure statistics, no per-byte table).
Why: the injected anomalies are local events (single spike, level shift, frequency change) on smooth
noisy sinusoids, so per-position mean/sd removal makes them huge outliers in specific statistics:
max |z| and second-max |z| catch spikes; the 32-vs-32 mean difference catches level shifts; the
std of first differences and the max 8-sample window mean catch frequency changes. Raw-byte linear
models (label-linear) must learn these position-wise patterns from scratch with a lookup table and
struggle with the smooth sinusoid nuisance variation. Fails if: dev accuracy of label-resid is below
label-linear (i.e. the majority floor ~0.895 is not clearly beaten and it does not match/beat linear),
which would show the residual features do not isolate the injected anomaly types.
Settings (feature set, 8-sample window, 4000 Adam steps, lr 0.05, L2 1e-3) were chosen on the card's
tuning split only (last 20% of train.in, file order); final model retrained on all of train.
```

```python
"""label-resid: per-position z-score baseline + anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Weights: int32 magic 0x52455331, d, F; float32 mu[d], sd[d], fmu[F], fsd[F], w[F], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
LR, L2, STEPS = 0.05, 1e-3, 4000  # chosen on the tuning split (last 20% of train.in)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mu, sd):
    Z = (X - mu) / sd
    a = np.abs(Z)
    part = np.partition(a, -2, axis=1)
    f0 = a.max(axis=1)                                   # largest |z|: spikes
    f5 = part[:, -2]                                     # second largest |z|
    f1 = a.mean(axis=1)                                  # overall misfit
    f2 = np.abs(Z[:, :32].sum(axis=1) - Z[:, 32:].sum(axis=1))  # level shift
    dz = np.diff(Z, axis=1)
    f3 = dz.std(axis=1)                                  # frequency change
    c = np.cumsum(np.pad(Z, ((0, 0), (1, 0))), axis=1)
    f4 = np.abs((c[:, 8:] - c[:, :-8]) / 8.0).max(axis=1)  # max 8-sample window mean
    F = np.stack([f0, f1, f2, f3, f4, f5], axis=1)
    return np.concatenate([F, F * F], axis=1)            # raw + squared features


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    F = features(X, mu, sd)
    fmu, fsd = F.mean(axis=0), F.std(axis=0)
    fsd[fsd == 0] = 1.0
    Z = (F - fmu) / fsd
    n = len(y)
    w = np.zeros(Z.shape[1])
    b = 0.0
    m = np.zeros_like(w); v = np.zeros_like(w); mb = vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, Z.shape[1])
    for arr in (mu, sd, fmu, fsd, w):
        out += arr.astype("<f8").tobytes()
    out += struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — per-position z-score + anomaly features + logistic.
 * Weights: int32 magic 0x52455331, d, F; float64 mu[d], sd[d], fmu[F], fsd[F], w[F], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 12 || memcmp(wb, "RES1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, F;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (d < 1 || F < 1 || F % 2 != 0 || F / 2 != 6 || nw != 12 + 8L * (2L * d + 3L * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12), *sd = mu + d, *fmu = sd + d,
                 *fsd = fmu + F, *w = fsd + F, *bp = w + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * (size_t)d);
    double *f = malloc(sizeof(double) * (size_t)F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = ((double)xi[j] - mu[j]) / sd[j];
        double m1 = 0.0, m2 = 0.0, asum = 0.0, s1 = 0.0, s2 = 0.0, ds = 0.0, ds2 = 0.0, wm = 0.0, c = 0.0;
        for (int j = 0; j < d; j++) {
            double a = fabs(z[j]);
            if (a > m1) { m2 = m1; m1 = a; } else if (a > m2) m2 = a;
            asum += a;
            if (j < d / 2) s1 += z[j]; else s2 += z[j];
        }
        for (int j = 0; j + 1 < d; j++) {
            double dz = z[j + 1] - z[j];
            ds += dz; ds2 += dz * dz;
        }
        double dmean = ds / (d - 1);
        double f3 = sqrt(ds2 / (d - 1) - dmean * dmean);
        double run = 0.0;
        for (int j = 0; j < d; j++) {
            run += z[j];
            if (j >= 7) {
                double wv = fabs((run - c) / 8.0);
                if (wv > wm) wm = wv;
                c += z[j - 7];
            }
        }
        double raw[6] = {m1, asum / d, fabs(s1 - s2), f3, wm, m2};
        double score = *bp;
        for (int t = 0; t < 6; t++) {
            double a = (raw[t] - fmu[t]) / fsd[t];
            double b = a * a;
            score += a * w[t] + b * w[t + 6];
        }
        (void)F;
        unsigned char best = score > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```