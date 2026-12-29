```hypothesis
Family: label-resid — a hand-built "smooth-sinusoid residual" feature extractor plus a trained logistic head, exported as a tiny weight file.
Why it should work: normal windows are a slow sinusoid plus noise, so fitting a per-window quadratic and looking at the residuals isolates exactly the three injected anomaly types: a single-sample spike gives a huge max |r| and outliers >3 robust sds; a level shift gives a big first-half/second-half residual-mean difference; a frequency change leaves a correlated, high-variance oscillating residual and inflates robust spread. Nine standardized features (max|r|, outlier count, half-mean gap, lag-1 autocorr, diff energy, MAD, max/MAD, |slope|, |curvature|) fed to logistic regression should beat the per-byte table-linear model, which must learn the waveform shape from raw bytes. If dev accuracy is at or below label-linear, the residual features are not capturing the injected anomaly types and the family fails.
Cost: ~O(64) arithmetic per item, no big table walk — competitive with label-linear at much smaller weights.
```

```python
"""label-resid: residual-feature anomaly detector for fixed-size ordinal byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per window: dequantize bytes to floats, fit a quadratic trend by least squares (closed-form normal
equations), compute 9 residual features (max|r|, outlier count vs robust sd, first/second-half mean
gap, lag-1 autocorrelation, first-difference energy, robust sd (MAD), max|r|/MAD, |slope|, |curvature|),
z-score with training statistics, and train a logistic head with Adam (fixed seed).
Weights file: int32 magic 0x46525331 ('FRS1'), d, F; then float32 mu[F], inv_sd[F], w[F], bias."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, BATCH, L2 = 1, 200, 0.05, 64, 1e-4
MAGIC = 0x46525331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, d) uint8 -> (n, 9) float64 residual features."""
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    t2 = t * t
    S2, S4 = t2.sum(), (t2 * t2).sum()
    b0 = x.sum(1)
    b1 = (x * t).sum(1)
    b2 = (x * t2).sum(1)
    det = d * S4 - S2 * S2
    c0 = (S4 * b0 - S2 * b2) / det
    c1 = b1 / S2
    c2 = (d * b2 - S2 * b0) / det
    r = x - (c0 + c1 * t + c2 * t2)[:, None]
    med = np.median(r, axis=1)
    mad = np.median(np.abs(r - med[:, None]), axis=1) * 1.4826 + 1e-6
    return np.stack([
        np.abs(r).max(1),
        (np.abs(r) > 3.0 * mad[:, None]).sum(1).astype(np.float64),
        np.abs(r[:, :d // 2].mean(1) - r[:, d // 2:].mean(1)),
        (r[:, :-1] * r[:, 1:]).sum(1) / (d - 1) / (r.var(1) + 1e-9),
        (np.diff(r, axis=1) ** 2).mean(1),
        mad,
        np.abs(r).max(1) / mad,
        np.abs(c1),
        np.abs(c2),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Ftr = features(X)
    mu = Ftr.mean(0)
    sd = Ftr.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (Ftr - mu) / sd
    n, F = Z.shape
    rng = np.random.default_rng(SEED)
    w = np.zeros(F)
    b = 0.0
    m = np.zeros(F)
    v = np.zeros(F)
    mb = vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
            g = p - yy
            gw = z.T @ g / len(yy) + L2 * w
            gb = g.mean()
            t += 1
            m = 0.9 * m + 0.1 * gw
            v = 0.999 * v + 0.001 * gw * gw
            w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, F)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes 9 quadratic-residual features per record, applies a
 * z-score + linear head, writes N one-byte records (1 = anomaly). Weights file (train.py):
 * int32 magic 0x46525331, d, F; float32 mu[F], inv_sd[F], w[F], bias. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static double median(double *a, int n) { /* a is scratch, n even */
    qsort(a, n, sizeof(double), cmpd);
    return 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x52 || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (d < 4 || F < 1 || F > MAXF || nw != 12L + 4L * (3L * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *inv = mu + F, *w = inv + F;
    float bf; memcpy(&bf, wb + 12 + 4L * (3L * F), 4);
    double bias = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xs[MAXF], r[MAXF], ab[MAXF], t2[MAXF];
    int dd = (int)d;
    for (int i = 0; i < dd; i++) { double t = i - (dd - 1) / 2.0; t2[i] = t * t; }
    double S2 = 0, S4 = 0;
    for (int i = 0; i < dd; i++) { S2 += t2[i]; S4 += t2[i] * t2[i]; }
    double det = dd * S4 - S2 * S2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != dd) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, dd); return 3; }
        for (int j = 0; j < dd; j++) xs[j] = xi[j] / 255.0 * 8.0 - 4.0;
        double b0 = 0, b1 = 0, b2 = 0;
        for (int j = 0; j < dd; j++) { b0 += xs[j]; b1 += xs[j] * (t2[j] > 0 ? 1 : -1) * 0; }
        /* recompute properly: b1 uses t, need sign; store t implicitly */
        double t1[MAXF];
        for (int j = 0; j < dd; j++) t1[j] = j - (dd - 1) / 2.0;
        b0 = b1 = b2 = 0;
        for (int j = 0; j < dd; j++) { b0 += xs[j]; b1 += xs[j] * t1[j]; b2 += xs[j] * t2[j]; }
        double c0 = (S4 * b0 - S2 * b2) / det, c1 = b1 / S2, c2 = (dd * b2 - S2 * b0) / det;
        double mr = 0, var = 0, de = 0;
        for (int j = 0; j < dd; j++) {
            r[j] = xs[j] - (c0 + c1 * t1[j] + c2 * t2[j]);
            mr += r[j]; ab[j] = r[j] < 0 ? -r[j] : r[j];
        }
        mr /= dd;
        for (int j = 0; j < dd; j++) var += (r[j] - mr) * (r[j] - mr);
        var /= dd;
        for (int j = 0; j + 1 < dd; j++) { double df = r[j + 1] - r[j]; de += df * df; }
        de /= dd - 1;
        double med = median(ab, dd); /* note: ab sorted in place */
        double madd = 0;
        double *ab2 = malloc(sizeof(double) * dd);
        for (int j = 0; j < dd; j++) { ab2[j] = r[j] - med; if (ab2[j] < 0) ab2[j] = -ab2[j]; }
        madd = median(ab2, dd) * 1.4826 + 1e-6;
        free(ab2);
        /* redo abs(r) since ab was sorted destructively */
        double maxr = 0;
        int cnt = 0;
        for (int j = 0; j < dd; j++) {
            double a = r[j] < 0 ? -r[j] : r[j];
            if (a > maxr) maxr = a;
            if (a > 3.0 * madd) cnt++;
        }
        double m1 = 0, m2 = 0;
        for (int j = 0; j < dd / 2; j++) m1 += r[j];
        for (int j = dd / 2; j < dd; j++) m2 += r[j];
        m1 /= dd / 2; m2 /= dd - dd / 2;
        double ac = 0;
        for (int j = 0; j + 1 < dd; j++) ac += r[j] * r[j + 1];
        ac = ac / (dd - 1) / (var + 1e-9);
        double f[9] = {maxr, (double)cnt, m1 - m2 < 0 ? -(m1 - m2) : m1 - m2,
                       ac, de, madd, maxr / madd,
                       c1 < 0 ? -c1 : c1, c2 < 0 ? -c2 : c2};
        double s = bias;
        for (int j = 0; j < F; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) * (double)inv[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```