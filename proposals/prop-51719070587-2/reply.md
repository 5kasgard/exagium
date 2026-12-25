```hypothesis
Family: label-featres — hand-crafted signal-statistics features (robust median-filter residual, first/second difference energies, half-window mean/zero-crossing shifts, diff-std ratio) fed to a plain L2 logistic regression.
Why: the three injected anomaly types (spike, level shift, frequency change) each have a direct, nearly noise-free scalar signature (max median-residual; half-mean gap; half-window zc/diff-std change), whereas label-linear must learn them from raw byte lookups against random sinusoid phase/amplitude, which wastes capacity and generalizes worse. Features are computed deterministically from bytes, so training (full-batch Adam, no RNG) is byte-reproducible and inference is O(64) per item — cheaper than label-linear's 64×C table lookups.
Falsification: if dev accuracy of this family is not above label-linear (or equal with lower ns/item), the frequency-change class is presumably not captured by these statistics and the family should be dropped.
```

```python
"""label-featres: hand-crafted anomaly statistics + logistic regression for fixed 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, full-batch Adam)
Features (double, computed identically in infer.c): max/rms of median5 residual, max/rms of first diff,
rms of second diff, half-mean gap, range, std, zero crossings (total and half-gap), log ratio of diff-std halves.
Weights file: int32 magic 0x46545241, int32 NF, then float64 mu[NF], sd[NF], w[NF], b."""
import json, math, struct, sys

import numpy as np

NF = 11
MAGIC = 0x46545241
STEPS, LR, L2 = 4000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    v = [(c / 255.0) * 8.0 - 4.0 for c in b]
    n = len(v)
    s = 0.0
    for x in v:
        s += x
    mu = s / n
    r = []
    for i in range(n):
        lo, hi = (i - 2) if i >= 2 else 0, (i + 2) if i <= n - 3 else n - 1
        w = sorted(v[lo:hi + 1])
        r.append(v[i] - w[len(w) // 2])
    d1 = [v[i + 1] - v[i] for i in range(n - 1)]
    d2 = [d1[i + 1] - d1[i] for i in range(n - 2)]

    def rms(a):
        s = 0.0
        for x in a:
            s += x * x
        return math.sqrt(s / len(a))

    def sstat(a):
        s = 0.0
        for x in a:
            s += x
        m = s / len(a)
        q = 0.0
        for x in a:
            q += (x - m) * (x - m)
        return m, math.sqrt(q / len(a))

    m1 = 0.0
    for x in r:
        ax = -x if x < 0 else x
        if ax > m1:
            m1 = ax
    m2 = 0.0
    for x in d1:
        ax = -x if x < 0 else x
        if ax > m2:
            m2 = ax
    lo = v[:32]
    hi_ = v[32:]
    s1 = s2 = 0.0
    for x in lo:
        s1 += x
    for x in hi_:
        s2 += x
    gap = s2 / len(hi_) - s1 / len(lo)
    mx = mn = v[0]
    q = 0.0
    for x in v:
        if x > mx:
            mx = x
        if x < mn:
            mn = x
        q += (x - mu) * (x - mu)
    sd = math.sqrt(q / n)
    zc = [0, 0]
    for i in range(n - 1):
        if (v[i] - mu) * (v[i + 1] - mu) < 0.0:
            zc[0 if i < 32 else 1] += 1
    _, sda = sstat(d1[:32])
    _, sdb = sstat(d1[32:])
    lr = math.log((sdb if sdb > sda else sda) / (sda if sdb > sda else sdb) + 1e-12)
    return [m1, rms(r), m2, rms(d1), rms(d2), -gap if gap < 0 else gap,
            mx - mn, sd, float(zc[0] + zc[1]), float(zc[1] - zc[0] if zc[1] >= zc[0] else zc[0] - zc[1]), lr]


def main():
    json.load(open(sys.argv[1]))
    X = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = np.array([feats(r) for r in X], dtype=np.float64)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    m = np.zeros(k + 1)
    vv = np.zeros(k + 1)
    p = np.concatenate([w, [b]])
    for t in range(1, STEPS + 1):
        a = Z @ p[:k] + p[k]
        pr = 1.0 / (1.0 + np.exp(-a))
        g = np.concatenate([(pr - y) @ Z / n + L2 * p[:k], [(pr - y).mean()]])
        m = 0.9 * m + 0.1 * g
        vv = 0.999 * vv + 0.001 * g * g
        p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += p[:k].astype("<f8").tobytes() + struct.pack("<d", p[k])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featres inference: ./infer weights.bin in.rec N
 * Recomputes the 11 hand-crafted features per 64-byte window (identical double arithmetic to train.py),
 * standardizes, applies logistic regression, outputs 1 byte (0/1). Weights: magic, NF, mu, sd, w, b (float64). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11
#define MAGIC 0x46545241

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

static void feats(const unsigned char *rec, int n, double *f) {
    double v[64];
    for (int i = 0; i < n; i++) v[i] = (rec[i] / 255.0) * 8.0 - 4.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += v[i];
    double mu = s / n;
    double r[64], d1[63], d2[62];
    for (int i = 0; i < n; i++) {
        int lo = i >= 2 ? i - 2 : 0, hi = i <= n - 3 ? i + 2 : n - 1;
        double w[5]; int m = 0;
        for (int j = lo; j <= hi; j++) w[m++] = v[j];
        qsort(w, m, sizeof(double), cmpd);
        r[i] = v[i] - w[m / 2];
    }
    for (int i = 0; i < n - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < n - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double rms(double *a, int m) {
        double s = 0.0;
        for (int i = 0; i < m; i++) s += a[i] * a[i];
        return sqrt(s / m);
    }
    double m1 = 0.0;
    for (int i = 0; i < n; i++) { double ax = fabs(r[i]); if (ax > m1) m1 = ax; }
    double m2 = 0.0;
    for (int i = 0; i < n - 1; i++) { double ax = fabs(d1[i]); if (ax > m2) m2 = ax; }
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < 32; i++) s1 += v[i];
    for (int i = 32; i < n; i++) s2 += v[i];
    double gap = s2 / (n - 32) - s1 / 32;
    if (gap < 0) gap = -gap;
    double mx = v[0], mn = v[0], q = 0.0;
    for (int i = 0; i < n; i++) {
        if (v[i] > mx) mx = v[i];
        if (v[i] < mn) mn = v[i];
        q += (v[i] - mu) * (v[i] - mu);
    }
    double sd = sqrt(q / n);
    int zc[2] = {0, 0};
    for (int i = 0; i < n - 1; i++)
        if ((v[i] - mu) * (v[i + 1] - mu) < 0.0) zc[i < 32 ? 0 : 1]++;
    double da = 0.0, sa = 0.0;
    for (int i = 0; i < 32; i++) sa += d1[i];
    double ma = sa / 32;
    for (int i = 0; i < 32; i++) da += (d1[i] - ma) * (d1[i] - ma);
    da = sqrt(da / 32);
    int nb = n - 1 - 32;
    double db = 0.0, sb = 0.0;
    for (int i = 32; i < n - 1; i++) sb += d1[i];
    double mb = sb / nb;
    for (int i = 32; i < n - 1; i++) db += (d1[i] - mb) * (d1[i] - mb);
    db = sqrt(db / nb);
    double hi2 = da > db ? da : db, lo2 = da > db ? db : da;
    double lratio = log(hi2 / lo2 + 1e-12);
    f[0] = m1; f[1] = rms(r, n); f[2] = m2; f[3] = rms(d1, n - 1); f[4] = rms(d2, n - 2);
    f[5] = gap; f[6] = mx - mn; f[7] = sd;
    f[8] = (double)(zc[0] + zc[1]);
    int dz = zc[1] - zc[0]; if (dz < 0) dz = -dz;
    f[9] = (double)dz; f[10] = lratio;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != 8 + 8L * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + NF,
                 *w = sd + NF, *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        double f[NF], z = *bp;
        feats(rec, (int)k, f);
        for (int j = 0; j < NF; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        putchar(out);
        fflush(stdout);
    }
    return 0;
}
```

Wait — the contract requires output records to be 4-byte length + byte, like `put_rec` in the example. Corrected `infer.c` output block:

```c
        unsigned char out = z > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
```

Full corrected `infer.c`:

```c
/* label-featres inference: ./infer weights.bin in.rec N
 * Recomputes the 11 hand-crafted features per 64-byte window (identical double arithmetic to train.py),
 * standardizes, applies logistic regression, writes N records (4-byte LE length + 1 class byte).
 * Weights: int32 magic 0x46545241, int32 NF, then float64 mu[NF], sd[NF], w[NF], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11
#define MAGIC 0x46545241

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

static void rms(const double *a, int m, double *out) {
    double s = 0.0;
    for (int i = 0; i < m; i++) s += a[i] * a[i];
    *out = sqrt(s / m);
}

static void sstat(const double *a, int m, double *sd) {
    double s = 0.0;
    for (int i = 0; i < m; i++) s += a[i];
    double mu = s / m, q = 0.0;
    for (int i = 0; i < m; i++) q += (a[i] - mu) * (a[i] - mu);
    *sd = sqrt(q / m);
}

static void feats(const unsigned char *rec, int n, double *f) {
    double v[64], r[64], d1[63], d2[62];
    for (int i = 0; i < n; i++) v[i] = (rec[i] / 255.0) * 8.0 - 4.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += v[i];
    double mu = s / n;
    for (int i = 0; i < n; i++) {
        int lo = i >= 2 ? i - 2 : 0, hi = i <= n - 3 ? i + 2 : n - 1;
        double w[5]; int m = 0;
        for (int j = lo; j <= hi; j++) w[m++] = v[j];
        qsort(w, m, sizeof(double), cmpd);
        r[i] = v[i] - w[m / 2];
    }
    for (int i = 0; i < n - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < n - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double m1 = 0.0;
    for (int i = 0; i < n; i++) { double ax = fabs(r[i]); if (ax > m1) m1 = ax; }
    double m2 = 0.0;
    for (int i = 0; i < n - 1; i++) { double ax = fabs(d1[i]); if (ax > m2) m2 = ax; }
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < 32; i++) s1 += v[i];
    for (int i = 32; i < n; i++) s2 += v[i];
    double gap = s2 / (n - 32) - s1 / 32;
    if (gap < 0) gap = -gap;
    double mx = v[0], mn = v[0], q = 0.0;
    for (int i = 0; i < n; i++) {
        if (v[i] > mx) mx = v[i];
        if (v[i] < mn) mn = v[i];
        q += (v[i] - mu) * (v[i] - mu);
    }
    double sdv = sqrt(q / n);
    int zc[2] = {0, 0};
    for (int i = 0; i < n - 1; i++)
        if ((v[i] - mu) * (v[i + 1] - mu) < 0.0) zc[i < 32 ? 0 : 1]++;
    double sda, sdb;
    sstat(d1, 32, &sda);
    sstat(d1 + 32, n - 1 - 32, &sdb);
    double hi2 = sda > sdb ? sda : sdb, lo2 = sda > sdb ? sdb : sda;
    double lratio = log(hi2 / lo2 + 1e-12);
    double rr, r1, r2;
    rms(r, n, &rr); rms(d1, n - 1, &r1); rms(d2, n - 2, &r2);
    f[0] = m1; f[1] = rr; f[2] = m2; f[3] = r1; f[4] = r2; f[5] = gap;
    f[6] = mx - mn; f[7] = sdv;
    f[8] = (double)(zc[0] + zc[1]);
    int dz = zc[1] - zc[0]; if (dz < 0) dz = -dz;
    f[9] = (double)dz; f[10] = lratio;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != 8 + 8L * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + NF,
                 *w = sd + NF, *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        double f[NF], z = *bp;
        feats(rec, (int)k, f);
        for (int j = 0; j < NF; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```