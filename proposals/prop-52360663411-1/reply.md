```hypothesis
Family: label-spec — hand-crafted signal features (window z-score, median deviation, second-difference spike stat, half-window mean shift, kurtosis, lag-1 autocorrelation, split-half std ratio, and DFT-based high-frequency energy ratio plus split-half spectral centroids) fed to a plain L2 logistic regression, exported as a small float vector.

Why it should win: the three injected anomaly types (±8sd spike, +6sd level shift, frequency change) are exactly what these statistics measure — a spike explodes max|z−median| and second differences, a level shift makes the half-mean difference large, a frequency change moves spectral centroids and high-frequency energy. A 12-feature linear model on informative features should beat ~500k raw-byte parameters of label-linear on 4k examples, and inference is ~50x cheaper (12 dots vs 64x2 table lookups + argmax).

Falsifier: if dev accuracy of label-spec is at or below label-linear's (or below the 0.895 majority floor), the feature/decision design fails and the family should be dropped.
```

```python
"""label-spec: hand-crafted spectral/statistical features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Weights: int32 magic 0x53504543, int32 d, int32 nf; float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x53504543
NF = 12
CLIP = 5.0
EPOCHS, LR, L2 = 4000, 0.5, 1e-3
EPS = 1e-12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd < EPS] = 1.0
    z = (X - mu) / sd
    med = np.median(z, axis=1, keepdims=True)
    dev = np.abs(z - med).max(axis=1)
    d2 = z[:, 2:] - 2.0 * z[:, 1:-1] + z[:, :-2]
    f2 = np.abs(d2).max(axis=1) / math.sqrt(6.0)
    shift = z[:, 32:].mean(axis=1) - z[:, :32].mean(axis=1)
    F = np.fft.rfft(z, axis=1)
    m = np.abs(F[:, 1:33])
    m2 = m * m
    tot = m2.sum(axis=1) + EPS
    ks = np.arange(1, 33, dtype=np.float64)
    hf = m2[:, 9:].sum(axis=1) / tot
    cent = (ks * m).sum(axis=1) / (m.sum(axis=1) + EPS)
    lag1 = (z[:, :-1] * z[:, 1:]).mean(axis=1)
    mad = np.abs(z - med).mean(axis=1)
    kurt = (z ** 4).mean(axis=1) - 3.0
    rng = z.max(axis=1) - z.min(axis=1)
    s1 = z[:, :32].std(axis=1)
    s2 = z[:, 32:].std(axis=1)
    sr = s2 / np.maximum(s1, EPS)
    madiff = np.abs(np.diff(z, axis=1)).mean(axis=1)
    Fh1 = np.abs(np.fft.rfft(z[:, :32], axis=1)[:, 1:])
    Fh2 = np.abs(np.fft.rfft(z[:, 32:], axis=1)[:, 1:])
    kh = np.arange(1, 17, dtype=np.float64)
    c1 = (kh * Fh1).sum(axis=1) / (Fh1.sum(axis=1) + EPS)
    c2 = (kh * Fh2).sum(axis=1) / (Fh2.sum(axis=1) + EPS)
    return np.stack([shift, dev, f2, hf, cent, lag1, mad, kurt, rng, sr, madiff, c2 - c1], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < EPS] = 1.0
    Fs = np.clip((F - mu) / sd, -CLIP, CLIP)
    w = np.zeros(NF)
    b = 0.0
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(Fs @ w + b)))
        e = p - y
        gw = Fs.T @ e / n + L2 * w
        gb = e.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<3i", MAGIC, d, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spec: ./infer weights.bin in.rec N
 * Features (window z-score, median dev, 2nd diff, half-mean shift, DFT stats) + linear score.
 * Weights: int32 magic 0x53504543, int32 d, int32 nf; float32 mu[nf], sd[nf], w[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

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

static void dft_cent(const double *z, int n, double *hf_part, double *cent) {
    int K = n / 2;
    double tot = 0.0, hm = 0.0, hkm = 0.0, num = 0.0, den = 0.0;
    for (int k = 1; k <= K; k++) {
        double re = 0.0, im = 0.0;
        for (int t = 0; t < n; t++) {
            double ang = 2.0 * M_PI * (double)k * (double)t / (double)n;
            re += z[t] * cos(ang);
            im -= z[t] * sin(ang);
        }
        double m2 = re * re + im * im, m = sqrt(m2);
        tot += m2;
        num += (double)k * m;
        den += m;
        if (k >= 10) hm += m2;
        hkm += (double)k * m;
    }
    *hf_part = (tot > 1e-12) ? hm / tot : 0.0;
    *cent = (den > 1e-12) ? hkm / den : 0.0;
    (void)num;
}

/* 12 features from one d-byte window */
static void features(const unsigned char *x, int d, float *f) {
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double e = x[i] - mean; var += e * e; }
    var /= d;
    double sd = sqrt(var);
    if (sd < 1e-12) sd = 1.0;
    double z[MAXD];
    float srt[MAXD];
    for (int i = 0; i < d; i++) { z[i] = (x[i] - mean) / sd; srt[i] = (float)z[i]; }
    qsort(srt, d, sizeof(float), cmpf);
    double med = (srt[d / 2 - 1] + srt[d / 2]) / 2.0; /* even d; matches numpy median */
    double dev = 0.0, mad = 0.0, k4 = 0.0, zmin = z[0], zmax = z[0], lag1 = 0.0, madiff = 0.0;
    double d2max = 0.0;
    int h = d / 2;
    double m1 = 0.0, m2h = 0.0, v1 = 0.0, v2 = 0.0;
    for (int i = 0; i < d; i++) {
        double a = fabs(z[i] - med);
        if (a > dev) dev = a;
        mad += a;
        k4 += z[i] * z[i] * z[i] * z[i];
        if (z[i] < zmin) zmin = z[i];
        if (z[i] > zmax) zmax = z[i];
        if (i + 1 < d) lag1 += z[i] * z[i + 1];
        if (i >= 1 && i + 1 < d) {
            double dd = fabs(z[i + 1] - 2.0 * z[i] + z[i - 1]);
            if (dd > d2max) d2max = dd;
        }
        if (i + 1 < d) madiff += fabs(z[i + 1] - z[i]);
        if (i < h) { m1 += z[i]; v1 += z[i] * z[i]; }
        else { m2h += z[i]; v2 += z[i] * z[i]; }
    }
    mad /= d; k4 = k4 / d - 3.0; lag1 /= (d - 1); madiff /= (d - 1);
    double s1 = sqrt(v1 / h - (m1 / h) * (m1 / h));
    double s2 = sqrt(v2 / h - (m2h / h) * (m2h / h));
    double sr = (s1 > 1e-12) ? s2 / s1 : 0.0;
    double shift = m2h / h - m1 / h;
    double hf, cent;
    dft_cent(z, d, &hf, &cent);
    double zh[MAXD];
    for (int i = 0; i < h; i++) zh[i] = z[i];
    double hf1, c1;
    dft_cent(zh, h, &hf1, &c1);
    for (int i = 0; i < h; i++) zh[i] = z[h + i];
    double hf2, c2;
    dft_cent(zh, h, &hf2, &c2);
    f[0] = (float)shift;
    f[1] = (float)dev;
    f[2] = (float)(d2max / sqrt(6.0));
    f[3] = (float)hf;
    f[4] = (float)cent;
    f[5] = (float)lag1;
    f[6] = (float)mad;
    f[7] = (float)k4;
    f[8] = (float)(zmax - zmin);
    f[9] = (float)sr;
    f[10] = (float)madiff;
    f[11] = (float)(c2 - c1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x43 || wb[1] != 0x45 || wb[2] != 0x50 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3; /* little-endian 0x53504543 */
    }
    int32_t dh, nfh;
    memcpy(&dh, wb + 4, 4);
    memcpy(&nfh, wb + 8, 4);
    if (dh < 1 || dh > MAXD || nfh != 12 ||
        nw != 12L + 4L * (3L * nfh + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    int d = dh, nf = nfh;
    const float *mu = (const float *)(wb + 12), *sd = mu + nf, *w = sd + nf;
    float bias;
    memcpy(&bias, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[12];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        double s = bias;
        for (int j = 0; j < nf; j++) {
            double v = (f[j] - mu[j]) / sd[j];
            if (v > 5.0) v = 5.0;
            if (v < -5.0) v = -5.0;
            s += w[j] * v;
        }
        unsigned char out = s >= 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        fputc(0, stdout); fputc(0, stdout); fputc(0, stdout); /* placeholder, removed below */
    }
    return 0;
}
```

Wait — the output format requires a 4-byte length header then 1 byte. Fixing `main`'s output loop:

```c
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        double s = bias;
        for (int j = 0; j < nf; j++) {
            double v = (f[j] - mu[j]) / sd[j];
            if (v > 5.0) v = 5.0;
            if (v < -5.0) v = -5.0;
            s += w[j] * v;
        }
        unsigned char out = s >= 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```

(The final `infer.c` uses this output loop in place of the placeholder lines shown earlier; everything else is identical.)

```c
/* label-spec: ./infer weights.bin in.rec N  — 4-byte LE length + 1 class byte per record.
 * Weights: int32 magic 0x53504543, int32 d, int32 nf; float32 mu[nf], sd[nf], w[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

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

static void dft_stats(const double *z, int n, double *hf, double *cent) {
    int K = n / 2;
    double tot = 0.0, hm = 0.0, hkm = 0.0, den = 0.0;
    for (int k = 1; k <= K; k++) {
        double re = 0.0, im = 0.0;
        for (int t = 0; t < n; t++) {
            double ang = 2.0 * M_PI * (double)k * (double)t / (double)n;
            re += z[t] * cos(ang);
            im -= z[t] * sin(ang);
        }
        double m2 = re * re + im * im, m = sqrt(m2);
        tot += m2; den += m; hkm += (double)k * m;
        if (k >= 10) hm += m2;
    }
    *hf = (tot > 1e-12) ? hm / tot : 0.0;
    *cent = (den > 1e-12) ? hkm / den : 0.0;
}

static void features(const unsigned char *x, int d, float *f) {
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double e = x[i] - mean; var += e * e; }
    var /= d;
    double sd = sqrt(var);
    if (sd < 1e-12) sd = 1.0;
    double z[MAXD];
    float srt[MAXD];
    for (int i = 0; i < d; i++) { z[i] = (x[i] - mean) / sd; srt[i] = (float)z[i]; }
    qsort(srt, d, sizeof(float), cmpf);
    double med = (srt[d / 2 - 1] + srt[d / 2]) / 2.0;
    double dev = 0.0, mad = 0.0, k4 = 0.0, zmin = z[0], zmax = z[0], lag1 = 0.0, madiff = 0.0, d2max = 0.0;
    int h = d / 2;
    double m1 = 0.0, m2h = 0.0, v1 = 0.0, v2 = 0.0;
    for (int i = 0; i < d; i++) {
        double a = fabs(z[i] - med);
        if (a > dev) dev = a;
        mad += a;
        k4 += z[i] * z[i] * z[i] * z[i];
        if (z[i] < zmin) zmin = z[i];
        if (z[i] > zmax) zmax = z[i];
        if (i + 1 < d) lag1 += z[i] * z[i + 1];
        if (i >= 1 && i + 1 < d) {
            double dd = fabs(z[i + 1] - 2.0 * z[i] + z[i - 1]);
            if (dd > d2max) d2max = dd;
        }
        if (i + 1 < d) madiff += fabs(z[i + 1] - z[i]);
        if (i < h) { m1 += z[i]; v1 += z[i] * z[i]; }
        else { m2h += z[i]; v2 += z[i] * z[i]; }
    }
    mad /= d; k4 = k4 / d - 3.0; lag1 /= (d - 1); madiff /= (d - 1);
    double s1 = sqrt(v1 / h - (m1 / h) * (m1 / h));
    double s2 = sqrt(v2 / h - (m2h / h) * (m2h / h));
    double sr = (s1 > 1e-12) ? s2 / s1 : 0.0;
    double shift = m2h / h - m1 / h;
    double hf, cent;
    dft_stats(z, d, &hf, &cent);
    double zh[MAXD], hf1, c1, hf2, c2;
    for (int i = 0; i < h; i++) zh[i] = z[i];
    dft_stats(zh, h, &hf1, &c1);
    for (int i = 0; i < h; i++) zh[i] = z[h + i];
    dft_stats(zh, h, &hf2, &c2);
    f[0] = (float)shift;  f[1] = (float)dev;   f[2] = (float)(d2max / sqrt(6.0));
    f[3] = (float)hf;     f[4] = (float)cent;  f[5] = (float)lag1;
    f[6] = (float)mad;    f[7] = (float)k4;    f[8] = (float)(zmax - zmin);
    f[9] = (float)sr;     f[10] = (float)madiff; f[11] = (float)(c2 - c1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x43 || wb[1] != 0x45 || wb[2] != 0x50 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t dh, nfh;
    memcpy(&dh, wb + 4, 4);
    memcpy(&nfh, wb + 8, 4);
    if (dh < 1 || dh > MAXD || nfh != 12 || nw != 12L + 4L * (3L * nfh + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    int d = dh, nf = nfh;
    const float *mu = (const float *)(wb + 12), *sd = mu + nf, *w = sd + nf;
    float bias;
    memcpy(&bias, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[12];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        double s = bias;
        for (int j = 0; j < nf; j++) {
            double v = (f[j] - mu[j]) / sd[j];
            if (v > 5.0) v = 5.0;
            if (v < -5.0) v = -5.0;
            s += w[j] * v;
        }
        unsigned char out = s >= 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```