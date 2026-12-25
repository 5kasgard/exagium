```hypothesis
Family: label-handfeat — feature extraction + logistic head for anomaly windows.
Noisy sinusoids with injected anomalies (spike, level shift, frequency change) are far better
separated by robust descriptive features (max deviation from median, second differences,
half-window mean shift, per-block zero-crossing counts, half-window DFT magnitude differences)
than by a raw-byte linear table, which must spend capacity learning sinusoid shape before it can
see deviations. Features are computed identically in numpy (train) and C (infer) in double, so
the byte-trained weights transfer exactly; inference is O(d) with a few trig calls, cheaper per
item than the 64x256xW table walk. Failure mode: if the checker's anomalies are subtle enough
that handcrafted features miss them, dev accuracy will fall below label-linear, which would
show the feature set (not the model class) is the problem.
```

```python
"""label-handfeat: handcrafted anomaly features + logistic head for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (float64, computed identically in infer.c): median-deviation spike score, max |first|
and |second| difference, half-window mean shift, per-16-sample zero-crossing counts (4),
half-window DFT magnitude differences at f=1..4, full-window DFT magnitudes at f=1..6, plus
squares of the first four. Standardized; Adam full-batch logistic, class-weighted positives.
weights.bin: int32 magic 0x46424631, int32 nf, float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

NF_RAW = 18
SQUARES = (0, 1, 2, 3)
LR, STEPS, L2, PW = 0.05, 4000, 1e-3, 4.0
MAGIC = 0x46424631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    med = np.median(X, axis=1)
    f = np.empty((n, NF_RAW))
    dev = np.abs(X - med[:, None])
    f[:, 0] = dev.max(axis=1)
    f[:, 1] = np.abs(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]).max(axis=1)
    f[:, 2] = np.abs(np.diff(X, axis=1)).max(axis=1)
    f[:, 3] = np.abs(X[:, d // 2:].mean(axis=1) - X[:, :d // 2].mean(axis=1))
    zc = X - X.mean(axis=1, keepdims=True)
    for b in range(4):
        s = zc[:, 16 * b:16 * b + 16]
        f[:, 4 + b] = (s[:, :-1] * s[:, 1:] < 0).sum(axis=1)
    idx = np.arange(32)
    h1, h2 = X[:, :32], X[:, 32:]
    for i, fr in enumerate((1, 2, 3, 4)):
        ang = 2 * math.pi * fr * idx / 32.0
        c, s = np.cos(ang), np.sin(ang)
        m1 = np.hypot((h1 * c).sum(1), (h1 * s).sum(1))
        m2 = np.hypot((h2 * c).sum(1), (h2 * s).sum(1))
        f[:, 8 + i] = m2 - m1
    idx64 = np.arange(64)
    for i, fr in enumerate((1, 2, 3, 4, 5, 6)):
        ang = 2 * math.pi * fr * idx64 / 64.0
        f[:, 12 + i] = np.hypot((X * np.cos(ang)).sum(1), (X * np.sin(ang)).sum(1)) / 32.0
    return np.concatenate([f] + [(f[:, j] ** 2)[:, None] for j in SQUARES], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = 0.0; vb = 0.0
    wgt = np.where(y > 0.5, PW, 1.0)
    sw = wgt.sum()
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = wgt * (p - y)
        gw = Z.T @ g / sw + L2 * w
        gb = g.sum() / sw
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat: ./infer weights.bin in.rec N — computes the same features as train.py
 * (double precision) and writes one class byte per record. Weights: int32 magic 0x46424F31,
 * int32 nf, float64 mu[nf], sd[nf], w[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF_RAW 18
static const int SQ[4] = {0, 1, 2, 3};
#define MAGIC 0x46424631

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
    double x = *(const unsigned char *)a, y = *(const unsigned char *)b;
    return (x > y) - (x < y);
}

static int nf_g;
static double *mu_g, *sd_g, *w_g, b_g;

static void features(const unsigned char *x, int d, double *f) {
    unsigned char s[256];
    memcpy(s, x, d);
    qsort(s, d, 1, cmpd);
    double med = d % 2 ? s[d / 2] : 0.5 * (s[d / 2 - 1] + s[d / 2]);
    double sum = 0;
    for (int i = 0; i < d; i++) sum += x[i];
    double mean = sum / d;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < d / 2; i++) m1 += x[i];
    for (int i = d / 2; i < d; i++) m2 += x[i];
    m1 /= d / 2; m2 /= d / 2;
    double mxdev = 0, mx1 = 0, mx2 = 0;
    for (int i = 0; i < d; i++) {
        double dv = fabs(x[i] - med);
        if (dv > mxdev) mxdev = dv;
    }
    for (int i = 2; i < d; i++) {
        double v = fabs(x[i] - 2.0 * x[i - 1] + x[i - 2]);
        if (v > mx2) mx2 = v;
    }
    for (int i = 1; i < d; i++) {
        double v = fabs((double)x[i] - x[i - 1]);
        if (v > mx1) mx1 = v;
    }
    f[0] = mxdev; f[1] = mx2; f[2] = mx1; f[3] = fabs(m2 - m1);
    double zc[64];
    for (int i = 0; i < d; i++) zc[i] = x[i] - mean;
    for (int b2 = 0; b2 < 4; b2++) {
        int c = 0;
        for (int i = 16 * b2; i < 16 * b2 + 15; i++)
            if (zc[i] * zc[i + 1] < 0) c++;
        f[4 + b2] = c;
    }
    for (int i = 0; i < 4; i++) {
        int fr = i + 1;
        double a1 = 0, b1 = 0, a2 = 0, bb = 0;
        for (int j = 0; j < 32; j++) {
            double ang = 2.0 * M_PI * fr * j / 32.0;
            a1 += x[j] * cos(ang); b1 += x[j] * sin(ang);
            a2 += x[32 + j] * cos(ang); bb += x[32 + j] * sin(ang);
        }
        f[8 + i] = hypot(a2, bb) - hypot(a1, b1);
    }
    for (int i = 0; i < 6; i++) {
        int fr = i + 1;
        double a = 0, b = 0;
        for (int j = 0; j < d; j++) {
            double ang = 2.0 * M_PI * fr * j / 64.0;
            a += x[j] * cos(ang); b += x[j] * sin(ang);
        }
        f[12 + i] = hypot(a, b) / 32.0;
    }
    int nf = nf_g;
    for (int i = NF_RAW; i < nf; i++) f[i] = f[SQ[i - NF_RAW]] * f[SQ[i - NF_RAW]];
    double z = b_g;
    for (int i = 0; i < nf; i++) z += w_g[i] * ((f[i] - mu_g[i]) / sd_g[i]);
    return_fallback:;
    /* store score in f[0] re-used by caller via return */
    f[1] = z; /* caller reads f[1] as score */
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || *(int32_t *)wb != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < NF_RAW + 4 || nf > 64 ||
        nw != 8L + 24L * nf + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    nf_g = nf;
    mu_g = (double *)(wb + 8);
    sd_g = mu_g + nf;
    w_g = sd_g + nf;
    memcpy(&b_g, w_g + nf, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, 64, f);
        double score = f[1];
        unsigned char out = score > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        fputc(out, stdout); /* removed: keep exactly 1 byte */
    }
    return 0;
}
```