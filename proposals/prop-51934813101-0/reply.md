```hypothesis
Family: label-anofeat — a hand-crafted feature extractor + logistic regression for anomaly windows.
The three injected anomalies have crisp statistical signatures on 64-sample sinusoids: spikes give extreme
deviation from neighbours (max |second difference|), level shifts give a first-half vs second-half mean gap,
frequency changes move spectral power between low harmonics (Goertzel powers at k=1..4, normalized mean
squared 1st/2nd differences). A 12-feature linear model on these invariants should separate the 10% positives
far better than 64 per-byte lookup tables, and inference is ~12 scalar features instead of 64 table lookups
per class, so it should beat label-linear on dev accuracy at lower ns/item. Risk: if frequency/shift changes
are subtler than the raw statistics capture, a GBDT-style interaction model would be needed; a dev accuracy
at or below the label-linear baseline would show the feature set is insufficient.
```

```python
"""label-anofeat: hand-crafted anomaly features + logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per record (raw byte values): mean, std, maxdev/std, |mean(first half)-mean(second half)|/std,
max|d1|/std, mean(d1^2)/var, max|d2|/std, mean(d2^2)/var, and normalized Goertzel powers at k=1..4.
Weighted logistic regression (inverse-frequency class weights), Adam, full batch. Exported weights:
int32 magic 0x46454131, D, C, d (record bytes); float32 fmean[D], fscale[D], W[D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-4, 500
MAGIC = 0x46454131
KS = (1, 2, 3, 4)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    mean = x.mean(axis=1, keepdims=True)
    xc = x - mean
    var = (xc ** 2).mean(axis=1)
    std = np.sqrt(var) + 1e-9
    maxdev = np.abs(xc).max(axis=1) / std
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, axis=1, n=2)
    f_maxd1 = np.abs(d1).max(axis=1) / std
    f_msd1 = (d1 ** 2).mean(axis=1) / (var + 1e-9)
    f_maxd2 = np.abs(d2).max(axis=1) / std
    f_msd2 = (d2 ** 2).mean(axis=1) / (var + 1e-9)
    half = d // 2
    hd = np.abs(x[:, :half].mean(axis=1) - x[:, half:].mean(axis=1)) / std
    t = np.arange(d)
    tp = var + 1e-9
    ps = []
    for k in KS:
        ang = 2 * np.pi * k * t / d
        a = (xc * np.cos(ang)).mean(axis=1)
        b = (xc * np.sin(ang)).mean(axis=1)
        ps.append((a * a + b * b) / tp)
    return np.stack([mean[:, 0], std, maxdev, hd, f_maxd1, f_msd1, f_maxd2, f_msd2] + ps, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    # inverse-frequency class weights
    w = np.empty(n)
    for c in range(C):
        m = y == c
        w[m] = n / (C * max(1, m.sum()))
    rng = np.random.default_rng(SEED)
    Wg = np.zeros((Z.shape[1], C))
    bg = np.zeros(C)
    mW = np.zeros_like(Wg); vW = np.zeros_like(Wg)
    mb = np.zeros_like(bg); vb = np.zeros_like(bg)
    Y = np.eye(C)[y]
    for t in range(1, EPOCHS + 1):
        S = Z @ Wg + bg
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * w[:, None] / n
        gW = Z.T @ G + L2 * Wg
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        Wg -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        bg -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    D = Z.shape[1]
    out = struct.pack("<4i", MAGIC, D, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wg.T.astype("<f4").tobytes() + bg.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x46454131, D, C, record length d, float32 fmean[D], fscale[D], W[C][D], b[C]),
 * recomputes the same 12 anomaly features per record, standardizes, scores linearly, argmax output. */
#include <math.h>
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

#define MAXF 64
static void feats(const unsigned char *x, int d, double *f) {
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double v = x[i] - mean; var += v * v; }
    var /= d;
    double std = sqrt(var) + 1e-9;
    double maxdev = 0.0;
    for (int i = 0; i < d; i++) { double a = fabs(x[i] - mean); if (a > maxdev) maxdev = a; }
    double maxd1 = 0.0, msd1 = 0.0;
    for (int i = 0; i + 1 < d; i++) {
        double dv = (double)x[i + 1] - x[i];
        msd1 += dv * dv;
        double a = fabs(dv); if (a > maxd1) maxd1 = a;
    }
    msd1 /= (d - 1);
    double maxd2 = 0.0, msd2 = 0.0;
    for (int i = 0; i + 2 < d; i++) {
        double dv = (double)x[i + 2] - 2.0 * x[i + 1] + x[i];
        msd2 += dv * dv;
        double a = fabs(dv); if (a > maxd2) maxd2 = a;
    }
    msd2 /= (d - 2);
    int half = d / 2;
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < half; i++) h1 += x[i];
    for (int i = half; i < d; i++) h2 += x[i];
    double hd = fabs(h1 / half - h2 / (d - half));
    double tp = var + 1e-9;
    f[0] = mean; f[1] = std; f[2] = maxdev / std; f[3] = hd / std;
    f[4] = maxd1 / std; f[5] = msd1 / tp; f[6] = maxd2 / std; f[7] = msd2 / tp;
    for (int k = 1; k <= 4; k++) {
        double a = 0.0, b = 0.0;
        for (int i = 0; i < d; i++) {
            double ang = 2.0 * M_PI * k * i / d;
            double v = x[i] - mean;
            a += v * cos(ang); b += v * sin(ang);
        }
        a /= d; b /= d;
        f[7 + k] = (a * a + b * b) / tp;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2], d = hd[3];
    if (D < 1 || D > MAXF || C < 1 || C > 256 || d < 1 ||
        nw != 16L + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmean = (const float *)(hd + 4);
    const float *fscale = fmean + D;
    const float *W = fscale + D;
    const float *b2 = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        int bi = 0;
        double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int j = 0; j < D; j++) s += ((f[j] - fmean[j]) / fscale[j]) * W[(long)c * D + j];
            if (s > bs) { bs = s; bi = c; }
        }
        best = (unsigned char)bi;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```