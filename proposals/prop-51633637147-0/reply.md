```hypothesis
Family: label-feat — a small feature-engineered logistic classifier for fixed-size byte time-series.
Instead of learning per-byte tables, train.py extracts ~14 interpretable statistics per 64-sample window
(mean, std, max |first difference|, max |second difference|, second-half minus first-half mean, lag-1
autocorrelation, log DFT magnitudes at 8 integer frequencies, dominant-frequency index), z-scores them on
the training set, and fits a two-class logistic regression with Adam. All three anomaly types (spike, level
shift, frequency change) map directly onto these statistics: spikes dominate difference maxima, level shifts
move the half-mean difference, frequency changes redistribute DFT energy, so a linear separator on these
features should be near the Bayes rate, well above the label-linear per-byte table. Failure evidence: dev
accuracy at or below label-linear's (i.e. not clearly above ~0.93), which would mean the quantized sinusoid
structure is not captured by these statistics. Cost: ~15 double-precision passes over 64 bytes per item,
far fewer multiply-adds than the 64×W table accumulation.
```

```python
"""label-feat: feature-engineered logistic regression for fixed-size byte time series.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window: mean, std, max|d1|, max|d2|, half-mean shift, lag-1 autocorr, log DFT mag at
f=1..8 cycles/window, argmax-frequency index. Z-scored with training stats; L2 logistic regression,
Adam, full-batch, fixed iterations. Weights: int32 magic 0x46454131, nf, C; float32 mu[nf], sd[nf],
W[C][nf], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 400
NFREQ = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: int n x d (raw byte values 0..255); returns float64 n x nf
    x = X.astype(np.float64)
    n, d = x.shape
    t = np.arange(d)
    ang = 2.0 * math.pi * np.arange(1, NFREQ + 1)[:, None] * t[None, :] / d
    cs, sn = np.cos(ang), np.sin(ang)
    m1 = np.abs(np.diff(x, axis=1)).max(axis=1)
    m2 = np.abs(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]).max(axis=1)
    half = x[:, d // 2:].mean(axis=1) - x[:, :d // 2].mean(axis=1)
    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    zc = x - mu[:, None]
    denom = (zc * zc).sum(axis=1)
    ac1 = (zc[:, 1:] * zc[:, :-1]).sum(axis=1) / np.where(denom > 0, denom, 1.0)
    re = x @ cs.T
    im = x @ sn.T
    mag = np.log(np.sqrt(re * re + im * im) + 1e-9)
    argf = mag.argmax(axis=1).astype(np.float64)
    return np.column_stack([mu, sd, m1, m2, half, ac1, mag, argf])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, nf), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, EPOCHS + 1):
        S = Z @ W.T + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = G.T @ Z + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46454131, nf, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat: ./infer weights.bin in.rec N — feature logistic classifier for fixed-size byte windows.
 * Weights: int32 magic 0x46454131, nf, C, d; float32 mu[nf], sd[nf], W[C][nf], b[C].
 * Feature order (must match train.py): mean, std, max|d1|, max|d2|, half-mean shift, lag-1 autocorr,
 * log DFT mag f=1..8 (Goertzel-free direct sums), argmax-frequency index. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFREQ 8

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

static double feat_mean(const double *x, int d) { double s = 0; for (int i = 0; i < d; i++) s += x[i]; return s / d; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2], d = hd[3];
    int base = 6 + 2 * nf + C * nf + C; /* feature vector length */
    if (nf < 1 || C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * (2 * (long)nf + (long)C * nf + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *b = W + (long)C * nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)base);
    double *xb = malloc(sizeof(double) * (size_t)d);
    double *sc = malloc(sizeof(double) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xb[j] = xi[j];
        double mean = feat_mean(xb, d), var = 0;
        for (int j = 0; j < d; j++) var += (xb[j] - mean) * (xb[j] - mean);
        double sstd = sqrt(var / d);
        double m1 = 0, m2 = 0;
        for (int j = 1; j < d; j++) { double a = fabs(xb[j] - xb[j - 1]); if (a > m1) m1 = a; }
        for (int j = 2; j < d; j++) { double a = fabs(xb[j] - 2.0 * xb[j - 1] + xb[j - 2]); if (a > m2) m2 = a; }
        double h1 = 0, h2 = 0;
        for (int j = 0; j < d / 2; j++) h1 += xb[j];
        for (int j = d / 2; j < d; j++) h2 += xb[j];
        double half = h2 / (d - d / 2) - h1 / (d / 2);
        double num = 0;
        for (int j = 1; j < d; j++) num += (xb[j] - mean) * (xb[j - 1] - mean);
        double ac1 = var > 0 ? num / var : 0.0;
        int f = 0;
        fv[f++] = mean; fv[f++] = sstd; fv[f++] = m1; fv[f++] = m2; fv[f++] = half; fv[f++] = ac1;
        double bestm = -1e30; int bestf = 0;
        for (int fr = 1; fr <= NFREQ; fr++) {
            double re = 0, im = 0;
            for (int j = 0; j < d; j++) {
                double a = 2.0 * M_PI * fr * j / d;
                re += xb[j] * cos(a); im += xb[j] * sin(a);
            }
            double mg = log(sqrt(re * re + im * im) + 1e-9);
            fv[f++] = mg;
            if (mg > bestm) { bestm = mg; bestf = fr - 1; }
        }
        fv[f++] = (double)bestf;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) {
                double z = (fv[j] - (double)mu[j]) / ((double)sd[j] > 1e-12f ? (double)sd[j] : 1.0);
                s += z * (double)W[(long)c * nf + j];
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```