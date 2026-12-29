```hypothesis
Family: label-sigfeat — hand-crafted signal features (moments + DFT shape) with a multinomial logistic head.
Anomalies here are structured (isolated spike, level shift, frequency change), so features that directly
measure them — max second difference (spike), half-window mean gap (shift), high-frequency energy share
and dominant-bin location (frequency change) — should separate classes far better than 64 per-byte linear
terms, which must learn waveform-shape invariance from scratch. Features are computed identically in numpy
(float64) and C (double), standardized with train stats, so train/infer agree. Fixed hyperparameters, no
tuning, fully deterministic Adam full-batch, tiny weights file (8 features). Failure evidence: dev accuracy
at or below label-linear, or a spike/shift feature failing to fire on dev-style anomalies; then the feature
set, not the head, is the bottleneck.
```

```python
"""label-sigfeat: hand-crafted signal features + multinomial logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (float64): mean, std, |mean(second half)-mean(first half)|, max |second difference|,
max |x|, high-frequency energy share (DFT bins 5..32 / bins 1..32), dominant DFT bin / 32,
max DFT magnitude / std. Standardized with train mu/sd; Adam full-batch softmax, fixed settings.
Weights: int32 magic 0x53464731, f (nfeat), C, 0; float32 mu[f], sd[f], W[f][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 400, 0.05, 1e-3
MAGIC = 0x53464731


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n,64) uint8 -> (n,f) float64
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    f = np.empty((n, 8), np.float64)
    f[:, 0] = x.mean(1)
    f[:, 1] = x.std(1)
    f[:, 2] = np.abs(x[:, 32:].mean(1) - x[:, :32].mean(1))
    d2 = np.abs(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]).max(1)
    f[:, 3] = d2
    f[:, 4] = np.abs(x).max(1)
    F = np.fft.rfft(x, axis=1)          # bins 0..32
    mag = np.abs(F)
    lo = mag[:, 1:32].sum(1)
    f[:, 5] = mag[:, 5:33].sum(1) / (lo + 1e-9)
    f[:, 6] = mag[:, 1:33].argmax(1) / 32.0
    f[:, 7] = mag[:, 1:33].max(1) / (f[:, 1] + 1e-9)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, f = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((n, 1))], axis=1)  # bias column
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    P = np.zeros((f + 1, C), np.float64)
    m = np.zeros_like(P)
    v = np.zeros_like(P)
    for t in range(1, EPOCHS + 1):
        S = Z @ P
        S -= S.max(1, keepdims=True)
        Q = np.exp(S)
        Q /= Q.sum(1, keepdims=True)
        G = Z.T @ (Q - Y) / n
        G[:-1] += L2 * P[:-1]
        m = 0.9 * m + 0.1 * G
        v = 0.999 * v + 0.001 * G * G
        P -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W, b = P[:-1], P[-1]
    out = struct.pack("<4i", MAGIC, f, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 8 signal features in double, standardizes with stored mu/sd, argmax over C classes.
 * Weights: int32 magic 0x53464731, f, C, 0; float32 mu[f], sd[f], W[f][C], b[C]. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 8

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

static void features(const unsigned char *xb, double *f, const double *mu, const double *sd) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, m1 = 0, m2 = 0, d2max = 0, amax = 0;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < 32; i++) { s1 += x[i]; s2 += x[i + 32]; }
    double var = 0;
    for (int i = 0; i < D; i++) { double e = x[i] - mean; var += e * e; if (fabs(x[i]) > amax) amax = fabs(x[i]); }
    var /= D;
    double std = sqrt(var) > 0 ? sqrt(var) : 1e-12;
    for (int i = 1; i + 1 < D; i++) {
        double d2 = fabs(x[i - 1] - 2.0 * x[i] + x[i + 1]);
        if (d2 > d2max) d2max = d2;
    }
    /* DFT bins 1..32 */
    double mag[33], sumlo = 0, sumhi = 0, maxmag = 0;
    int argmax = 1;
    for (int k = 1; k <= 32; k++) {
        double re = 0, im = 0, w = 2.0 * M_PI * k / D;
        for (int i = 0; i < D; i++) {
            double ph = w * i;
            re += x[i] * cos(ph);
            im -= x[i] * sin(ph);
        }
        mag[k] = sqrt(re * re + im * im);
        if (k <= 31) sumlo += mag[k];
        if (k >= 5) sumhi += mag[k];
        if (mag[k] > maxmag) { maxmag = mag[k]; argmax = k; }
    }
    f[0] = mean;
    f[1] = std;
    f[2] = fabs(s2 / 32.0 - s1 / 32.0);
    f[3] = d2max;
    f[4] = amax;
    f[5] = sumhi / (sumlo + 1e-9);
    f[6] = (double)argmax / 32.0;
    f[7] = maxmag / (std + 1e-9);
    for (int i = 0; i < NF; i++) f[i] = (f[i] - mu[i]) / sd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wf = (float *)slurp(argv[1], &nw);
    if (nw < 16 || (uint32_t)wf[0] != 0x53464731u) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wf, 16);
    int f = hd[1], C = hd[3];
    if (f != NF || C < 1 || C > 256 || nw != 16L + 4L * (2L * f + (long)f * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = wf + 4, *sd = mu + f, *W = sd + f, *b = W + (long)f * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double muf[NF], sdf[NF];
        for (int j = 0; j < NF; j++) { muf[j] = mu[j]; sdf[j] = sd[j] > 0 ? sd[j] : 1.0; }
        features(xi, fv, muf, sdf);
        int best = 0; double bests = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += (double)W[(long)j * C + c] * fv[j];
            if (s > bests) { bests = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```