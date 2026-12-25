```hypothesis
Family: label-featlin — hand-crafted time-series feature extraction + multinomial logistic regression.
The anomalies are defined by structure a flat per-byte linear table models poorly: injected spikes show up as large
residuals from a local moving average, level shifts as a step in chunk means, frequency changes as chunk-std patterns.
So I compute deterministic features in C (8 chunk means, 8 chunk stds, mean-abs/max/min residual from a centered
5-tap moving average), z-score them with training statistics, and train a 2-class logistic head in numpy.
This should beat label-linear's table-linear because the discriminative signal is concentrated in these few
statistics instead of spread over 64 per-byte lookups. If dev accuracy is <= label-linear's, the hypothesis fails.
Reproducibility: fixed seed, full-batch deterministic gradient descent, pure numpy.
```

```python
"""label-featlin: hand-crafted time-series features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window (raw byte values x[0..63]):
  - 8 chunk means (chunks of 8)
  - 8 chunk stds (chunks of 8)
  - mean |r|, max r, min r, where r = x - centered 5-tap moving average (edges use available taps)
Weights file: int32 magic 0x46455431, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, SEED, EPOCHS, LR = 0x46455431, 1, 3000, 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> (n, nf) float64
    Xf = X.astype(np.float64)
    n = Xf.shape[0]
    chunk = Xf.reshape(n, 8, 8)
    cm = chunk.mean(axis=2)                       # (n,8) chunk means
    cs = chunk.std(axis=2)                        # (n,8) chunk stds
    # centered 5-tap moving average with shrinking edges
    k = 2
    num = np.zeros_like(Xf)
    den = np.zeros_like(Xf)
    for off in range(-k, k + 1):
        lo, hi = max(0, off), min(64, 64 + off)
        num[:, lo:hi] += Xf[:, lo - off:hi - off]
        den[:, lo:hi] += 1.0
    r = Xf - num / den
    extra = np.stack([np.abs(r).mean(axis=1), r.max(axis=1), r.min(axis=1)], axis=1)
    return np.concatenate([cm, cs, extra], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    W = np.zeros((nf + 1, C))  # last row is bias
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    for _ in range(EPOCHS):
        S = Z @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / len(y)
        W -= LR * (Z.T @ G)
    out = struct.pack("<3i", MAGIC, nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W[:nf].astype("<f4").tobytes(order="C") + W[nf].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin: ./infer weights.bin in.rec N
 * Features per 64-byte window: 8 chunk means, 8 chunk stds, mean|r|, max r, min r from a
 * centered 5-tap moving average; z-scored; logistic head. Output: 1 byte argmax class.
 * Weights: int32 magic 0x46455431, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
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

static double feat[MAXF];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46455431) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf < 1 || nf > MAXF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out[1];
    double xs[MAXD], r[MAXD];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != MAXD && (int)k > MAXD) { fprintf(stderr, "item %ld too long\n", i); return 3; }
        int d = (int)k;
        for (int j = 0; j < d; j++) xs[j] = xi[j];
        int f = 0;
        /* chunk means and stds: chunk size = d/8 */
        int cs = d / 8; if (cs < 1) cs = 1;
        for (int c = 0; c < 8 && f < nf; c++) {
            int lo = c * cs, hi = (c == 7) ? d : lo + cs;
            if (lo >= d) { feat[f++] = 0.0; feat[f++] = 0.0; continue; }
            double s = 0.0, s2 = 0.0; int cnt = hi - lo;
            for (int j = lo; j < hi; j++) { s += xs[j]; s2 += xs[j] * xs[j]; }
            double m = s / cnt;
            feat[f++] = m;
            double v = s2 / cnt - m * m;
            feat[f++] = v > 0 ? sqrt(v) : 0.0;
        }
        /* centered 5-tap moving average residuals */
        double ar = 0.0, mx = -1e30, mn = 1e30;
        for (int j = 0; j < d; j++) {
            double s = 0.0; int cnt = 0;
            for (int o = -2; o <= 2; o++) {
                int jj = j + o;
                if (jj >= 0 && jj < d) { s += xs[jj]; cnt++; }
            }
            r[j] = xs[j] - s / cnt;
            ar += fabs(r[j]);
            if (r[j] > mx) mx = r[j];
            if (r[j] < mn) mn = r[j];
        }
        if (f + 3 <= nf) { feat[f++] = ar / d; feat[f++] = mx; feat[f++] = mn; }
        while (f < nf) feat[f++] = 0.0;
        /* score */
        double best = 0; unsigned char bi = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++)
                s += (feat[j] - (double)mu[j]) / ((double)sd[j] != 0.0 ? (double)sd[j] : 1.0) * (double)W[(long)j * C + c];
            if (c == 0 || s > best) { best = s; bi = (unsigned char)c; }
        }
        out[0] = bi;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```