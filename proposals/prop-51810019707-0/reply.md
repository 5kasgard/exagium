```hypothesis
Family: label-statlogit — logistic regression on handcrafted time-series statistics of the decoded 64-sample window.
Why: anomalies here are injected spikes, level shifts, or frequency changes on smooth noisy sinusoids. Each is
captured by a few robust statistics: max |first difference| and mean |first difference| (spike, frequency change),
count of large jumps (level shift), std and max |x - mean| (amplitude/frequency), max |second difference| (spike).
A ~8-dim feature space with a linear separator should generalize far better than 64*256 lookup weights trained on
4000 examples, and inference costs ~64 float ops instead of a table lookup per byte.
Result showing failure: if dev accuracy of statlogit is below label-linear's, or if per-item cost is not lower,
the handcrafted features miss anomaly structure and the family should be dropped.
```
```python
"""label-statlogit: logistic regression on window statistics for anomaly byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Weights file: int32 magic 0x53544C31, D, C; float32 mu[D], sd[D], W[C][D], b[C] (C=2)."""
import json, math, struct, sys

import numpy as np

SEED = 1
ITERS, LR = 4000, 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, d) uint8 rows -> (n, F) float64 statistics of decoded values."""
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0          # inverse of (x+4)/8*255
    d1 = np.diff(v, axis=1)                                  # first differences
    d2 = np.diff(v, 2, axis=1)                               # second differences
    mu = v.mean(axis=1, keepdims=True)
    sd = v.std(axis=1, keepdims=True) + 1e-9
    f = np.concatenate([
        np.abs(d1).max(axis=1, keepdims=True),               # spike / level shift edge
        np.abs(d1).mean(axis=1, keepdims=True),              # frequency change
        (np.abs(d1) > 2.0).sum(axis=1, keepdims=True).astype(np.float64),  # jump count
        np.abs(d2).max(axis=1, keepdims=True),               # spike curvature
        sd,                                                  # variance (freq change)
        np.abs(v - mu).max(axis=1, keepdims=True),           # max deviation from mean
        mu,
        np.abs(np.diff(v, axis=1)).max(axis=1, keepdims=True) * 0.0 + np.abs(v[:, :-1] - mu).mean(axis=1, keepdims=True),
    ], axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu_f, sd_f = F.mean(0), F.std(0)
    sd_f[sd_f == 0] = 1.0
    Z = (F - mu_f) / sd_f
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1).astype(np.float64)
    D = Z.shape[1]
    # balanced class weights
    pos = max(y.sum(), 1); neg = max(len(y) - pos, 1)
    wgt = np.where(y == 1, len(y) / (2.0 * pos), len(y) / (2.0 * neg))
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, D))
    m = np.zeros_like(W); s2 = np.zeros_like(W) + 1e-8
    Yh = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        S = Z @ W.T
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = ((P - Yh) * wgt[:, None]).T @ Z / len(y)
        m = 0.9 * m + 0.1 * G
        s2 = 0.999 * s2 + 0.001 * G * G
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(s2 / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53544C31, D, C, 0)
    out += mu_f.astype("<f4").tobytes() + sd_f.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statlogit: ./infer weights.bin in.rec N
 * weights: int32 magic 0x53544C31, D, C, 0; float32 mu[D], sd[D], W[C][D]. Output: 1 byte class per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define BYTES 64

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (D < 1 || D > MAXD || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * D + (long)C * D)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + D, *W = sd + D;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[BYTES], d1[BYTES], d2[BYTES], f[MAXD], sc[256];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != BYTES) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, BYTES); return 3; }
        double m = 0;
        for (int j = 0; j < BYTES; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; m += v[j]; }
        m /= BYTES;
        for (int j = 0; j < BYTES - 1; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < BYTES - 2; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double sdv = 0, mad = 0, mxd = 0, mnd = 0, mx2 = 0, mxdev = 0, cnt = 0, mamean = 0;
        for (int j = 0; j < BYTES; j++) { double e = v[j] - m; sdv += e * e; if (fabs(e) > mxdev) mxdev = fabs(e); }
        sdv = sqrt(sdv / BYTES);
        for (int j = 0; j < BYTES - 1; j++) {
            double a = fabs(d1[j]); mnd += a; if (a > mxd) mxd = a; if (a > 2.0) cnt += 1.0;
            mamean += fabs(v[j] - m);
        }
        mamean /= BYTES - 1;
        mnd /= BYTES - 1;
        for (int j = 0; j < BYTES - 2; j++) if (fabs(d2[j]) > mx2) mx2 = fabs(d2[j]);
        f[0] = mxd; f[1] = mnd; f[2] = cnt; f[3] = mx2; f[4] = sdv;
        f[5] = mxdev; f[6] = m; f[7] = mamean;
        if (D != 8) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        for (int c = 0; c < C; c++) {
            double s = 0;
            for (int j = 0; j < D; j++)
                s += W[(long)c * D + j] * ((f[j] - (double)mu[j]) / ((double)sd[j] != 0.0 ? (double)sd[j] : 1.0));
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        out1 = best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```