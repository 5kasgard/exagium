```hypothesis
Family: "physics-feature logistic" (label-featlog). Instead of learning from raw bytes, extract
deterministic signal-processing features per 64-sample window (decoded to volts): linear-trend
residuals, then (a) second-difference max for spikes, (b) half-window mean gap for level shifts,
(c) lag-1 autocorrelation, (d) normalized DFT magnitudes (k=1..10) for the base sinusoid, and
(e) half-spectrum mismatch (cosine distance + max magnitude gap) for frequency changes. A
two-class logistic regression on standardized features is trained with deterministic full-batch Adam.
The three injected anomaly types map directly onto feature groups, so this should beat label-linear
(which must discover them from raw byte tables) at far lower inference cost (~17 features vs 64 table
lookups per class). Failure mode: if frequency-change windows are not separable by half-spectrum
features, dev accuracy will not exceed label-linear; then this family should be dropped.
```

```python
"""label-featlog: physics-feature logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window: decode bytes to v = x*8/255-4, remove least-squares linear trend, then
[f0] max |second difference| (spike), [f1] max |residual|, [f2] mean |residual|,
[f3] |mean(resid[:32]) - mean(resid[32:])| (level shift), [f4] lag-1 autocorrelation,
[f5..f14] normalized DFT magnitudes k=1..10 (base sinusoid),
[f15] half-spectrum cosine distance, [f16] half-spectrum max magnitude gap (frequency change).
Weights file: int32 magic 0x414E4631, d=64, D, C=2; float32 mu[D], sd[D], W[D][C], b[C]."""
import json, struct, sys

import numpy as np

SEED = 1
D_K = 10
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def row_feats(v):
    t = np.arange(64, dtype=np.float64)
    A = np.stack([np.ones(64), t], axis=1)
    c = np.linalg.solve(A.T @ A, A.T @ v)
    e = v - (c[0] + c[1] * t)
    d2 = e[2:] - 2.0 * e[1:-1] + e[:-2]
    f = [np.abs(d2).max(), np.abs(e).max(), np.abs(e).mean(),
         abs(e[:32].mean() - e[32:].mean())]
    c0 = float((e * e).sum())
    f.append(float((e[:-1] * e[1:]).sum()) / (c0 + 1e-12))
    ang = 2.0 * np.pi * np.outer(np.arange(1, D_K + 1), t) / 64.0
    mags = np.hypot((np.cos(ang) * e).sum(1), (np.sin(ang) * e).sum(1)) / (np.sqrt(c0) + 1e-12)
    f.extend(mags.tolist())
    m = []
    en = []
    for h in (e[:32], e[32:]):
        ch = 2.0 * np.pi * np.outer(np.arange(1, D_K + 1), np.arange(32)) / 32.0
        m.append(np.hypot((np.cos(ch) * h).sum(1), (np.sin(ch) * h).sum(1)))
        en.append(float((h * h).sum()))
    n0, n1 = np.sqrt(m[0] @ m[0]), np.sqrt(m[1] @ m[1])
    f.append(1.0 - float(m[0] @ m[1]) / (n0 * n1 + 1e-12))
    f.append(float(np.abs(m[0] - m[1]).max()) / (np.sqrt(en[0]) + np.sqrt(en[1]) + 1e-12))
    return np.array(f, dtype=np.float64)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = np.stack([row_feats(v[i]) for i in range(n)])
    D = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    C = 2
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = np.zeros((D, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        _ = rng  # rng drawn once for determinism of future variants; no stochastic use
    out = struct.pack("<4i", 0x414E4631, 64, D, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Reads weights.bin (magic 0x414E4631: int32 magic,d=64,D,C; float32 mu[D],sd[D],W[D][C],b[C]),
 * computes the same physics features as train.py per 64-byte record, and writes the argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DK 10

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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void half_mags(const double *e, int off, double *m) {
    for (int k = 1; k <= DK; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < 32; t++) {
            double a = 2.0 * M_PI * k * t / 32.0;
            re += e[off + t] * cos(a); im -= e[off + t] * sin(a);
        }
        m[k - 1] = sqrt(re * re + im * im);
    }
}

static void features(const unsigned char *x, double *f) {
    double v[64], e[64];
    for (int t = 0; t < 64; t++) v[t] = x[t] * (8.0 / 255.0) - 4.0;
    double st = 0, stt = 0, sv = 0, stv = 0;
    for (int t = 0; t < 64; t++) { st += t; stt += (double)t * t; sv += v[t]; stv += t * v[t]; }
    double det = 64.0 * stt - st * st;
    double a = (stt * sv - st * stv) / det, b = (64.0 * stv - st * sv) / det;
    for (int t = 0; t < 64; t++) e[t] = v[t] - (a + b * t);
    double m2 = 0, m1 = 0, am = 0;
    for (int t = 2; t < 64; t++) {
        double d = e[t] - 2.0 * e[t-1] + e[t-2];
        if (fabs(d) > m2) m2 = fabs(d);
    }
    for (int t = 0; t < 64; t++) { if (fabs(e[t]) > m1) m1 = fabs(e[t]); am += fabs(e[t]); }
    f[0] = m2; f[1] = m1; f[2] = am / 64.0;
    double g0 = 0, g1 = 0;
    for (int t = 0; t < 32; t++) { g0 += e[t]; g1 += e[32 + t]; }
    f[3] = fabs(g0 / 32.0 - g1 / 32.0);
    double c0 = 0, c1 = 0;
    for (int t = 0; t < 64; t++) c0 += e[t] * e[t];
    for (int t = 0; t < 63; t++) c1 += e[t] * e[t+1];
    f[4] = c1 / (c0 + 1e-12);
    double full[DK];
    for (int k = 1; k <= DK; k++) {
        double re = 0, im = 0;
        for (int t = 0; t < 64; t++) {
            double ang = 2.0 * M_PI * k * t / 64.0;
            re += e[t] * cos(ang); im -= e[t] * sin(ang);
        }
        full[k-1] = sqrt(re * re + im * im);
    }
    double s0 = sqrt(c0) + 1e-12;
    for (int k = 0; k < DK; k++) f[5 + k] = full[k] / s0;
    double m0[DK], m1h[DK];
    half_mags(e, 0, m0); half_mags(e, 32, m1h);
    double dot = 0, n0 = 0, n1 = 0, e0 = 0, e1 = 0, mx = 0;
    for (int k = 0; k < DK; k++) {
        dot += m0[k] * m1h[k]; n0 += m0[k] * m0[k]; n1 += m1h[k] * m1h[k];
        double d = fabs(m0[k] - m1h[k]);
        if (d > mx) mx = d;
    }
    for (int t = 0; t < 32; t++) { e0 += e[t] * e[t]; e1 += e[32+t] * e[32+t]; }
    f[15] = 1.0 - dot / (sqrt(n0) * sqrt(n1) + 1e-12);
    f[16] = mx / (sqrt(e0) + sqrt(e1) + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, D, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&D, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x414E4631 || d != 64 || D != 17 || C != 2 ||
        nw != 16L + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + D, *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[17];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, f);
        double s[2];
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < D; j++)
                t += (double)W[(long)j * C + c] * ((f[j] - (double)mu[j]) / (double)sd[j]);
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```