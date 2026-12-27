```hypothesis
Family: label-featlin — z-scored hand-crafted signal-statistics features + weighted multinomial logistic
regression (linear model on a 12-d feature space, not on raw bytes).
Why: the three anomaly types have direct, cheap statistics — spikes show in max |x[i]-(x[i-1]+x[i+1])/2|
and max |second difference|; level shifts show in mean(x[32:])-mean(x[:32]); frequency changes show in a
zero-crossing-rate asymmetry between halves. A linear model on these aligned features should beat raw-byte
logistic (label-linear), at ~12 floats/item instead of 64 table lookups (much lower cost per item).
Risk: if the injected anomalies are shaped so these statistics do not separate (e.g. very subtle frequency
change), dev accuracy will fall to the majority floor (~0.895) while label-linear beats it — that result
would show the family fails here.
Determinism: full-batch Adam, zero init, no RNG. Weights: magic FEA1, mu/sd/W/b float32.
```

```python
"""label-featlin: hand-crafted signal features + weighted logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (double): mean, std, max|d1|, max|d2|, mean-half gap, whole ZCR, half-ZCR gap,
mean|d2|, max midpoint deviation (spike), range, mean|d1|, std(d1).
Format: int32 magic 0x46454131, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

F = 12
LR, STEPS, L2 = 0.05, 3000, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    n = x.shape[0]
    f = np.empty((n, F))
    m = x.mean(axis=1, keepdims=True)
    f[:, 0] = m[:, 0]
    f[:, 1] = x.std(axis=1)
    f[:, 2] = np.abs(d1).max(axis=1)
    f[:, 3] = np.abs(d2).max(axis=1)
    f[:, 4] = x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)
    a = x - m
    f[:, 5] = (a[:, :-1] * a[:, 1:] < 0).sum(axis=1)
    ah = x[:, :32] - x[:, :32].mean(axis=1, keepdims=True)
    bh = x[:, 32:] - x[:, 32:].mean(axis=1, keepdims=True)
    f[:, 6] = (ah[:, :-1] * ah[:, 1:] < 0).sum(axis=1) / 31.0 - (bh[:, :-1] * bh[:, 1:] < 0).sum(axis=1) / 31.0
    f[:, 7] = np.abs(d2).mean(axis=1)
    mid = (x[:, :-2] + x[:, 2:]) * 0.5
    f[:, 8] = np.abs(x[:, 1:-1] - mid).max(axis=1)
    f[:, 9] = x.max(axis=1) - x.min(axis=1)
    f[:, 10] = np.abs(d1).mean(axis=1)
    f[:, 11] = d1.std(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = feats(X)
    mu = Fv.mean(axis=0)
    sd = Fv.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float64)
    n = len(y)
    pos = int((y == 1).sum())
    wc = float(n - pos) / pos if pos else 1.0
    w = np.where(y == 1, wc, 1.0)
    wsum = w.sum()
    W = np.zeros((F, C))
    b = np.zeros(C)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * w[:, None]
        gW = Z.T @ G / wsum + L2 * W
        gb = G.sum(axis=0) / wsum
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46454131, F, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin: ./infer weights.bin in.rec N — signal features + linear classifier.
 * Weights: int32 magic 0x46454131, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C]. Output: 1 byte class. */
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

#define F 12

static void compute_feats(const unsigned char *xi, int d, double *f) {
    double x[512], a1[512], a2[512];
    if (d > 512) d = 512;
    for (int i = 0; i < d; i++) x[i] = xi[i] / 255.0 * 8.0 - 4.0;
    int nd1 = d - 1, nd2 = d - 2;
    for (int i = 0; i < nd1; i++) a1[i] = x[i + 1] - x[i];
    for (int i = 0; i < nd2; i++) a2[i] = a1[i + 1] - a1[i];
    double m = 0.0;
    for (int i = 0; i < d; i++) m += x[i];
    m /= d;
    double v = 0.0;
    for (int i = 0; i < d; i++) { double t = x[i] - m; v += t * t; }
    f[0] = m;
    f[1] = d > 1 ? v / d : 0.0; /* variance; sqrt below */
    double mx1 = 0.0, mx2 = 0.0, s2 = 0.0, s1 = 0.0;
    for (int i = 0; i < nd1; i++) { double t = a1[i] < 0 ? -a1[i] : a1[i]; if (t > mx1) mx1 = t; s1 += t; }
    for (int i = 0; i < nd2; i++) { double t = a2[i] < 0 ? -a2[i] : a2[i]; if (t > mx2) mx2 = t; s2 += t; }
    f[2] = mx1;
    f[3] = mx2;
    double mh = 0.0, fh = 0.0;
    for (int i = d / 2; i < d; i++) mh += x[i];
    for (int i = 0; i < d / 2; i++) fh += x[i];
    f[4] = mh / (d - d / 2) - fh / (d / 2 ? d / 2 : 1);
    int z = 0;
    for (int i = 0; i + 1 < d; i++) if (x[i] * x[i + 1] < 0) z++;
    f[5] = (double)z;
    double mh2 = 0.0, fh2 = 0.0;
    for (int i = d / 2; i < d; i++) mh2 += x[i];
    mh2 /= (d - d / 2);
    for (int i = 0; i < d / 2; i++) fh2 += x[i];
    fh2 /= (d / 2 ? d / 2 : 1);
    int zh = 0, zf = 0, nh = 0, nf = 0;
    for (int i = d / 2; i + 1 < d; i++) { if ((x[i] - mh2) * (x[i + 1] - mh2) < 0) zh++; nh++; }
    for (int i = 0; i + 1 < d / 2; i++) { if ((x[i] - fh2) * (x[i + 1] - fh2) < 0) zf++; nf++; }
    f[6] = (nf ? (double)zf / nf : 0.0) - (nh ? (double)zh / nh : 0.0);
    f[7] = nd2 ? s2 / nd2 : 0.0;
    double mxm = 0.0;
    for (int i = 1; i + 1 < d; i++) {
        double t = x[i] - (x[i - 1] + x[i + 1]) * 0.5;
        if (t < 0) t = -t;
        if (t > mxm) mxm = t;
    }
    f[8] = mxm;
    double lo = x[0], hi = x[0];
    for (int i = 1; i < d; i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
    f[9] = hi - lo;
    f[10] = nd1 ? s1 / nd1 : 0.0;
    double v1 = 0.0;
    for (int i = 0; i < nd1; i++) { double t = a1[i] - (nd1 ? s1 / nd1 : 0.0); v1 += t * t; }
    f[11] = nd1 ? v1 / nd1 : 0.0;
    f[1] = f[1] > 0.0 ? sqrt(f[1]) : 0.0;
    f[11] = f[11] > 0.0 ? sqrt(f[11]) : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int Ff = hd[1], C = hd[2];
    if (Ff != F || C < 1 || C > 256 || nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    float s[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != Ff + 52 || (int)k != hd[0]) { /* placeholder never taken */ }
        if ((int)k < 2) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        compute_feats(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double acc = b[c];
            for (int j = 0; j < F; j++) {
                double zj = (f[j] - (double)mu[j]) / (double)sd[j];
                acc += zj * (double)W[(long)j * C + c];
            }
            s[c] = (float)acc;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```