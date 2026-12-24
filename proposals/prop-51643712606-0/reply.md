```hypothesis
Family: label-feat-ridge — hand-crafted signal features (moments, first/second difference
stats, lag-1 autocorrelation of d1, quadratic-trend residual, max deviation from a 5-point
moving average, moving-average step = level-shift detector, zero-crossing rate) standardized
and fed to multinomial logistic regression trained with Adam in numpy.
Why: the three anomaly types (spike, level shift, frequency change) are exactly what these
statistics separate — spikes -> large ma5 residual and max|d1|; level shifts -> large ma3
step and half-mean difference; frequency change -> zero-crossing rate and d2 energy. A linear
model in this ~18-dim feature space should beat label-linear's 256-entry-per-byte pixel-space
table, and inference is O(d) with tiny memory, so cost per item should also drop.
Falsifier: if dev accuracy of the feature-ridge model is <= label-linear's dev accuracy (or
not clearly above the 0.895 majority floor) after tuning only on the last 20% of train.in,
the family does not transfer and should be dropped.
```

```python
"""Feature-ridge family for label tasks with fixed-size byte items (anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1)
Each item is decoded to floats, reduced to K hand-crafted signal features, standardized,
and classified by multinomial logistic regression (Adam, minibatch 64, L2 1e-3).
Weights: int32 magic 0x46454131, K, C; float32 mu[K], sd[K], W[K][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-3, 64, 600000, 100
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: float64 (n, d) -> float64 (n, K). Must match infer.c feature for feature."""
    n, d = X.shape
    m = X.mean(1, keepdims=True)
    sd = X.std(1)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(d1, axis=1)
    m1 = d1.mean(1, keepdims=True)
    s1 = d1.std(1)
    c1 = ((d1[:, :-1] - m1) * (d1[:, 1:] - m1)).mean(1)
    t = np.arange(d) * 2.0 / (d - 1) - 1.0
    A = np.stack([np.ones(d), t, t * t], 1)
    coef, *_ = np.linalg.lstsq(A, X.T, rcond=None)
    r = X - coef.T @ A.T
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(X, 1)], 1)
    ma5 = (S[:, 5:] - S[:, :-5]) / 5.0
    ma3 = (S[:, 3:] - S[:, :-3]) / 3.0
    eps = 1e-8
    F = np.stack([
        X.mean(1), sd, X.min(1), X.max(1),
        np.abs(d1).mean(1), s1, np.abs(d1).max(1),
        d2.std(1), np.abs(d2).max(1),
        c1 / (s1 * s1 + eps),
        r.std(1),
        np.abs(X[:, 2:-2] - ma5).max(1),
        (np.abs(d1) > 3.0 * (s1[:, None] + eps)).mean(1),
        (d1 ** 3).mean(1),
        ((X - m) ** 4).mean(1),
        np.abs(np.diff(ma3, axis=1)).max(1),
        np.abs(X[:, :d // 2].mean(1) - X[:, d // 2:].mean(1)),
        ((X[:, 1:] - m) * (X[:, :-1] - m) < 0).mean(1),
    ], 1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = (X.astype(np.float64) * 8.0 / 255.0) - 4.0
    F = feats(V)
    n, K = F.shape
    mu = F.mean(0)
    sd = F.std(0) + 1e-8
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    W = np.zeros((K, C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, -(-SAMPLES // n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, K, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-ridge family: ./infer weights.bin in.rec N
 * Recomputes the K hand-crafted features per 64-sample window (see train.py feats()),
 * standardizes, and emits the argmax class (first max wins). One byte per record.
 * Format: int32 magic 0x46454131, K, C; float32 mu[K], sd[K], W[K][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 1024
#define MAXK 64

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

/* features of one window; must match train.py feats() exactly */
static void feats(const unsigned char *xb, int d, double *f) {
    double x[MAXD];
    double sum = 0, sum2 = 0;
    for (int i = 0; i < d; i++) { x[i] = (double)xb[i] * 8.0 / 255.0 - 4.0; sum += x[i]; sum2 += x[i] * x[i]; }
    double mean = sum / d;
    double var = sum2 / d - mean * mean; if (var < 0) var = 0;
    double sd = sqrt(var);
    double mn = x[0], mx = x[0];
    for (int i = 1; i < d; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    int d1n = d - 1, d2n = d - 2;
    double ad1s = 0, d1s = 0, d1s2 = 0, mad1 = 0, d2s = 0, d2s2 = 0, mad2 = 0, d1c = 0, d1cu = 0;
    for (int i = 0; i < d1n; i++) {
        double v = x[i + 1] - x[i];
        ad1s += fabs(v); d1s += v; d1s2 += v * v; if (fabs(v) > mad1) mad1 = fabs(v);
        if (i < d2n) {
            double w = x[i + 2] - 2.0 * x[i + 1] + x[i];
            d2s += w; d2s2 += w * w; if (fabs(w) > mad2) mad2 = fabs(w);
        }
    }
    double m1 = d1s / d1n, s1v = d1s2 / d1n - m1 * m1; if (s1v < 0) s1v = 0;
    double s1 = sqrt(s1v);
    for (int i = 0; i < d1n - 1; i++)
        d1cu += (x[i + 1] - x[i] - m1) * (x[i + 2] - x[i + 1] - m1);
    d1c = d1cu / (d1n - 1);
    /* quadratic fit residual: least squares on 1, t, t^2 with t = 2i/(d-1) - 1 */
    double S0 = d, S1 = 0, S2 = 0, S3 = 0, S4 = 0, B0 = 0, B1 = 0, B2 = 0;
    for (int i = 0; i < d; i++) {
        double t = 2.0 * i / (d - 1) - 1.0, t2 = t * t;
        S1 += t; S2 += t2; S3 += t2 * t; S4 += t2 * t2;
        B0 += x[i]; B1 += t * x[i]; B2 += t2 * x[i];
    }
    double M[3][3] = {{S0, S1, S2}, {S1, S2, S3}, {S2, S3, S4}};
    double Y[3] = {B0, B1, B2}, c[3];
    for (int col = 0; col < 3; col++) {
        double Mm[3][3], detn = 0, detd = 0;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Mm[i][j] = M[i][j];
        for (int i = 0; i < 3; i++) Mm[i][col] = Y[i];
        detd = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
             - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
             + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
        detn = Mm[0][0] * (Mm[1][1] * Mm[2][2] - Mm[1][2] * Mm[2][1])
             - Mm[0][1] * (Mm[1][0] * Mm[2][2] - Mm[1][2] * Mm[2][0])
             + Mm[0][2] * (Mm[1][0] * Mm[2][1] - Mm[1][1] * Mm[2][0]);
        c[col] = detn / detd;
    }
    double rs = 0;
    for (int i = 0; i < d; i++) {
        double t = 2.0 * i / (d - 1) - 1.0;
        double e = x[i] - (c[0] + c[1] * t + c[2] * t * t);
        rs += e * e;
    }
    /* moving averages via prefix sums */
    double cs[MAXD + 1]; cs[0] = 0;
    for (int i = 0; i < d; i++) cs[i + 1] = cs[i] + x[i];
    double mdev = 0, mastep = 0, halfdiff;
    for (int i = 0; i + 5 <= d; i++) {
        double ma = (cs[i + 5] - cs[i]) / 5.0;
        double e = fabs(x[i + 2] - ma);
        if (e > mdev) mdev = e;
    }
    for (int i = 0; i + 3 <= d; i++) {
        double a = (cs[i + 3] - cs[i]) / 3.0, b = (cs[i + 4] - cs[i + 1]) / 3.0;
        if (fabs(b - a) > mastep) mastep = fabs(b - a);
    }
    halfdiff = fabs((cs[d / 2] / (d / 2)) - ((cs[d] - cs[d / 2]) / (d - d / 2)));
    int thr = 0, zc = 0;
    for (int i = 0; i < d1n; i++) {
        double v = x[i + 1] - x[i];
        if (fabs(v) > 3.0 * (s1 + 1e-8)) thr++;
        if (i < d - 1 && (x[i + 1] - mean) * (x[i] - mean) < 0) zc++;
    }
    double d1c3 = 0;
    for (int i = 0; i < d1n; i++) { double v = x[i + 1] - x[i]; d1c3 += v * v * v; }
    double k4 = 0;
    for (int i = 0; i < d; i++) { double e = x[i] - mean; k4 += e * e * e * e; }
    int i = 0;
    f[i++] = mean;              f[i++] = sd;                f[i++] = mn;  f[i++] = mx;
    f[i++] = ad1s / d1n;        f[i++] = s1;                f[i++] = mad1;
    f[i++] = sqrt(d2s2 / d2n - (d2s / d2n) * (d2s / d2n) < 0 ? 0 : d2s2 / d2n - (d2s / d2n) * (d2s / d2n));
    f[i++] = mad2;
    f[i++] = d1c / (s1 * s1 + 1e-8);
    f[i++] = sqrt(rs / d);
    f[i++] = mdev;
    f[i++] = (double)thr / d1n;
    f[i++] = d1c3 / d1n;
    f[i++] = k4 / d;
    f[i++] = mastep;
    f[i++] = halfdiff;
    f[i++] = (double)zc / (d - 1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, K, C;
    memcpy(&magic, wb, 4); memcpy(&K, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46454131 || K < 1 || K > MAXK || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * K + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + K;
    const float *W = sd + K, *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXK], s[MAXK];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k <= 1 || (int)k > MAXD) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        feats(xi, (int)k, f);
        for (int j = 0; j < K; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] > 0 ? (double)sd[j] : 1.0f);
            s[j] = z; /* reuse s as standardized feature vector */
        }
        int best = 0; double bs = -HUGE_VAL;
        for (int c = 0; c < C; c++) {
            double sc = (double)b[c];
            for (int j = 0; j < K; j++) sc += s[j] * (double)W[(long)j * C + c];
            if (c == 0 || sc > bs) { bs = sc; best = c; }
        }
        ob[0] = (unsigned char)best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```