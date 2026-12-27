```hypothesis
Family: label-feats — feature-engineered logistic regression for fixed-size byte time series. train.py maps each
64-sample window to 11 interpretable statistics (mean, std, min, max, half-mean gap, mean/max |first diff|,
max |second diff|, zero-crossing rate, residual std and max |residual| after a quadratic least-squares fit),
z-scores them on train, and fits multinomial logistic regression with deterministic full-batch Adam. infer.c
recomputes the same features in double from the raw bytes and applies the stored linear layer.
Why it should do well: the three anomaly types are nearly linearly separable in these features — spikes give
huge max|residual|/max|diff|, level shifts give a large half-mean gap, frequency changes raise residual std,
diff energy and zero-crossing rate. A linear model on raw bytes (label-linear) must learn these indirectly
through 256-way per-byte tables; here they are given directly, so accuracy should rise while cost per item
stays tiny (a few hundred flops, no 64x256 table walk). The quadratic fit also removes the sinusoid baseline
that confuses raw-byte models.
Falsification: if dev accuracy of label-feats is <= label-linear, or the quadratic fit is too slow/fragile in C
(numeric mismatch flipping predictions), the family fails and should be dropped.
```

```python
"""label-feats: feature-engineered logistic regression for byte time-series label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Each window is reduced to K statistics (see features()), z-scored on train, then multinomial logistic
regression is fit with full-batch Adam (fixed epochs). Weights format:
int32 magic 0x46455431, K, C, d; float32 mu[K], sd[K], W[K][C], b[C]. infer.c recomputes the features."""
import json, struct, sys

import numpy as np

MAGIC = 0x46455431
EPOCHS, LR, L2 = 500, 0.05, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    A = np.stack([np.ones(d), t, t * t])          # quadratic basis
    G = A @ A.T
    coef = np.linalg.solve(G, A @ X.T)            # 3 x n
    resid = X - coef.T @ A
    diffs = np.diff(X, axis=1)
    sd2 = np.diff(X, 2, axis=1)
    m = X.mean(1)
    half = d // 2
    s = X > m[:, None]
    zc = (s[:, 1:] != s[:, :-1]).mean(1)
    return np.stack([
        m, X.std(1), X.min(1), X.max(1),
        X[:, half:].mean(1) - X[:, :half].mean(1),
        np.abs(diffs).mean(1), np.abs(diffs).max(1),
        np.abs(sd2).max(1), zc,
        resid.std(1), np.abs(resid).max(1),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    n, K = Z.shape
    W = np.zeros((K, C))
    b = np.zeros(C)
    Y = np.eye(C)[y]
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for it in range(1, EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** it)) / (np.sqrt(vW / (1 - 0.999 ** it)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    out = struct.pack("<4i", MAGIC, K, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feats: ./infer weights.bin in.rec N
 * Recomputes the 11 features of train.py in double from each d-byte record, z-scores with stored mu/sd,
 * applies the linear layer, writes the argmax class (first max wins) as a 1-byte record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static void solve3(double M[3][3], double r[3]) {
    for (int i = 0; i < 3; i++) {
        int p = i;
        for (int j = i + 1; j < 3; j++) if (fabs(M[j][i]) > fabs(M[p][i])) p = j;
        if (p != i) {
            for (int j = 0; j < 3; j++) { double t = M[i][j]; M[i][j] = M[p][j]; M[p][j] = t; }
            double t = r[i]; r[i] = r[p]; r[p] = t;
        }
        for (int j = i + 1; j < 3; j++) {
            double f = M[j][i] / M[i][i];
            for (int k = i; k < 3; k++) M[j][k] -= f * M[i][k];
            r[j] -= f * r[i];
        }
    }
    for (int i = 2; i >= 0; i--) {
        double s = r[i];
        for (int k = i + 1; k < 3; k++) s -= M[i][k] * r[k];
        r[i] = s / M[i][i];
    }
}

static void feat(const unsigned char *x, int d, double *f) {
    double m = 0;
    for (int i = 0; i < d; i++) m += x[i];
    m /= d;
    double var = 0, mn = x[0], mx = x[0];
    for (int i = 0; i < d; i++) {
        double v = x[i];
        var += (v - m) * (v - m);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    int half = d / 2;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < half; i++) m1 += x[i];
    for (int i = half; i < d; i++) m2 += x[i];
    m1 /= half; m2 /= (d - half);
    double ad = 0, md = 0;
    for (int i = 0; i + 1 < d; i++) {
        double dv = (double)x[i + 1] - (double)x[i];
        ad += fabs(dv);
        if (fabs(dv) > md) md = fabs(dv);
    }
    double msd2 = 0;
    for (int i = 0; i + 2 < d; i++) {
        double dv = (double)x[i + 2] - 2.0 * (double)x[i + 1] + (double)x[i];
        if (fabs(dv) > msd2) msd2 = fabs(dv);
    }
    int zc = 0;
    for (int i = 0; i + 1 < d; i++) if ((x[i] > m) != (x[i + 1] > m)) zc++;
    double M[3][3] = {{0}}, r[3] = {0};
    for (int i = 0; i < d; i++) {
        double row[3] = {1.0, (double)i, (double)i * (double)i};
        for (int a = 0; a < 3; a++) {
            r[a] += row[a] * (double)x[i];
            for (int b = 0; b < 3; b++) M[a][b] += row[a] * row[b];
        }
    }
    solve3(M, r);
    double ss = 0, mr = 0;
    for (int i = 0; i < d; i++) {
        double e = (double)x[i] - (r[0] + r[1] * (double)i + r[2] * (double)i * (double)i);
        ss += e * e;
        if (fabs(e) > mr) mr = fabs(e);
    }
    f[0] = m; f[1] = sqrt(var / d); f[2] = mn; f[3] = mx;
    f[4] = m2 - m1; f[5] = ad / (d - 1); f[6] = md; f[7] = msd2;
    f[8] = (double)zc / (d - 1); f[9] = sqrt(ss / d); f[10] = mr;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x46455431) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], C = hd[2], d = hd[3];
    if (K < 1 || K > 1024 || C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * (2L * K + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + K, *W = sd + K, *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[64], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feat(xi, d, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < K; j++) s += (double)W[(long)j * C + c] * ((f[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```