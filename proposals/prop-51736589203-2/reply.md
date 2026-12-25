```hypothesis
Family: "label-anomalyfeat" — a feature-based anomaly detector, not a generic classifier. The card says windows are 64-sample noisy sinusoids; anomalies are a single spike (huge first/second difference), a level shift (local mean jump), or a frequency change (large residual after fitting a fixed 2-harmonic sinusoid basis, plus a zero-crossing count change). So I compute 9 cheap closed-form features per window (max/mean |Δ|, max 2nd diff, half-mean gap, max sliding-mean jump, zero crossings, and max/std/mean residual after a fixed 5-parameter least-squares sinusoid fit), then a single balanced logistic unit on z-scored features. This should beat label-linear because the discriminative signal is engineered in, not learned from raw bytes; and it is far cheaper per item (O(64) with a 5x5 solve, no 64x256 table walk). Failure mode: if residual/derivative features do not separate the three anomaly types (e.g. anomalies injected without replacing the sample, or noise scale making spikes invisible), dev accuracy will sit at the majority floor (~0.90) and the family should be dropped.
```

```python
"""label-anomalyfeat: engineered sinusoid-anomaly features + balanced logistic unit.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per 64-byte window (decoded v = x*8/255-4): max|dv|, mean|dv|, max|d2v|,
|mean(first half)-mean(second half)|, max jump of sliding-8 means, zero crossings of v-mean(v),
max|resid|, std(resid), mean|resid| after fixed 2-harmonic least-squares fit.
Threshold tuned on the card's tuning split (last 20% of train.in, file order), then refit on all train.
weights.bin: int32 magic 0x414E4631, F, C=2; float32 mu[F], sd[F], w[F], bias, thr."""
import json, math, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, L = V.shape
    d1 = np.abs(np.diff(V, axis=1))
    f1, f2 = d1.max(1), d1.mean(1)
    f3 = np.abs(np.diff(V, 2, axis=1)).max(1)
    f4 = np.abs(V[:, :L // 2].mean(1) - V[:, L // 2:].mean(1))
    c = np.cumsum(V, axis=1)
    w = 8
    m = (c[:, w:] - c[:, :-w]) / w
    f5 = np.abs(m[:, w:] - m[:, :-w]).max(1)
    vc = V - V.mean(1, keepdims=True)
    f6 = ((vc[:, :-1] < 0) != (vc[:, 1:] < 0)).sum(1).astype(np.float64)
    t = np.arange(L) / L
    B = np.stack([np.ones(L), np.sin(2 * np.pi * t), np.cos(2 * np.pi * t),
                  np.sin(4 * np.pi * t), np.cos(4 * np.pi * t)], 1)
    Gi = np.linalg.inv(B.T @ B)
    R = V - (V @ B @ Gi) @ B.T
    f7, f8, f9 = np.abs(R).max(1), R.std(1), np.abs(R).mean(1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9], 1)


def fit(Z, y, iters):
    n = len(y)
    pw = (n - y.sum()) / max(y.sum(), 1)
    sw = np.where(y == 1, pw, 1.0) / n
    w = np.zeros(Z.shape[1]); b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = vb = 0.0
    for t in range(1, iters + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        e = sw * (p - y)
        gw = Z.T @ e + L2 * w
        gb = e.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(y)
    cut = n - n // 5                      # tuning split: last 20%, file order
    F = features(V)
    mu, sd = F[:cut].mean(0), F[:cut].std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w, b = fit(Z[:cut], y[:cut], ITERS)
    s = Z[:cut] @ w + b
    best_t, best_a = -1e30, -1.0
    for t in np.unique(s):
        a = ((s > t).astype(np.int64) == y[:cut]).mean()
        if a > best_a:
            best_a, best_t = a, t
    mu, sd = F.mean(0), F.std(0)          # refit on all train
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w, b = fit(Z, y, ITERS)
    out = struct.pack("<3i", 0x414E4631, Z.shape[1], 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<2f", float(b), float(best_t))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomalyfeat: ./infer weights.bin in.rec N
 * 9 engineered sinusoid-anomaly features per 64-byte window, one logistic unit.
 * weights.bin: int32 magic 0x414E4631, F, C=2; float32 mu[F], sd[F], w[F], bias, thr.
 * Output record: 4-byte LE length 1, then one class byte. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 9

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static double B[D][5], Gi[5][5];

static void build_basis(void) {
    double G[5][5];
    for (int j = 0; j < D; j++) {
        double t = (double)j / D;
        B[j][0] = 1.0;
        B[j][1] = sin(2.0 * 3.14159265358979323846 * t);
        B[j][2] = cos(2.0 * 3.14159265358979323846 * t);
        B[j][3] = sin(4.0 * 3.14159265358979323846 * t);
        B[j][4] = cos(4.0 * 3.14159265358979323846 * t);
    }
    for (int a = 0; a < 5; a++)
        for (int b = 0; b < 5; b++) {
            double s = 0;
            for (int j = 0; j < D; j++) s += B[j][a] * B[j][b];
            G[a][b] = s;
        }
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) Gi[i][j] = (i == j) ? 1.0 : 0.0;
    for (int c = 0; c < 5; c++) {
        int p = c;
        for (int r = c + 1; r < 5; r++)
            if (fabs(G[r][c]) > fabs(G[p][c])) p = r;
        if (p != c)
            for (int j = 0; j < 5; j++) {
                double t = G[c][j]; G[c][j] = G[p][j]; G[p][j] = t;
                t = Gi[c][j]; Gi[c][j] = Gi[p][j]; Gi[p][j] = t;
            }
        double pv = G[c][c];
        if (fabs(pv) < 1e-12) { fprintf(stderr, "singular basis\n"); exit(3); }
        for (int j = 0; j < 5; j++) { G[c][j] /= pv; Gi[c][j] /= pv; }
        for (int r = 0; r < 5; r++)
            if (r != c) {
                double f = G[r][c];
                for (int j = 0; j < 5; j++) { G[r][j] -= f * G[c][j]; Gi[r][j] -= f * Gi[c][j]; }
            }
    }
}

static void features(const unsigned char *x, double *f) {
    double v[D], mean = 0;
    for (int j = 0; j < D; j++) { v[j] = x[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
    mean /= D;
    double m1 = 0, m2 = 0;
    for (int j = 0; j < D / 2; j++) { m1 += v[j]; m2 += v[j + D / 2]; }
    f[3] = fabs(m1 / (D / 2) - m2 / (D / 2));
    double mx1 = 0, sm1 = 0, mx2 = 0;
    for (int j = 0; j < D - 1; j++) {
        double a = fabs(v[j + 1] - v[j]);
        if (a > mx1) mx1 = a;
        sm1 += a;
        if (j < D - 2) {
            double b = fabs(v[j + 2] - 2 * v[j + 1] + v[j]);
            if (b > mx2) mx2 = b;
        }
    }
    f[0] = mx1; f[1] = sm1 / (D - 1); f[2] = mx2;
    double cm[D + 1];
    cm[0] = 0;
    for (int j = 0; j < D; j++) cm[j + 1] = cm[j] + v[j];
    int w = 8;
    double mx5 = 0;
    for (int j = 0; j + 2 * w <= D; j++) {
        double a = fabs((cm[j + 2 * w] - cm[j + w]) / w - (cm[j + w] - cm[j]) / w);
        if (a > mx5) mx5 = a;
    }
    f[4] = mx5;
    int zc = 0;
    for (int j = 0; j < D - 1; j++)
        if ((v[j] - mean < 0) != (v[j + 1] - mean < 0)) zc++;
    f[5] = (double)zc;
    double c[5];
    for (int a = 0; a < 5; a++) {
        double s = 0;
        for (int j = 0; j < D; j++) s += v[j] * B[j][a];
        c[a] = s;
    }
    double coef[5];
    for (int a = 0; a < 5; a++) {
        double s = 0;
        for (int b = 0; b < 5; b++) s += Gi[a][b] * c[b];
        coef[a] = s;
    }
    double ss = 0, sabs = 0, mxr = 0;
    for (int j = 0; j < D; j++) {
        double r = v[j] - (coef[0] * B[j][0] + coef[1] * B[j][1] + coef[2] * B[j][2] +
                           coef[3] * B[j][3] + coef[4] * B[j][4]);
        ss += r * r;
        sabs += fabs(r);
        if (fabs(r) > mxr) mxr = fabs(r);
    }
    f[6] = mxr; f[7] = sqrt(ss / D); f[8] = sabs / D;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    build_basis();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t F = 0, C = 0;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&F, wb, 4); memcpy(&C, wb + 4, 4);
    if (F != NF || C != 2 || nw != 12 + 4L * (3 * NF + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *W = sd + F;
    float bias = W[F], thr = W[F + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(x + pos + 4, f);
        pos += 4 + k;
        double s = bias;
        for (int j = 0; j < NF; j++) s += W[j] * ((f[j] - (double)mu[j]) / ((double)sd[j] != 0 ? (double)sd[j] : 1.0));
        unsigned char cls = (s > (double)thr) ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```