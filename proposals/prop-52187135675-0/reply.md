```hypothesis
Family: label-specres — spectral-residual feature detector + logistic head. For each 64-sample window, decode bytes to floats, run a 10-frequency Goertzel/DFT, fit and subtract the dominant sinusoid (then the top two), and reduce the window to 14 robust features: level, spread, max/mean/std of the one- and two-tone residuals, max first/second differences, half-window mean shift, second-best/best power ratio, best cycle index, amplitude, and residual spike excess. These directly expose all three injected anomaly types (spike -> huge max residual/spike excess; level shift -> split-mean diff and residual floor; frequency change -> phase mismatch leaves large residuals). A plain z-scored multinomial logistic head on these features should land near the ~0.98 of feature-MLP proposals at a few thousand instructions per item (only 640 trig accumulations per window), beating label-linear (0.9595) on accuracy at comparable cost. Failure mode: if the residual features do not separate the classes, dev accuracy will sit near the majority floor (0.9) and the family should be dropped.
```
```python
"""Spectral-residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Per window: decode bytes (x = b*8/255 - 4), Goertzel over cycles 1..min(10, d//2),
subtract best sinusoid (r1) and best-two (r2); 14 features; z-score; softmax (Adam, full batch).
Weights: int32 magic 0x414E4631, d, NF, C; float32 mu[NF], inv[NF], W[NF*C], b[C]."""
import json, struct, sys

import numpy as np

NF = 14
SEED, LR, L2, ITERS = 1, 0.05, 1e-4, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    K = min(10, d // 2)
    t = np.arange(d)
    Ck = np.zeros((K, d))
    Sk = np.zeros((K, d))
    for k in range(1, K + 1):
        Ck[k - 1] = np.cos(2.0 * np.pi * k * t / d)
        Sk[k - 1] = np.sin(2.0 * np.pi * k * t / d)
    ck = X @ Ck.T
    sk = X @ Sk.T
    p = ck * ck + sk * sk
    kb = np.argmax(p, axis=1)
    idx = np.arange(n)
    pbest = p[idx, kb]
    p2 = p.copy()
    p2[idx, kb] = -1.0
    ks = np.argmax(p2, axis=1)
    m = X.mean(axis=1)
    h1 = m + 2.0 / d * (ck[idx, kb, None] * Ck[kb] + sk[idx, kb, None] * Sk[kb])
    r1 = X - h1
    r2 = r1 - 2.0 / d * (ck[idx, ks, None] * Ck[ks] + sk[idx, ks, None] * Sk[ks])
    a1 = np.abs(r1)
    a2 = np.abs(r2)
    d1 = np.abs(np.diff(X, axis=1)).max(axis=1)
    d2 = np.abs(X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]).max(axis=1)
    split = np.abs(X[:, d // 2:].mean(axis=1) - X[:, :d // 2].mean(axis=1))
    ratio = np.where(pbest > 0.0, p[idx, ks] / np.maximum(pbest, 1e-300), 0.0)
    amp = 2.0 * np.sqrt(np.maximum(pbest, 0.0)) / d
    spike = a1.max(axis=1) - a1.mean(axis=1)
    return np.stack([m, X.std(axis=1), a1.max(axis=1), a1.mean(axis=1), r1.std(axis=1),
                     d1, d2, split, ratio, kb.astype(np.float64), amp,
                     a2.max(axis=1), a2.mean(axis=1), spike], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    inv = np.where(sd > 0, 1.0 / np.maximum(sd, 1e-12), 0.0)
    Z = (F - mu) * inv
    Zb = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    W = np.zeros((NF + 1, C))
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    n = len(Z)
    for it in range(1, ITERS + 1):
        S = Zb @ W
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        G = Zb.T @ P / n
        G[:-1] += L2 * W[:-1]
        m = 0.9 * m + 0.1 * G
        v = 0.999 * v + 0.001 * G * G
        W -= LR * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
    Wf = W[:-1].astype(np.float32)
    bf = W[-1].astype(np.float32)
    out = struct.pack("<4i", 0x414E4631, d, NF, C)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Spectral-residual features + logistic head: ./infer weights.bin in.rec N
 * Weight file: int32 magic 0x414E4631, d, NF, C; float32 mu[NF], inv[NF], W[NF*C], b[C].
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define NF 14

static const double PI = 3.14159265358979323846;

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

static int K, kb, ksb;
static double m, pbest;

static void features(const double *x, int d, double *F) {
    double ck[10], sk[10], p[10], r1[MAXD];
    m = 0.0;
    for (int t = 0; t < d; t++) m += x[t];
    m /= d;
    for (int k = 1; k <= K; k++) {
        double c = 0.0, s = 0.0;
        for (int t = 0; t < d; t++) {
            double a = 2.0 * PI * k * t / d;
            c += x[t] * cos(a);
            s += x[t] * sin(a);
        }
        ck[k - 1] = c; sk[k - 1] = s; p[k - 1] = c * c + s * s;
    }
    kb = 0;
    for (int i = 1; i < K; i++) if (p[i] > p[kb]) kb = i;
    ksb = kb == 0 ? (K > 1 ? 1 : 0) : 0;
    for (int i = 0; i < K; i++) if (i != kb && p[i] > p[ksb]) ksb = i;
    pbest = p[kb];
    double m1 = 0.0, mae1 = 0.0, mx1 = 0.0, mae2 = 0.0, mx2 = 0.0;
    for (int t = 0; t < d; t++) {
        double a = 2.0 * PI * (kb + 1) * t / d;
        double h = m + 2.0 / d * (ck[kb] * cos(a) + sk[kb] * sin(a));
        r1[t] = x[t] - h;
        double fa = fabs(r1[t]);
        m1 += r1[t]; mae1 += fa; if (fa > mx1) mx1 = fa;
        double b = 2.0 * PI * (ksb + 1) * t / d;
        double h2 = h + 2.0 / d * (ck[ksb] * cos(b) + sk[ksb] * sin(b));
        double fa2 = fabs(x[t] - h2);
        mae2 += fa2; if (fa2 > mx2) mx2 = fa2;
    }
    m1 /= d; mae1 /= d; mae2 /= d;
    double v1 = 0.0;
    for (int t = 0; t < d; t++) { double e = r1[t] - m1; v1 += e * e; }
    v1 = sqrt(v1 / d);
    double mx1d = 0.0, mx2d = 0.0;
    for (int t = 0; t + 1 < d; t++) { double e = fabs(x[t + 1] - x[t]); if (e > mx1d) mx1d = e; }
    for (int t = 0; t + 2 < d; t++) {
        double e = fabs(x[t + 2] - 2.0 * x[t + 1] + x[t]);
        if (e > mx2d) mx2d = e;
    }
    double m1h = 0.0, m2h = 0.0;
    for (int t = 0; t < d / 2; t++) { m1h += x[t]; m2h += x[t + d / 2]; }
    m1h /= d / 2; m2h /= d / 2;
    double ratio = pbest > 0.0 ? p[ksb] / pbest : 0.0;
    double amp = 2.0 * sqrt(pbest > 0.0 ? pbest : 0.0) / d;
    F[0] = m;
    F[1] = 0.0;
    for (int t = 0; t < d; t++) { double e = x[t] - m; F[1] += e * e; }
    F[1] = sqrt(F[1] / d);
    F[2] = mx1;
    F[3] = mae1;
    F[4] = v1;
    F[5] = mx1d;
    F[6] = mx2d;
    F[7] = fabs(m2h - m1h);
    F[8] = ratio;
    F[9] = (double)kb;
    F[10] = amp;
    F[11] = mx2;
    F[12] = mae2;
    F[13] = mx1 - mae1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], C = hd[3];
    if (d < 4 || d > MAXD || nf != NF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + nf;
    const float *W = inv + nf, *b = W + (long)nf * C;
    K = d / 2; if (K > 10) K = 10;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xd[MAXD], F[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int t = 0; t < d; t++) xd[t] = xi[t] * (8.0 / 255.0) - 4.0;
        features(xd, d, F);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < nf; j++) {
            double f = (F[j] - (double)mu[j]) * (double)inv[j];
            for (int c = 0; c < C; c++) s[c] += (double)W[(long)j * C + c] * f;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```