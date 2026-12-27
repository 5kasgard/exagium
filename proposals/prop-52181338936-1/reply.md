```hypothesis
Family: feat-lin — deterministic hand-crafted anomaly features fed to a multinomial logistic regression.
The task card says anomalies are exactly three kinds: injected spikes, level shifts, and frequency changes on noisy
sinusoids. A linear model on features aimed at those mechanisms (max deviation from a 5-sample moving average,
adjacent 4-sample mean gap for level shifts, per-block cosine/sinusoid energies at k=1,2,3 with adjacent-block
energy gaps for frequency changes, plus diff/extreme-z shape stats and two cross terms) should separate the classes
far better than label-linear's per-byte lookup, which cannot express cross-position comparisons at all. It costs
~25 features × ~a few ops each, so far under label-linear's ~2400 ins/item. Failure mode: if dev accuracy stays
at or below the label-linear front (≈0.9595 at that cost), the feature set is missing the generator's signature.
```
```python
"""feat-lin: hand-crafted anomaly features + multinomial logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process, single thread)
Features per window (decoded x = byte*8/255 - 4): [mean, std, max|d1|, mean|d1|, max|d2|, max|x - movavg5|,
max adjacent-4-mean gap (level shift), extreme z-score, cos/sin block energies (k=1,2,3 x 4 blocks of 16),
max adjacent-block energy gap per k, 2 cross terms]. Standardized on train, softmax Adam, minibatch 64.
Weights file: int32 magic 0x46545231, F, C; float32 mu[F], sd[F], W[F][C] (row-major F x C), b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def movavg(x, w=5):
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.empty(n)
    for t in range(n):
        lo = max(0, t - w // 2)
        hi = min(n, t + w // 2 + 1)
        out[t] = (c[hi] - c[lo]) / (hi - lo)
    return out


def feats_row(x):
    n = len(x)
    m = x.mean()
    s = x.std() or 1.0
    d = np.diff(x)
    d2 = np.diff(d)
    dev = np.abs(x - movavg(x)).max()
    lev = 0.0
    for t in range(n - 7):
        lev = max(lev, abs(x[t:t + 4].mean() - x[t + 4:t + 8].mean()))
    Es = []
    for k in (1, 2, 3):
        for b in range(4):
            blk = x[16 * b:16 * b + 16]
            ang = 2.0 * math.pi * k * np.arange(16 * b, 16 * b + 16) / 16.0
            Es.append(math.hypot((blk * np.cos(ang)).sum(), (blk * np.sin(ang)).sum()) / 8.0)
    E = np.array(Es).reshape(3, 4)
    adj = np.abs(np.diff(E, axis=1)).max(axis=1)
    z = np.abs(x - m).max() / s
    base = np.array([m, s, np.abs(d).max(), np.abs(d).mean(), np.abs(d2).max(), dev, lev, z])
    return np.concatenate([base, E.ravel(), adj, [z * np.abs(d2).max(), lev * np.abs(d).mean()]])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xd = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    Fmat = np.array([feats_row(row) for row in Xd])
    F = Fmat.shape[1]
    mu = Fmat.mean(axis=0)
    sd = Fmat.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((Fmat - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            zb, yy = Z[idx], y[idx]
            S = zb @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = zb.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<2i", 0x46545231, F, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-lin inference: ./infer weights.bin in.rec N
 * Recomputes the same 25 features as train.py (double precision), standardizes, linear scores, argmax
 * (first max wins). Weights file: int32 magic 0x46545231, F, C; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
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

#define MAXD 4096
#define MAXF 256

static void features(const unsigned char *xb, int n, double *f, int *nf) {
    if (n > MAXD) { fprintf(stderr, "item too long\n"); exit(3); }
    double x[MAXD];
    for (int i = 0; i < n; i++) x[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i];
    double m = sum / n;
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (x[i] - m) * (x[i] - m);
    double s = sqrt(ss / n); if (s == 0.0) s = 1.0;
    double csum[MAXD + 1];
    csum[0] = 0.0;
    for (int i = 0; i < n; i++) csum[i + 1] = csum[i] + x[i];
    double dev = 0.0, ad1max = 0.0, ad1sum = 0.0, ad2max = 0.0;
    int p = 0;
    for (int t = 0; t < n; t++) {
        int lo = t - 2 < 0 ? 0 : t - 2, hi = t + 3 > n ? n : t + 3;
        double ma = (csum[hi] - csum[lo]) / (hi - lo);
        double a = fabs(x[t] - ma);
        if (a > dev) dev = a;
    }
    for (int t = 0; t + 1 < n; t++) {
        double a = fabs(x[t + 1] - x[t]);
        if (a > ad1max) ad1max = a;
        ad1sum += a;
        if (t + 2 < n) { double b2 = fabs(x[t + 2] - 2 * x[t + 1] + x[t]); if (b2 > ad2max) ad2max = b2; }
    }
    (void)p;
    double lev = 0.0;
    for (int t = 0; t + 8 <= n; t++) {
        double a = 0, b3 = 0;
        for (int i = 0; i < 4; i++) { a += x[t + i]; b3 += x[t + 4 + i]; }
        a /= 4.0; b3 /= 4.0;
        double g = fabs(a - b3);
        if (g > lev) lev = g;
    }
    double zmax = 0.0;
    for (int i = 0; i < n; i++) { double a = fabs(x[i] - m); if (a > zmax) zmax = a; }
    double z = zmax / s;
    double E[12];
    for (int k = 1; k <= 3; k++)
        for (int b4 = 0; b4 < 4; b4++) {
            double cs = 0, sn = 0;
            for (int i = 0; i < 16; i++) {
                double ang = 2.0 * M_PI * k * (16 * b4 + i) / 16.0;
                cs += x[16 * b4 + i] * cos(ang);
                sn += x[16 * b4 + i] * sin(ang);
            }
            E[k * 4 - 4 + b4] = sqrt(cs * cs + sn * sn) / 8.0;
        }
    double adj[3];
    for (int k = 0; k < 3; k++) {
        double g = 0.0;
        for (int b4 = 0; b4 + 1 < 4; b4++) {
            double a = fabs(E[k * 4 + b4 + 1] - E[k * 4 + b4]);
            if (a > g) g = a;
        }
        adj[k] = g;
    }
    int i = 0;
    f[i++] = m; f[i++] = s; f[i++] = ad1max; f[i++] = ad1sum / (n > 1 ? n - 1 : 1);
    f[i++] = ad2max; f[i++] = dev; f[i++] = lev; f[i++] = z;
    for (int e = 0; e < 12; e++) f[i++] = E[e];
    for (int e = 0; e < 3; e++) f[i++] = adj[e];
    f[i++] = z * ad2max; f[i++] = lev * (ad1sum / (n > 1 ? n - 1 : 1));
    *nf = i;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46545231 || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 12L + 4L * (F + F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * MAXF);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 9) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        int nf; features(xi, (int)k, fv, &nf);
        if (nf != (int)F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double v = (fv[j] - mu[j]) / (sd[j] == 0.0f ? 1.0f : sd[j]);
            for (int c = 0; c < C; c++) sc[c] += (float)(v * W[(long)j * C + c]);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```