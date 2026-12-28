```hypothesis
Family: label-sigstat — logistic regression over handcrafted window statistics (second-difference
spike/level features + per-frequency Goertzel band energies for the frequency-change anomaly), not a
table over raw bytes. Anomalies here are local (spike: huge second difference), global (level shift:
half-mean difference, rolling-mean jump) or spectral (frequency change: redistributed band energies),
so 15 such features should separate classes far better than a linear model on z-scored raw bytes,
which must learn sinusoid structure from scratch. All features are computed identically (double) in
train.py and infer.c, so the C re-derives them; train.py only fits a small softmax head (deterministic,
seconds). Failure mode: if dev accuracy of sigstat <= label-linear's, the anomalies are not captured by
these statistics and the family should be dropped.
```

```python
"""label-sigstat: softmax over handcrafted anomaly statistics for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (double math, recomputed identically in infer.c):
  f0 mean|d2|, f1 max|d2|, f2 std(d2), f3 mean(y[:32])-mean(y[32:]), f4 max|d2|/(mean|d2|+1e-6),
  f5..f12 log1p(Goertzel energy of band k=1..8 over the 64 samples), f13 low-band share, f14 high-band share.
Weights file: int32 magic 0x46545231, F, C; float32 mu[F], sd[F], W[C][F] (row-major), b[C]."""
import json, struct, sys

import numpy as np

MAGIC, SEED, EPOCHS, LR, L2 = 0x46545231, 1, 500, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = X.astype(np.float64) / 127.5 - 1.0
    d2 = y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]
    ang = 2.0 * np.pi * np.arange(1, 9)[None, :] * np.arange(64)[:, None] / 64.0
    cs, sn = np.cos(ang), np.sin(ang)
    A, B = y @ cs, y @ sn
    E = A * A + B * B
    tot = E.sum(1) + 1e-9
    cols = [np.abs(d2).mean(1), np.abs(d2).max(1), d2.std(1),
            y[:, :32].mean(1) - y[:, 32:].mean(1),
            np.abs(d2).max(1) / (np.abs(d2).mean(1) + 1e-6)]
    cols += [np.log1p(E[:, k]) for k in range(8)]
    cols += [E[:, :4].sum(1) / tot, E[:, 4:].sum(1) / tot]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((C, F))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        S = Z @ W.T + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW, gb = G.T @ Z + L2 * W, G.sum(0)
        t += 1
        mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
        mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    Fl = F.shape[1]
    out = (struct.pack("<3i", MAGIC, Fl, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigstat: ./infer weights.bin in.rec N — recomputes the 15 handcrafted features in double
 * (identical formulas to train.py), standardizes, scores with softmax weights, argmax (first wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

#define F 15
#define D 64

static void features(const unsigned char *xi, double *f) {
    double y[D], d2[D - 2];
    for (int i = 0; i < D; i++) y[i] = xi[i] / 127.5 - 1.0;
    double sa = 0, sm = 0, mx = 0, s = 0, s2 = 0;
    for (int i = 0; i < D - 2; i++) {
        double v = y[i + 2] - 2.0 * y[i + 1] + y[i];
        d2[i] = v;
        double a = fabs(v);
        sa += a; if (a > mx) mx = a;
        s += v; s2 += v * v;
    }
    int m = D - 2;
    double mean = s / m, var = s2 / m - mean * mean;
    if (var < 0) var = 0;
    double lmean = 0, rmean = 0;
    for (int i = 0; i < 32; i++) { lmean += y[i]; rmean += y[i + 32]; }
    lmean /= 32.0; rmean /= 32.0;
    f[0] = sa / m;
    f[1] = mx;
    f[2] = sqrt(var);
    f[3] = lmean - rmean;
    f[4] = mx / (sa / m + 1e-6);
    double E[8], tot = 0;
    for (int k = 1; k <= 8; k++) {
        double A = 0, B = 0;
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * k * i / 64.0;
            A += y[i] * cos(a);
            B += y[i] * sin(a);
        }
        E[k - 1] = A * A + B * B;
        tot += E[k - 1];
    }
    tot += 1e-9;
    for (int k = 0; k < 8; k++) f[5 + k] = log1p(E[k]);
    double lo = 0, hi = 0;
    for (int k = 0; k < 4; k++) lo += E[k];
    for (int k = 4; k < 8; k++) hi += E[k];
    f[13] = lo / tot;
    f[14] = hi / tot;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, Fh, C;
    memcpy(&magic, wb, 4); memcpy(&Fh, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46545231 || Fh != F || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12 + 4L * (2 * F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], sc[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += W[(long)c * F + j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```