```hypothesis
Family: feat-mlp2 — a small hand-crafted-feature MLP (one ReLU layer) for the anomaly windows. Instead of
learning filters from raw bytes (cnn/conv families, which mostly failed or plateaued near 0.965), I decode the
bytes to signal values and compute 19 cheap deterministic features that directly match the three injection types:
level shift (half-mean gap), spike (max/mean residual vs a 3-sample running median), frequency change (half-window
Goertzel magnitude differences at k=1..8, normalized by window std) plus basic stats (mean/std/max, zero-crossing
rates, half-window first-difference std). Features are standardized with training stats and fed to a 16-unit ReLU
MLP trained with Adam. Weights export as raw doubles; infer.c recomputes the same features in C (libc/libm only,
static trig tables, no per-item sin/cos calls). Expected cost ~4-6k instructions/item at accuracy near the 0.98
feature-family frontier, beating label-linear. Failure mode: if the engineered features do not separate the three
anomaly types, dev accuracy will sit at or below the ~0.905 majority floor or well under label-linear; then the
feature set (not the head) is the problem.
```

```python
"""feat-mlp2: engineered-signal-feature MLP for the anomaly task (label family).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
19 features per 64-sample window (decoded x = b*8/255 - 4): mean, std, max|x|, half-mean gap (level shift),
max and mean |x - median3(x)| (spike), zero-crossing rates (full / half1 / half2), first-difference std per half,
and Goertzel half-window magnitude differences |F1(k)|-|F2(k)| /(std) for k=1..8 (frequency change).
Standardized, then a 19->16 ReLU -> 2 softmax MLP, Adam lr 3e-3, L2 1e-4, batch 64, <=100 epochs.
Weights file: int32 magic 0x414E4631, d=19, H=16, C, then float64 mu[d], sd[d], W1[d*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, MAX_EPOCHS, SAMPLES = 1, 16, 3e-3, 1e-4, 64, 100, 600000
MAGIC = 0x414E4631
D = 19


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    Xf = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(Xf)
    F = np.empty((n, D))
    mean = Xf.mean(1)
    std = Xf.std(1) + 1e-12
    F[:, 0] = mean
    F[:, 1] = Xf.std(1)
    F[:, 2] = np.abs(Xf).max(1)
    F[:, 3] = Xf[:, 32:].mean(1) - Xf[:, :32].mean(1)
    left = np.concatenate([Xf[:, :1], Xf[:, :-1]], axis=1)
    right = np.concatenate([Xf[:, 1:], Xf[:, -1:]], axis=1)
    med = np.median(np.stack([left, Xf, right]), axis=0)
    res = np.abs(Xf - med)
    F[:, 4] = res.max(1)
    F[:, 5] = res.mean(1)
    s = Xf > mean[:, None]
    F[:, 6] = np.sum(s[:, 1:] != s[:, :-1], axis=1) / 63.0
    F[:, 7] = np.sum(s[:, 1:32] != s[:, :31], axis=1) / 31.0
    F[:, 8] = np.sum(s[:, 33:] != s[:, 32:63], axis=1) / 31.0
    d1 = np.diff(Xf, axis=1)
    F[:, 9] = d1[:, :31].std(1)
    F[:, 10] = d1[:, 32:].std(1)
    ii = np.arange(32)
    for k in range(1, 9):
        ang = 2.0 * math.pi * k * ii / 64.0
        c, sn = np.cos(ang), np.sin(ang)
        a1 = np.hypot(Xf[:, :32] @ c, Xf[:, :32] @ sn)
        a2 = np.hypot(Xf[:, 32:] @ c, Xf[:, 32:] @ sn)
        F[:, 10 + k] = (a1 - a2) / std
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D))
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H))
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hh = np.maximum(S, 0.0)
            L = hh @ W2 + b2
            L = L - L.max(1, keepdims=True)
            P = np.exp(L)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P / len(yy)
            gS = (g @ W2.T) * (S > 0)
            grads = [z.T @ gS + L2 * W1, gS.sum(0), hh.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i2, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i2]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, H, C)
    for arr in (mu, sd, W1, b1, W2, b2):
        out += np.ascontiguousarray(arr, dtype="<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp2 inference: ./infer weights.bin in.rec N
 * Recomputes the 19 engineered features (see train.py) per 64-byte record in double, standardizes with the
 * stored mu/sd, runs the 19->16 ReLU -> C softmax head, writes the argmax class byte per record.
 * Weights: int32 magic 0x414E4631, d(=19), H, C; float64 mu[d], sd[d], W1[d*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
static double COS[8][32], SIN[8][32];

static void init_tables(void) {
    for (int k = 1; k <= 8; k++)
        for (int i = 0; i < 32; i++) {
            double a = 2.0 * PI * k * i / 64.0;
            COS[k - 1][i] = cos(a);
            SIN[k - 1][i] = sin(a);
        }
}

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static double med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { b = c; }
    return a > b ? a : b;
}

static void features(const unsigned char *b, double *F) {
    double x[64], mean = 0.0, std = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = b[i] * (8.0 / 255.0) - 4.0; mean += x[i]; }
    mean /= 64.0;
    for (int i = 0; i < 64; i++) { double dv = x[i] - mean; std += dv * dv; }
    std = sqrt(std / 64.0) + 1e-12;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    m1 /= 32.0; m2 /= 32.0;
    double mx = 0.0, resmax = 0.0, ressum = 0.0;
    for (int i = 0; i < 64; i++) {
        if (fabs(x[i]) > mx) mx = fabs(x[i]);
        double l = x[i > 0 ? i - 1 : 0], r = x[i < 63 ? i + 1 : 63];
        double rv = fabs(x[i] - med3(l, x[i], r));
        if (rv > resmax) resmax = rv;
        ressum += rv;
    }
    int zc = 0, zc1 = 0, zc2 = 0;
    for (int i = 0; i < 63; i++)
        if ((x[i] > mean) != (x[i + 1] > mean)) zc++;
    for (int i = 0; i < 31; i++) {
        if ((x[i] > mean) != (x[i + 1] > mean)) zc1++;
        if ((x[32 + i] > mean) != (x[33 + i] > mean)) zc2++;
    }
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < 31; i++) {
        double d1 = x[i + 1] - x[i], d2 = x[33 + i] - x[32 + i];
        s1 += d1 * d1; s2 += d2 * d2;
    }
    F[0] = mean; F[1] = std; F[2] = mx; F[3] = m2 - m1;
    F[4] = resmax; F[5] = ressum / 64.0;
    F[6] = zc / 63.0; F[7] = zc1 / 31.0; F[8] = zc2 / 31.0;
    F[9] = sqrt(s1 / 31.0); F[10] = sqrt(s2 / 31.0);
    for (int k = 1; k <= 8; k++) {
        double r1 = 0.0, i1 = 0.0, r2 = 0.0, i2 = 0.0;
        for (int i = 0; i < 32; i++) {
            r1 += x[i] * COS[k - 1][i];
            i1 += x[i] * SIN[k - 1][i];
            r2 += x[32 + i] * COS[k - 1][i];
            i2 += x[32 + i] * SIN[k - 1][i];
        }
        double a1 = sqrt(r1 * r1 + i1 * i1), a2 = sqrt(r2 * r2 + i2 * i2);
        F[10 + k] = (a1 - a2) / std;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, H, C;
    memcpy(&d, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d != 19 || H < 1 || C < 1 || C > 256 ||
        nw != 16L + 8L * (2L * d + (long)d * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + d;
    const double *W1 = sd + d;
    const double *b1 = W1 + (long)d * H;
    const double *W2 = b1 + H;
    const double *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * d);
    double *hid = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    unsigned char out1;
    init_tables();
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, F);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < d; j++) a += ((F[j] - mu[j]) / sd[j]) * W1[(long)j * H + h];
            hid[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int h = 0; h < H; h++) a += hid[h] * W2[(long)h * C + c];
            sc[c] = a;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = c;
        out1 = (unsigned char)best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```