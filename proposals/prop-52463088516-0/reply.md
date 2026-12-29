```hypothesis
Family: label-statfeat — hand-crafted signal-statistics features + a small ReLU MLP.
The three anomaly types have direct statistical signatures: spikes show up in robust max-deviation
(max|x-median| vs MAD) and spike counts; level shifts in the first-half/second-half mean gap;
frequency changes in lag-1/lag-2 autocorrelation, zero crossings, mean |first/second difference|,
and DFT magnitudes at k=1..8. A ~27-feature vector captures all three mechanisms explicitly, so a
tiny MLP should beat raw-byte linear tables (which must discover these statistics from 64-byte
lookups) at far lower inference cost than conv/CNN families (one feature pass + 27x16 MLP).
Failure mode: if injected anomalies are subtler than these statistics (e.g. small phase shifts),
dev accuracy will stay at or below label-linear (~0.96) and the family should be dropped.
```
```python
"""Statistical-feature MLP for the anomaly task (label-statfeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process)
Features per 64-sample window (decoded v = b/255*8 - 4): mean, std, min, max, median, MAD,
max|v-median|, mean first 32, mean last 32, their gap, lag-1/lag-2 autocorrelation, zero crossings
of v-mean, mean|diff|, max|diff|, mean|2nd diff|, skew, kurtosis, robust spike count, and |DFT|
magnitudes at k=1..8. Features are z-scored; a H-unit ReLU MLP is trained with Adam (softmax CE).
Weights format: int32 magic 0x41465431, D, H, C; float64 mu[D], sd[D];
float32 W1[D][H], b1[H], W2[H][C], b2[C]. infer.c recomputes the same features in double."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 300
MAGIC = 0x41465431  # "AFT1"
D = 27


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    F = np.empty((n, D), np.float64)
    m = V.mean(1)
    s = V.std(1)
    med = np.median(V, 1)
    dev = np.abs(V - med[:, None])
    mad = np.median(dev, 1)
    vc = V - m[:, None]
    den = (vc * vc).sum(1) + 1e-12
    F[:, 0] = m
    F[:, 1] = s
    F[:, 2] = V.min(1)
    F[:, 3] = V.max(1)
    F[:, 4] = med
    F[:, 5] = mad
    F[:, 6] = dev.max(1)
    F[:, 7] = V[:, :32].mean(1)
    F[:, 8] = V[:, 32:].mean(1)
    F[:, 9] = F[:, 8] - F[:, 7]
    F[:, 10] = (vc[:, :-1] * vc[:, 1:]).sum(1) / den
    F[:, 11] = (vc[:, :-2] * vc[:, 2:]).sum(1) / den
    F[:, 12] = (vc[:, 1:] * vc[:, :-1] < 0).sum(1).astype(np.float64)
    dif = np.diff(V, 1)
    F[:, 13] = np.abs(dif).mean(1)
    F[:, 14] = np.abs(dif).max(1)
    F[:, 15] = np.abs(np.diff(V, 2)).mean(1)
    z = vc / (s[:, None] + 1e-12)
    F[:, 16] = (z ** 3).mean(1)
    F[:, 17] = (z ** 4).mean(1) - 3.0
    F[:, 18] = (dev > 4 * mad[:, None] + 1e-12).sum(1).astype(np.float64)
    j0 = np.arange(d)
    for k in range(1, 9):
        ang = 2 * math.pi * k * j0 / d
        re = (V * np.cos(ang)).sum(1) / (d / 2)
        im = (V * np.sin(ang)).sum(1) / (d / 2)
        F[:, 18 + k] = np.hypot(re, im)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    if d != 64:
        sys.exit("this family assumes 64-sample windows")
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(V)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = ((F - mu) / sd).astype(np.float64)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / (D + H)))
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H))
    b2 = np.zeros(C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    params = [W1, b1, W2, b2]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            zb, yy = Z[idx], y[idx]
            a = zb @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy))
            gh = (g @ W2.T) * (a > 0)
            grads = [zb.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, H, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statfeat: ./infer weights.bin in.rec N
 * Recomputes the 27 statistical features per 64-sample window (double precision, same formulas as
 * train.py), z-scores them, runs a small ReLU MLP, writes one byte (argmax class, first max wins).
 * Weights format: int32 magic 0x41465431, D, H, C; float64 mu[D], sd[D];
 * float32 W1[D][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 27
#define WIN 64

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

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

static void features(const unsigned char *b, double *f) {
    double v[WIN], srt[WIN], m = 0.0, s = 0.0;
    for (int j = 0; j < WIN; j++) { v[j] = b[j] / 255.0 * 8.0 - 4.0; m += v[j]; }
    m /= WIN;
    for (int j = 0; j < WIN; j++) { double t = v[j] - m; s += t * t; }
    s = sqrt(s / WIN);
    double mn = v[0], mxv = v[0];
    for (int j = 1; j < WIN; j++) {
        if (v[j] < mn) mn = v[j];
        if (v[j] > mxv) mxv = v[j];
    }
    memcpy(srt, v, sizeof v);
    qsort(srt, WIN, sizeof(double), cmpd);
    double med = (srt[31] + srt[32]) / 2.0;
    double mad, mx = 0.0;
    for (int j = 0; j < WIN; j++) {
        srt[j] = fabs(v[j] - med);
        if (srt[j] > mx) mx = srt[j];
    }
    qsort(srt, WIN, sizeof(double), cmpd);
    mad = (srt[31] + srt[32]) / 2.0;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[32 + j]; }
    m1 /= 32.0; m2 /= 32.0;
    double den = 0.0, ac1 = 0.0, ac2 = 0.0, zc = 0.0, sk = 0.0, ku = 0.0, spike = 0.0;
    for (int j = 0; j < WIN; j++) {
        double t = v[j] - m, zz = t / (s + 1e-12);
        den += t * t; sk += zz * zz * zz; ku += zz * zz * zz * zz;
        if (fabs(v[j] - med) > 4.0 * mad + 1e-12) spike += 1.0;
    }
    for (int j = 0; j < WIN - 1; j++) {
        ac1 += (v[j] - m) * (v[j + 1] - m);
        if ((v[j] - m) * (v[j + 1] - m) < 0.0) zc += 1.0;
    }
    for (int j = 0; j < WIN - 2; j++) ac2 += (v[j] - m) * (v[j + 2] - m);
    ac1 /= den + 1e-12; ac2 /= den + 1e-12;
    double meand = 0.0, maxd = 0.0, meand2 = 0.0;
    for (int j = 0; j < WIN - 1; j++) {
        double a = fabs(v[j + 1] - v[j]);
        meand += a; if (a > maxd) maxd = a;
    }
    meand /= WIN - 1;
    for (int j = 0; j < WIN - 2; j++) meand2 += fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]);
    meand2 /= WIN - 2;
    f[0] = m; f[1] = s; f[2] = mn; f[3] = mxv; f[4] = med; f[5] = mad; f[6] = mx;
    f[7] = m1; f[8] = m2; f[9] = m2 - m1; f[10] = ac1; f[11] = ac2; f[12] = zc;
    f[13] = meand; f[14] = maxd; f[15] = meand2;
    f[16] = sk / WIN; f[17] = ku / WIN - 3.0; f[18] = spike;
    for (int k = 1; k <= 8; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < WIN; j++) {
            double ang = 2.0 * M_PI * k * j / WIN;
            re += v[j] * cos(ang); im += v[j] * sin(ang);
        }
        f[18 + k] = hypot(re, im) / 32.0;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, Din, Hin, Cin;
    memcpy(&mg, wb, 4); memcpy(&Din, wb + 4, 4); memcpy(&Hin, wb + 8, 4); memcpy(&Cin, wb + 12, 4);
    if (mg != 0x41465431 || Din != D || Hin < 1 || Hin > 4096 || Cin < 1 || Cin > 256) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    long need = 16 + 16L * D + 4L * (D * Hin + Hin + (long)Hin * Cin + Cin);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + D;
    const float *W1 = (const float *)(sd + D), *b1 = W1 + (long)D * Hin;
    const float *W2 = b1 + Hin, *b2 = W2 + (long)Hin * Cin;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D];
    double *acc = malloc(sizeof(double) * Hin);
    float *sc = malloc(sizeof(float) * Cin);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != WIN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WIN); return 3; }
        features(xi, f);
        for (int u = 0; u < Hin; u++) {
            double a = b1[u];
            for (int j = 0; j < D; j++) a += ((f[j] - mu[j]) / sd[j]) * (double)W1[(long)j * Hin + u];
            acc[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < Cin; c++) {
            double t = b2[c];
            for (int u = 0; u < Hin; u++) t += acc[u] * (double)W2[(long)u * Cin + c];
            sc[c] = (float)t;
        }
        unsigned char best = 0;
        for (int c = 1; c < Cin; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```