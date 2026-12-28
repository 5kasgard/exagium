```hypothesis
Family: anomfeat-mlp — a 19-feature anomaly detector + small ReLU MLP, computed natively in infer.c.
The card's anomalies are structured (isolated ±8sd spike, +6sd level shift, mid-window frequency change) and the
carrier is a smooth noisy sinusoid, so ~20 cheap statistics (mean/std, half-split mean+std gap, max/std of first
differences, moving-neighbour spike score and exceedance count, max |z|, lag-1 autocorrelation, 8 half-window
DFT amplitude differences at k=1..8 cycles/half, high/low spectral ratio) should separate classes almost linearly.
A 16-unit MLP on standardized features should approach the feat-mlp accuracy (~0.98) at a few thousand
instructions per item, beating label-linear (which must learn byte tables with no temporal structure) on both
axes. Failure mode: if dev accuracy <= label-linear's or features misfit the C/training implementations
(mismatches show as accuracy near the 0.905 floor), the family does not work.
```

```python
"""anomfeat-mlp: hand-crafted anomaly features + one hidden ReLU layer, for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (19, identical to infer.c): mean, std, half-mean gap, half-std gap, max|diff|/sd(diff), sd(diff)/s,
spike max |v - mean(4 clipped neighbours)|/s, count of those > 4s, max|z|, lag-1 autocorr, 8 half-window DFT
amplitude differences (k=1..8 cycles per 32 samples, /s), high/low half-spectral energy ratio.
Weights format: int32 magic 0x41464D31, d, F, H, C; float32 mu[F], inv[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, POS_W = 1, 3e-3, 1e-4, 64, 600000, 100, 2.0
MAGIC, D = 0x41464D31, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n = V.shape[0]
    m = V.mean(1)
    s = np.maximum(V.std(1), 1e-6)
    m1, m2 = V[:, :32].mean(1), V[:, 32:].mean(1)
    s1, s2 = V[:, :32].std(1), V[:, 32:].std(1)
    Dif = np.diff(V, axis=1)
    maxd = np.abs(Dif).max(1)
    stdd = np.maximum(Dif.std(1), 1e-6)
    pad = np.pad(V, ((0, 0), (2, 2)), mode="edge")
    nb = (pad[:, :64] + pad[:, 1:65] + pad[:, 3:67] + pad[:, 4:68]) / 4.0
    E = np.abs(V - nb)
    spike = E.max(1) / s
    cnt = (E > 4.0 * s[:, None]).sum(1).astype(np.float64)
    zmax = np.abs(V - m[:, None]).max(1) / s
    ac1 = ((V[:, :-1] - m[:, None]) * (V[:, 1:] - m[:, None])).sum(1) / 63.0 / (s * s)
    t = np.arange(32.0)
    a1 = np.zeros((n, 8)); a2 = np.zeros((n, 8))
    for k in range(1, 9):
        ang = 2.0 * np.pi * k * t / 32.0
        c, sn = np.cos(ang), np.sin(ang)
        a1[:, k - 1] = np.hypot(V[:, :32] @ c, V[:, :32] @ sn)
        a2[:, k - 1] = np.hypot(V[:, 32:] @ c, V[:, 32:] @ sn)
    spec = (a2 - a1) / s[:, None]
    tot = (a1 ** 2 + a2 ** 2).sum(1)
    hf = (a1[:, 4:] ** 2 + a2[:, 4:] ** 2).sum(1) / np.maximum(tot, 1e-9)
    return np.column_stack([m, s, m2 - m1, s2 - s1, maxd / stdd, stdd / s, spike, cnt, zmax, ac1, spec, hf])


def main():
    card = json.load(open(sys.argv[1]))
    raw = records(sys.argv[2])
    X = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(V)
    mu = F.mean(0)
    sd = np.maximum(F.std(0), 1e-6)
    Z = ((F - mu) / sd).astype(np.float64)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    w = np.where(y == 1, POS_W, 1.0)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            S = z @ W1 + b1
            hmask = S > 0
            h = S * hmask
            Sc = h @ W2 + b2
            Sc = Sc - Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None]
            P /= ww.sum()
            g = P.astype(np.float64)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, k, H, C)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomfeat-mlp: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes 19 anomaly features (identical to train.py), standardizes with stored
 * mu/inv, one ReLU hidden layer, argmax class (first max wins). Output: one byte per record.
 * Weights: int32 magic 0x41464D31, d, F, H, C; float32 mu[F], inv[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define HALF 32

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

static double CS[9][HALF], SN[9][HALF];

static void init_trig(void) {
    for (int k = 1; k <= 8; k++)
        for (int t = 0; t < HALF; t++) {
            double a = 2.0 * M_PI * k * t / HALF;
            CS[k][t] = cos(a); SN[k][t] = sin(a);
        }
}

static void features(const unsigned char *b, const double *mu, const double *inv, double *z) {
    double v[D], dif[D - 1], f[19];
    for (int t = 0; t < D; t++) v[t] = b[t] * (8.0 / 255.0) - 4.0;
    double m = 0;
    for (int t = 0; t < D; t++) m += v[t];
    m /= D;
    double var = 0;
    for (int t = 0; t < D; t++) var += (v[t] - m) * (v[t] - m);
    var /= D;
    double s = sqrt(var); if (s < 1e-6) s = 1e-6;
    double m1 = 0, m2 = 0;
    for (int t = 0; t < HALF; t++) { m1 += v[t]; m2 += v[HALF + t]; }
    m1 /= HALF; m2 /= HALF;
    double v1 = 0, v2 = 0;
    for (int t = 0; t < HALF; t++) { v1 += (v[t] - m1) * (v[t] - m1); v2 += (v[HALF + t] - m2) * (v[HALF + t] - m2); }
    double s1 = sqrt(v1 / HALF), s2 = sqrt(v2 / HALF);
    double dmean = 0;
    for (int t = 0; t < D - 1; t++) { dif[t] = v[t + 1] - v[t]; dmean += dif[t]; }
    dmean /= (D - 1);
    double dvar = 0, maxd = 0;
    for (int t = 0; t < D - 1; t++) {
        double d = dif[t] - dmean; dvar += d * d;
        if (fabs(dif[t]) > maxd) maxd = fabs(dif[t]);
    }
    dvar /= (D - 1);
    double sd = sqrt(dvar); if (sd < 1e-6) sd = 1e-6;
    double spike = 0; int cnt = 0;
    for (int t = 0; t < D; t++) {
        int i1 = t >= 2 ? t - 2 : 0, i2 = t >= 1 ? t - 1 : 0;
        int i3 = t < D - 1 ? t + 1 : D - 1, i4 = t < D - 2 ? t + 2 : D - 1;
        double nb = (v[i1] + v[i2] + v[i3] + v[i4]) / 4.0;
        double e = fabs(v[t] - nb);
        if (e > spike) spike = e;
        if (e > 4.0 * s) cnt++;
    }
    double zmax = 0;
    for (int t = 0; t < D; t++) {
        double e = fabs(v[t] - m) / s;
        if (e > zmax) zmax = e;
    }
    double ac = 0;
    for (int t = 0; t < D - 1; t++) ac += (v[t] - m) * (v[t + 1] - m);
    double ac1 = ac / ((D - 1) * var);
    double tot = 0, hi = 0;
    for (int k = 1; k <= 8; k++) {
        double c1 = 0, sn1 = 0, c2 = 0, sn2 = 0;
        for (int t = 0; t < HALF; t++) {
            c1 += v[t] * CS[k][t]; sn1 += v[t] * SN[k][t];
            c2 += v[HALF + t] * CS[k][t]; sn2 += v[HALF + t] * SN[k][t];
        }
        double a1 = sqrt(c1 * c1 + sn1 * sn1), a2 = sqrt(c2 * c2 + sn2 * sn2);
        f[9 + k] = (a2 - a1) / s;
        tot += a1 * a1 + a2 * a2;
        if (k >= 5) hi += a1 * a1 + a2 * a2;
    }
    double hf = hi / (tot > 1e-9 ? tot : 1e-9);
    f[0] = m; f[1] = s; f[2] = m2 - m1; f[3] = s2 - s1;
    f[4] = maxd / sd; f[5] = sd / s; f[6] = spike / s; f[7] = (double)cnt;
    f[8] = zmax; f[9] = ac1; f[18] = hf;
    for (int j = 0; j < 19; j++) z[j] = (f[j] - mu[j]) * inv[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0] || wb[1] || wb[2] || wb[3]) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t d, F, Hh, C;
    memcpy(&d, wb + 8, 4); memcpy(&F, wb + 12, 4); memcpy(&Hh, wb + 16, 4); memcpy(&C, wb + 20, 4);
    if (magic != 0x41464D31 || d != D || F != 19 || C < 2 || C > 256 || Hh < 1 || Hh > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 20 + 4L * (2 * F + (long)F * Hh + Hh + (long)Hh * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w32 = (const float *)(wb + 20);
    double mu[19], inv[19];
    for (int j = 0; j < F; j++) { mu[j] = w32[j]; inv[j] = w32[F + j]; }
    const float *W1 = w32 + 2 * F, *b1 = W1 + (long)F * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    init_trig();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[19], h[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, mu, inv, z);
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += z[j] * W1[(long)j * Hh + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        int arg = 0; double bs = 0;
        for (int c = 0; c < C; c++) {
            double sc = b2[c];
            for (int u = 0; u < Hh; u++) sc += h[u] * W2[(long)u * C + c];
            if (c == 0 || sc > bs) { bs = sc; arg = c; }
        }
        best = (unsigned char)arg;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```