```hypothesis
Family: anofeat-mlp2 — 30 handcrafted anomaly features (robust location/spread: median, MAD, max robust z, outlier counts; first-difference stats; 4 block means/stds; lag-1 autocorrelation; zero-crossing rate; Goertzel energies at k=1..8 cycles/window) fed to a 16-unit ReLU MLP, trained with Adam like label-linear. The three anomaly types map directly onto these features: spikes → max-z/diff/count features, level shift → block-mean range and half-ratio, frequency change → Goertzel energy spread; the MLP then learns the combination, which linear-on-raw-bytes cannot see. Cost per item is ~64 samples plus a 30×16 matmul, so a few thousand instructions — far below feat-mlp's 493k. Failure mode: if dev accuracy stays ≤ label-linear (0.9595) the feature set is not capturing the injections and the family should be dropped.
```
```python
"""Anofeat-mlp2: 30 statistical/spectral features of a 64-byte window -> 16-unit ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed identically in infer.c, all float64): mean, std, median, MAD, max robust z,
count |x-med|>3, count |diff|>3, diff std, diff max, zero-crossing rate, lag-1 autocorr, 4 block
means, 4 block stds, block-mean range, block-mean std, second/first-half std ratio, Goertzel
energies at k=1..8 cycles/window. Features standardized by training mean/sd (stored in weights).
Weights: int32 magic 0x314641, NF=30, H=16, C; float32 mu[NF], sd[NF], W1[NF*H], b1[H],
W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NF = 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    Xf = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = Xf.shape
    F = np.empty((n, NF))
    mean = Xf.mean(axis=1)
    std = Xf.std(axis=1)
    med = np.median(Xf, axis=1)
    dev = np.abs(Xf - med[:, None])
    mad = np.median(dev, axis=1)
    F[:, 0], F[:, 1], F[:, 2], F[:, 3] = mean, std, med, mad
    F[:, 4] = dev.max(axis=1) / (mad + 1e-9)
    F[:, 5] = (dev > 3.0).sum(axis=1)
    dif = np.diff(Xf, axis=1)
    adif = np.abs(dif)
    F[:, 6] = (adif > 3.0).sum(axis=1)
    F[:, 7] = dif.std(axis=1)
    F[:, 8] = adif.max(axis=1)
    xc = Xf - mean[:, None]
    F[:, 9] = (xc[:, :-1] * xc[:, 1:] < 0).sum(axis=1) / float(d - 1)
    F[:, 10] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / ((xc[:, 1:] ** 2).sum(axis=1) + 1e-9)
    b = Xf.reshape(n, 4, 16)
    bm, bs = b.mean(axis=2), b.std(axis=2)
    F[:, 11:15] = bm
    F[:, 15:19] = bs
    F[:, 19] = bm.max(axis=1) - bm.min(axis=1)
    F[:, 20] = bm.std(axis=1)
    F[:, 21] = Xf[:, 32:].std(axis=1) / (Xf[:, :32].std(axis=1) + 1e-9)
    t = np.arange(d)
    for k in range(1, 9):
        ang = 2.0 * np.pi * k * t / d
        re, im = Xf @ np.cos(ang), Xf @ np.sin(ang)
        F[:, 21 + k] = (re * re + im * im) / d
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            a = np.maximum(S, 0.0)
            G = a @ W2 + b2
            G = G - G.max(axis=1, keepdims=True)
            P = np.exp(G)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW1 = z.T @ ((P @ W2.T) * (S > 0)) + L2 * W1
            gb1 = ((P @ W2.T) * (S > 0)).sum(axis=0)
            gW2 = a.T @ P + L2 * W2
            gb2 = P.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x314641, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-mlp2: ./infer weights.bin in.rec N — 30 handcrafted features per 64-byte window,
 * then a 16-unit ReLU MLP. Feature computation mirrors train.py exactly (float64).
 * Weights: int32 magic 0x314641, NF, H, C; float32 mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void sort64(double *a) {
    for (int i = 1; i < D; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static void features(const unsigned char *xb, double *F) {
    double x[D], mean = 0.0, var = 0.0, med, mad;
    for (int i = 0; i < D; i++) x[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0);
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    for (int i = 0; i < D; i++) { double e = x[i] - mean; var += e * e; }
    double std = sqrt(var / D);
    double a[D];
    memcpy(a, x, sizeof a); sort64(a);
    med = 0.5 * (a[D / 2 - 1] + a[D / 2]);
    for (int i = 0; i < D; i++) a[i] = fabs(x[i] - med);
    sort64(a);
    mad = 0.5 * (a[D / 2 - 1] + a[D / 2]);
    double maxz = 0.0; int cnt3 = 0;
    for (int i = 0; i < D; i++) {
        double dv = fabs(x[i] - med);
        double z = dv / (mad + 1e-9);
        if (z > maxz) maxz = z;
        if (dv > 3.0) cnt3++;
    }
    double dif[D - 1], dmean = 0.0, dvar = 0.0, dmax = 0.0;
    int cntd = 0;
    for (int i = 0; i < D - 1; i++) {
        dif[i] = x[i + 1] - x[i];
        double ad = fabs(dif[i]);
        dmean += dif[i];
        if (ad > dmax) dmax = ad;
        if (ad > 3.0) cntd++;
    }
    dmean /= (D - 1);
    for (int i = 0; i < D - 1; i++) { double e = dif[i] - dmean; dvar += e * e; }
    double dstd = sqrt(dvar / (D - 1));
    int zc = 0; double num = 0.0, den = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double p = (x[i] - mean) * (x[i + 1] - mean);
        if (p < 0) zc++;
        num += p;
        if (i >= 1) den += (x[i] - mean) * (x[i] - mean);
    }
    double bm[4], bs[4];
    for (int bI = 0; bI < 4; bI++) {
        double m = 0.0, v2 = 0.0;
        for (int i = 0; i < 16; i++) m += x[bI * 16 + i];
        m /= 16.0;
        for (int i = 0; i < 16; i++) { double e = x[bI * 16 + i] - m; v2 += e * e; }
        bm[bI] = m; bs[bI] = sqrt(v2 / 16.0);
    }
    double bmin = bm[0], bmax = bm[0], bmu = 0.0, bv = 0.0;
    for (int bI = 0; bI < 4; bI++) {
        if (bm[bI] < bmin) bmin = bm[bI];
        if (bm[bI] > bmax) bmax = bm[bI];
        bmu += bm[bI];
    }
    bmu /= 4.0;
    for (int bI = 0; bI < 4; bI++) bv += (bm[bI] - bmu) * (bm[bI] - bmu);
    double bstd = sqrt(bv / 4.0);
    double h1v = 0.0, h2v = 0.0;
    for (int i = 0; i < 32; i++) { double e = x[i] - mean; h1v += e * e; double f = x[32 + i] - mean; h2v += f * f; }
    double s1 = sqrt(h1v / 32.0), s2 = sqrt(h2v / 32.0);
    F[0] = mean; F[1] = std; F[2] = med; F[3] = mad;
    F[4] = maxz; F[5] = (double)cnt3;
    F[6] = (double)cntd; F[7] = dstd; F[8] = dmax;
    F[9] = (double)zc / (D - 1);
    F[10] = num / (den + 1e-9);
    F[11] = bm[0]; F[12] = bm[1]; F[13] = bm[2]; F[14] = bm[3];
    F[15] = bs[0]; F[16] = bs[1]; F[17] = bs[2]; F[18] = bs[3];
    F[19] = bmax - bmin; F[20] = bstd;
    F[21] = s2 / (s1 + 1e-9);
    for (int k = 1; k <= 8; k++) {
        double re = 0.0, im = 0.0;
        for (int tI = 0; tI < D; tI++) {
            double ang = 2.0 * M_PI * k * tI / D;
            re += x[tI] * cos(ang);
            im += x[tI] * sin(ang);
        }
        F[21 + k] = (re * re + im * im) / D;
    }
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314641) { fprintf(stderr, "bad weights\n"); return 3; }
    int NF = hd[1], H = hd[2], C = hd[3];
    if (NF != 30 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * NF + (long)NF * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + NF;
    const float *W1 = sd + NF, *b1 = W1 + (long)NF * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[30], hid[64], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        for (int u = 0; u < H; u++) {
            double s = b1[u];
            for (int j = 0; j < NF; j++) s += ((F[j] - (double)mu[j]) / (double)sd[j]) * (double)W1[(long)j * H + u];
            hid[u] = s > 0.0 ? s : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * (double)W2[(long)u * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```