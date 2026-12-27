```hypothesis
Family "resid-mlp": a robust-residual feature extractor + tiny MLP. Each 64-byte window is reduced to
12 cheap, interpretable features computed against the window median (found via a 256-bin histogram):
top-3 robust |z| scores, mean |z|, mean z^2, spike fraction, max split-mean shift, half-mean shift,
zero-crossing asymmetry between halves, Goertzel spectral-distance between halves (k=1..4, tables
precomputed once), and per-half ranges. These target exactly the three injected anomaly types (spike,
level shift, frequency change) far more directly than raw byte tables, so a ~12->8->2 MLP should reach
~0.98 accuracy like feat-mlp at a fraction of its cost. Failure signature: if dev accuracy stays near
label-linear's 0.9595, the hand features miss the anomaly modes and the family should be dropped.
Cost target: ~2-3k instructions/item (histogram median + 512 fused mult-adds), beating the 0.9750@8789
front point at similar or better accuracy.
```

```python
"""Robust-residual features + small MLP for the anomaly task (family resid-mlp).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window (float64, computed identically in infer.c): median via 256-bin histogram,
MAD scale, top-3 |z|, mean|z|, mean z^2, spike fraction (|z|>4), max split-mean shift, half-mean
shift, zero-crossing asymmetry, Goertzel spectral distance between halves (k=1..4), per-half ranges.
Standardized, then ReLU MLP (nf->H->C), Adam, minibatch 64.
Weights: int32 magic 0x414E4631, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 8, 3e-3, 1e-4, 64, 120


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    F = np.zeros((n, 12), np.float64)
    h2 = d // 2
    half = (d + 1) // 2
    jj = np.arange(h2)
    cosT = np.array([np.cos(2 * math.pi * k * jj / h2) for k in range(1, 5)]) if h2 > 0 else np.zeros((4, 0))
    sinT = np.array([np.sin(2 * math.pi * k * jj / h2) for k in range(1, 5)]) if h2 > 0 else np.zeros((4, 0))
    for w in range(n):
        bi = X[w]
        b = bi.astype(np.float64)
        hist = np.bincount(bi, minlength=256)
        med = int(np.argmax(np.cumsum(hist) >= half))
        dh = np.bincount(np.abs(bi.astype(np.int64) - med), minlength=256)
        mad = int(np.argmax(np.cumsum(dh) >= half))
        mean, var = b.mean(), b.std()
        s = 1.4826 * mad
        if s < 1e-9:
            s = var if var > 1e-9 else 1.0
        z = (b - med) / s
        a = np.abs(z)
        srt = np.sort(a)[::-1]
        zmax = srt[0] if d >= 1 else 0.0
        z2 = srt[1] if d >= 2 else 0.0
        z3 = srt[2] if d >= 3 else 0.0
        ma, ms = a.mean(), (z * z).mean()
        spike = (a > 4.0).sum() / d
        csum = np.concatenate([[0.0], np.cumsum(b)])
        fcut = 0.0
        for c in (d // 4, d // 2, 3 * d // 4):
            if 0 < c < d:
                v = abs((csum[d] - csum[c]) / (d - c) - csum[c] / c) / (var + 1e-9)
                fcut = max(fcut, v)
        shift = ((csum[d] - csum[d // 2]) / (d - d // 2) - csum[d // 2] / (d // 2)) / (var + 1e-9) if d >= 2 else 0.0
        zcv = 0.0
        rng = 0.0
        if h2 >= 2:
            zc = []
            for hh in range(2):
                u = np.sign(b[hh * h2:(hh + 1) * h2] - med)
                zc.append((u[1:] * u[:-1] < 0).sum())
            zcv = abs(zc[0] - zc[1])
            P = np.zeros((2, 4))
            for hh in range(2):
                v = b[hh * h2:(hh + 1) * h2] - med
                P[hh] = (v @ cosT.T) ** 2 + (v @ sinT.T) ** 2
            gd = np.abs(P[0] - P[1]).sum() / (P.sum() + 1e-9)
        else:
            gd = 0.0
        lr_ = []
        for hh in range(2):
            v = b[hh * h2:(hh + 1) * h2]
            lr_.append((v.max() - v.min()) / (var + 1e-9) if h2 >= 1 else 0.0)
        F[w] = [zmax, z2, z3, ma, ms, spike, fcut, shift, zcv, gd, lr_[0], lr_[1]]
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, json.load(open(sys.argv[1]))["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            m = S > 0
            hact = S * m
            L = hact @ W2 + b2
            L = L - L.max(axis=1, keepdims=True)
            P = np.exp(L)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = ((g @ W2.T) * m).astype(np.float32)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip((W1, b1, W2, b2), grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* resid-mlp: robust-residual features + small MLP for the anomaly task.
 * ./infer weights.bin in.rec N  (weights format: see train.py) */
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

static double g_cos[4][512], g_sin[4][512];
static int g_h2 = 0;

static void features(const unsigned char *b, int d, double *F, double *zbuf) {
    int hist[256], j, k;
    memset(hist, 0, sizeof hist);
    for (j = 0; j < d; j++) hist[b[j]]++;
    int half = (d + 1) / 2, cum = 0, med = 0;
    for (j = 0; j < 256; j++) { cum += hist[j]; if (cum >= half) { med = j; break; } }
    int dhist[256];
    memset(dhist, 0, sizeof dhist);
    for (j = 0; j < d; j++) dhist[abs((int)b[j] - med)]++;
    cum = 0; int mad = 0;
    for (j = 0; j < 256; j++) { cum += dhist[j]; if (cum >= half) { mad = j; break; } }
    double mean = 0; for (j = 0; j < d; j++) mean += b[j]; mean /= d;
    double var = 0; for (j = 0; j < d; j++) { double t = b[j] - mean; var += t * t; }
    var = sqrt(var / d);
    double s = 1.4826 * mad;
    if (s < 1e-9) s = var > 1e-9 ? var : 1.0;
    double zmax = 0, z2 = 0, z3 = 0, ma = 0, ms = 0;
    int spike = 0;
    for (j = 0; j < d; j++) {
        zbuf[j] = (b[j] - med) / s;
        double a = fabs(zbuf[j]);
        ma += a; ms += zbuf[j] * zbuf[j];
        if (a > 4.0) spike++;
        if (a > zmax) { z3 = z2; z2 = zmax; zmax = a; }
        else if (a > z2) { z3 = z2; z2 = a; }
        else if (a > z3) { z3 = a; }
    }
    ma /= d; ms /= d;
    double csum[513], pre = 0;
    for (j = 0; j <= d; j++) { csum[j] = pre; if (j < d) pre += b[j]; }
    double fcut = 0;
    int cuts[3]; cuts[0] = d / 4; cuts[1] = d / 2; cuts[2] = 3 * d / 4;
    for (k = 0; k < 3; k++) {
        int c = cuts[k];
        if (c > 0 && c < d) {
            double v = fabs((csum[d] - csum[c]) / (d - c) - csum[c] / c) / (var + 1e-9);
            if (v > fcut) fcut = v;
        }
    }
    double shift = 0;
    if (d >= 2) shift = ((csum[d] - csum[d / 2]) / (d - d / 2) - csum[d / 2] / (d / 2)) / (var + 1e-9);
    int h2 = d / 2, zcv = 0;
    double gd = 0, lr0 = 0, lr1 = 0;
    if (h2 >= 2 && h2 <= 512 && g_h2 == h2) {
        int zc[2] = {0, 0};
        for (k = 0; k < 2; k++)
            for (j = 1; j < h2; j++) {
                double u = b[k * h2 + j - 1] - med, v = b[k * h2 + j] - med;
                if ((u > 0 && v < 0) || (u < 0 && v > 0)) zc[k]++;
            }
        zcv = abs(zc[0] - zc[1]);
        double P[2][4];
        for (k = 0; k < 2; k++)
            for (int q = 0; q < 4; q++) {
                double sr = 0, si = 0;
                for (j = 0; j < h2; j++) {
                    double v = b[k * h2 + j] - med;
                    sr += v * g_cos[q][j]; si += v * g_sin[q][j];
                }
                P[k][q] = sr * sr + si * si;
            }
        double tot = 0;
        for (int q = 0; q < 4; q++) { gd += fabs(P[0][q] - P[1][q]); tot += P[0][q] + P[1][q]; }
        gd /= tot + 1e-9;
    }
    for (k = 0; k < 2; k++) {
        double mn = 1e30, mx = -1e30;
        for (j = 0; j < h2; j++) {
            double v = b[k * h2 + j];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        double r = h2 >= 1 ? (mx - mn) / (var + 1e-9) : 0.0;
        if (k == 0) lr0 = r; else lr1 = r;
    }
    F[0] = zmax; F[1] = z2; F[2] = z3; F[3] = ma; F[4] = ms; F[5] = spike / (double)d;
    F[6] = fcut; F[7] = shift; F[8] = zcv; F[9] = gd; F[10] = lr0; F[11] = lr1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf < 1 || nf > 1024 || H < 1 || H > 1024 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    int d = 0;
    /* infer d from first record later; but header carries nf only, so read d from first item */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t k0 = 0;
    long save = pos;
    if (N) { next_rec(x, nx, &save, &k0); }
    d = (int)k0;
    if (N && (d < 4 || d > 4096)) { fprintf(stderr, "bad item size %d\n", d); return 3; }
    int h2 = d / 2;
    g_h2 = h2;
    if (h2 >= 2 && h2 <= 512)
        for (int q = 0; q < 4; q++)
            for (int j = 0; j < h2; j++) {
                g_cos[q][j] = cos(2.0 * M_PI * (q + 1) * j / h2);
                g_sin[q][j] = sin(2.0 * M_PI * (q + 1) * j / h2);
            }
    double *F = malloc(sizeof(double) * nf);
    double *zbuf = malloc(sizeof(double) * (d > 0 ? d : 1));
    double *hid = malloc(sizeof(double) * H);
    unsigned char best;
    pos = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, F, zbuf);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < nf; j++) {
                double z = (F[j] - mu[j]) / sd[j];
                a += z * W1[(long)j * H + h];
            }
            hid[h] = a > 0 ? a : 0;
        }
        double bscore = b2[0];
        best = 0;
        for (int c = 1; c < C; c++) {
            double sc = b2[c];
            for (int h = 0; h < H; h++) sc += hid[h] * W2[(long)h * C + c];
            if (sc > bscore) { bscore = sc; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```