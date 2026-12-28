```hypothesis
Family: label-featnet — a feature-engineered MLP. Instead of raw-byte tables or convolutions, train.py extracts 22 deterministic physics-style features per window (level stats, half-window shift, diff/spike statistics, linear-trend residual, and DFT magnitudes k=1..8 plus peak/ratio features that capture the injected spike, level-shift, and frequency-change modes), standardizes them, and trains a small 22→8→2 ReLU net with full-batch Adam (deterministic, no RNG in the loop). infer.c recomputes the same features in C and does one forward pass: ~a few thousand instructions per item, far below the raw-feature MLP front (10k), and the features match the three anomaly types exactly, which raw-table models must spend many parameters to approximate. Prior hand-feature answers (anofeat 0.9815, featlog 0.9705) show the feature route is strong; a hidden layer should close the gap to featmlp (0.9805) at a fraction of its cost. Failure mode: if the dev accuracy lands near the majority floor or below label-linear (~0.93), the features do not separate the anomaly types and the family should be dropped.
```
```python
"""label-featnet: 22 engineered window features -> standardized -> 22-8-2 ReLU MLP, full-batch Adam.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread, no RNG in training loop)
Weights: int32 magic 0x314C4546 ("FEL1"), F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C].
Features (in order, on v = byte*8/255 - 4): mean, std, min, max, mean(first32)-mean(last32),
max|diff|, std(diff), max|v-median|, count(|v-mean|>2.5*std), LS slope, resid std after detrend,
DFT magnitudes k=1..8 (/64), max mag k=1..16, argmax bin k (1..16), sum(mag k=2..16)/(mag k=1+eps)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys
import numpy as np

H, C = 8, 2
LR, STEPS, L2 = 0.02, 4000, 1e-4
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):  # v: (n,64) float64 decoded samples
    n = v.shape[0]
    t = np.arange(64, dtype=np.float64)
    mean = v.mean(1)
    var = ((v - mean[:, None]) ** 2).mean(1)
    std = np.sqrt(var)
    mn, mx = v.min(1), v.max(1)
    half = v[:, :32].mean(1) - v[:, 32:].mean(1)
    d = np.diff(v, axis=1)
    maxd = np.abs(d).max(1)
    dm = d.mean(1)
    dstd = np.sqrt(((d - dm[:, None]) ** 2).mean(1))
    med = np.median(v, axis=1)
    devmax = np.abs(v - med[:, None]).max(1)
    outc = (np.abs(v - mean[:, None]) > 2.5 * std[:, None] + 1e-12).sum(1).astype(np.float64)
    tc = t - 31.5
    slope = (v * tc[None, :]).sum(1) / (tc * tc).sum()
    resid = v - slope[:, None] * tc[None, :]
    rm = resid.mean(1)
    rstd = np.sqrt(((resid - rm[:, None]) ** 2).mean(1))
    ang = 2 * np.pi * np.outer(np.arange(1, 17), t) / 64.0
    cs, sn = np.cos(ang), np.sin(ang)
    re = (v @ cs.T) / 64.0
    im = (v @ sn.T) / 64.0
    mag = np.hypot(re, im)  # (n,16), bins k=1..16
    base = np.stack([mean, std, mn, mx, half, maxd, dstd, devmax, outc, slope, rstd], axis=1)
    fftmax = mag.max(1, keepdims=True)
    fftarg = (mag.argmax(1) + 1).astype(np.float64)[:, None]
    ratio = (mag[:, 1:].sum(1) / (mag[:, 0] + 1e-9))[:, None]
    return np.concatenate([base, mag[:, :8], fftmax, fftarg, ratio], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    Fmat = feats(v)
    n, F = Fmat.shape
    mu = Fmat.mean(0)
    sd = Fmat.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fmat - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W1 = rng.uniform(-1, 1, (F, H)) * np.sqrt(6.0 / F)
    b1 = np.zeros(H)
    W2 = rng.uniform(-1, 1, (H, C)) * np.sqrt(6.0 / H)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for step in range(1, STEPS + 1):
        a = Z @ W1 + b1
        h = np.maximum(a, 0.0)
        S = h @ W2 + b2
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gh = (G @ W2.T) * (a > 0)
        grads = [Z.T @ gh + L2 * W1, gh.sum(0), h.T @ G + L2 * W2, G.sum(0)]
        for i, (p, g) in enumerate(zip(params, grads)):
            m, vv = state[i]
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** step)) / (np.sqrt(vv / (1 - 0.999 ** step)) + 1e-8)
    out = struct.pack("<4i", 0x314C4546, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featnet: recompute the 22 window features in C, standardize, 22-H-C ReLU forward pass.
 * ./infer weights.bin in.rec N  — output is one byte (class index) per input record.
 * Weights: int32 magic 0x314C4546, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* features in the exact order used by train.py; v = byte*8/255 - 4 */
static void features(const unsigned char *b, double *f) {
    double v[64], d[63], med[64];
    double mean = 0.0, var = 0.0, mn = 0.0, mx = 0.0, half = 0.0;
    double maxd = 0.0, dm = 0.0, dstd = 0.0, devmax = 0.0, outc = 0.0;
    double slope, rstd, num = 0.0, denom = 0.0;
    int i, k;
    for (i = 0; i < 64; i++) { v[i] = b[i] * (8.0 / 255.0) - 4.0; mean += v[i]; }
    mean /= 64.0;
    mn = mx = v[0];
    for (i = 0; i < 64; i++) {
        var += (v[i] - mean) * (v[i] - mean);
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        half += (i < 32) ? v[i] : -v[i];
    }
    var /= 64.0;
    half /= 32.0;
    for (i = 0; i < 63; i++) {
        d[i] = v[i + 1] - v[i];
        dm += d[i];
        if (fabs(d[i]) > maxd) maxd = fabs(d[i]);
    }
    dm /= 63.0;
    for (i = 0; i < 63; i++) dstd += (d[i] - dm) * (d[i] - dm);
    dstd = sqrt(dstd / 63.0);
    memcpy(med, v, sizeof(v));
    qsort(med, 64, sizeof(double), cmp_dbl);
    double m = 0.5 * (med[31] + med[32]);
    double thr = 2.5 * sqrt(var) + 1e-12;
    for (i = 0; i < 64; i++) {
        double dv = fabs(v[i] - m);
        if (dv > devmax) devmax = dv;
        if (fabs(v[i] - mean) > thr) outc += 1.0;
    }
    for (i = 0; i < 64; i++) {
        double tc = i - 31.5;
        num += v[i] * tc;
        denom += tc * tc;
    }
    slope = num / denom;
    double rm = 0.0;
    for (i = 0; i < 64; i++) rm += v[i] - slope * (i - 31.5);
    rm /= 64.0;
    double rv = 0.0;
    for (i = 0; i < 64; i++) { double e = v[i] - slope * (i - 31.5) - rm; rv += e * e; }
    rstd = sqrt(rv / 64.0);
    f[0] = mean; f[1] = sqrt(var); f[2] = mn; f[3] = mx; f[4] = half;
    f[5] = maxd; f[6] = dstd; f[7] = devmax; f[8] = outc; f[9] = slope; f[10] = rstd;
    double bestmag = -1.0, sumlo = 0.0, sumhi = 0.0;
    int bestk = 1;
    for (k = 1; k <= 16; k++) {
        double re = 0.0, im = 0.0;
        for (i = 0; i < 64; i++) {
            double ang = 2.0 * M_PI * k * i / 64.0;
            re += v[i] * cos(ang);
            im += v[i] * sin(ang);
        }
        re /= 64.0; im /= 64.0;
        double mg = sqrt(re * re + im * im);
        if (k <= 8) f[10 + k] = mg;
        if (mg > bestmag) { bestmag = mg; bestk = k; }
        if (k == 1) sumlo = mg; else sumhi += mg;
    }
    f[19] = bestmag; f[20] = (double)bestk;
    f[21] = sumhi / (sumlo + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, Fi, Hi, Ci;
    memcpy(&magic, wb, 4); memcpy(&Fi, wb + 4, 4); memcpy(&Hi, wb + 8, 4); memcpy(&Ci, wb + 12, 4);
    if (magic != 0x314C4546 || Fi < 1 || Fi > 64 || Hi < 1 || Hi > 256 || Ci < 1 || Ci > 256) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    long F = Fi, H = Hi, C = Ci;
    if (nw != 16 + 4L * (2 * F + F * H + H + H * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[64], hid[256], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < (int)F; j++) f[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        for (int h = 0; h < (int)H; h++) {
            double a = (double)b1[h];
            for (int j = 0; j < (int)F; j++) a += f[j] * (double)W1[(long)j * H + h];
            hid[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < (int)C; c++) {
            double s = (double)b2[c];
            for (int h = 0; h < (int)H; h++) s += hid[h] * (double)W2[(long)h * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < (int)C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```