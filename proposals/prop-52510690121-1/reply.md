```hypothesis
Family: feat-anom — 42 hand-crafted time-series features (half-mean shift, per-half std / mean-abs-diff /
lag-1 autocorr / zero-crossing rate, second-difference spike maxima with the window middle excluded,
min/max, and per-half Fourier amplitude/power/log-power-ratio/phase-alignment at k=1,2,3) standardized and
fed to a small ReLU MLP (16 hidden) trained with Adam.
Why: the three anomaly types (spike, level shift, frequency change) are each nearly linearly separable in
these statistics, unlike raw bytes where label-linear must learn the filters itself from 4000 examples; the
C side is ~30 dot products over 64 bytes, so cost per item should be a few thousand instructions — far below
label-linear's per-byte table walk if accuracy matches, and near the 0.98 feature-based frontier at much
lower cost.
Disconfirming result: dev accuracy at or below label-linear, or a train/tuning split showing the features
do not separate anomalies from clean windows (accuracy stuck near the 0.905 majority floor).
```

```python
"""feat-anom: hand-crafted anomaly features + small ReLU MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (per window, x = byte*8/255 - 4): mean; half means + diff; full/per-half std; per-half mean |first
difference|; second-difference max (all, and excluding the middle boundary band), count |r|>3; min/max;
per-half lag-1 autocorrelation; per-half zero-crossing rate; per-half Fourier amplitude (A,B) and power at
k=1,2,3 plus log power ratio and cosine of phase difference between halves.  Standardized (train mu/sd),
MLP H=16, Adam lr 3e-3, L2 1e-4, batch 64, 100 epochs, positive class weight 2.
Weights: int32 magic 0x41463231, nf, H, C; float32 mu[nf], sd[nf], W1[nf][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, POSW = 1, 16, 3e-3, 1e-4, 64, 600000, 100, 2.0
MAGIC, NF = 0x41463231, 42

CT = {k: [math.cos(2.0 * math.pi * k * j / 32.0) for j in range(32)] for k in (1, 2, 3)}
ST = {k: [math.sin(2.0 * math.pi * k * j / 32.0) for j in range(32)] for k in (1, 2, 3)}


def feats(b):
    x = [b[i] * (8.0 / 255.0) - 4.0 for i in range(64)]
    f = []
    s = 0.0
    for v in x:
        s += v
    mean = s / 64.0
    f.append(mean)
    s0 = s1 = 0.0
    for i in range(32):
        s0 += x[i]; s1 += x[32 + i]
    h0 = s0 / 32.0; h1 = s1 / 32.0
    f.append(h0); f.append(h1); f.append(h1 - h0)
    v0 = v1 = vf = 0.0
    for i in range(64):
        d = x[i] - mean; vf += d * d
        if i < 32: v0 += d * d
        else: v1 += d * d
    f.append(math.sqrt(vf / 64.0)); f.append(math.sqrt(v0 / 32.0)); f.append(math.sqrt(v1 / 32.0))
    a0 = a1 = 0.0
    for i in range(31):
        a0 += abs(x[i + 1] - x[i]); a1 += abs(x[33 + i] - x[32 + i])
    f.append(a0 / 31.0); f.append(a1 / 31.0)
    maxr = maxr2 = -1e30; cnt = 0.0
    for i in range(1, 63):
        r = x[i] - (x[i - 1] + x[i + 1]) * 0.5
        ar = r if r > 0 else -r
        if ar > maxr: maxr = ar
        if not (28 <= i <= 35) and ar > maxr2: maxr2 = ar
        if ar > 3.0: cnt += 1.0
    f.append(maxr); f.append(maxr2); f.append(cnt)
    mn = 1e30; mx = -1e30
    for v in x:
        if v < mn: mn = v
        if v > mx: mx = v
    f.append(mn); f.append(mx)
    for lo, m in ((0, h0), (32, h1)):
        num = den = 0.0
        for i in range(31):
            u = x[lo + i] - m; w = x[lo + i + 1] - m
            num += u * w; den += u * u + w * w
        f.append(num / den if den > 0 else 0.0)
    for lo in (0, 32):
        pr = x[lo] - mean; c = 0.0
        for i in range(31):
            cu = x[lo + i + 1] - mean
            if (cu > 0) != (pr > 0): c += 1.0
            pr = cu
        f.append(c / 31.0)
    for k in (1, 2, 3):
        A0 = B0 = A1 = B1 = 0.0
        ct, st = CT[k], ST[k]
        for j in range(32):
            c = ct[j]; sn = st[j]
            A0 += x[j] * c; B0 += x[j] * sn
            A1 += x[32 + j] * c; B1 += x[32 + j] * sn
        A0 /= 32.0; B0 /= 32.0; A1 /= 32.0; B1 /= 32.0
        P0 = A0 * A0 + B0 * B0; P1 = A1 * A1 + B1 * B1
        f.append(A0); f.append(B0); f.append(A1); f.append(B1)
        f.append(P0); f.append(P1)
        f.append(math.log((P1 + 1e-9) / (P0 + 1e-9)))
        den = math.sqrt(P0 * P1)
        f.append((A0 * A1 + B0 * B1) / den if den > 0 else 0.0)
    return f


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    X = [r for r in recs]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert all(len(r) == card["input"]["bytes"] for r in X)
    F = np.array([feats(r) for r in X], dtype=np.float64)
    mu = F.mean(0); sd = F.std(0); sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, nf = Z.shape
    assert nf == NF
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    cw = np.ones(C, np.float64); cw[1] = POSW
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            Sc = h @ W2 + b2
            Sc = Sc - Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= cw[yy]
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-anom inference: ./infer weights.bin in.rec N
 * Recomputes the 42 features of train.py per 64-byte record in double, standardizes with stored mu/sd,
 * one ReLU layer, argmax class (first max wins). Weights: int32 magic 0x41463231, nf, H, C; float32
 * mu[nf], sd[nf], W1[nf][H], b1[H], W2[H][C], b2[C]. */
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

#define PI 3.14159265358979323846
#define NF 42

static void compute_feats(const unsigned char *b, double *f) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    int p = 0;
    double s = 0.0;
    for (int i = 0; i < 64; i++) s += x[i];
    double mean = s / 64.0;
    f[p++] = mean;
    double s0 = 0.0, s1 = 0.0;
    for (int i = 0; i < 32; i++) { s0 += x[i]; s1 += x[32 + i]; }
    double h0 = s0 / 32.0, h1 = s1 / 32.0;
    f[p++] = h0; f[p++] = h1; f[p++] = h1 - h0;
    double v0 = 0.0, v1 = 0.0, vf = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = x[i] - mean; vf += d * d;
        if (i < 32) v0 += d * d; else v1 += d * d;
    }
    f[p++] = sqrt(vf / 64.0); f[p++] = sqrt(v0 / 32.0); f[p++] = sqrt(v1 / 32.0);
    double a0 = 0.0, a1 = 0.0;
    for (int i = 0; i < 31; i++) {
        a0 += fabs(x[i + 1] - x[i]); a1 += fabs(x[33 + i] - x[32 + i]);
    }
    f[p++] = a0 / 31.0; f[p++] = a1 / 31.0;
    double maxr = -1e30, maxr2 = -1e30; double cnt = 0.0;
    for (int i = 1; i < 63; i++) {
        double r = x[i] - (x[i - 1] + x[i + 1]) * 0.5;
        double ar = r > 0 ? r : -r;
        if (ar > maxr) maxr = ar;
        if (!(i >= 28 && i <= 35) && ar > maxr2) maxr2 = ar;
        if (ar > 3.0) cnt += 1.0;
    }
    f[p++] = maxr; f[p++] = maxr2; f[p++] = cnt;
    double mn = 1e30, mx = -1e30;
    for (int i = 0; i < 64; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    f[p++] = mn; f[p++] = mx;
    double hm[2] = {h0, h1};
    for (int half = 0; half < 2; half++) {
        int lo = half * 32; double m = hm[half];
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 31; i++) {
            double u = x[lo + i] - m, w = x[lo + i + 1] - m;
            num += u * w; den += u * u + w * w;
        }
        f[p++] = den > 0 ? num / den : 0.0;
    }
    for (int half = 0; half < 2; half++) {
        int lo = half * 32;
        double pr = x[lo] - mean, c = 0.0;
        for (int i = 0; i < 31; i++) {
            double cu = x[lo + i + 1] - mean;
            if ((cu > 0) != (pr > 0)) c += 1.0;
            pr = cu;
        }
        f[p++] = c / 31.0;
    }
    for (int k = 1; k <= 3; k++) {
        double A0 = 0, B0 = 0, A1 = 0, B1 = 0;
        for (int j = 0; j < 32; j++) {
            double c = cos(2.0 * PI * k * j / 32.0), sn = sin(2.0 * PI * k * j / 32.0);
            A0 += x[j] * c; B0 += x[j] * sn;
            A1 += x[32 + j] * c; B1 += x[32 + j] * sn;
        }
        A0 /= 32.0; B0 /= 32.0; A1 /= 32.0; B1 /= 32.0;
        double P0 = A0 * A0 + B0 * B0, P1 = A1 * A1 + B1 * B1;
        f[p++] = A0; f[p++] = B0; f[p++] = A1; f[p++] = B1;
        f[p++] = P0; f[p++] = P1;
        f[p++] = log((P1 + 1e-9) / (P0 + 1e-9));
        double den = sqrt(P0 * P1);
        f[p++] = den > 0 ? (A0 * A1 + B0 * B1) / den : 0.0;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, nf, H, C;
    memcpy(&mg, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x41463231 || nf != NF || H < 1 || H > 4096 || C < 2 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_feats(xi, F);
        for (int w = 0; w < H; w++) {
            float a = b1[w];
            for (int j = 0; j < NF; j++) {
                float z = (float)((F[j] - (double)mu[j]) / (double)sd[j]);
                a += z * W1[(long)j * H + w];
            }
            hid[w] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int w = 0; w < H; w++)
            for (int c = 0; c < C; c++) sc[c] += hid[w] * W2[(long)w * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```