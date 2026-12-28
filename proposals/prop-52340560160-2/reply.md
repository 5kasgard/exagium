```hypothesis
Family: anomfeat-mlp — hand-crafted anomaly statistics (robust spike score vs neighbor median, best-split mean shift, zero-crossing counts per half, half-window lag-1 autocorrelations, and the 6 lowest DFT magnitudes) fed into a tiny standardized 14→12→2 ReLU MLP.
Why: the three injected anomaly types (spike, level shift, frequency change) are each nearly linearly separable in these statistics, while clean noisy sinusoids concentrate tightly; a 14-dim MLP needs only ~200 multiply-adds per item, far below the 10k–500k of whole-signal feature learners, so it should beat label-linear's raw-table accuracy at a fraction of its cost.
Falsifier: if dev accuracy stays at or below label-linear's (majority-anchored ~0.90) or feature/train/infer mismatch causes crashes, the family fails.
```

```python
"""anomfeat-mlp: hand-crafted anomaly statistics + tiny ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x314D4641, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
Features (computed identically in infer.c, float64 then standardized):
 y = x/255*8-4; spike = max_i |y[i]-median(y[i-2],y[i-1],y[i+1],y[i+2])|/sd;
 splitmax, splitarg = max over s in 8..56 of |mean(y[s:])-mean(y[:s])|/sd and s/64;
 zc1, zc2 = sign-change counts of (y-mu) in halves, zcd = |zc1-zc2|;
 ac1, ac2 = lag-1 autocorrelation of each half;
 mag1..mag6 = |DFT_k(y)|/64 for k=1..6."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, EPOCHS, BATCH = 1, 12, 0.03, 1e-4, 300, 64
MAGIC = 0x314D4641


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = y.shape
    mu = y.mean(1, keepdims=True)
    sd = np.maximum(y.std(1, keepdims=True), 1e-6)
    # spike vs median of 4 neighbours (edge-padded)
    p = np.pad(y, ((0, 0), (2, 2)), mode="edge")
    nb = np.stack([p[:, 0:d], p[:, 1:d + 1], p[:, d + 1:d + 3], p[:, d + 2:d + 4]], axis=2)
    r = np.abs(y - np.median(nb, axis=2)) / sd
    f_spike = r.max(1)
    # best mean-shift split
    cs = np.cumsum(y, axis=1)
    tot = cs[:, -1:]
    best_m, best_s = np.full(n, -1.0), np.zeros(n)
    for s in range(8, 57):
        dm = np.abs((tot - cs[:, s - 1:s]) / (d - s) - cs[:, s - 1:s] / s) / sd
        m = dm[:, 0]
        upd = m > best_m
        best_m = np.where(upd, m, best_m)
        best_s = np.where(upd, float(s) / d, best_s)
    # zero crossings per half
    sg = np.sign(y - mu)
    ch = np.diff(sg, axis=1) != 0
    zc1 = ch[:, :d // 2 - 1].sum(1).astype(np.float64)
    zc2 = ch[:, d // 2:].sum(1).astype(np.float64)
    # lag-1 autocorrelation of each half
    def ac(h):
        hm = h - h.mean(1, keepdims=True)
        var = (hm * hm).sum(1)
        cov = (hm[:, :-1] * hm[:, 1:]).sum(1)
        return cov / np.maximum(var, 1e-12)
    # lowest DFT magnitudes
    t = np.arange(d)
    mags = []
    for k in range(1, 7):
        ang = 2 * math.pi * k * t / d
        re = (y * np.cos(ang)).sum(1) / d
        im = (y * np.sin(ang)).sum(1) / d
        mags.append(np.hypot(re, im))
    F = np.stack([f_spike, best_m, best_s, zc1, zc2, np.abs(zc1 - zc2),
                  ac(y[:, :d // 2]), ac(y[:, d // 2:])] + mags, axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Fraw = features(X)
    mu, sd = Fraw.mean(0), np.maximum(Fraw.std(0), 1e-9)
    Z = ((Fraw - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hact = np.maximum(S, 0)
            Sc = hact @ W2 + b2
            Sc = Sc - Sc.max(1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, k, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomfeat-mlp: ./infer weights.bin in.rec N
 * Reads weights from train.py (magic 0x314D4641, F, H, C + float32 mu,sd,W1,b1,W2,b2),
 * recomputes the 14 anomaly features in double, standardizes, tiny ReLU MLP, argmax. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 14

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

static double median4(double a, double b, double c, double e) {
    double v[4] = {a, b, c, e};
    for (int i = 1; i < 4; i++) { double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; } v[j + 1] = x; }
    return 0.5 * (v[1] + v[2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314D4641) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], H = hd[2], C = hd[3];
    if (f != F || H < 1 || C != 2 ||
        nw != 16 + 4L * (2L * f + (long)f * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + f;
    const float *W1 = sd + f, *b1 = W1 + (long)f * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[D], fr[F];
    float hid[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double m = 0, v = 0;
        for (int j = 0; j < D; j++) { y[j] = xi[j] / 255.0 * 8.0 - 4.0; m += y[j]; }
        m /= D;
        for (int j = 0; j < D; j++) v += (y[j] - m) * (y[j] - m);
        v /= D;
        double sdv = sqrt(v); if (sdv < 1e-6) sdv = 1e-6;
        /* spike */
        double sp = 0;
        for (int j = 0; j < D; j++) {
            double a = y[j - 2 < 0 ? 0 : j - 2], b = y[j - 1 < 0 ? 0 : j - 1];
            double c = y[j + 1 > D - 1 ? D - 1 : j + 1], e = y[j + 2 > D - 1 ? D - 1 : j + 2];
            double r = fabs(y[j] - median4(a, b, c, e)) / sdv;
            if (r > sp) sp = r;
        }
        /* best mean-shift split */
        double cs[D + 1]; cs[0] = 0;
        for (int j = 0; j < D; j++) cs[j + 1] = cs[j] + y[j];
        double bm = -1, bs = 0;
        for (int s = 8; s <= 56; s++) {
            double dm = fabs((cs[D] - cs[s]) / (D - s) - cs[s] / s) / sdv;
            if (dm > bm) { bm = dm; bs = (double)s / D; }
        }
        /* zero crossings per half */
        double zc1 = 0, zc2 = 0;
        for (int j = 0; j < D - 1; j++)
            if ((y[j] - m) * (y[j + 1] - m) < 0) {
                if (j < D / 2 - 1) zc1++; else zc2++;
            }
        /* lag-1 autocorr of halves */
        double ac[2];
        for (int h = 0; h < 2; h++) {
            int s0 = h * D / 2, L = D / 2;
            double hm = 0;
            for (int j = 0; j < L; j++) hm += y[s0 + j];
            hm /= L;
            double vv = 0, cv = 0;
            for (int j = 0; j < L; j++) vv += (y[s0 + j] - hm) * (y[s0 + j] - hm);
            for (int j = 0; j < L - 1; j++) cv += (y[s0 + j] - hm) * (y[s0 + j + 1] - hm);
            ac[h] = cv / (vv < 1e-12 ? 1e-12 : vv);
        }
        /* DFT magnitudes k=1..6 */
        fr[0] = sp; fr[1] = bm; fr[2] = bs; fr[3] = zc1; fr[4] = zc2; fr[5] = fabs(zc1 - zc2);
        fr[6] = ac[0]; fr[7] = ac[1];
        for (int kk = 1; kk <= 6; kk++) {
            double re = 0, im = 0;
            for (int j = 0; j < D; j++) {
                double ang = 2.0 * M_PI * kk * j / D;
                re += y[j] * cos(ang); im += y[j] * sin(ang);
            }
            re /= D; im /= D;
            fr[7 + kk] = sqrt(re * re + im * im);
        }
        /* standardize + MLP forward */
        for (int h = 0; h < H; h++) hid[h] = b1[h];
        for (int j = 0; j < F; j++) {
            float z = (float)((fr[j] - (double)mu[j]) / (double)sd[j]);
            const float *w = W1 + (long)j * H;
            for (int h = 0; h < H; h++) {
                float a = hid[h] + z * w[h];
                hid[h] = a > 0.0f ? a : 0.0f;
            }
        }
        float s0 = b2[0], s1 = b2[1];
        for (int h = 0; h < H; h++) {
            s0 += hid[h] * W2[(long)h * C];
            s1 += hid[h] * W2[(long)h * C + 1];
        }
        best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```