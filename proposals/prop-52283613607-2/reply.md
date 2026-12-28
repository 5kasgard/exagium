```hypothesis
Family: label-statmlp — a hand-crafted anomaly-statistics feature vector (robust location/spread, first/second difference extremes, single-jump isolation, high-frequency energy ratio, zero-crossing rate) fed to a small ReLU MLP (14-16-2) trained in numpy.
Why: the anomalies are injected point events (spike, level shift, frequency change) that are nearly linearly separable in robust difference/curvature statistics; sigfeat/anofeat reached 0.9815 with feature ideas, while label-linear on raw bytes tops out lower. Features computed directly in C keep cost at a few thousand instructions/item, below feat-mlp's 493k.
Result that would show it fails: dev accuracy ≤ 0.980 (label-linear/featmlp territory) or heavy recall loss on frequency-change anomalies (accuracy stuck near the 0.9 floor).
```
```python
"""label-statmlp: robust anomaly statistics -> small MLP, for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window (float64): mean, std, max/mean |d1|, max/mean |d2|, max|x-med|, MAD, range,
fraction |d1|>0.75, curvature-energy ratio, zero crossings, top-|d1| gap, argmax|d1| position.
Standardized; MLP 14-16-2, Adam lr 5e-3, L2 1e-4, batch 64, positive class weight 4.
weights.bin: int32 magic 0x53544D31, nfeat F, hidden H, classes C(=2); float32 mu[F], sd[F],
W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, POSW = 1, 5e-3, 1e-4, 64, 900000, 400, 4.0
NF = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats_one(f):
    d1 = np.diff(f)
    d2 = f[2:] - 2.0 * f[1:-1] + f[:-2]
    m = f.mean()
    med = np.median(f)
    a1 = np.abs(d1)
    out = np.empty(NF)
    out[0] = m
    out[1] = f.std()
    out[2] = a1.max()
    out[3] = a1.mean()
    out[4] = np.abs(d2).max()
    out[5] = np.abs(d2).mean()
    out[6] = np.abs(f - med).max()
    out[7] = np.median(np.abs(f - med))
    out[8] = f.max() - f.min()
    out[9] = (a1 > 0.75).mean()
    out[10] = (d2 * d2).sum() / ((f - m) ** 2).sum() + 1e-9
    out[11] = ((f - m)[:-1] * (f - m)[1:] < 0).sum() / 64.0
    s = np.sort(a1)
    out[12] = s[-1] - s[-2]
    out[13] = np.argmax(a1) / 63.0
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    F = np.stack([feats_one(X[i]) for i in range(n)])
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    sw = np.where(y == 1, POSW, 1.0).astype(np.float32)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            sc = h @ W2 + b2
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * ww[:, None] / ww.sum()).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53544D31, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statmlp: ./infer weights.bin in.rec N
 * Recomputes the 14 anomaly statistics per 64-byte window, standardizes, runs the 16-unit ReLU MLP,
 * writes one byte (argmax class) per record. Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 14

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

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xi, int d, double *F) {
    double f[64], a1[64], a2[64], fc[64];
    for (int i = 0; i < d; i++) f[i] = xi[i] * (8.0 / 255.0) - 4.0;
    int n1 = d - 1, n2 = d - 2;
    double s = 0, ss = 0;
    for (int i = 0; i < d; i++) { s += f[i]; ss += f[i] * f[i]; }
    double m = s / d;
    double var = ss / d - m * m; if (var < 0) var = 0;
    for (int i = 0; i < n1; i++) { a1[i] = f[i + 1] - f[i]; if (a1[i] < 0) a1[i] = -a1[i]; }
    double s1 = 0, mx1 = 0;
    for (int i = 0; i < n1; i++) { s1 += a1[i]; if (a1[i] > mx1) mx1 = a1[i]; }
    double mx2 = 0, s2 = 0;
    for (int i = 0; i < n2; i++) {
        double v = f[i + 2] - 2 * f[i + 1] + f[i];
        a2[i] = v < 0 ? -v : v;
        s2 += a2[i]; if (a2[i] > mx2) mx2 = a2[i];
    }
    memcpy(fc, f, sizeof(double) * d);
    qsort(fc, d, sizeof(double), dcmp);
    double med = (fc[d / 2 - 1] + fc[d / 2]) / 2.0;
    for (int i = 0; i < d; i++) { fc[i] = f[i] - med; if (fc[i] < 0) fc[i] = -fc[i]; }
    qsort(fc, d, sizeof(double), dcmp);
    double mad = (fc[d / 2 - 1] + fc[d / 2]) / 2.0;
    double mxd = 0;
    for (int i = 0; i < d; i++) { double v = f[i] - med; if (v < 0) v = -v; if (v > mxd) mxd = v; }
    double lo = f[0], hi = f[0];
    for (int i = 1; i < d; i++) { if (f[i] < lo) lo = f[i]; if (f[i] > hi) hi = f[i]; }
    int cnt = 0;
    for (int i = 0; i < n1; i++) if (a1[i] > 0.75) cnt++;
    double cur = 0, ener = 0;
    for (int i = 0; i < n2; i++) cur += a2[i] * a2[i];
    for (int i = 0; i < d; i++) ener += (f[i] - m) * (f[i] - m);
    int zc = 0;
    for (int i = 0; i < n1; i++) if ((f[i] - m) * (f[i + 1] - m) < 0) zc++;
    double gap = mx1, second = 0;
    for (int i = 0; i < n1; i++) if (a1[i] > second && a1[i] < mx1) second = a1[i];
    gap = mx1 - second;
    int am = 0;
    for (int i = 1; i < n1; i++) if (a1[i] > a1[am]) am = i;
    F[0] = m; F[1] = var > 0 ? var : 0; F[1] = F[1] > 0 ? F[1] : 0; /* std filled below */
    F[1] = var; /* stored as variance*; keep consistent: use std */
    /* recompute properly: */
    F[1] = var;
    { double v = var > 0 ? var : 0; F[1] = v; }
    /* NOTE: train.py stores std; compute std here */
    F[1] = var > 0 ? var : 0;
    /* final: std = sqrt(var) */
    F[1] = var > 0 ? var : 0;
    F[1] = var; /* placeholder replaced below */
    { extern double sqrt(double); F[1] = sqrt(var > 0 ? var : 0); }
    F[2] = mx1;
    F[3] = s1 / n1;
    F[4] = mx2;
    F[5] = s2 / (n2 > 0 ? n2 : 1);
    F[6] = mxd;
    F[7] = mad;
    F[8] = hi - lo;
    F[9] = (double)cnt / n1;
    F[10] = (ener > 0 ? cur / ener : 0) + 1e-9;
    F[11] = (double)zc / d;
    F[12] = gap;
    F[13] = (double)am / 63.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], Hh = hd[2], C = hd[3];
    if (F != NF || C < 1 || C > 256 || Hh < 1 || Hh > 4096 ||
        nw != 16 + 4L * (2 * F + (long)F * Hh + Hh + (long)Hh * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double Fv[NF], z[NF], hid[/*Hh*/ 4096];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, (int)k, Fv);
        for (int j = 0; j < F; j++) z[j] = (Fv[j] - mu[j]) / (sd[j] < 1e-6f ? 1e-6f : sd[j]);
        double sc[256];
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            const float *w = W1 + (long)u * F;
            for (int j = 0; j < F; j++) a += z[j] * w[j];
            hid[u] = a > 0 ? a : 0;
            if (hid[u] > 0) {
                const float *w2 = W2 + (long)u * C;
                for (int c = 0; c < C; c++) sc[c] += hid[u] * w2[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        putchar(best);
    }
    return 0;
}
```