```hypothesis
Family: statfeat-mlp — a 12-dimensional anomaly-statistic feature extractor (mean, std, half-mean shift, first/second-difference mean+max, linear-trend residual mean+max, kurtosis, high-frequency energy ratio, lag-1 autocorrelation) standardized on training statistics, fed to a small 16-unit ReLU MLP. The injected anomaly types are exactly what these statistics respond to: spikes blow up second differences and kurtosis, level shifts blow up the half-mean shift and trend residual, frequency changes blow up the difference-energy ratio and drop autocorrelation — while a per-byte table (label-linear) must learn each sample position's role from scratch and cannot pool evidence across positions. Features cost only a few hundred ops per item, so cost per item stays near the cheap end of the front. If dev accuracy does not beat label-linear (or the cheap featlog point ~0.97 at ~4.4k inst/item), the statistic set is missing the discriminative signal and the family fails.
```
```python
"""statfeat-mlp: robust anomaly statistics + small MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (float64, identical formulas to infer.c): x=(b-127.5)/31.875 over 64 samples;
[mean, std, |mean(0:32)-mean(32:64)|, mean|dx|, max|dx|, mean|d2x|, max|d2x|,
 mean|trend resid|, max|trend resid|, kurtosis, sum(dx^2)/(var*63), lag1 autocorr].
Standardized by train mean/sd, clipped to +-10. 16 hidden ReLU units, softmax, Adam
lr 3e-3, L2 1e-4, batch 64, 150 epochs. Weights file:
int32 magic 0x53463141, d, H, C; float32 mu[d], sd[d], W1[d][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

D, H, C = 12, 16, 2
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 150
MAGIC = 0x53463141


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = (X.astype(np.float64) - 127.5) / 31.875
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    m = x.mean(axis=1, keepdims=True)
    c = x - m
    var = (c * c).sum(axis=1) / 63.0
    sd = np.sqrt(var)
    m1 = x[:, :32].mean(axis=1)
    m2 = x[:, 32:].mean(axis=1)
    t = np.arange(64.0)
    tc = t - t.mean()
    slope = (c @ tc) / (tc * tc).sum()
    r = c - slope[:, None] * tc
    f = np.stack([
        m[:, 0], sd, np.abs(m1 - m2),
        np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1),
        np.abs(d2).mean(axis=1), np.abs(d2).max(axis=1),
        np.abs(r).mean(axis=1), np.abs(r).max(axis=1),
        (c ** 4).mean(axis=1) / (var * var + 1e-6),
        (d1 * d1).sum(axis=1) / (var * 63.0 + 1e-6),
        (c[:, :63] * c[:, 1:]).sum(axis=1) / (var * 63.0 + 1e-6),
    ], axis=1)
    assert f.shape == (X.shape[0], D)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    Cn = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = np.clip((F - mu) / sd, -10.0, 10.0).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, Cn)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(Cn, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hmask = a > 0
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mst, vst = state[i]
                mst *= 0.9; mst += 0.1 * gr
                vst *= 0.999; vst += 0.001 * gr * gr
                p -= LR * (mst / (1 - 0.9 ** t)) / (np.sqrt(vst / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, H, Cn)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statfeat-mlp: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes the same 12 anomaly statistics as train.py,
 * standardizes with stored mu/sd (clip +-10), runs a ReLU MLP, writes one class byte.
 * Format: int32 magic 0x53463141, d, H, C; float32 mu[d], sd[d], W1[d][H], b1[H], W2[H][C], b2[C]. */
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

#define D 12

static void features(const unsigned char *b, double f[D]) {
    double x[64], c[64], d1[63], d2[62], r[64];
    double sum = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = ((double)b[i] - 127.5) / 31.875; sum += x[i]; }
    double mean = sum / 64.0;
    double var = 0.0, k4 = 0.0;
    for (int i = 0; i < 64; i++) { c[i] = x[i] - mean; var += c[i] * c[i]; k4 += c[i] * c[i] * c[i] * c[i]; }
    var /= 63.0;
    double sd = sqrt(var);
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[i + 32]; }
    m1 /= 32.0; m2 /= 32.0;
    double a1 = 0.0, mx1 = 0.0, e1 = 0.0;
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i + 1] - x[i];
        double ad = fabs(d1[i]); a1 += ad; if (ad > mx1) mx1 = ad; e1 += d1[i] * d1[i];
    }
    double a2 = 0.0, mx2 = 0.0;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i + 1] - d1[i];
        double ad = fabs(d2[i]); a2 += ad; if (ad > mx2) mx2 = ad;
    }
    /* least-squares linear trend on t=0..63 (centered), residual */
    double num = 0.0, s4 = 0.0;
    for (int i = 0; i < 64; i++) { double tc = i - 31.5; num += c[i] * tc; s4 += tc * tc; }
    double slope = num / s4;
    double arm = 0.0, mrr = 0.0;
    for (int i = 0; i < 64; i++) {
        r[i] = c[i] - slope * (i - 31.5);
        double ar = fabs(r[i]); arm += ar; if (ar > mrr) mrr = ar;
    }
    double ac = 0.0;
    for (int i = 0; i < 63; i++) ac += c[i] * c[i + 1];
    f[0] = mean;
    f[1] = sd;
    f[2] = fabs(m1 - m2);
    f[3] = a1 / 63.0;
    f[4] = mx1;
    f[5] = a2 / 62.0;
    f[6] = mx2;
    f[7] = arm / 64.0;
    f[8] = mrr;
    f[9] = (k4 / 64.0) / (var * var + 1e-6);
    f[10] = e1 / (var * 63.0 + 1e-6);
    f[11] = ac / (var * 63.0 + 1e-6);
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53463141) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != D || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + (long)d * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + d;
    const float *W1 = sd + d, *b1 = W1 + (long)d * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D], z[D];
    float *h = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < D; j++) {
            double v = (f[j] - (double)mu[j]) / (double)sd[j];
            if (v > 10.0) v = 10.0; if (v < -10.0) v = -10.0;
            z[j] = v;
        }
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < D; j++) a += z[j] * (double)W1[(long)j * H + u];
            h[u] = a > 0.0f ? (float)a : 0.0f;
        }
        for (int cc = 0; cc < C; cc++) {
            double a = (double)b2[cc];
            for (int u = 0; u < H; u++) a += (double)h[u] * (double)W2[(long)u * C + cc];
            s[cc] = (float)a;
        }
        unsigned char best = 0;
        for (int cc = 1; cc < C; cc++) if (s[cc] > s[best]) best = (unsigned char)cc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```