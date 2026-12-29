```hypothesis
Family: label-specstats — 18 hand-crafted time/spectral features (mean, std, min/max, mean/max |Δ1|, max |Δ2|, max residual vs 3-point moving average, half-window mean shift, Goertzel magnitudes k=1..8, zero-crossing count of the centered series), z-scored and fed to a small ReLU MLP (H=24).
Why: anomalies are exactly spikes, level shifts and frequency changes; each is captured by an explicit, nearly parameter-free feature, so a tiny head can separate them far better than a per-byte linear table while infer stays cheap (one 64-sample Goertzel pass + ~500 MLP ops, ~3–4k instructions/item, below the 7860 of spec).
Features are computed with identical double-precision recurrences in numpy and C (sample-by-sample Goertzel), so train/infer agree; train exports float32 weights, size-checked in infer.c.
Falsification: if dev accuracy stays at or below label-linear (~0.96) or the checker reports train/infer mismatches, the feature set is insufficient or the dual implementations diverge and the family is dropped.
```

```python
"""label-specstats: fixed spectral+temporal statistics of a 64-byte window -> small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (double, raw byte values x[0..63]):
 mean, std, min, max, mean|d1|, max|d1|, max|d2|, max |x[i+1]-movavg3(i)|, mean(first half)-mean(second half),
 sqrt(Goertzel power) for k=1..8 (sample-by-sample recurrence, same as C), zero-crossing count of centered x.
Standardized with training mean/sd; MLP H=24, Adam lr 3e-3, L2 1e-4, batch 64, epochs min(150, ceil(500000/n)).
weights.bin: int32 magic 0x46435053, F, H, C; float32 mu[F], inv[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 24, 1, 3e-3, 1e-4, 64, 500000, 150
F, C = 18, 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    n = x.shape[0]
    mean = x.sum(axis=1) / 64.0
    xc = x - mean[:, None]
    std = np.sqrt((xc * xc).sum(axis=1) / 64.0)
    d1 = np.abs(x[:, 1:] - x[:, :-1])
    d2 = np.abs(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2])
    m3 = (x[:, :-2] + x[:, 1:-1] + x[:, 2:]) / 3.0
    res = np.abs(x[:, 1:-1] - m3).max(axis=1)
    f = [mean, std, x.min(axis=1), x.max(axis=1),
         d1.mean(axis=1), d1.max(axis=1), d2.max(axis=1), res,
         x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)]
    coeff = 2.0 * np.cos(2.0 * np.pi * np.arange(1, 9) / 64.0)
    s1 = np.zeros((n, 8))
    s2 = np.zeros((n, 8))
    for i in range(64):
        s = x[:, i:i + 1] + coeff * s1 - s2
        s2 = s1
        s1 = s
    for j in range(8):
        p = s1[:, j] * s1[:, j] + s2[:, j] * s2[:, j] - coeff[j] * s1[:, j] * s2[:, j]
        f.append(np.sqrt(np.maximum(p, 0.0)))
    f.append(((xc[:, 1:] * xc[:, :-1]) < 0).sum(axis=1).astype(np.float64))
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Z = feats(X)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0.0] = 1.0
    Zs = (Z - mu) / sd
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
    b1 = np.zeros(H, np.float64)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C, np.float64)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Zs[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float64)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46435053, F, H, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specstats: ./infer weights.bin in.rec N
 * 18 spectral/temporal features per 64-byte record (identical double-precision recurrences to train.py),
 * z-scored, small ReLU MLP, argmax. Output: one byte per record, the class index.
 * weights.bin: int32 magic 0x46435053, F, H, C; float32 mu[F], inv[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PI = 3.14159265358979323846;
#define F 18
#define HMAX 64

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
    double x[64];
    double mean = 0.0, sum = 0.0, mabs = 0.0, mn = 255.0, mx = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = (double)b[i]; mean += x[i]; if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    mean /= 64.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; sum += d * d; }
    double std = sqrt(sum / 64.0);
    double md1 = 0.0, xd1 = 0.0, xd2 = 0.0, xres = 0.0;
    for (int i = 0; i < 63; i++) {
        double d1 = fabs(x[i + 1] - x[i]);
        md1 += d1; if (d1 > xd1) xd1 = d1;
    }
    md1 /= 63.0;
    for (int i = 0; i < 62; i++) {
        double d2 = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (d2 > xd2) xd2 = d2;
    }
    for (int i = 0; i < 62; i++) {
        double m3 = (x[i] + x[i + 1] + x[i + 2]) / 3.0;
        double r = fabs(x[i + 1] - m3);
        if (r > xres) xres = r;
    }
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < 32; i++) { h1 += x[i]; h2 += x[i + 32]; }
    h1 /= 32.0; h2 /= 32.0;
    double coeff[8], s1[8], s2[8];
    for (int j = 0; j < 8; j++) {
        coeff[j] = 2.0 * cos(2.0 * PI * (double)(j + 1) / 64.0);
        s1[j] = 0.0; s2[j] = 0.0;
    }
    for (int i = 0; i < 64; i++) {
        for (int j = 0; j < 8; j++) {
            double s = x[i] + coeff[j] * s1[j] - s2[j];
            s2[j] = s1[j]; s1[j] = s;
        }
    }
    int zc = 0;
    for (int i = 1; i < 64; i++)
        if ((x[i] - mean) * (x[i - 1] - mean) < 0.0) zc++;
    f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx;
    f[4] = md1; f[5] = xd1; f[6] = xd2; f[7] = xres;
    f[8] = h1 - h2;
    for (int j = 0; j < 8; j++) {
        double p = s1[j] * s1[j] + s2[j] * s2[j] - coeff[j] * s1[j] * s2[j];
        if (p < 0.0) p = 0.0;
        f[9 + j] = sqrt(p);
    }
    f[17] = (double)zc;
    (void)mabs;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, Fw, Hw, Cw;
    memcpy(&mg, wb, 4); memcpy(&Fw, wb + 4, 4); memcpy(&Hw, wb + 8, 4); memcpy(&Cw, wb + 12, 4);
    if (mg != 0x46435053 || Fw != F || Cw != 2 || Hw < 1 || Hw > HMAX ||
        nw != 16 + 4L * (2L * F + (long)F * Hw + Hw + (long)Hw * Cw + Cw)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *inv = mu + F;
    const float *W1 = inv + F;
    const float *b1 = W1 + (long)F * Hw;
    const float *W2 = b1 + Hw;
    const float *b2 = W2 + (long)Hw * Cw;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], z[F], h[HMAX], s[Cw > 0 ? Cw : 2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - (double)mu[j]) * (double)inv[j];
        for (int u = 0; u < Hw; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < F; j++) a += z[j] * (double)W1[(long)j * Hw + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < Cw; c++) s[c] = (double)b2[c];
        for (int u = 0; u < Hw; u++)
            for (int c = 0; c < Cw; c++) s[c] += h[u] * (double)W2[(long)u * Cw + c];
        unsigned char best = 0;
        for (int c = 1; c < Cw; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```