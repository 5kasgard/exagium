```hypothesis
Family: anowave — a Haar-wavelet / residual-statistics feature extractor feeding a tiny 2-layer MLP (21 handcrafted features, 16 hidden units). The three anomaly types are exactly what multiscale detail coefficients expose: injected spikes dominate level-1 Haar details and the median-5 residual; level shifts maximise the CUSUM and the half-mean difference; frequency changes change the mid/high-scale detail energies and the half-window standard deviations. Unlike raw-byte tables or conv nets, features are computed in O(d) with fixed integer indexing, so per-item cost should be a few thousand instructions (vs 490k for feat-mlp) while accuracy should be in the 0.97–0.986 range, beating label-linear. If dev accuracy lands near the 0.905 majority floor, the feature/label link is wrong and the family fails.
```
```python
"""anowave: Haar detail + residual-statistic features -> small MLP, for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (float32, must mirror infer.c exactly): per Haar level l=1..4 mean|d|, max|d|, rms(d);
max|diff(y)|, mean|diff(y)|; max |y - med5|; max|cumsum(y-mean)|/n; std(y[:32]); std(y[32:]);
mean(y[32:])-mean(y[:32]); max|y|; count(|diff|>3). Standardised, then MLP H=16 ReLU, weighted softmax CE,
full-batch Adam. Weights: int32 magic 0x41574E31, p, H, C; float32 mu[p], isd[p], W1[p*H], b1[H], W2[H*C], b2[C]."""
import json, struct, sys

import numpy as np

H = 16
STEPS, LR, L2 = 3000, 0.03, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.ascontiguousarray(X, dtype=np.uint8)
    Y = (X.astype(np.float32) - np.float32(127.5)) / np.float32(31.875)
    n, d = Y.shape
    F = []
    a = Y.copy()
    for _ in range(4):
        e, o = a[:, 1::2], a[:, 0::2]
        dc = (e - o) * np.float32(0.70710678)
        a = (e + o) * np.float32(0.70710678)
        F += [np.abs(dc).mean(1), np.abs(dc).max(1), np.sqrt((dc * dc).mean(1))]
    d1 = Y[:, 1:] - Y[:, :-1]
    F += [np.abs(d1).max(1), np.abs(d1).mean(1)]
    pad = np.pad(Y, ((0, 0), (2, 2)), mode="edge")
    win = np.stack([pad[:, i:i + d] for i in range(5)], axis=2)
    med = np.median(win, axis=2).astype(np.float32)
    F.append(np.abs(Y - med).max(1))
    c = np.cumsum(Y - Y.mean(1, keepdims=True), axis=1, dtype=np.float32)
    F.append(np.abs(c).max(1) / np.float32(d))
    s0 = Y[:, :32].std(1); s1 = Y[:, 32:].std(1)
    F += [s0, s1, Y[:, 32:].mean(1) - Y[:, :32].mean(1), np.abs(Y).max(1)]
    F.append((np.abs(d1) > np.float32(3.0)).sum(1).astype(np.float32))
    return np.stack(F, 1).astype(np.float32)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    p = F.shape[1]
    mu = F.mean(0).astype(np.float32)
    sd = F.std(0).astype(np.float32)
    sd[sd == 0] = np.float32(1.0)
    isd = (np.float32(1.0) / sd).astype(np.float32)
    Z = ((F - mu) * isd).astype(np.float64)
    n = len(y)
    wc = np.array([n / (2.0 * max(1, (y == c).sum())) for c in range(C)])
    Yoh = np.eye(C)[y]
    rng = np.random.default_rng(1)
    W1 = (rng.normal(0, 0.3, (p, H)) / math_sqrt(p) if False else rng.normal(0, 0.3 / p ** 0.5, (p, H))).astype(np.float64)
    b1 = np.zeros(H); W2 = np.zeros((H, C)); b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(q) for q in params]; v = [np.zeros_like(q) for q in params]
    for t in range(1, STEPS + 1):
        h = np.maximum(Z @ W1 + b1, 0)
        s = h @ W2 + b2
        s = s - s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        G = (P - Yoh) * wc[y][:, None] / n
        gW2 = h.T @ G + L2 * W2; gb2 = G.sum(0)
        gh = (G @ W2.T) * (h > 0)
        gW1 = Z.T @ gh + L2 * W1; gb1 = gh.sum(0)
        grads = [gW1, gb1, gW2, gb2]
        for i, q in enumerate(params):
            m[i] *= 0.9; m[i] += 0.1 * grads[i]
            v[i] *= 0.999; v[i] += 0.001 * grads[i] ** 2
            q -= LR * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41574E31, p, H, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anowave infer: ./infer weights.bin in.rec N
 * Recomputes the 21 Haar/residual features (float32, same order as train.py), z-scores them,
 * runs a 16-unit ReLU MLP, outputs one byte: argmax class. Weights: see train.py. */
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

#define P_FEAT 21
#define D 64

static void features(const unsigned char *xb, float *f) {
    float y[D], a[D];
    for (int i = 0; i < D; i++) y[i] = ((float)xb[i] - 127.5f) / 31.875f;
    int p = 0, m = D;
    for (int i = 0; i < D; i++) a[i] = y[i];
    for (int l = 0; l < 4; l++) {
        int h = m / 2, mn = 0; float mx = 0, en = 0;
        for (int i = 0; i < h; i++) {
            float dc = (a[2 * i + 1] - a[2 * i]) * 0.70710678f;
            a[i] = (a[2 * i + 1] + a[2 * i]) * 0.70710678f;
            float ad = fabsf(dc); mn += ad; if (ad > mx) mx = ad; en += dc * dc;
        }
        f[p++] = (float)mn / h; f[p++] = mx; f[p++] = sqrtf(en / h);
        m = h;
    }
    float d1max = 0, d1sum = 0;
    for (int i = 0; i + 1 < D; i++) {
        float ad = fabsf(y[i + 1] - y[i]);
        if (ad > d1max) d1max = ad; d1sum += ad;
    }
    f[p++] = d1max; f[p++] = d1sum / 63;
    float sp = 0;
    for (int i = 0; i < D; i++) {
        float w[5]; int lo = i - 2; if (lo < 0) lo = 0; if (lo > D - 5) lo = D - 5;
        for (int j = 0; j < 5; j++) w[j] = y[lo + j];
        for (int j = 1; j < 5; j++) { float v = w[j]; int k = j - 1; while (k >= 0 && w[k] > v) { w[k + 1] = w[k]; k--; } w[k + 1] = v; }
        float ad = fabsf(y[i] - w[2]); if (ad > sp) sp = ad;
    }
    f[p++] = sp;
    float mean = 0; for (int i = 0; i < D; i++) mean += y[i]; mean /= D;
    float c = 0, cmax = 0;
    for (int i = 0; i < D; i++) { c += y[i] - mean; float ac = fabsf(c); if (ac > cmax) cmax = ac; }
    f[p++] = cmax / D;
    float m0 = 0, m1 = 0, v0 = 0, v1 = 0;
    for (int i = 0; i < 32; i++) m0 += y[i]; m0 /= 32;
    for (int i = 32; i < D; i++) m1 += y[i]; m1 /= 32;
    for (int i = 0; i < 32; i++) { float t = y[i] - m0; v0 += t * t; }
    for (int i = 32; i < D; i++) { float t = y[i] - m1; v1 += t * t; }
    f[p++] = sqrtf(v0 / 32); f[p++] = sqrtf(v1 / 32); f[p++] = m1 - m0;
    float ay = 0; for (int i = 0; i < D; i++) { float t = fabsf(y[i]); if (t > ay) ay = t; }
    f[p++] = ay;
    float cnt = 0;
    for (int i = 0; i + 1 < D; i++) if (fabsf(y[i + 1] - y[i]) > 3.0f) cnt += 1.0f;
    f[p++] = cnt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, p, H, C;
    memcpy(&magic, wb, 4); memcpy(&p, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x41574E31 || p != P_FEAT || H < 1 || C != 2 ||
        nw != 16 + 4L * (2 * p + (long)p * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *isd = mu + p;
    const float *W1 = isd + p, *b1 = W1 + (long)p * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[P_FEAT], hid[H], s[2];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int h = 0; h < H; h++) {
            float a = b1[h];
            for (int j = 0; j < P_FEAT; j++) a += (f[j] - mu[j]) * isd[j] * W1[(long)j * H + h];
            hid[h] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < 2; c++) {
            float a = b2[c];
            for (int h = 0; h < H; h++) a += hid[h] * W2[(long)h * 2 + c];
            s[c] = a;
        }
        out = s[1] > s[0] ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```