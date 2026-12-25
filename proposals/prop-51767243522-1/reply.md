```hypothesis
Family: label-deriv — a "delta features" MLP for fixed-length ordinal byte windows. The anomaly card's
anomalies (spike, level shift, frequency change) live in the *shape* of the signal, not its absolute byte
values, so first/second differences plus window stats (mean, std, range, max |diff|) are far more linearly
separable than raw bytes. A small MLP (H=32) on ~195 normalized features should beat label-linear's
raw-byte logistic table; if dev accuracy is <= label-linear's or inference cost per item is much higher
without a gain, the family does not work here. Cost is still modest: ~6k multiply-adds per item.
Deterministic (seed 1, single-thread numpy), trains in seconds.
```
```python
"""Delta-feature MLP for ordinal fixed-length byte windows (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per record: raw bytes (d), first differences (d-1), second differences (d-2), plus 6 window
statistics (mean, std, min, max, max|d1|, mean|d1|). Each feature is z-scored with training mu/sd.
One hidden ReLU layer (H=32) + softmax, Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x46454131, d, H, C, F; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    stats = np.stack([x.mean(1), x.std(1), x.min(1), x.max(1),
                      np.abs(d1).max(1), np.abs(d1).mean(1)], axis=1)
    return np.concatenate([x, d1, d2, stats], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).shape[1]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    raw = features(X)
    mu = raw.mean(0)
    sd = raw.std(0)
    sd[sd == 0] = 1.0
    Z = ((raw - mu) / sd).astype(np.float32)
    n = len(Z)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, X.shape[1], H, C, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Delta-feature MLP for ordinal fixed-length byte windows: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x46454131, d, H, C, F; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
 * Features: raw bytes, first diffs, second diffs, mean, std, min, max, max|d1|, mean|d1| (F = d+(d-1)+(d-2)+6). */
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

static double feat_mean(const float *v, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n;
}
static double feat_std(const float *v, int n, double mu) {
    double s = 0; for (int i = 0; i < n; i++) { double e = v[i] - mu; s += e * e; }
    return sqrt(s / n);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], F = hd[4];
    if (d < 3 || C < 1 || C > 256 || H < 1 || H > 4096 || F != d + (d - 1) + (d - 2) + 6) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 20L + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 5), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v = malloc(sizeof(float) * (size_t)d);
    float *z = malloc(sizeof(float) * (size_t)F);
    float *h = malloc(sizeof(float) * (size_t)H);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (float)xi[j];
        for (int j = 0; j < d - 1; j++) v[d + j] = v[j + 1] - v[j];
        for (int j = 0; j < d - 2; j++) v[d + d - 1 + j] = v[d + j + 1] - v[d + j];
        int o = d + (d - 1) + (d - 2);
        double m = feat_mean(v, d), st = feat_std(v, d, m);
        float mn = v[0], mx = v[0], mad = 0.0f; double sumad = 0.0;
        for (int j = 0; j < d; j++) { if (v[j] < mn) mn = v[j]; if (v[j] > mx) mx = v[j]; }
        for (int j = 0; j < d - 1; j++) {
            float a = fabsf(v[d + j]);
            if (a > mad) mad = a;
            sumad += a;
        }
        v[o] = (float)m; v[o + 1] = (float)st; v[o + 2] = mn; v[o + 3] = mx;
        v[o + 4] = mad; v[o + 5] = (float)(sumad / (d - 1));
        for (int f = 0; f < F; f++) z[f] = (v[f] - mu[f]) / sd[f];
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            const float *w = W1 + (long)u;
            for (int f = 0; f < F; f++) a += z[f] * w[(long)f * H];
            h[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hv = h[u];
            if (hv != 0.0f) for (int c = 0; c < C; c++) s[c] += hv * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```