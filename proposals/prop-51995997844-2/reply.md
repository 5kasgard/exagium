```hypothesis
Family: label-anofeat-mlp — a fixed, hand-crafted time-domain/spectral feature extractor (max second difference, max adjacent difference, max residual to a 7-sample moving average, max CUSUM split-statistic, half-mean shift, 6-bin DFT magnitudes of each 32-sample half, three stds) followed by a small ReLU MLP (20 inputs, 16 hidden) trained with Adam.
Rationale: all three anomaly types are simple parametric distortions of a smooth sinusoid; the injected spike, level shift and frequency change each map to one or two of these features almost linearly, so a tiny MLP on ~20 physical features should classify far better than 64 raw bytes through a generic linear table (label-linear ≈ 0.9595), while inference costs a few thousand instructions (vs 493k for feat-mlp).
Risk / falsification: if the C feature code's fp differs enough from numpy's, or the features fail to separate frequency changes, dev accuracy will not beat 0.9595; a dev accuracy at or below label-linear's would disconfirm the family.
```

```python
"""label-anofeat-mlp: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (computed identically in infer.c, double precision): x = byte*8/255 - 4;
 f0 max|x_i - 2x_{i-1} + x_{i-2}|; f1 max|x_i - x_{i-1}|; f2 max residual to moving average (window 7, edge clamp);
 f3 max |mean(x[:s+1]) - mean(x[s+1:])| over splits; f4 |mean(half2) - mean(half1)|;
 f5..f16 DFT magnitudes k=1..6 of each half (/32); f17 global std; f18 std half1; f19 std half2.
Weights: int32 magic 0x314F4641, K, H, C; float32 mu[K], isd[K], W1[K*H] (or [K*C] if H=0), b1[H or C],
 and if H: W2[H*C], b2[C]. Features are z-scored with mu/isd at train and inference time."""
import json, math, struct, sys

import numpy as np

D, NFREQ, K = 64, 6, 20
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 800000, 300
MAGIC = 0x314F4641


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(x)
    f = np.zeros((n, K))
    d2 = np.zeros((n, D)); d2[:, 2:] = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2])
    d1 = np.zeros((n, D)); d1[:, 1:] = np.abs(x[:, 1:] - x[:, :-1])
    pad = np.pad(x, ((0, 0), (3, 3)), mode="edge")
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(pad, axis=1)], axis=1)
    ma = (c[:, 7:] - c[:, :-7]) / 7.0
    res = np.abs(x - ma)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1:]
    idx = np.arange(1, D, dtype=np.float64)
    splits = np.abs(cs[:, :-1] / idx - (tot - cs[:, :-1]) / (D - idx))
    mean1 = x[:, :32].mean(axis=1)
    mean2 = x[:, 32:].mean(axis=1)
    f[:, 0] = d2.max(axis=1); f[:, 1] = d1.max(axis=1); f[:, 2] = res.max(axis=1)
    f[:, 3] = splits.max(axis=1); f[:, 4] = np.abs(mean2 - mean1)
    t = np.arange(32, dtype=np.float64)
    p = 5
    for h in range(2):
        seg = x[:, h * 32:(h + 1) * 32]
        for k in range(1, NFREQ + 1):
            ang = 2.0 * math.pi * k * t / 32.0
            re = seg @ np.cos(ang); im = seg @ np.sin(ang)
            f[:, p] = np.sqrt(re * re + im * im) / 32.0
            p += 1
    f[:, 17] = x.std(axis=1)
    f[:, 18] = x[:, :32].std(axis=1)
    f[:, 19] = x[:, 32:].std(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd == 0] = 1.0
    isd = 1.0 / sd
    Z = ((F - mu) * isd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, K, H, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat-mlp inference: ./infer weights.bin in.rec N
 * Reads the feature-extractor weights written by train.py (see format there), recomputes the
 * 20 features per 64-byte record in double precision, runs the ReLU MLP, writes one class byte
 * per record (4-byte LE length + 1 byte). Exits 3 on bad weights or wrong record size. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 20
#define NFREQ 6
#define D 64
#define MAGIC 0x314F4641

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static void features(const unsigned char *bb, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = bb[i] * (8.0 / 255.0) - 4.0;
    double m1 = 0, m2 = 0;
    for (int i = 2; i < D; i++) { double v = fabs(x[i] - 2 * x[i - 1] + x[i - 2]); if (v > m1) m1 = v; }
    for (int i = 1; i < D; i++) { double v = fabs(x[i] - x[i - 1]); if (v > m2) m2 = v; }
    double m3 = 0;
    for (int i = 0; i < D; i++) {
        double s = 0;
        for (int j = -3; j <= 3; j++) { int q = i + j; if (q < 0) q = 0; if (q > D - 1) q = D - 1; s += x[q]; }
        double v = fabs(x[i] - s / 7.0); if (v > m3) m3 = v;
    }
    double tot = 0;
    for (int i = 0; i < D; i++) tot += x[i];
    double cs = 0, m4 = 0;
    for (int i = 0; i < D - 1; i++) {
        cs += x[i];
        double v = fabs(cs / (i + 1) - (tot - cs) / (double)(D - 1 - i));
        if (v > m4) m4 = v;
    }
    double mean1 = 0, mean2 = 0;
    for (int i = 0; i < 32; i++) { mean1 += x[i]; mean2 += x[i + 32]; }
    mean1 /= 32.0; mean2 /= 32.0;
    double m5 = fabs(mean2 - mean1);
    f[0] = m1; f[1] = m2; f[2] = m3; f[3] = m4; f[4] = m5;
    int p = 5;
    for (int h = 0; h < 2; h++)
        for (int k = 1; k <= NFREQ; k++) {
            double re = 0, im = 0;
            for (int i = 0; i < 32; i++) {
                double ang = 2.0 * M_PI * k * i / 32.0;
                re += x[h * 32 + i] * cos(ang); im += x[h * 32 + i] * sin(ang);
            }
            f[p++] = sqrt(re * re + im * im) / 32.0;
        }
    double s1 = 0, s2 = 0, mu = 0, so = 0;
    for (int i = 0; i < 32; i++) {
        s1 += (x[i] - mean1) * (x[i] - mean1);
        s2 += (x[i + 32] - mean2) * (x[i + 32] - mean2);
    }
    s1 = sqrt(s1 / 32.0); s2 = sqrt(s2 / 32.0);
    for (int i = 0; i < D; i++) mu += x[i];
    mu /= (double)D;
    for (int i = 0; i < D; i++) so += (x[i] - mu) * (x[i] - mu);
    so = sqrt(so / (double)D);
    f[17] = so; f[18] = s1; f[19] = s2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || nw % 4 != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != MAGIC) { fprintf(stderr, "bad magic\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (k != K || H < 1 || H > 4096 || C != 2) { fprintf(stderr, "bad header\n"); return 3; }
    long want = 16 + 4L * (2 * k + (long)k * H + H + (long)H * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *isd = mu + k;
    const float *W1 = isd + k, *b1 = W1 + (long)k * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[K];
    double hid[4096];
    double sc[256];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t len;
        const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < K; j++) a += ((f[j] - (double)mu[j]) * (double)isd[j]) * (double)W1[(long)j * H + u];
            hid[u] = a > 0.0 ? a : 0.0;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * (double)W2[(long)u * C + c];
            sc[c] = s;
            if (c > 0 && sc[c] > sc[best]) best = c;
        }
        ob[0] = (unsigned char)best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```