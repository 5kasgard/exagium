```hypothesis
Family: label-sinfit — hand-crafted sinusoid/anomaly features (level, spread, first/second differences, half-window mean/std shift, max deviation from a 3-point smoother, Goertzel band energies at 1..6 cycles per window, max |x-mean|) feeding a small trained ReLU MLP (16 hidden) exported as plain float weights.
Why: the three anomaly types (spike, level shift, frequency change) are each captured directly by a few of these features (max|d2|/local-dev for spikes, half-mean diff for shifts, band-energy redistribution for frequency changes), so a linear/1-hidden-layer head on them should beat raw-byte table models like label-linear (~0.96) and approach the 0.98 feature-based front at a few thousand instructions per item (only 64-sample loops, no convolutions).
Failure mode: if dev accuracy <= label-linear's or features mis-detect frequency changes (band energies not discriminative), the family does not pay off.
```
```python
"""label-sinfit: sinusoid/anomaly handcrafted features + small ReLU MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x53464C31, d, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
Features (on x = byte*(8/255)-4): mean, std, mean|d1|, max|d1|, max|d2|, half-mean diff, half stds x2,
Goertzel energies at k=1..6 cycles/window, max |x_j - (x_{j-1}+x_{j+1})/2|, max |x-mean|."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 150
NFREQ = 6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: float64 (n, d) decoded samples. Returns (n, F)."""
    n, d = X.shape
    t = 2.0 * np.pi * np.arange(d) / d
    cols = []
    cols.append(X.mean(1))
    cols.append(X.std(1))
    d1 = np.diff(X, axis=1)
    cols.append(np.abs(d1).mean(1))
    cols.append(np.abs(d1).max(1))
    d2 = np.diff(X, 2, axis=1)
    cols.append(np.abs(d2).max(1))
    cols.append(X[:, d // 2:].mean(1) - X[:, :d // 2].mean(1))
    cols.append(X[:, :d // 2].std(1))
    cols.append(X[:, d // 2:].std(1))
    for k in range(1, NFREQ + 1):
        a = (X @ np.cos(k * t)) / (d / 2.0)
        b = (X @ np.sin(k * t)) / (d / 2.0)
        cols.append(a * a + b * b)
    cols.append(np.abs(X[:, 1:-1] - 0.5 * (X[:, :-2] + X[:, 2:])).max(1))
    cols.append(np.abs(X - X.mean(1, keepdims=True)).max(1))
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    Fraw = feats(X)
    F = Fraw.shape[1]
    mu = Fraw.mean(0)
    sd = Fraw.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((Fraw - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * np.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * np.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", 0x53464C31, d, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-sinfit inference: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py on each 64-byte record, then a small ReLU MLP, argmax class.
 * Weights: int32 magic 0x53464C31, d, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFREQ 6
#define MAXF 32
#define MAXH 64
#define MAXC 4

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

static void features(const unsigned char *bytes, int d, float *f) {
    double x[256];
    for (int j = 0; j < d && j < 256; j++) x[j] = bytes[j] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int j = 0; j < d; j++) mean += x[j];
    mean /= d;
    double var = 0.0;
    for (int j = 0; j < d; j++) var += (x[j] - mean) * (x[j] - mean);
    var /= d;
    int p = 0;
    f[p++] = (float)mean;
    f[p++] = (float)sqrt(var);
    double m1 = 0.0, mx1 = 0.0, mx2 = 0.0;
    for (int j = 0; j + 1 < d; j++) {
        double dv = x[j + 1] - x[j];
        double av = fabs(dv);
        m1 += av;
        if (av > mx1) mx1 = av;
    }
    m1 /= (d - 1);
    for (int j = 0; j + 2 < d; j++) {
        double dv = x[j + 2] - 2.0 * x[j + 1] + x[j];
        double av = fabs(dv);
        if (av > mx2) mx2 = av;
    }
    double h1 = 0.0, h2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (int j = 0; j < d / 2; j++) h1 += x[j];
    h1 /= (d / 2);
    for (int j = d / 2; j < d; j++) h2 += x[j];
    h2 /= (d - d / 2);
    for (int j = 0; j < d / 2; j++) v1 += (x[j] - h1) * (x[j] - h1);
    v1 /= (d / 2);
    for (int j = d / 2; j < d; j++) v2 += (x[j] - h2) * (x[j] - h2);
    v2 /= (d - d / 2);
    f[p++] = (float)m1;
    f[p++] = (float)mx1;
    f[p++] = (float)mx2;
    f[p++] = (float)(h2 - h1);
    f[p++] = (float)sqrt(v1);
    f[p++] = (float)sqrt(v2);
    for (int k = 1; k <= NFREQ; k++) {
        double a = 0.0, b = 0.0;
        for (int j = 0; j < d; j++) {
            double ph = k * 2.0 * M_PI * j / d;
            a += x[j] * cos(ph);
            b += x[j] * sin(ph);
        }
        a /= d / 2.0; b /= d / 2.0;
        f[p++] = (float)(a * a + b * b);
    }
    double mxdev = 0.0;
    for (int j = 1; j + 1 < d; j++) {
        double dv = fabs(x[j] - 0.5 * (x[j - 1] + x[j + 1]));
        if (dv > mxdev) mxdev = dv;
    }
    f[p++] = (float)mxdev;
    double mxm = 0.0;
    for (int j = 0; j < d; j++) {
        double dv = fabs(x[j] - mean);
        if (dv > mxm) mxm = dv;
    }
    f[p++] = (float)mxm;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "SFL1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, F, H, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (d < 1 || d > 256 || F < 1 || F > MAXF || H < 1 || H > MAXH || C < 1 || C > MAXC ||
        nw != 20L + 4L * (F + F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 20), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[MAXF], hid[MAXH], sc[MAXC];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            for (int j = 0; j < F; j++) a += feat[j] * W1[(long)j * H + u];
            hid[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) sc[c] += hid[u] * W2[(long)u * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```