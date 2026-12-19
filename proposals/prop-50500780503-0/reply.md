```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that are not well captured by per-byte linear models. A feature-based linear model using statistical and spectral features (mean, variance, differences, FFT magnitudes) provides shift-invariant representations that should detect anomalies more accurately with minimal inference cost (16 features, 64 samples). If dev accuracy does not exceed label-linear, the features are insufficient.
```

```python
"""Feature-based linear model for anomaly detection: computes 16 handcrafted features per 64-byte window
and trains a logistic regression. Features: mean, std, min, max, max/mean abs first/second differences,
FFT magnitudes at 8 frequencies. Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # 'FEAT'
N_FEAT = 16
N_FFT = 8
WIN = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (64,) uint8 -> (16,) float32
    xf = x.astype(np.float32)
    # basic stats
    mean = xf.mean()
    std = xf.std()
    mn = xf.min()
    mx = xf.max()
    # first differences
    d1 = np.abs(np.diff(xf))
    max_d1 = d1.max()
    mean_d1 = d1.mean()
    # second differences
    d2 = np.abs(np.diff(xf, n=2))
    max_d2 = d2.max()
    mean_d2 = d2.mean()
    # FFT magnitudes at k=1..8
    n = WIN
    k_vals = np.arange(1, N_FFT + 1, dtype=np.float32)
    n_arr = np.arange(n, dtype=np.float32)
    angles = 2 * np.pi * k_vals[:, None] * n_arr[None, :] / n  # (8,64)
    cos_t = np.cos(angles)
    sin_t = np.sin(angles)
    real = cos_t @ xf
    imag = -sin_t @ xf
    mags = np.sqrt(real * real + imag * imag)
    return np.array([mean, std, mn, mx, max_d1, mean_d1, max_d2, mean_d2] + mags.tolist(), dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    assert X_bytes.shape[1] == WIN

    # compute features
    rng = np.random.default_rng(SEED)
    X_feat = np.stack([compute_features(X_bytes[i]) for i in range(n)])
    # standardize features
    f_mean = X_feat.mean(axis=0)
    f_std = X_feat.std(axis=0)
    f_std[f_std == 0] = 1.0
    X = (X_feat - f_mean) / f_std
    X = X.astype(np.float32)

    # linear model: W (16, C), b (C,)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    out = struct.pack("<4i", MAGIC, N_FEAT, C, WIN)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feature-based linear inference for anomaly detection: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0 or 1).
 * Weights format: magic(0x46454154), n_feat(16), n_class(2), win(64),
 *   f_mean[16], f_std[16], W[16*2], b[2] (all float32 little-endian). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

/* compute 16 features from 64 uint8 samples into float out[16] */
static void compute_features(const unsigned char *x, float *out) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;

    float var = 0.0f, mn = 255.0f, mx = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
        if (xf[i] < mn) mn = xf[i];
        if (xf[i] > mx) mx = xf[i];
    }
    float std = sqrtf(var / 64.0f);

    float max_d1 = 0.0f, sum_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(xf[i+1] - xf[i]);
        if (d > max_d1) max_d1 = d;
        sum_d1 += d;
    }
    float mean_d1 = sum_d1 / 63.0f;

    float max_d2 = 0.0f, sum_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf(xf[i+2] - 2.0f * xf[i+1] + xf[i]);
        if (d > max_d2) max_d2 = d;
        sum_d2 += d;
    }
    float mean_d2 = sum_d2 / 62.0f;

    /* FFT magnitudes at k=1..8 */
    float mags[8];
    for (int k = 1; k <= 8; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float ang = 2.0f * M_PI * k * n / 64.0f;
            real += xf[n] * cosf(ang);
            imag -= xf[n] * sinf(ang);
        }
        mags[k-1] = sqrtf(real * real + imag * imag);
    }

    out[0] = mean; out[1] = std; out[2] = mn; out[3] = mx;
    out[4] = max_d1; out[5] = mean_d1; out[6] = max_d2; out[7] = mean_d2;
    for (int i = 0; i < 8; i++) out[8 + i] = mags[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], WIN = hd[3];
    if (F != 16 || C != 2 || WIN != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expect = 20 + 4L * (F + F + F * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *f_mean = (float *)(hd + 5);
    float *f_std = f_mean + F;
    float *W = f_std + F;
    float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != WIN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WIN); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += feat[j] * W[j * C + c];
            scores[c] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```