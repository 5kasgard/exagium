```hypothesis
The anomaly task involves detecting rare (10%) deviations in 64-sample noisy sinusoids: spikes, level shifts, or frequency changes. A linear model on raw bytes (label-linear) ignores temporal structure. Handcrafted features capturing mean, variance, zero-crossings, level shifts, differences, autocorrelation, and a few DFT magnitudes directly target the known anomaly types. A logistic regression on these 16 features should exceed label-linear's accuracy with far fewer operations (no per-byte tables, just 16 dot products). If dev accuracy does not reach ~0.98, the feature set is insufficient.
```

```python
"""anofeat-logistic: logistic regression on 16 handcrafted features for anomaly detection.
Features: mean, std, max_abs_dev, zero_crossings, level_shift, max_abs_diff, sum_abs_diff, autocorr_lag1, DFT mags k=1..7.
Train: deterministic Adam, same hyperparams as label-linear. Weights: magic 0x414E4F46, d=16, H=0, C=2, W[16x2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'
D = 16
C = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_floats(b):
    # (x+4)/8*255 -> x = b/255*8 - 4
    return (np.frombuffer(b, dtype=np.uint8).astype(np.float32) * (8.0/255.0) - 4.0)

def extract_features(x):  # x: float32[64]
    n = len(x)
    mean = x.mean()
    xc = x - mean
    std = math.sqrt((xc*xc).mean()) or 1.0
    max_abs_dev = np.abs(xc).max()
    # zero crossings
    zc = np.sum((xc[:-1] * xc[1:]) < 0)
    # level shift
    level_shift = x[:32].mean() - x[32:].mean()
    # first differences
    diff = x[1:] - x[:-1]
    max_abs_diff = np.abs(diff).max()
    sum_abs_diff = np.abs(diff).sum()
    # autocorr lag1
    num = np.sum(x[:-1] * x[1:])
    den = np.sum(x * x)
    autocorr = num / den if den > 0 else 0.0
    # DFT magnitudes k=1..7
    dft_mags = np.zeros(7, dtype=np.float32)
    for k in range(1, 8):
        angles = 2 * math.pi * k * np.arange(n) / n
        real = np.sum(x * np.cos(angles))
        imag = np.sum(x * np.sin(angles))
        dft_mags[k-1] = math.sqrt(real*real + imag*imag)
    feats = np.array([mean, std, max_abs_dev, zc, level_shift,
                      max_abs_diff, sum_abs_diff, autocorr] + list(dft_mags), dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)
    # extract features
    X = np.zeros((n, D), dtype=np.float32)
    for i, b in enumerate(X_bytes):
        X[i] = extract_features(bytes_to_floats(b))
    # standardize features on training set (mean 0, std 1)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    X = (X - mu) / sigma
    # train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = X[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # save weights: magic, d, H, C, W, b
    # also save feature normalization (mu, sigma) so infer can standardize
    # We'll append mu and sigma after W and b.
    out = struct.pack("<4i", MAGIC, D, 0, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anofeat-logistic inference: ./infer weights.bin in.rec N
 * Weights format: magic 0x414E4F46, d=16, H=0, C=2, W[16x2], b[2], mu[16], sigma[16] (all float32 LE).
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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

static void extract_features(const unsigned char *b, float *feat, const float *mu, const float *sigma) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0f/255.0f) - 4.0f;
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    float var = 0.0f, max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = xc[i];
        var += v * v;
        if (fabsf(v) > max_abs_dev) max_abs_dev = fabsf(v);
    }
    float std = sqrtf(var / 64.0f);
    if (std == 0.0f) std = 1.0f;
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0.0f) zc++;
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_second += x[i];
    mean_first /= 32.0f; mean_second /= 32.0f;
    float level_shift = mean_first - mean_second;
    float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = x[i+1] - x[i];
        float ad = fabsf(d);
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_abs_diff += ad;
    }
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) num += x[i] * x[i+1];
    for (int i = 0; i < 64; i++) den += x[i] * x[i];
    float autocorr = (den > 0.0f) ? num / den : 0.0f;
    float dft_mags[7] = {0};
    for (int k = 1; k <= 7; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * 3.14159265358979323846f * k * n / 64.0f;
            real += x[n] * cosf(angle);
            imag += x[n] * sinf(angle);
        }
        dft_mags[k-1] = sqrtf(real*real + imag*imag);
    }
    float raw[16] = {mean, std, max_abs_dev, (float)zc, level_shift,
                     max_abs_diff, sum_abs_diff, autocorr,
                     dft_mags[0], dft_mags[1], dft_mags[2], dft_mags[3],
                     dft_mags[4], dft_mags[5], dft_mags[6]};
    for (int i = 0; i < 16; i++) feat[i] = (raw[i] - mu[i]) / sigma[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F46 || hd[1] != 16 || hd[2] != 0 || hd[3] != 2) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int d = hd[1], C = hd[3];
    long expected = 16 + (long)d * C * 4 + (long)C * 4 + (long)d * 4 * 2;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *W = (float *)(wb + 16);
    float *b = W + d * C;
    float *mu = b + C;
    float *sigma = mu + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat, mu, sigma);
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < d; j++) s += feat[j] * W[j * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```