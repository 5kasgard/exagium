```hypothesis
Family: label-statlog (statistical features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) in a noisy sinusoid are captured by simple statistics: mean, std, max absolute difference, autocorrelations. A linear model on these 10 features is extremely fast, tiny, and should beat the raw-byte linear baseline (label-linear ~0.9695) by focusing on the relevant signal properties.
Failure: Dev accuracy ≤ 0.9695 or feature computation mismatch between train.py and infer.c.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255 -> original x in [-4, 4] approximately
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n, d = X_bytes.shape
    assert d == 64
    X = dequantize(X_bytes)  # (n, 64) float32
    feats = np.zeros((n, 10), dtype=np.float32)
    for i in range(n):
        x = X[i]
        mean = x.mean()
        std = x.std()
        if std == 0:
            std = 1.0
        diff = x[1:] - x[:-1]
        max_abs_diff = np.abs(diff).max()
        mean_diff = diff.mean()
        # autocorrelation at lag 1 and 2
        xc = x - mean
        denom = (xc * xc).sum()
        if denom == 0:
            ac1 = ac2 = 0.0
        else:
            ac1 = (xc[1:] * xc[:-1]).sum() / denom
            ac2 = (xc[2:] * xc[:-2]).sum() / denom
        max_val = x.max()
        min_val = x.min()
        range_val = max_val - min_val
        feats[i] = [mean, std, max_abs_diff, mean_diff, ac1, ac2, max_val, min_val, range_val, 0.0]  # last placeholder
    # 10th feature: sum of squared second differences (frequency change indicator)
    # second diff = x[i+2] - 2*x[i+1] + x[i]
    # We'll compute it here:
    second_diff = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    feats[:, 9] = (second_diff * second_diff).sum(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    feats = compute_features(X_bytes)
    n, n_feats = feats.shape

    # Standardize features on training set
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (feats - feat_mean) / feat_std
    Z = Z.astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Logistic regression weights: (n_feats, C)
    W = (rng.uniform(-1, 1, (n_feats, C)) * math.sqrt(6.0 / n_feats)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin
    # Magic: 0x5354414C ("STAL")
    # int32: n_feats, C
    # float32: feat_mean[n_feats], feat_std[n_feats], W[n_feats*C], b[C]
    out = struct.pack("<3i", 0x5354414C, n_feats, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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

static float dequantize(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

static void compute_features(const unsigned char *x_bytes, float *feats) {
    // x_bytes: 64 bytes
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = dequantize(x_bytes[i]);

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float max_abs_diff = 0.0f;
    float mean_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float diff = x[i] - x[i-1];
        float ad = fabsf(diff);
        if (ad > max_abs_diff) max_abs_diff = ad;
        mean_diff += diff;
    }
    mean_diff /= 63.0f;

    // autocorrelation lag 1 and 2
    float ac1 = 0.0f, ac2 = 0.0f;
    if (var > 0.0f) {
        for (int i = 1; i < 64; i++) ac1 += (x[i] - mean) * (x[i-1] - mean);
        ac1 /= var;
        for (int i = 2; i < 64; i++) ac2 += (x[i] - mean) * (x[i-2] - mean);
        ac2 /= var;
    }

    float max_val = x[0], min_val = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > max_val) max_val = x[i];
        if (x[i] < min_val) min_val = x[i];
    }
    float range_val = max_val - min_val;

    // sum of squared second differences
    float sec_diff_sum = 0.0f;
    for (int i = 0; i < 62; i++) {
        float sd = x[i+2] - 2.0f * x[i+1] + x[i];
        sec_diff_sum += sd * sd;
    }

    feats[0] = mean;
    feats[1] = std;
    feats[2] = max_abs_diff;
    feats[3] = mean_diff;
    feats[4] = ac1;
    feats[5] = ac2;
    feats[6] = max_val;
    feats[7] = min_val;
    feats[8] = range_val;
    feats[9] = sec_diff_sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x5354414C) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feats = hdr[1];
    int C = hdr[2];
    if (C != 2 || n_feats != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + 4 * (2 * n_feats + n_feats * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(hdr + 3);
    float *feat_std = feat_mean + n_feats;
    float *W = feat_std + n_feats;
    float *b = W + n_feats * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[10], z[10], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < n_feats; j++) {
            z[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < n_feats; j++) sum += z[j] * W[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```