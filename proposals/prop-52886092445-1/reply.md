```hypothesis
Family: anomfeat_robust. Uses 16 handcrafted time-series features (mean, std, median, max deviations, differences, autocorrelations, slope, half-window diff) normalized per feature, fed to a logistic regression trained with Adam. Should capture spikes, level shifts, and frequency changes better than per-byte linear model. Failure would show if features are insufficient or if linear model cannot separate the anomaly classes.
```

```python
import json
import math
import struct
import sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    n = X_bytes.shape[0]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    feats = np.zeros((n, 16), dtype=np.float32)
    t = np.arange(64, dtype=np.float32)
    t_mean = 31.5
    t_var_sum = 21840.0
    for i in range(n):
        x = X[i]
        x_uint8 = X_bytes[i]
        mean = x.mean()
        std = x.std() + 1e-8
        max_val = x.max()
        min_val = x.min()
        hist = np.bincount(x_uint8, minlength=256)
        cdf = np.cumsum(hist)
        median_idx = np.searchsorted(cdf, (cdf[-1] + 1) // 2)
        median = (median_idx / 255.0) * 8.0 - 4.0
        max_abs_dev = np.abs(x - median).max()
        diff1 = np.abs(x[1:] - x[:-1])
        mean_abs_diff1 = diff1.mean()
        max_abs_diff1 = diff1.max()
        x_centered = x - mean
        denom = np.sum(x_centered ** 2) + 1e-8
        autocorr1 = np.sum(x_centered[:-1] * x_centered[1:]) / denom
        diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
        sum_sq_diff2 = np.sum(diff2 ** 2)
        count_above = np.sum(x > mean + 2 * std)
        count_below = np.sum(x < mean - 2 * std)
        slope = np.sum((t - t_mean) * x_centered) / t_var_sum
        half_diff = x[32:].mean() - x[:32].mean()
        autocorr2 = np.sum(x_centered[:-2] * x_centered[2:]) / denom
        diff1_raw = x[1:] - x[:-1]
        var_diff1 = diff1_raw.var()
        feats[i] = [mean, std, max_val, min_val, median, max_abs_dev,
                    mean_abs_diff1, max_abs_diff1, autocorr1, sum_sq_diff2,
                    count_above, count_below, slope, half_diff,
                    autocorr2, var_diff1]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    Z = compute_features(X_bytes)
    n, F = Z.shape
    mean = Z.mean(axis=0)
    std = Z.std(axis=0) + 1e-8
    Z_norm = (Z - mean) / std
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t_step = 0
    def sg(S):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        return (P / len(y)).astype(np.float32)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            g = sg(logits)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t_step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t_step)) / (np.sqrt(v / (1 - 0.999 ** t_step)) + 1e-8)
    magic = 0x414E4F4D
    out = struct.pack("<3i", magic, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x_bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (x_bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f) + 1e-8f;
    float max_val = x[0], min_val = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > max_val) max_val = x[i];
        if (x[i] < min_val) min_val = x[i];
    }
    int hist[256] = {0};
    for (int i = 0; i < 64; i++) hist[x_bytes[i]]++;
    int cdf = 0, median_idx = 0;
    for (int v = 0; v < 256; v++) {
        cdf += hist[v];
        if (cdf >= 32) { median_idx = v; break; }
    }
    float median = (median_idx / 255.0f) * 8.0f - 4.0f;
    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(x[i] - median);
        if (d > max_abs_dev) max_abs_dev = d;
    }
    float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    float diff1[63];
    for (int i = 0; i < 63; i++) {
        diff1[i] = x[i+1] - x[i];
        float ad = fabsf(diff1[i]);
        sum_abs_diff1 += ad;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    float mean_abs_diff1 = sum_abs_diff1 / 63.0f;
    float x_centered[64];
    for (int i = 0; i < 64; i++) x_centered[i] = x[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += x_centered[i] * x_centered[i];
    denom += 1e-8f;
    float autocorr1 = 0.0f;
    for (int i = 0; i < 63; i++) autocorr1 += x_centered[i] * x_centered[i+1];
    autocorr1 /= denom;
    float sum_sq_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = x[i+2] - 2.0f * x[i+1] + x[i];
        sum_sq_diff2 += d2 * d2;
    }
    int count_above = 0, count_below = 0;
    float threshold_high = mean + 2.0f * std;
    float threshold_low = mean - 2.0f * std;
    for (int i = 0; i < 64; i++) {
        if (x[i] > threshold_high) count_above++;
        if (x[i] < threshold_low) count_below++;
    }
    float t_mean = 31.5f;
    float t_var_sum = 21840.0f;
    float slope_num = 0.0f;
    for (int i = 0; i < 64; i++) slope_num += (i - t_mean) * x_centered[i];
    float slope = slope_num / t_var_sum;
    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += x[i];
    for (int i = 32; i < 64; i++) sum_second += x[i];
    float half_diff = (sum_second / 32.0f) - (sum_first / 32.0f);
    float autocorr2 = 0.0f;
    for (int i = 0; i < 62; i++) autocorr2 += x_centered[i] * x_centered[i+2];
    autocorr2 /= denom;
    float mean_diff1 = 0.0f, mean_sq_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean_diff1 += diff1[i];
        mean_sq_diff1 += diff1[i] * diff1[i];
    }
    mean_diff1 /= 63.0f;
    mean_sq_diff1 /= 63.0f;
    float var_diff1 = mean_sq_diff1 - mean_diff1 * mean_diff1;
    feat[0] = mean; feat[1] = std; feat[2] = max_val; feat[3] = min_val;
    feat[4] = median; feat[5] = max_abs_dev; feat[6] = mean_abs_diff1; feat[7] = max_abs_diff1;
    feat[8] = autocorr1; feat[9] = sum_sq_diff2; feat[10] = (float)count_above; feat[11] = (float)count_below;
    feat[12] = slope; feat[13] = half_diff; feat[14] = autocorr2; feat[15] = var_diff1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = (int)hd[1], C = (int)hd[2];
    if (C != 2 || F != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (2*F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float *)(wb + 12);
    float *std = mean + F;
    float *W = std + F;
    float *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], feat_norm[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int f = 0; f < F; f++) feat_norm[f] = (feat[f] - mean[f]) / std[f];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat_norm[f] * W[f * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```