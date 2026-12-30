```hypothesis
Family: statfeat (statistical feature extraction + logistic regression)
Why: The anomalies (spike, level shift, frequency change) manifest as distinct statistical deviations in the 64-sample window. Handcrafted features (mean, variance, differences, autocorrelations) capture these with few dimensions, enabling a lightweight linear classifier that outperforms per-byte linear models at similar cost.
Failure indicator: If dev accuracy <= label-linear (approx 0.936) or instructions per item exceed 2000, the feature set is insufficient or too costly.
```

```python
"""statfeat: statistical feature extraction + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x53544146  # "STAF"
N_FEAT = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features_one(x):
    """x: 64 uint8 -> 16 float32 features."""
    f = x.astype(np.float32)
    mean = f.mean()
    std = f.std()
    maxv = f.max()
    minv = f.min()
    mean_first32 = f[:32].mean()
    mean_last32 = f[32:].mean()
    mean_first16 = f[:16].mean()
    mean_last16 = f[48:].mean()
    diff = np.abs(f[1:] - f[:-1])
    max_abs_diff = diff.max()
    mean_abs_diff = diff.mean()
    centered = f - mean
    sign = np.sign(centered)
    zc = ((sign[:-1] * sign[1:]) < 0).sum()
    var = std * std + 1e-6
    cov1 = (centered[:-1] * centered[1:]).sum() / 63.0
    autocorr1 = cov1 / var
    cov2 = (centered[:-2] * centered[2:]).sum() / 62.0
    autocorr2 = cov2 / var
    cov4 = (centered[:-4] * centered[4:]).sum() / 60.0
    autocorr4 = cov4 / var
    energy_high = (diff ** 2).mean()
    peak_to_peak = (maxv - minv) / (std + 1e-6)
    return np.array([mean, std, maxv, minv, mean_first32, mean_last32,
                     mean_first16, mean_last16, max_abs_diff, mean_abs_diff,
                     zc, autocorr1, autocorr2, autocorr4, energy_high, peak_to_peak],
                    dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = [np.frombuffer(r, dtype=np.uint8) for r in records(sys.argv[2])]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)

    # Compute features for all training samples
    F = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        F[i] = compute_features_one(X_bytes[i])

    # Normalization constants
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std

    # Binary logistic regression with Adam
    rng = np.random.default_rng(SEED)
    w = np.zeros(N_FEAT, dtype=np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z_batch = Z[idx]
            y_batch = y[idx].astype(np.float32)
            scores = Z_batch @ w + b
            p = 1.0 / (1.0 + np.exp(-scores))
            grad = (p - y_batch) / len(idx)
            grad_w = Z_batch.T @ grad + L2 * w
            grad_b = grad.sum()
            t += 1
            # Adam update
            m_w = 0.9 * m_w + 0.1 * grad_w
            v_w = 0.999 * v_w + 0.001 * grad_w * grad_w
            m_b = 0.9 * m_b + 0.1 * grad_b
            v_b = 0.999 * v_b + 0.001 * grad_b * grad_b
            m_w_hat = m_w / (1 - 0.9 ** t)
            v_w_hat = v_w / (1 - 0.999 ** t)
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # Pack weights file
    # Magic (I), n_features (i), feat_mean (16f), feat_std (16f), w (16f), b (f)
    fmt = "<I i 16f 16f 16f f"
    out = struct.pack(fmt, MAGIC, N_FEAT,
                      *feat_mean, *feat_std, *w, b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat inference: ./infer weights.bin in.rec N
 * Computes 16 statistical features, normalizes, linear score, threshold at 0. */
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

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += f[i];
    mean /= 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = f[i] - mean; var += d * d; }
    var /= 64.0f;
    float std = sqrtf(var);

    float maxv = f[0], minv = f[0];
    for (int i = 1; i < 64; i++) {
        if (f[i] > maxv) maxv = f[i];
        if (f[i] < minv) minv = f[i];
    }

    float sum_first32 = 0.0f, sum_last32 = 0.0f;
    for (int i = 0; i < 32; i++) sum_first32 += f[i];
    for (int i = 32; i < 64; i++) sum_last32 += f[i];
    float mean_first32 = sum_first32 / 32.0f;
    float mean_last32 = sum_last32 / 32.0f;

    float sum_first16 = 0.0f, sum_last16 = 0.0f;
    for (int i = 0; i < 16; i++) sum_first16 += f[i];
    for (int i = 48; i < 64; i++) sum_last16 += f[i];
    float mean_first16 = sum_first16 / 16.0f;
    float mean_last16 = sum_last16 / 16.0f;

    float max_abs_diff = 0.0f, sum_abs_diff = 0.0f, sum_sq_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(f[i+1] - f[i]);
        if (d > max_abs_diff) max_abs_diff = d;
        sum_abs_diff += d;
        sum_sq_diff += d * d;
    }
    float mean_abs_diff = sum_abs_diff / 63.0f;
    float energy_high = sum_sq_diff / 63.0f;

    float centered[64];
    for (int i = 0; i < 64; i++) centered[i] = f[i] - mean;

    int zc = 0;
    for (int i = 0; i < 63; i++) {
        float s1 = (centered[i] > 0) - (centered[i] < 0);
        float s2 = (centered[i+1] > 0) - (centered[i+1] < 0);
        if (s1 * s2 < 0) zc++;
    }

    float var_eps = var + 1e-6f;
    float cov1 = 0.0f, cov2 = 0.0f, cov4 = 0.0f;
    for (int i = 0; i < 63; i++) cov1 += centered[i] * centered[i+1];
    cov1 /= 63.0f;
    for (int i = 0; i < 62; i++) cov2 += centered[i] * centered[i+2];
    cov2 /= 62.0f;
    for (int i = 0; i < 60; i++) cov4 += centered[i] * centered[i+4];
    cov4 /= 60.0f;

    float autocorr1 = cov1 / var_eps;
    float autocorr2 = cov2 / var_eps;
    float autocorr4 = cov4 / var_eps;

    float peak_to_peak = (maxv - minv) / (std + 1e-6f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = mean_first32;
    feat[5] = mean_last32;
    feat[6] = mean_first16;
    feat[7] = mean_last16;
    feat[8] = max_abs_diff;
    feat[9] = mean_abs_diff;
    feat[10] = (float)zc;
    feat[11] = autocorr1;
    feat[12] = autocorr2;
    feat[13] = autocorr4;
    feat[14] = energy_high;
    feat[15] = peak_to_peak;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 204) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x53544146) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t n_feat = (int32_t)(wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24);
    if (n_feat != 16) { fprintf(stderr, "bad n_feat\n"); return 3; }
    if (nw != 204) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(wb + 8);
    const float *feat_std  = (const float *)(wb + 8 + 16*4);
    const float *w         = (const float *)(wb + 8 + 32*4);
    const float *b_ptr     = (const float *)(wb + 8 + 48*4);
    float bias = *b_ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], norm[16];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 16; j++) norm[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        float score = bias;
        for (int j = 0; j < 16; j++) score += w[j] * norm[j];
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```