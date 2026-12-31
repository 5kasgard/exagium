```hypothesis
We propose label-anomlog: logistic regression on 15 handcrafted anomaly features (mean, std, range, max deviation, max 1st/2nd diff, zero-crossing rate, autocorr lag 1/2, high-freq energy, skewness, kurtosis, spike counts). These directly target the injected anomalies (spike ±8σ, level shift +6σ, frequency change) and are O(64) to compute. Inference is a single dot product, so CPU cost should be lower than label-linear's per-byte tables while capturing cross-sample interactions. If dev accuracy ≤ 0.9695 (label-linear), the feature set is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
FEATURE_NAMES = [
    "mean", "std", "range", "max_abs_dev", "max_abs_diff1", "max_abs_diff2",
    "zero_cross_rate", "acf1", "acf2", "hf_energy", "skew", "kurtosis",
    "spike_high", "spike_low", "max_abs"
]
F = len(FEATURE_NAMES)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # arr: uint8[64] -> float64[64] in original scale [-4,4]
    return (arr.astype(np.float64) / 255.0) * 8.0 - 4.0

def compute_features(x):
    # x: float64[64]
    n = len(x)
    mean = x.mean()
    std = x.std() + 1e-12
    xc = x - mean
    # 0 mean, 1 std
    feats = [mean, std]
    # 2 range
    feats.append(x.max() - x.min())
    # 3 max abs deviation
    feats.append(np.abs(xc).max())
    # 4 max abs first diff
    diff1 = np.diff(x)
    feats.append(np.abs(diff1).max())
    # 5 max abs second diff
    diff2 = np.diff(diff1)
    feats.append(np.abs(diff2).max())
    # 6 zero crossing rate of xc
    zc = np.sum((xc[:-1] * xc[1:]) < 0) / (n - 1)
    feats.append(zc)
    # 7 autocorr lag 1
    acf1 = np.sum(xc[:-1] * xc[1:]) / np.sum(xc * xc)
    feats.append(acf1)
    # 8 autocorr lag 2
    acf2 = np.sum(xc[:-2] * xc[2:]) / np.sum(xc * xc)
    feats.append(acf2)
    # 9 high-frequency energy: 2nd order high-pass
    if n >= 3:
        hp = x[1:-1] - 0.5 * (x[:-2] + x[2:])
        feats.append(np.mean(hp * hp))
    else:
        feats.append(0.0)
    # 10 skewness
    feats.append(np.mean(xc**3) / (std**3))
    # 11 kurtosis (excess)
    feats.append(np.mean(xc**4) / (std**4) - 3.0)
    # 12 spike high count (> mean + 3*std)
    feats.append(float(np.sum(x > mean + 3*std)))
    # 13 spike low count (< mean - 3*std)
    feats.append(float(np.sum(x < mean - 3*std)))
    # 14 max absolute value
    feats.append(np.abs(x).max())
    return np.array(feats, dtype=np.float64)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features
    Z = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = bytes_to_float(X_bytes[i])
        Z[i] = compute_features(x).astype(np.float32)

    # Standardize features across training set (optional but helps convergence)
    # We'll store mean/std for each feature to apply in inference? Simpler: don't standardize, rely on Adam.
    # But we must apply same transformation in C. So we either standardize in train and export params,
    # or compute features that are already normalized. Let's standardize in train and export feature_mean, feature_std.
    # However, the example label-linear does per-byte standardization using training stats.
    # We'll do the same: compute mean and std of each feature on training set, then normalize.
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-6
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Linear model: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, F, C, feature_mean[F], feature_std[F], W[F*C], b[C]
    # All float32 little-endian.
    out = struct.pack("<3i", MAGIC, F, C)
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

// Feature computation exactly matching Python
static void compute_features(const unsigned char *bytes, float *feat) {
    // Convert to float in [-4,4]
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    // Mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    // Std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f) + 1e-12f;
    // Centered
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    // Features
    // 0 mean, 1 std
    feat[0] = mean;
    feat[1] = std;
    // 2 range
    float minv = x[0], maxv = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    feat[2] = maxv - minv;
    // 3 max abs deviation
    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float ad = fabsf(xc[i]);
        if (ad > max_abs_dev) max_abs_dev = ad;
    }
    feat[3] = max_abs_dev;
    // 4 max abs first diff
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(x[i+1] - x[i]);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    feat[4] = max_abs_diff1;
    // 5 max abs second diff
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = (x[i+2] - x[i+1]) - (x[i+1] - x[i]);
        float ad = fabsf(d2);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    feat[5] = max_abs_diff2;
    // 6 zero crossing rate
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        if (xc[i] * xc[i+1] < 0) zc++;
    }
    feat[6] = zc / 63.0f;
    // 7 autocorr lag 1
    float num1 = 0.0f, den = 0.0f;
    for (int i = 0; i < 64; i++) den += xc[i] * xc[i];
    for (int i = 0; i < 63; i++) num1 += xc[i] * xc[i+1];
    feat[7] = num1 / den;
    // 8 autocorr lag 2
    float num2 = 0.0f;
    for (int i = 0; i < 62; i++) num2 += xc[i] * xc[i+2];
    feat[8] = num2 / den;
    // 9 high-frequency energy (2nd order high-pass)
    float hf_sum = 0.0f;
    for (int i = 1; i < 63; i++) {
        float hp = x[i] - 0.5f * (x[i-1] + x[i+1]);
        hf_sum += hp * hp;
    }
    feat[9] = hf_sum / 62.0f;
    // 10 skewness
    float skew_num = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xc[i];
        skew_num += d * d * d;
    }
    feat[10] = skew_num / (64.0f * std * std * std);
    // 11 kurtosis (excess)
    float kurt_num = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xc[i];
        float d2 = d * d;
        kurt_num += d2 * d2;
    }
    feat[11] = kurt_num / (64.0f * std * std * std * std) - 3.0f;
    // 12 spike high count
    int spike_high = 0;
    float thresh_high = mean + 3.0f * std;
    for (int i = 0; i < 64; i++) if (x[i] > thresh_high) spike_high++;
    feat[12] = (float)spike_high;
    // 13 spike low count
    int spike_low = 0;
    float thresh_low = mean - 3.0f * std;
    for (int i = 0; i < 64; i++) if (x[i] < thresh_low) spike_low++;
    feat[13] = (float)spike_low;
    // 14 max absolute value
    float max_abs = 0.0f;
    for (int i = 0; i < 64; i++) {
        float ad = fabsf(x[i]);
        if (ad > max_abs) max_abs = ad;
    }
    feat[14] = max_abs;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 15 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    // Expected size: 16 (header) + 4*F (mean) + 4*F (std) + 4*F*C (W) + 4*C (b)
    long expected = 16 + 4L * (F + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // Normalize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }
        // Linear model
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) {
                sum += feat[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```