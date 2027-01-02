```hypothesis
Family: stat-mlp2 (statistical features + 2-hidden-layer MLP). The anomaly types (spike, level shift, frequency change) produce distinct signatures in summary statistics, differences, and spectral features. A 32-feature vector (moments, diff stats, FFT magnitudes, autocorr, quantiles) fed to a 32→64→32→2 ReLU MLP should capture these non-linear interactions better than linear models on raw bytes, while remaining far cheaper than CNNs. If dev accuracy ≤0.978 (featmlp level) or instructions >20k/item, the feature set or architecture needs revision.
```

```python
"""stat-mlp2: statistical features + 2-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features: 32 handcrafted stats from 64-byte window. MLP: 32->64->32->2 with ReLU.
Exported weights: magic, nfeat, h1, h2, C, feat_mean, feat_std, W1, b1, W2, b2, W3, b3 (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H1, H2 = 64, 32  # hidden layer sizes
N_FEAT = 32

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # Center to [-1, 1] roughly: (x - 127.5) / 127.5
    x = (x - 127.5) / 127.5
    for i in range(n):
        xi = x[i]
        idx = 0
        # 1-5: mean, std, min, max, median
        f[i, idx] = xi.mean(); idx += 1
        f[i, idx] = xi.std(); idx += 1
        f[i, idx] = xi.min(); idx += 1
        f[i, idx] = xi.max(); idx += 1
        f[i, idx] = np.median(xi); idx += 1
        # 6-10: first diff stats
        d1 = np.diff(xi)
        f[i, idx] = d1.mean(); idx += 1
        f[i, idx] = d1.std(); idx += 1
        f[i, idx] = d1.max(); idx += 1
        f[i, idx] = d1.min(); idx += 1
        f[i, idx] = np.abs(d1).max(); idx += 1
        # 11-15: second diff stats
        d2 = np.diff(d1)
        f[i, idx] = d2.mean(); idx += 1
        f[i, idx] = d2.std(); idx += 1
        f[i, idx] = d2.max(); idx += 1
        f[i, idx] = d2.min(); idx += 1
        f[i, idx] = np.abs(d2).max(); idx += 1
        # 16-23: FFT magnitudes at 8 frequencies (1..8 cycles per window)
        fft = np.fft.rfft(xi)
        mag = np.abs(fft[1:9])  # skip DC, take 8 bins
        if len(mag) < 8:
            mag = np.pad(mag, (0, 8 - len(mag)))
        f[i, idx:idx+8] = mag; idx += 8
        # 24-27: autocorr at lags 1,2,3,4
        for lag in (1, 2, 3, 4):
            if lag < 64:
                f[i, idx] = np.corrcoef(xi[:-lag], xi[lag:])[0, 1]
            else:
                f[i, idx] = 0.0
            idx += 1
        # 28-32: quantiles 0.1, 0.25, 0.5, 0.75, 0.9
        f[i, idx:idx+5] = np.quantile(xi, [0.1, 0.25, 0.5, 0.75, 0.9])
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    # Extract features
    F = extract_features(X)  # (n, 32)
    n, d = F.shape
    assert d == N_FEAT

    # Normalize features (fit on train)
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (d, H1)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            # Backward
            g3 = softmax_grad(logits, yy)
            grad_W3 = h2.T @ g3 + L2 * W3
            grad_b3 = g3.sum(0)
            g2 = (g3 @ W3.T) * (a2 > 0)
            grad_W2 = h1.T @ g2 + L2 * W2
            grad_b2 = g2.sum(0)
            g1 = (g2 @ W2.T) * (a1 > 0)
            grad_W1 = z.T @ g1 + L2 * W1
            grad_b1 = g1.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, nfeat, h1, h2, C
    out = struct.pack("<5i", 0x534D4C32, N_FEAT, H1, H2, C)
    # feat_mean, feat_std (float32)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    # W1, b1, W2, b2, W3, b3
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* stat-mlp2 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x534D4C32, nfeat=32, h1=64, h2=32, C=2
 *   float32 feat_mean[32], feat_std[32]
 *   float32 W1[32][64], b1[64], W2[64][32], b2[32], W3[32][2], b3[2] */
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

// Simple median of 64 values using sorting network / insertion sort
static float median64(float *v) {
    // Insertion sort (64 is small)
    for (int i = 1; i < 64; i++) {
        float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; }
        v[j + 1] = key;
    }
    return (v[31] + v[32]) * 0.5f;
}

// Quantile for sorted array
static float quantile_sorted(float *v, float q) {
    float idx = q * 63.0f;
    int i = (int)idx;
    float f = idx - i;
    if (i >= 63) return v[63];
    return v[i] * (1.0f - f) + v[i + 1] * f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x534D4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], h1 = hd[2], h2 = hd[3], C = hd[4];
    if (nfeat != 32 || h1 != 64 || h2 != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight size
    long expected = 20 + (long)nfeat * 4 * 2 + (long)nfeat * h1 * 4 + h1 * 4 + (long)h1 * h2 * 4 + h2 * 4 + (long)h2 * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *feat_mean = (float *)(hd + 5);
    float *feat_std = feat_mean + nfeat;
    float *W1 = feat_std + nfeat;
    float *b1 = W1 + (long)nfeat * h1;
    float *W2 = b1 + h1;
    float *b2 = W2 + (long)h1 * h2;
    float *W3 = b2 + h2;
    float *b3 = W3 + (long)h2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float feat[32];
    float sorted[64];
    float h1_buf[64], h2_buf[32], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float [-1, 1] and compute features
        float sum = 0, sum2 = 0;
        float minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - 127.5f) / 127.5f;
            sorted[j] = v;
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        if (std < 1e-6f) std = 1e-6f;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = median64(sorted);  // sorts in place

        // First diff
        float d1[63], d1_sum = 0, d1_sum2 = 0, d1_max = -1e9, d1_min = 1e9, d1_maxabs = 0;
        for (int j = 0; j < 63; j++) {
            d1[j] = sorted[j + 1] - sorted[j];  // WRONG! sorted is sorted, need original order
        }
        // Re-read original order for diffs
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j + 1] - xf[j];
            d1_sum += d1[j];
            d1_sum2 += d1[j] * d1[j];
            if (d1[j] > d1_max) d1_max = d1[j];
            if (d1[j] < d1_min) d1_min = d1[j];
            float ad = fabsf(d1[j]); if (ad > d1_maxabs) d1_maxabs = ad;
        }
        feat[5] = d1_sum / 63.0f;
        feat[6] = sqrtf(d1_sum2 / 63.0f - feat[5] * feat[5]);
        feat[7] = d1_max;
        feat[8] = d1_min;
        feat[9] = d1_maxabs;

        // Second diff
        float d2[62], d2_sum = 0, d2_sum2 = 0, d2_max = -1e9, d2_min = 1e9, d2_maxabs = 0;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j + 1] - d1[j];
            d2_sum += d2[j];
            d2_sum2 += d2[j] * d2[j];
            if (d2[j] > d2_max) d2_max = d2[j];
            if (d2[j] < d2_min) d2_min = d2[j];
            float ad = fabsf(d2[j]); if (ad > d2_maxabs) d2_maxabs = ad;
        }
        feat[10] = d2_sum / 62.0f;
        feat[11] = sqrtf(d2_sum2 / 62.0f - feat[10] * feat[10]);
        feat[12] = d2_max;
        feat[13] = d2_min;
        feat[14] = d2_maxabs;

        // FFT magnitudes (8 bins, 1..8 cycles) - use simple DFT for real signal
        // Since 64 is small, compute directly: X[k] = sum x[n] * exp(-2pi i k n / 64)
        for (int bin = 1; bin <= 8; bin++) {
            float re = 0, im = 0;
            for (int n = 0; n < 64; n++) {
                float angle = -2.0f * M_PI * bin * n / 64.0f;
                float c = cosf(angle), s = sinf(angle);
                re += xf[n] * c;
                im += xf[n] * s;
            }
            feat[15 + bin - 1] = sqrtf(re * re + im * im);
        }

        // Autocorr at lags 1,2,3,4
        for (int lag = 1; lag <= 4; lag++) {
            float num = 0, den = 0;
            for (int n = 0; n < 64 - lag; n++) {
                num += (xf[n] - mean) * (xf[n + lag] - mean);
            }
            for (int n = 0; n < 64; n++) {
                float d = xf[n] - mean;
                den += d * d;
            }
            feat[23 + lag] = (den > 1e-9f) ? num / den : 0.0f;
        }

        // Quantiles (need sorted original)
        for (int j = 0; j < 64; j++) sorted[j] = xf[j];
        // Simple sort
        for (int j = 1; j < 64; j++) {
            float key = sorted[j];
            int k = j - 1;
            while (k >= 0 && sorted[k] > key) { sorted[k + 1] = sorted[k]; k--; }
            sorted[k + 1] = key;
        }
        feat[28] = quantile_sorted(sorted, 0.1f);
        feat[29] = quantile_sorted(sorted, 0.25f);
        feat[30] = quantile_sorted(sorted, 0.5f);
        feat[31] = quantile_sorted(sorted, 0.75f);
        feat[32] = quantile_sorted(sorted, 0.9f);  // wait, only 32 features (0-31)

        // Fix: quantiles at indices 27-31 (5 values)
        feat[27] = quantile_sorted(sorted, 0.1f);
        feat[28] = quantile_sorted(sorted, 0.25f);
        feat[29] = quantile_sorted(sorted, 0.5f);
        feat[30] = quantile_sorted(sorted, 0.75f);
        feat[31] = quantile_sorted(sorted, 0.9f);

        // Normalize features
        for (int j = 0; j < 32; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // MLP forward: 32->64->32->2
        // Layer 1: feat[32] -> h1[64] ReLU
        for (int u = 0; u < 64; u++) {
            float sum = b1[u];
            for (int j = 0; j < 32; j++) sum += feat[j] * W1[j * 64 + u];
            h1_buf[u] = sum > 0 ? sum : 0;
        }
        // Layer 2: h1[64] -> h2[32] ReLU
        for (int u = 0; u < 32; u++) {
            float sum = b2[u];
            for (int j = 0; j < 64; j++) sum += h1_buf[j] * W2[j * 32 + u];
            h2_buf[u] = sum > 0 ? sum : 0;
        }
        // Layer 3: h2[32] -> logits[2]
        for (int c = 0; c < 2; c++) {
            float sum = b3[c];
            for (int j = 0; j < 32; j++) sum += h2_buf[j] * W3[j * 2 + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```