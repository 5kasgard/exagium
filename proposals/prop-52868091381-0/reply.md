```hypothesis
Family: label-tfeat (temporal features + logistic regression). The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) create distinctive signatures in differences, autocorrelation, and spectral energy. Hand-crafted temporal features (diffs, DCT, autocorr, robust statistics) capture these with few dimensions, enabling a tiny linear classifier that should exceed 0.988 accuracy at ~2k instructions/item. Failure: dev accuracy ≤ 0.980 or instructions > 10k/item.
```
```python
"""label-tfeat: temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54464531  # 'TFE1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# Dequantize: byte -> (byte/255)*8 - 4
DEQ_SCALE = 8.0 / 255.0
DEQ_OFFSET = -4.0

def extract_features(x_bytes):
    """x_bytes: (N, 64) uint8 -> (N, F) float32 features"""
    x = x_bytes.astype(np.float32) * DEQ_SCALE + DEQ_OFFSET  # (N, 64)
    N = x.shape[0]
    feats = []
    
    # 1-2: mean, std
    feats.append(x.mean(axis=1, keepdims=True))
    feats.append(x.std(axis=1, keepdims=True))
    
    # First differences: (N, 63)
    d1 = x[:, 1:] - x[:, :-1]
    # 3-7: mean, std, max, min, mean_abs of d1
    feats.append(d1.mean(axis=1, keepdims=True))
    feats.append(d1.std(axis=1, keepdims=True))
    feats.append(d1.max(axis=1, keepdims=True))
    feats.append(d1.min(axis=1, keepdims=True))
    feats.append(np.abs(d1).mean(axis=1, keepdims=True))
    
    # 8: max absolute first diff (spike detector)
    feats.append(np.abs(d1).max(axis=1, keepdims=True))
    
    # Second differences: (N, 62)
    d2 = d1[:, 1:] - d1[:, :-1]
    # 9-11: mean, std, max_abs of d2
    feats.append(d2.mean(axis=1, keepdims=True))
    feats.append(d2.std(axis=1, keepdims=True))
    feats.append(np.abs(d2).max(axis=1, keepdims=True))
    
    # 12-13: skewness, kurtosis of d1 (approximate)
    d1_mean = d1.mean(axis=1, keepdims=True)
    d1_centered = d1 - d1_mean
    d1_var = d1_centered.var(axis=1, keepdims=True) + 1e-8
    d1_std = np.sqrt(d1_var)
    skew = (d1_centered**3).mean(axis=1, keepdims=True) / (d1_std**3)
    kurt = (d1_centered**4).mean(axis=1, keepdims=True) / (d1_var**2) - 3.0
    feats.append(skew)
    feats.append(kurt)
    
    # 14-15: autocorrelation at lag 1, 2 of x
    x_mean = x.mean(axis=1, keepdims=True)
    x_centered = x - x_mean
    x_var = x_centered.var(axis=1, keepdims=True) + 1e-8
    acf1 = (x_centered[:, :-1] * x_centered[:, 1:]).mean(axis=1, keepdims=True) / x_var
    acf2 = (x_centered[:, :-2] * x_centered[:, 2:]).mean(axis=1, keepdims=True) / x_var
    feats.append(acf1)
    feats.append(acf2)
    
    # 16-18: DCT coefficients 1,2,3 (type-II, orthogonal)
    # DCT-II: X[k] = sum_{n=0}^{N-1} x[n] cos(pi*k*(n+0.5)/N)
    N_samp = 64
    n = np.arange(N_samp, dtype=np.float32)
    for k in (1, 2, 3):
        cos_k = np.cos(np.pi * k * (n + 0.5) / N_samp)
        # Orthonormal scaling: sqrt(2/N) for k>0, sqrt(1/N) for k=0
        scale = np.sqrt(2.0 / N_samp)
        coef = (x * cos_k).sum(axis=1, keepdims=True) * scale
        feats.append(coef)
    
    # 19: high/low frequency energy ratio (DCT)
    # Compute first 8 DCT coefficients energy vs last 8 (indices 56-63)
    # Actually, let's do energy in k=1..8 vs k=9..32
    k_vals = np.arange(1, 33, dtype=np.float32)
    cos_mat = np.cos(np.pi * k_vals[:, None] * (n + 0.5) / N_samp)  # (32, 64)
    scale = np.sqrt(2.0 / N_samp)
    dct_all = (x @ cos_mat.T) * scale  # (N, 32)
    low_energy = (dct_all[:, :8]**2).sum(axis=1, keepdims=True)
    high_energy = (dct_all[:, 8:]**2).sum(axis=1, keepdims=True)
    feats.append(high_energy / (low_energy + 1e-8))
    
    # 20: zero crossings of d1
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    feats.append(zc)
    
    # 21: range (max - min)
    feats.append((x.max(axis=1, keepdims=True) - x.min(axis=1, keepdims=True)))
    
    # 22-23: approximate median and IQR via sorting (cheap for 64 samples)
    # Use partition for median (32nd) and quartiles (16th, 48th)
    x_sorted = np.sort(x, axis=1)
    feats.append(x_sorted[:, 32:33])  # median
    feats.append(x_sorted[:, 48:49] - x_sorted[:, 16:17])  # IQR
    
    return np.concatenate(feats, axis=1).astype(np.float32)  # (N, F)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    # Extract features
    Z = extract_features(X_bytes)  # (N, F)
    N, F = Z.shape
    
    # Normalize features (z-score)
    feat_mean = Z.mean(axis=0, keepdims=True).astype(np.float32)
    feat_std = Z.std(axis=0, keepdims=True).astype(np.float32)
    feat_std[feat_std < 1e-8] = 1.0
    Z_norm = (Z - feat_mean) / feat_std
    
    # Logistic regression with Adam (same as label-linear)
    rng = np.random.default_rng(SEED)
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
    
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / N))):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Pack weights: magic, F, C, feat_mean[F], feat_std[F], W[F*C], b[C]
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
/* label-tfeat: temporal features + logistic regression.
 * ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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

// Dequantize byte to float
static inline float deq(unsigned char b) {
    return b * (8.0f / 255.0f) - 4.0f;
}

// Compute 23 features from 64-byte window into dst[23]
static void compute_features(const unsigned char *x, float *dst) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = deq(x[i]);
    
    // 1-2: mean, std
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    dst[0] = mean;
    
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    var /= 64.0f;
    dst[1] = sqrtf(var + 1e-8f);
    
    // First differences d1[63]
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = xf[i+1] - xf[i];
    
    // 3: mean d1
    float m1 = 0.0f;
    for (int i = 0; i < 63; i++) m1 += d1[i];
    dst[2] = m1 / 63.0f;
    
    // 4: std d1
    float v1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - dst[2]; v1 += d * d; }
    dst[3] = sqrtf(v1 / 63.0f + 1e-8f);
    
    // 5: max d1, 6: min d1
    float max1 = d1[0], min1 = d1[0];
    for (int i = 1; i < 63; i++) {
        if (d1[i] > max1) max1 = d1[i];
        if (d1[i] < min1) min1 = d1[i];
    }
    dst[4] = max1;
    dst[5] = min1;
    
    // 7: mean |d1|
    float mabs1 = 0.0f;
    for (int i = 0; i < 63; i++) mabs1 += fabsf(d1[i]);
    dst[6] = mabs1 / 63.0f;
    
    // 8: max |d1|
    float maxabs1 = fabsf(d1[0]);
    for (int i = 1; i < 63; i++) { float a = fabsf(d1[i]); if (a > maxabs1) maxabs1 = a; }
    dst[7] = maxabs1;
    
    // Second differences d2[62]
    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    
    // 9: mean d2
    float m2 = 0.0f;
    for (int i = 0; i < 62; i++) m2 += d2[i];
    dst[8] = m2 / 62.0f;
    
    // 10: std d2
    float v2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - dst[8]; v2 += d * d; }
    dst[9] = sqrtf(v2 / 62.0f + 1e-8f);
    
    // 11: max |d2|
    float maxabs2 = fabsf(d2[0]);
    for (int i = 1; i < 62; i++) { float a = fabsf(d2[i]); if (a > maxabs2) maxabs2 = a; }
    dst[10] = maxabs2;
    
    // 12-13: skewness, kurtosis of d1
    float skew_num = 0.0f, kurt_num = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - dst[2];
        float d3 = d * d * d;
        float d4 = d3 * d;
        skew_num += d3;
        kurt_num += d4;
    }
    skew_num /= 63.0f;
    kurt_num /= 63.0f;
    float std1 = dst[3];
    dst[11] = skew_num / (std1 * std1 * std1 + 1e-8f);
    dst[12] = kurt_num / (var * var + 1e-8f) - 3.0f;  // var is x variance, close enough
    
    // 14-15: autocorrelation lag 1, 2 of x
    float x_var = var;
    float acf1 = 0.0f, acf2 = 0.0f;
    for (int i = 0; i < 63; i++) acf1 += (xf[i] - mean) * (xf[i+1] - mean);
    for (int i = 0; i < 62; i++) acf2 += (xf[i] - mean) * (xf[i+2] - mean);
    dst[13] = acf1 / (63.0f * x_var + 1e-8f);
    dst[14] = acf2 / (62.0f * x_var + 1e-8f);
    
    // 16-18: DCT coefficients 1,2,3 (orthonormal)
    const float scale = sqrtf(2.0f / 64.0f);
    for (int k = 1; k <= 3; k++) {
        float sum = 0.0f;
        for (int n = 0; n < 64; n++) {
            sum += xf[n] * cosf(M_PI * k * (n + 0.5f) / 64.0f);
        }
        dst[14 + k] = sum * scale;  // indices 15,16,17
    }
    
    // 19: high/low DCT energy ratio (k=1..8 vs 9..32)
    // Compute DCT for k=1..32
    float dct[32];
    for (int k = 1; k <= 32; k++) {
        float sum = 0.0f;
        for (int n = 0; n < 64; n++) {
            sum += xf[n] * cosf(M_PI * k * (n + 0.5f) / 64.0f);
        }
        dct[k-1] = sum * scale;
    }
    float low_e = 0.0f, high_e = 0.0f;
    for (int k = 0; k < 8; k++) low_e += dct[k] * dct[k];
    for (int k = 8; k < 32; k++) high_e += dct[k] * dct[k];
    dst[18] = high_e / (low_e + 1e-8f);
    
    // 20: zero crossings of d1
    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0.0f) zc++;
    dst[19] = (float)zc;
    
    // 21: range
    float xmin = xf[0], xmax = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < xmin) xmin = xf[i];
        if (xf[i] > xmax) xmax = xf[i];
    }
    dst[20] = xmax - xmin;
    
    // 22-23: median and IQR (approximate via sorting 64 elements)
    // Simple insertion sort for 64 elements
    float xsorted[64];
    memcpy(xsorted, xf, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = xsorted[i];
        int j = i - 1;
        while (j >= 0 && xsorted[j] > key) {
            xsorted[j+1] = xsorted[j];
            j--;
        }
        xsorted[j+1] = key;
    }
    dst[21] = xsorted[32];  // median
    dst[22] = xsorted[48] - xsorted[16];  // IQR
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    
    // Load weights
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54464531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 23 || C != 2) { fprintf(stderr, "bad weights dims: F=%d C=%d\n", F, C); return 3; }
    
    // Validate size: 12 + 4*F (mean) + 4*F (std) + 4*F*C (W) + 4*C (b)
    long expected = 12L + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[23], feat_norm[23], scores[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        compute_features(xi, feat);
        
        // Normalize
        for (int j = 0; j < F; j++) {
            feat_norm[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }
        
        // Linear classification
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) s += feat_norm[j] * W[(long)j * C + c];
            scores[c] = s;
        }
        
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```