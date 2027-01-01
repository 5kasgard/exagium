```hypothesis
Family: featmlp (feature-based MLP). The anomalies (spike, level shift, frequency change) create distinct signatures in simple time-series statistics (differences, autocorrelation, spectral energy, outlier counts). A small MLP on ~16 hand-crafted features captures these non-linear interactions far better than per-byte linear models, while staying extremely fast at inference (no per-byte tables, just 16 features → 16 hidden → 2 classes). Failure: if dev accuracy ≤ label-linear (~0.97) or instructions/item exceed ~5k.
```
```python
import json, math, struct, sys

import numpy as np

# Model config
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, F) float32 features."""
    n = X_bytes.shape[0]
    # Dequantize: byte in [0,255] -> x in [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)
    
    feats = []
    # 1. mean
    feats.append(X.mean(axis=1))
    # 2. std
    feats.append(X.std(axis=1))
    # 3. max
    feats.append(X.max(axis=1))
    # 4. min
    feats.append(X.min(axis=1))
    
    # First differences
    diff1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    # 5. mean diff1
    feats.append(diff1.mean(axis=1))
    # 6. std diff1
    feats.append(diff1.std(axis=1))
    # 7. max abs diff1 (spike detector)
    feats.append(np.abs(diff1).max(axis=1))
    
    # Second differences
    diff2 = X[:, 2:] - 2*X[:, 1:-1] + X[:, :-2]  # (n, 62)
    # 8. mean diff2
    feats.append(diff2.mean(axis=1))
    # 9. std diff2
    feats.append(diff2.std(axis=1))
    # 10. max abs diff2 (level shift detector)
    feats.append(np.abs(diff2).max(axis=1))
    
    # Autocorrelation at lag 1, 2 (on de-meaned)
    X_dm = X - X.mean(axis=1, keepdims=True)
    var = (X_dm * X_dm).mean(axis=1) + 1e-8
    # 11. autocorr lag 1
    feats.append((X_dm[:, :-1] * X_dm[:, 1:]).mean(axis=1) / var)
    # 12. autocorr lag 2
    feats.append((X_dm[:, :-2] * X_dm[:, 2:]).mean(axis=1) / var)
    
    # Spectral: simple DFT magnitudes at 4 low and 4 high frequencies
    # Use real DFT bins for k=1..4 (low) and k=28..31 (high, since 64 samples -> 32 bins)
    # Precompute cos/sin tables
    t = np.arange(64, dtype=np.float32)
    # Low freq bins 1,2,3,4
    low_energy = np.zeros(n, dtype=np.float32)
    high_energy = np.zeros(n, dtype=np.float32)
    for k in [1, 2, 3, 4]:
        cos_k = np.cos(2 * np.pi * k * t / 64)
        sin_k = np.sin(2 * np.pi * k * t / 64)
        re = (X * cos_k).mean(axis=1)
        im = (X * sin_k).mean(axis=1)
        low_energy += re*re + im*im
    for k in [28, 29, 30, 31]:
        cos_k = np.cos(2 * np.pi * k * t / 64)
        sin_k = np.sin(2 * np.pi * k * t / 64)
        re = (X * cos_k).mean(axis=1)
        im = (X * sin_k).mean(axis=1)
        high_energy += re*re + im*im
    # 13. low freq energy
    feats.append(low_energy)
    # 14. high freq energy
    feats.append(high_energy)
    
    # 15. outlier count: |x - mean| > 3*std
    std = X.std(axis=1, keepdims=True) + 1e-8
    outliers = np.sum(np.abs(X - X.mean(axis=1, keepdims=True)) > 3 * std, axis=1)
    feats.append(outliers.astype(np.float32))
    
    # 16. skewness
    m3 = ((X_dm / std) ** 3).mean(axis=1)
    feats.append(m3)
    
    # 17. kurtosis (excess)
    m4 = ((X_dm / std) ** 4).mean(axis=1)
    feats.append(m4 - 3.0)
    
    # 18. zero crossing rate (on de-meaned)
    zc = np.sum((X_dm[:, :-1] * X_dm[:, 1:]) < 0, axis=1)
    feats.append(zc.astype(np.float32) / 63.0)
    
    F = np.stack(feats, axis=1)  # (n, 18)
    return F.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    
    # Extract features
    Z = extract_features(X_bytes)  # (n, F)
    n, F = Z.shape
    
    # Normalize features on training set
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    
    rng = np.random.default_rng(SEED)
    
    # Initialize weights
    # W1: (F, H), b1: (H,)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C), b2: (C,)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)
            
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            
            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)
            
            # Backward
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[h <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Pack weights
    # Header: magic, F, H, C
    # Then: feat_mean[F], feat_std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    header = struct.pack("<4i", MAGIC, F, H, C)
    body = (
        feat_mean.astype("<f4").tobytes() +
        feat_std.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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

// Feature extraction for one 64-byte window
static void extract_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd) {
    // Dequantize to float [-4, 4]
    float X[64];
    for (int i = 0; i < 64; i++) {
        X[i] = (x[i] / 255.0f) * 8.0f - 4.0f;
    }
    
    // 1. mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += X[i];
    mean /= 64.0f;
    feat[0] = mean;
    
    // 2. std, 3. max, 4. min
    float var = 0.0f, maxv = X[0], minv = X[0];
    for (int i = 0; i < 64; i++) {
        float d = X[i] - mean;
        var += d * d;
        if (X[i] > maxv) maxv = X[i];
        if (X[i] < minv) minv = X[i];
    }
    float std = sqrtf(var / 64.0f + 1e-8f);
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    
    // First differences
    float diff1_sum = 0.0f, diff1_sqsum = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = X[i+1] - X[i];
        diff1_sum += d;
        diff1_sqsum += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    // 5. mean diff1
    feat[4] = diff1_sum / 63.0f;
    // 6. std diff1
    float diff1_mean = feat[4];
    float diff1_var = diff1_sqsum / 63.0f - diff1_mean * diff1_mean;
    if (diff1_var < 0) diff1_var = 0;
    feat[5] = sqrtf(diff1_var + 1e-8f);
    // 7. max abs diff1
    feat[6] = max_abs_diff1;
    
    // Second differences
    float diff2_sum = 0.0f, diff2_sqsum = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = X[i+2] - 2.0f * X[i+1] + X[i];
        diff2_sum += d;
        diff2_sqsum += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    // 8. mean diff2
    feat[7] = diff2_sum / 62.0f;
    // 9. std diff2
    float diff2_mean = feat[7];
    float diff2_var = diff2_sqsum / 62.0f - diff2_mean * diff2_mean;
    if (diff2_var < 0) diff2_var = 0;
    feat[8] = sqrtf(diff2_var + 1e-8f);
    // 10. max abs diff2
    feat[9] = max_abs_diff2;
    
    // Autocorrelation lag 1, 2 (on de-meaned)
    float Xdm[64];
    for (int i = 0; i < 64; i++) Xdm[i] = X[i] - mean;
    float ac1 = 0.0f, ac2 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += Xdm[i] * Xdm[i+1];
    for (int i = 0; i < 62; i++) ac2 += Xdm[i] * Xdm[i+2];
    // 11. autocorr lag 1
    feat[10] = ac1 / (63.0f * (var / 64.0f + 1e-8f));
    // 12. autocorr lag 2
    feat[11] = ac2 / (62.0f * (var / 64.0f + 1e-8f));
    
    // Spectral energy: low freq (k=1..4) and high freq (k=28..31)
    float low_energy = 0.0f, high_energy = 0.0f;
    for (int k = 1; k <= 4; k++) {
        float re = 0.0f, im = 0.0f;
        for (int i = 0; i < 64; i++) {
            float angle = 2.0f * 3.14159265358979323846f * k * i / 64.0f;
            re += X[i] * cosf(angle);
            im += X[i] * sinf(angle);
        }
        re /= 64.0f; im /= 64.0f;
        low_energy += re*re + im*im;
    }
    for (int k = 28; k <= 31; k++) {
        float re = 0.0f, im = 0.0f;
        for (int i = 0; i < 64; i++) {
            float angle = 2.0f * 3.14159265358979323846f * k * i / 64.0f;
            re += X[i] * cosf(angle);
            im += X[i] * sinf(angle);
        }
        re /= 64.0f; im /= 64.0f;
        high_energy += re*re + im*im;
    }
    // 13. low freq energy
    feat[12] = low_energy;
    // 14. high freq energy
    feat[13] = high_energy;
    
    // 15. outlier count (|x - mean| > 3*std)
    int outliers = 0;
    float threshold = 3.0f * std;
    for (int i = 0; i < 64; i++) {
        if (fabsf(X[i] - mean) > threshold) outliers++;
    }
    feat[14] = (float)outliers;
    
    // 16. skewness, 17. kurtosis (excess)
    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = Xdm[i] / std;
        float z2 = z * z;
        m3 += z2 * z;
        m4 += z2 * z2;
    }
    feat[15] = m3 / 64.0f;
    feat[16] = m4 / 64.0f - 3.0f;
    
    // 18. zero crossing rate
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        if (Xdm[i] * Xdm[i+1] < 0) zc++;
    }
    feat[17] = (float)zc / 63.0f;
    
    // Normalize
    for (int i = 0; i < 18; i++) {
        feat[i] = (feat[i] - fmean[i]) / fstd[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 18 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    
    // Expected size: 16 + 4*(F*2 + F*H + H + H*C + C)
    long expected = 16 + 4L * (F * 2 + F * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *fmean = (const float *)(wb + 16);
    const float *fstd = fmean + F;
    const float *W1 = fstd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[18];
    float h[16];
    float logits[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        extract_features(xi, feat, fmean, fstd);
        
        // Hidden layer: h = ReLU(feat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```