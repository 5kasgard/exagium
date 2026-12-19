```hypothesis
Family: label-temporal. Anomalies (spike, level shift, frequency change) are structural temporal patterns, not position-specific. Hand-crafted temporal/spectral features (differences, FFT magnitudes, autocorrelation) capture these efficiently. A linear model on 16 global features should beat per-position z-scoring (label-linear) with far fewer parameters and lower inference cost. Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-temporal: temporal/spectral features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (16): mean, std, range, mean_diff1, std_diff1, max_diff1, min_diff1, max_abs_diff2,
               fft_mag[1..8]. Linear classifier with Adam. Deterministic (seed 1)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x54454D50  # "TEMP"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 16) float32 features."""
    n = X_bytes.shape[0]
    # Convert to float centered at 0: byte 127.5 -> 0.0, scale ~8/255
    x = (X_bytes.astype(np.float32) - 127.5) * (8.0 / 255.0)  # (n, 64)
    
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: range (max - min)
    feats[:, 2] = x.max(axis=1) - x.min(axis=1)
    
    # First differences: (n, 63)
    diff1 = x[:, 1:] - x[:, :-1]
    # 3: mean of diff1
    feats[:, 3] = diff1.mean(axis=1)
    # 4: std of diff1
    feats[:, 4] = diff1.std(axis=1)
    # 5: max of diff1
    feats[:, 5] = diff1.max(axis=1)
    # 6: min of diff1
    feats[:, 6] = diff1.min(axis=1)
    
    # Second differences: (n, 62)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    # 7: max of |diff2|
    feats[:, 7] = np.abs(diff2).max(axis=1)
    
    # FFT magnitudes at bins 1..8 (bin 0 is DC ~ mean)
    # Use rfft for real input: 64 -> 33 complex bins (0..32)
    fft = np.fft.rfft(x, axis=1)  # (n, 33) complex64
    mag = np.abs(fft)             # (n, 33)
    # 8..15: bins 1..8
    feats[:, 8:16] = mag[:, 1:9]
    
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    
    # Extract features
    Z = extract_features(X_bytes)  # (n, 16)
    n, d = Z.shape
    assert d == N_FEAT
    
    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z_norm = ((Z - feat_mean) / feat_std).astype(np.float32)
    
    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (batch, C)
            
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Write weights: magic, d, C, feat_mean[d], feat_std[d], W[d*C], b[C]
    out = struct.pack("<3i", MAGIC, d, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal inference: ./infer weights.bin in.rec N
 * 16 global features (temporal/spectral) + linear classifier. */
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

/* Compute 16 features from 64-byte window (uint8 0..255). */
static void compute_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd) {
    // Convert to float centered: (byte - 127.5) * (8.0/255.0)
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (x[i] - 127.5f) * (8.0f / 255.0f);
    
    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    feat[0] = sum / 64.0f;
    
    // 1: std, 2: range
    float minv = xf[0], maxv = xf[0], var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - feat[0];
        var += d * d;
        if (xf[i] < minv) minv = xf[i];
        if (xf[i] > maxv) maxv = xf[i];
    }
    feat[1] = sqrtf(var / 64.0f);
    feat[2] = maxv - minv;
    
    // First differences
    float diff1[63];
    float sum_d1 = 0.0f, max_d1 = -1e9f, min_d1 = 1e9f, var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff1[i] = xf[i+1] - xf[i];
        sum_d1 += diff1[i];
        if (diff1[i] > max_d1) max_d1 = diff1[i];
        if (diff1[i] < min_d1) min_d1 = diff1[i];
    }
    feat[3] = sum_d1 / 63.0f;
    float mean_d1 = feat[3];
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - mean_d1;
        var_d1 += d * d;
    }
    feat[4] = sqrtf(var_d1 / 63.0f);
    feat[5] = max_d1;
    feat[6] = min_d1;
    
    // Second differences: max |diff2|
    float max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = diff1[i+1] - diff1[i];
        float ad2 = fabsf(d2);
        if (ad2 > max_abs_d2) max_abs_d2 = ad2;
    }
    feat[7] = max_abs_d2;
    
    // FFT magnitudes at bins 1..8 (real FFT of 64 points)
    // Manual DFT for bins 1..8: X[k] = sum_{n=0}^{63} x[n] * exp(-2j*pi*k*n/64)
    // We only need magnitude. Use symmetry: compute real and imag parts.
    for (int k = 1; k <= 8; k++) {
        float re = 0.0f, im = 0.0f;
        float angle_step = -2.0f * 3.14159265358979323846f * k / 64.0f;
        float angle = 0.0f;
        for (int n = 0; n < 64; n++) {
            float ca = cosf(angle);
            float sa = sinf(angle);
            re += xf[n] * ca;
            im += xf[n] * sa;
            angle += angle_step;
        }
        feat[7 + k] = sqrtf(re*re + im*im);
    }
    
    // Normalize
    for (int i = 0; i < 16; i++) {
        feat[i] = (feat[i] - fmean[i]) / fstd[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * (d + d + d*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *fmean = (const float *)(hd + 3);
    const float *fstd = fmean + d;
    const float *W = fstd + d;
    const float *b = W + d * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], logits[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        compute_features(xi, feat, fmean, fstd);
        
        // Linear classification: logits = feat @ W + b
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < d; j++) {
            logits[0] += feat[j] * W[j * C + 0];
            logits[1] += feat[j] * W[j * C + 1];
        }
        
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```