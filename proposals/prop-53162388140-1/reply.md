```hypothesis
Family: tsfeat (time-series feature linear). The 64-byte windows are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) are temporal patterns invisible to per-byte linear models. Hand-crafted features (differences, local statistics, zero-crossings, autocorrelations, spectral bands) capture these patterns. A logistic regression on ~24 features should beat label-linear (0.9695) at far lower cost than MLP/CNN. Failure: if feature engineering misses the discriminative signal or quantization destroys it, accuracy stays near linear baseline.
```

```python
"""tsfeat: time-series feature linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes 24 temporal features per 64-sample window, trains logistic regression with Adam.
Exports: magic(0x54534631), d=64, H=0, C=2, feat_mean[24], feat_std[24], W[24][2], b[2] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # 'TSF1'
N_FEAT = 24

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """uint8[64] -> float32[64], inverse of (x+4)/8*255 clipped."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 24) float32 features."""
    n = X_bytes.shape[0]
    X = np.zeros((n, 64), dtype=np.float32)
    for i in range(n):
        X[i] = dequantize(X_bytes[i])
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    
    # 0: mean, 1: std
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    
    # First differences
    diff = X[:, 1:] - X[:, :-1]          # (n, 63)
    feats[:, 2] = diff.mean(axis=1)      # mean diff
    feats[:, 3] = diff.std(axis=1)       # std diff
    feats[:, 4] = np.max(np.abs(diff), axis=1)  # max |diff| (spike)
    
    # Second differences
    diff2 = diff[:, 1:] - diff[:, :-1]   # (n, 62)
    feats[:, 5] = diff2.mean(axis=1)
    feats[:, 6] = diff2.std(axis=1)
    feats[:, 7] = np.max(np.abs(diff2), axis=1)
    
    # Zero crossings of diff (frequency proxy)
    zc = np.sum((diff[:, :-1] * diff[:, 1:]) < 0, axis=1)
    feats[:, 8] = zc.astype(np.float32)
    
    # Left/right half statistics (level shift)
    left, right = X[:, :32], X[:, 32:]
    feats[:, 9] = left.mean(axis=1) - right.mean(axis=1)   # mean shift
    feats[:, 10] = left.std(axis=1) / (right.std(axis=1) + 1e-6)  # std ratio
    
    # Quartile features
    feats[:, 11] = np.percentile(X, 10, axis=1)
    feats[:, 12] = np.percentile(X, 50, axis=1)
    feats[:, 13] = np.percentile(X, 90, axis=1)
    feats[:, 14] = feats[:, 13] - feats[:, 11]  # IQR
    
    # Autocorrelations at lags 1,2,4,8,16
    for li, lag in enumerate([1, 2, 4, 8, 16]):
        if lag < 64:
            x1 = X[:, :-lag]
            x2 = X[:, lag:]
            num = np.sum((x1 - feats[:, 0:1]) * (x2 - feats[:, 0:1]), axis=1)
            den = np.sum((X - feats[:, 0:1])**2, axis=1) + 1e-6
            feats[:, 15 + li] = num / den
    
    # Goertzel / DFT bins at 4 frequencies (approx 0.05, 0.1, 0.2, 0.3 cycles/sample)
    # Using simple DFT: sum x[n] * exp(-2j*pi*f*n)
    n_samp = 64
    freqs = np.array([0.05, 0.1, 0.15, 0.2], dtype=np.float32)
    for fi, f in enumerate(freqs):
        n_arr = np.arange(n_samp, dtype=np.float32)
        cos_w = np.cos(2 * np.pi * f * n_arr)
        sin_w = np.sin(2 * np.pi * f * n_arr)
        re = np.sum(X * cos_w, axis=1)
        im = np.sum(X * sin_w, axis=1)
        feats[:, 20 + fi] = np.sqrt(re*re + im*im)  # magnitude
    
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and card["input"]["bytes"] == 64
    
    # Compute features
    Z = compute_features(X_bytes)
    n, k = Z.shape
    assert k == N_FEAT
    
    # Standardize features using training statistics
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    
    rng = np.random.default_rng(SEED)
    # Logistic regression weights: (k, C)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Export: magic, d, H, C, feat_mean[24], feat_std[24], W[24][2], b[2]
    out = struct.pack("<4i", MAGIC, 64, 0, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* tsfeat infer: ./infer weights.bin in.rec N
 * Reads 24-feature logistic regression weights, computes features per 64-byte window, outputs class byte. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define N_FEAT 24
#define MAGIC 0x54534631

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

/* Compute 24 features from 64-byte window (uint8 0..255). */
static void compute_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd) {
    float X[64];
    for (int i = 0; i < 64; i++) X[i] = (x[i] / 255.0f) * 8.0f - 4.0f;

    float sum = 0, sum2 = 0;
    for (int i = 0; i < 64; i++) { sum += X[i]; sum2 += X[i]*X[i]; }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean*mean);
    feat[0] = mean; feat[1] = std;

    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = X[i+1] - X[i];
    float dsum = 0, dsum2 = 0, max_abs_d = 0;
    for (int i = 0; i < 63; i++) { dsum += diff[i]; dsum2 += diff[i]*diff[i]; if (fabsf(diff[i]) > max_abs_d) max_abs_d = fabsf(diff[i]); }
    feat[2] = dsum / 63.0f;
    feat[3] = sqrtf(dsum2 / 63.0f - feat[2]*feat[2]);
    feat[4] = max_abs_d;

    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    float d2sum = 0, d2sum2 = 0, max_abs_d2 = 0;
    for (int i = 0; i < 62; i++) { d2sum += diff2[i]; d2sum2 += diff2[i]*diff2[i]; if (fabsf(diff2[i]) > max_abs_d2) max_abs_d2 = fabsf(diff2[i]); }
    feat[5] = d2sum / 62.0f;
    feat[6] = sqrtf(d2sum2 / 62.0f - feat[5]*feat[5]);
    feat[7] = max_abs_d2;

    int zc = 0;
    for (int i = 0; i < 62; i++) if (diff[i] * diff[i+1] < 0) zc++;
    feat[8] = (float)zc;

    float lsum = 0, rsum = 0, lsum2 = 0, rsum2 = 0;
    for (int i = 0; i < 32; i++) { lsum += X[i]; lsum2 += X[i]*X[i]; }
    for (int i = 32; i < 64; i++) { rsum += X[i]; rsum2 += X[i]*X[i]; }
    float lmean = lsum / 32.0f, rmean = rsum / 32.0f;
    float lstd = sqrtf(lsum2 / 32.0f - lmean*lmean);
    float rstd = sqrtf(rsum2 / 32.0f - rmean*rmean);
    feat[9] = lmean - rmean;
    feat[10] = lstd / (rstd + 1e-6f);

    /* Percentiles via sorting indices (small n=64, simple insertion) */
    float sorted[64];
    memcpy(sorted, X, 64*sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i]; int j = i-1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    feat[11] = sorted[6];   // ~10th percentile (6.4 -> 6)
    feat[12] = sorted[32];  // median
    feat[13] = sorted[57];  // ~90th percentile (57.6 -> 57)
    feat[14] = feat[13] - feat[11];

    /* Autocorrelations at lags 1,2,4,8,16 */
    float var = 0;
    for (int i = 0; i < 64; i++) var += (X[i] - mean)*(X[i] - mean);
    for (int li = 0; li < 5; li++) {
        int lag = 1 << li;  // 1,2,4,8,16
        float num = 0;
        for (int i = 0; i < 64 - lag; i++) num += (X[i] - mean) * (X[i+lag] - mean);
        feat[15 + li] = (var > 1e-6f) ? num / var : 0.0f;
    }

    /* DFT magnitudes at 4 frequencies */
    float freqs[4] = {0.05f, 0.1f, 0.15f, 0.2f};
    for (int fi = 0; fi < 4; fi++) {
        float f = freqs[fi];
        float re = 0, im = 0;
        for (int n = 0; n < 64; n++) {
            float angle = 2 * M_PI * f * n;
            re += X[n] * cosf(angle);
            im += X[n] * sinf(angle);
        }
        feat[20 + fi] = sqrtf(re*re + im*im);
    }

    /* Standardize */
    for (int i = 0; i < N_FEAT; i++) feat[i] = (feat[i] - fmean[i]) / fstd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (N_FEAT + N_FEAT + N_FEAT*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 4);
    const float *fstd = fmean + N_FEAT;
    const float *W = fstd + N_FEAT;
    const float *b = W + N_FEAT * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEAT];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, feat, fmean, fstd);
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < N_FEAT; j++) {
            logits[0] += feat[j] * W[j*2 + 0];
            logits[1] += feat[j] * W[j*2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```