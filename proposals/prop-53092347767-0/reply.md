```hypothesis
Family: sinfeat (sinusoid anomaly features + logistic regression). The data are 64-sample quantized noisy sinusoids with three anomaly types (spike, level shift, frequency change). A per-byte linear model ignores temporal structure. sinfeat extracts 24 handcrafted features: dequantized mean/std, 1st/2nd difference stats (max, min, std, energy), autocorrelation at lags 1-4, zero-crossing rate, and 8-bin Goertzel power spectrum. Logistic regression on these features captures the anomaly signatures with far fewer parameters than a CNN, yielding higher accuracy at lower inference cost. Failure: if feature set misses frequency-change signature or quantization destroys phase info, accuracy stays near linear baseline (~0.97).
```
```python
"""sinfeat: sinusoid anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features (24 total, float32):
 0-1:  mean, std of dequantized signal
 2-5:  mean, std, max, min of 1st difference
 6-9:  mean, std, max, min of 2nd difference
10-13: energy (sum sq) of 1st diff, 2nd diff, signal, high-freq (diff^2)
14-17: autocorrelation at lags 1,2,3,4
18:    zero-crossing rate (on dequantized)
19-23: Goertzel power at 5 frequencies (k=1,2,3,4,5 cycles/window) + total power
Linear layer: 24 -> 2 classes. Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs<=100).
Weights format (little-endian):
  magic(0x53494E46), d_feat(24), n_classes(2)
  float32 dequant[256]          # byte -> float approx (x+4)/8*255 inverted
  float32 W[24][2], b[2]        # logistic regression weights
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53494E46  # 'SINF'
N_FEAT = 24
N_CLASS = 2
# Dequantization: byte b in 0..255 -> float x approx (b/255)*8 - 4
# Precompute lookup table
DEQUANT = np.array([(i / 255.0) * 8.0 - 4.0 for i in range(256)], dtype=np.float32)
# Goertzel frequencies: k cycles per 64 samples -> omega = 2*pi*k/64
GOERTZEL_K = np.array([1, 2, 3, 4, 5], dtype=np.int32)  # 5 bins
N_GOERTZ = len(GOERTZEL_K)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes: np.ndarray) -> np.ndarray:
    """X_bytes: (n, 64) uint8. Returns (n, 24) float32 features."""
    n = X_bytes.shape[0]
    # Dequantize
    X = DEQUANT[X_bytes]  # (n, 64) float32
    feats = np.empty((n, N_FEAT), dtype=np.float32)

    # 0-1: mean, std
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)

    # 1st difference: (n, 63)
    d1 = X[:, 1:] - X[:, :-1]
    # 2nd difference: (n, 62)
    d2 = d1[:, 1:] - d1[:, :-1]

    # 2-5: 1st diff stats
    feats[:, 2] = d1.mean(axis=1)
    feats[:, 3] = d1.std(axis=1)
    feats[:, 4] = d1.max(axis=1)
    feats[:, 5] = d1.min(axis=1)

    # 6-9: 2nd diff stats
    feats[:, 6] = d2.mean(axis=1)
    feats[:, 7] = d2.std(axis=1)
    feats[:, 8] = d2.max(axis=1)
    feats[:, 9] = d2.min(axis=1)

    # 10-13: energies
    feats[:, 10] = np.sum(d1 * d1, axis=1)           # 1st diff energy
    feats[:, 11] = np.sum(d2 * d2, axis=1)           # 2nd diff energy
    feats[:, 12] = np.sum(X * X, axis=1)             # signal energy
    # high-freq energy: sum of squared 2nd diff (approx Laplacian)
    feats[:, 13] = feats[:, 11]

    # 14-17: autocorrelation at lags 1-4 (normalized by variance)
    # Use biased estimator for speed
    x_centered = X - X.mean(axis=1, keepdims=True)
    var = np.sum(x_centered * x_centered, axis=1) + 1e-8
    for lag_idx, lag in enumerate([1, 2, 3, 4]):
        corr = np.sum(x_centered[:, :-lag] * x_centered[:, lag:], axis=1)
        feats[:, 14 + lag_idx] = corr / var

    # 18: zero-crossing rate on centered signal
    zc = np.sum((x_centered[:, :-1] * x_centered[:, 1:]) < 0, axis=1).astype(np.float32)
    feats[:, 18] = zc / 63.0

    # 19-23: Goertzel power at k=1..5 + total power (24th feature would be total, but we have 24 total)
    # Actually we have 5 Goertzel bins (19-23), that's 5 features.
    # Total features so far: 19 (0-18). 19-23 = 5 Goertzel. Total 24. Good.
    n_samples = 64
    for idx, k in enumerate(GOERTZEL_K):
        omega = 2.0 * math.pi * k / n_samples
        coeff = 2.0 * math.cos(omega)
        # Goertzel algorithm
        s1 = np.zeros(n, dtype=np.float32)
        s2 = np.zeros(n, dtype=np.float32)
        for t in range(n_samples):
            x_t = X[:, t]
            s0 = x_t + coeff * s1 - s2
            s2 = s1
            s1 = s0
        # Power = s1^2 + s2^2 - coeff*s1*s2
        power = s1 * s1 + s2 * s2 - coeff * s1 * s2
        feats[:, 19 + idx] = power

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Extract features
    Z = extract_features(X_bytes)  # (n, 24) float32
    n, d = Z.shape
    assert d == N_FEAT

    # Standardize features using training statistics (for numerical stability)
    # We'll bake the standardization into the weights at export time.
    mu = Z.mean(axis=0).astype(np.float32)
    sigma = Z.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    Z_norm = (Z - mu) / sigma

    # Logistic regression: Z_norm (n,24) @ W (24,2) + b (2,)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, dtype=np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    def softmax_grad(logits, y_true):
        # logits: (batch, 2)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_true)), y_true] -= 1.0
        return probs / len(y_true)  # (batch, 2)

    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_batch = Z_norm[idx]
            y_batch = y[idx]

            logits = z_batch @ W + b
            grad = softmax_grad(logits, y_batch)  # (batch, 2)

            gW = z_batch.T @ grad + L2 * W  # (24, 2)
            gb = grad.sum(axis=0) + L2 * b   # (2,)

            t += 1
            # Adam update
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)

            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)

            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Bake feature standardization into weights:
    # Original: (z - mu)/sigma @ W + b = z @ (W/sigma) + (b - mu @ (W/sigma))
    W_scaled = W / sigma[:, None]  # (24, 2)
    b_scaled = b - mu @ W_scaled   # (2,)

    # Validate: compute accuracy on training set
    logits_train = Z @ W_scaled + b_scaled
    pred = logits_train.argmax(axis=1)
    acc = (pred == y).mean()
    print(f"train accuracy: {acc:.4f}", file=sys.stderr)

    # Write weights.bin
    # Format: magic(4), d_feat(4), n_class(4), dequant[256](f4), W_scaled[24*2](f4), b_scaled[2](f4)
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += DEQUANT.astype("<f4").tobytes()
    out += W_scaled.astype("<f4").tobytes()
    out += b_scaled.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* sinfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized sinusoid window)
 * Output record: 1 byte (class 0 or 1)
 * Weights format (little-endian):
 *   int32 magic(0x53494E46), d_feat(24), n_class(2)
 *   float32 dequant[256]
 *   float32 W[24][2], b[2]
 */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53494E46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_feat = hd[1], n_class = hd[2];
    if (d_feat != 24 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: 12 + 256*4 + 24*2*4 + 2*4 = 12 + 1024 + 192 + 8 = 1236
    long expected = 12 + 256L*4 + (long)d_feat * n_class * 4 + (long)n_class * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *dequant = (const float *)(hd + 3);
    const float *W = dequant + 256;
    const float *b = W + (long)d_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[24];
    float logits[2];
    // Goertzel constants for k=1..5, n=64
    const float coeff[5] = {
        2.0f * cosf(2.0f * M_PI * 1 / 64.0f),
        2.0f * cosf(2.0f * M_PI * 2 / 64.0f),
        2.0f * cosf(2.0f * M_PI * 3 / 64.0f),
        2.0f * cosf(2.0f * M_PI * 4 / 64.0f),
        2.0f * cosf(2.0f * M_PI * 5 / 64.0f)
    };

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize to local float array
        float X[64];
        for (int j = 0; j < 64; j++) X[j] = dequant[xi[j]];

        // Features 0-1: mean, std
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += X[j];
        mean /= 64.0f;
        feat[0] = mean;

        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = X[j] - mean; var += d * d; }
        var /= 64.0f;
        feat[1] = sqrtf(var + 1e-8f);

        // Centered signal for autocorr and zero-crossing
        float Xc[64];
        for (int j = 0; j < 64; j++) Xc[j] = X[j] - mean;

        // 1st and 2nd differences
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = X[j+1] - X[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        // 2-5: 1st diff stats
        float sum_d1 = 0.0f, sum_d1_sq = 0.0f, max_d1 = d1[0], min_d1 = d1[0];
        for (int j = 0; j < 63; j++) {
            sum_d1 += d1[j];
            sum_d1_sq += d1[j] * d1[j];
            if (d1[j] > max_d1) max_d1 = d1[j];
            if (d1[j] < min_d1) min_d1 = d1[j];
        }
        feat[2] = sum_d1 / 63.0f;
        feat[3] = sqrtf(fmaxf(0.0f, sum_d1_sq / 63.0f - feat[2] * feat[2]));
        feat[4] = max_d1;
        feat[5] = min_d1;

        // 6-9: 2nd diff stats
        float sum_d2 = 0.0f, sum_d2_sq = 0.0f, max_d2 = d2[0], min_d2 = d2[0];
        for (int j = 0; j < 62; j++) {
            sum_d2 += d2[j];
            sum_d2_sq += d2[j] * d2[j];
            if (d2[j] > max_d2) max_d2 = d2[j];
            if (d2[j] < min_d2) min_d2 = d2[j];
        }
        feat[6] = sum_d2 / 62.0f;
        feat[7] = sqrtf(fmaxf(0.0f, sum_d2_sq / 62.0f - feat[6] * feat[6]));
        feat[8] = max_d2;
        feat[9] = min_d2;

        // 10-13: energies
        feat[10] = sum_d1_sq;              // 1st diff energy
        feat[11] = sum_d2_sq;              // 2nd diff energy
        float sig_energy = 0.0f;
        for (int j = 0; j < 64; j++) sig_energy += X[j] * X[j];
        feat[12] = sig_energy;             // signal energy
        feat[13] = sum_d2_sq;              // high-freq energy (same as 2nd diff energy)

        // 14-17: autocorrelation at lags 1-4 (biased, normalized by variance)
        // var already computed as population variance (divided by 64)
        // Use sum of products / (64 * var) for biased estimator
        float var_total = var * 64.0f;  // sum of squares
        if (var_total < 1e-8f) var_total = 1e-8f;
        for (int lag_idx = 0; lag_idx < 4; lag_idx++) {
            int lag = lag_idx + 1;
            float corr = 0.0f;
            for (int j = 0; j < 64 - lag; j++) corr += Xc[j] * Xc[j + lag];
            feat[14 + lag_idx] = corr / var_total;
        }

        // 18: zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (Xc[j] * Xc[j+1] < 0.0f) zc++;
        feat[18] = (float)zc / 63.0f;

        // 19-23: Goertzel power at k=1..5
        for (int idx = 0; idx < 5; idx++) {
            float s1 = 0.0f, s2 = 0.0f, c = coeff[idx];
            for (int t = 0; t < 64; t++) {
                float s0 = X[t] + c * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            float power = s1 * s1 + s2 * s2 - c * s1 * s2;
            feat[19 + idx] = power;
        }

        // Linear classification: logits = feat @ W + b
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int f = 0; f < 24; f++) sum += feat[f] * W[f * 2 + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```