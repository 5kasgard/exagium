```hypothesis
Family: anofeat-linear — fixed handcrafted features (statistics, differences, autocorrelations) fed to a logistic regression.
Why: The anomalies (spike, level shift, frequency change) create distinct signatures in temporal statistics that a linear model on raw bytes cannot capture efficiently. A small set of 20 features (mean, std, min, max, 1st/2nd difference moments, lag-1..5 autocorrelations, zero-crossing rate) is cheap to compute in C and highly discriminative for sinusoidal anomalies.
Failure signal: Dev accuracy ≤ label-linear (≈0.9695) or instructions per item > 10k (features are O(64) so should be ~2k).
```

```python
"""anofeat-linear: handcrafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x414E4F46 ('ANOF'), uint32 F=20, uint32 C=2,
  float32 feature_mean[F], float32 feature_std[F],
  float32 W[F*C], float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'
F = 20  # number of features
C = 2   # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """Convert 64 uint8 bytes to float32 signal in [-4, 4]."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(sig):  # sig: (64,) float32
    """Return 20 features as float32 array."""
    feat = np.empty(F, dtype=np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    feat[0] = sig.mean()
    feat[1] = sig.std()
    feat[2] = sig.min()
    feat[3] = sig.max()
    # first differences (63)
    d1 = sig[1:] - sig[:-1]
    feat[4] = d1.mean()
    feat[5] = d1.std()
    feat[6] = d1.max()
    feat[7] = d1.min()
    # second differences (62)
    d2 = d1[1:] - d1[:-1]
    feat[8] = d2.mean()
    feat[9] = d2.std()
    feat[10] = d2.max()
    feat[11] = d2.min()
    # autocorrelations lag 1..5
    mu = feat[0]
    var = feat[1] * feat[1]
    if var == 0:
        feat[12:17] = 0.0
    else:
        for lag in range(1, 6):
            corr = np.mean((sig[:-lag] - mu) * (sig[lag:] - mu)) / var
            feat[11 + lag] = corr
    # zero-crossing rate of (sig - mean)
    zc = np.sum((sig[:-1] - mu) * (sig[1:] - mu) < 0)
    feat[17] = zc / 63.0
    # energy in first 3 DFT bins (approximate frequency content) - using Goertzel for 3 freqs
    # We'll use a simple DFT for 3 frequencies: 0.1, 0.2, 0.3 cycles/sample (normalized)
    # But to keep it simple and fast, we'll use the sum of squares of first 3 DFT magnitudes.
    # Since we don't have FFT in inference, we'll skip and use something else.
    # Instead, use mean absolute first difference and max absolute first difference.
    feat[18] = np.mean(np.abs(d1))
    feat[19] = np.max(np.abs(d1))
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features for all samples
    X_feat = np.empty((n, F), dtype=np.float32)
    for i in range(n):
        sig = dequantize(X_bytes[i])
        X_feat[i] = compute_features(sig)

    # Standardize features on training set
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = (X_feat - feat_mean) / feat_std

    # Logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<3I", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anofeat-linear inference: ./infer weights.bin in.rec N
 * Computes 20 features per 64-byte window, standardizes, applies logistic regression. */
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

/* Compute 20 features from 64-byte window (dequantized to [-4,4]). */
static void compute_features(const unsigned char *bytes, float *feat) {
    float sig[64];
    for (int i = 0; i < 64; i++) {
        sig[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    // 0: mean, 1: std, 2: min, 3: max
    float sum = 0.0f, minv = sig[0], maxv = sig[0];
    for (int i = 0; i < 64; i++) {
        sum += sig[i];
        if (sig[i] < minv) minv = sig[i];
        if (sig[i] > maxv) maxv = sig[i];
    }
    float mean = sum / 64.0f;
    feat[0] = mean;
    feat[2] = minv;
    feat[3] = maxv;
    // variance
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = sig[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    feat[1] = sqrtf(var);

    // first differences
    float d1[63];
    float sum_d1 = 0.0f, min_d1 = 0.0f, max_d1 = 0.0f, var_d1 = 0.0f, abs_d1_sum = 0.0f, abs_d1_max = 0.0f;
    for (int i = 0; i < 63; i++) {
        d1[i] = sig[i+1] - sig[i];
        sum_d1 += d1[i];
        if (i == 0) { min_d1 = d1[i]; max_d1 = d1[i]; }
        else { if (d1[i] < min_d1) min_d1 = d1[i]; if (d1[i] > max_d1) max_d1 = d1[i]; }
        float ad = fabsf(d1[i]);
        abs_d1_sum += ad;
        if (ad > abs_d1_max) abs_d1_max = ad;
    }
    float mean_d1 = sum_d1 / 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - mean_d1;
        var_d1 += d * d;
    }
    var_d1 /= 63.0f;
    feat[4] = mean_d1;
    feat[5] = sqrtf(var_d1);
    feat[6] = max_d1;
    feat[7] = min_d1;
    feat[18] = abs_d1_sum / 63.0f;
    feat[19] = abs_d1_max;

    // second differences
    float d2[62];
    float sum_d2 = 0.0f, min_d2 = 0.0f, max_d2 = 0.0f, var_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        sum_d2 += d2[i];
        if (i == 0) { min_d2 = d2[i]; max_d2 = d2[i]; }
        else { if (d2[i] < min_d2) min_d2 = d2[i]; if (d2[i] > max_d2) max_d2 = d2[i]; }
    }
    float mean_d2 = sum_d2 / 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = d2[i] - mean_d2;
        var_d2 += d * d;
    }
    var_d2 /= 62.0f;
    feat[8] = mean_d2;
    feat[9] = sqrtf(var_d2);
    feat[10] = max_d2;
    feat[11] = min_d2;

    // autocorrelations lag 1..5
    if (var == 0.0f) {
        for (int lag = 1; lag <= 5; lag++) feat[11+lag] = 0.0f;
    } else {
        for (int lag = 1; lag <= 5; lag++) {
            float corr = 0.0f;
            for (int i = 0; i < 64 - lag; i++) {
                corr += (sig[i] - mean) * (sig[i+lag] - mean);
            }
            corr /= (64 - lag);
            corr /= var;
            feat[11+lag] = corr;
        }
    }

    // zero-crossing rate
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        if ((sig[i] - mean) * (sig[i+1] - mean) < 0) zc++;
    }
    feat[17] = zc / 63.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 20 || C != 2) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *feat_mean = (float *)(hd + 3);
    float *feat_std  = feat_mean + F;
    float *W = feat_std + F;
    float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F], xnorm[F], logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int f = 0; f < F; f++) {
            float std = feat_std[f];
            xnorm[f] = (std > 0.0f) ? (feat[f] - feat_mean[f]) / std : 0.0f;
        }
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < F; f++) {
            float xf = xnorm[f];
            for (int c = 0; c < C; c++) logits[c] += xf * W[f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```