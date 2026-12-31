```hypothesis
Family: label-featlog (feature-based logistic regression).  
Why: The raw 64-byte windows are quantized sinusoids; anomalies are spikes, level shifts, or frequency changes. Hand-crafted features (statistics, differences, autocorrelation, FFT energies, quantiles) capture these patterns better than raw bytes for a linear model. A logistic regression on ~23 features is extremely fast at inference (microseconds) and should beat the raw linear baseline (0.9695) while staying far cheaper than CNN/MLP families.  
Failure signal: If dev accuracy ≤ 0.9695 or inference cost exceeds 5000 instructions/item, the feature set is insufficient or too costly.
```

```python
"""label-featlog: feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Computes 23 hand-crafted features per 64-byte window, standardizes, trains logistic regression with Adam.
Weights format: magic 0x46454C46 ('FEAT'), version 1, n_features, n_classes,
feature_mean[n_features], feature_std[n_features], W[n_features*n_classes], b[n_classes] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
VAL_FRACTION = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_uint8):
    """X_uint8: (n, 64) uint8 -> (n, 23) float32 features."""
    n = X_uint8.shape[0]
    X = X_uint8.astype(np.float32)  # 0..255
    feats = np.zeros((n, 23), dtype=np.float32)

    # Basic stats
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)

    # First differences
    diff1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    feats[:, 4] = diff1.mean(axis=1)
    feats[:, 5] = diff1.std(axis=1)
    feats[:, 6] = np.abs(diff1).max(axis=1)

    # Second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    feats[:, 7] = diff2.mean(axis=1)
    feats[:, 8] = diff2.std(axis=1)
    feats[:, 9] = np.abs(diff2).max(axis=1)

    # Autocorrelation at lags 1,2,3
    for lag, col in [(1, 10), (2, 11), (3, 12)]:
        x1 = X[:, :-lag]
        x2 = X[:, lag:]
        num = ((x1 - feats[:, 0:1]) * (x2 - feats[:, 0:1])).mean(axis=1)
        den = feats[:, 1] ** 2
        feats[:, col] = np.where(den > 1e-6, num / den, 0.0)

    # Spike count (|x - mean| > 4*std)
    spike_thresh = 4 * feats[:, 1:2]
    feats[:, 13] = (np.abs(X - feats[:, 0:1]) > spike_thresh).sum(axis=1).astype(np.float32)

    # Max absolute deviation from local median (window 5)
    max_dev = np.zeros(n, dtype=np.float32)
    for i in range(n):
        x = X[i]
        med = np.zeros_like(x)
        for j in range(64):
            lo = max(0, j - 2)
            hi = min(64, j + 3)
            med[j] = np.median(x[lo:hi])
        max_dev[i] = np.max(np.abs(x - med))
    feats[:, 14] = max_dev

    # FFT energies (real FFT, 33 bins including DC)
    fft = np.fft.rfft(X, axis=1)  # (n, 33) complex
    mag = np.abs(fft) ** 2
    feats[:, 15] = mag[:, 1:6].sum(axis=1)    # low  (bins 1-5)
    feats[:, 16] = mag[:, 6:11].sum(axis=1)   # mid  (bins 6-10)
    feats[:, 17] = mag[:, 11:33].sum(axis=1)  # high (bins 11-32)

    # Quantiles
    for q, col in [(0.1, 18), (0.25, 19), (0.5, 20), (0.75, 21), (0.9, 22)]:
        feats[:, col] = np.quantile(X, q, axis=1)

    return feats


def softmax_grad(logits, y):
    """logits (B, C), y (B,) -> gradient (B, C)"""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_logreg(Z, y, C, lr, l2, rng, max_epochs):
    """Z: (n, F) float32, y: (n,) int -> W (F, C), b (C,) float32"""
    n, F = Z.shape
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)  # (B, C)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            t += 1
            # Adam
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    feats = compute_features(X_bytes)

    # Split for tuning (last 20%)
    n = len(y)
    val_start = int(n * (1 - VAL_FRACTION))
    Z_train, Z_val = feats[:val_start], feats[val_start:]
    y_train, y_val = y[:val_start], y[val_start:]

    # Standardize on training set
    mean = Z_train.mean(axis=0)
    std = Z_train.std(axis=0)
    std[std < 1e-6] = 1.0
    Z_train = (Z_train - mean) / std
    Z_val = (Z_val - mean) / std

    rng = np.random.default_rng(SEED)
    best_acc, best_W, best_b, best_lr, best_l2 = -1, None, None, None, None

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(Z_train, y_train, C, lr, l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_train))))
            acc = evaluate(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc, best_W, best_b, best_lr, best_l2 = acc, W, b, lr, l2

    # Retrain on all data with best hyperparams
    Z_all = (feats - mean) / std
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    W_final, b_final = train_logreg(Z_all, y, C, best_lr, best_l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # Write weights
    F = feats.shape[1]
    magic = 0x46454C46  # 'FEAT'
    version = 1
    out = struct.pack("<4i", magic, version, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()  # (F, C) row-major
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Computes 23 features from 64-byte window, standardizes, applies logistic regression.
 * Output: one byte per record (class index 0 or 1). */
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

/* compute 23 features from 64 uint8 samples (0..255) into float[23] */
static void compute_features(const unsigned char *x, float *feat) {
    float X[64];
    for (int i = 0; i < 64; i++) X[i] = (float)x[i];

    // 0: mean, 1: std, 2: min, 3: max
    float sum = 0, min = 255, max = 0;
    for (int i = 0; i < 64; i++) {
        sum += X[i];
        if (X[i] < min) min = X[i];
        if (X[i] > max) max = X[i];
    }
    float mean = sum / 64.0f;
    float var = 0;
    for (int i = 0; i < 64; i++) { float d = X[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);
    feat[0] = mean; feat[1] = std; feat[2] = min; feat[3] = max;

    // first differences (63)
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = X[i+1] - X[i];
    float sum1 = 0, max_abs1 = 0;
    for (int i = 0; i < 63; i++) { sum1 += diff1[i]; float a = fabsf(diff1[i]); if (a > max_abs1) max_abs1 = a; }
    float mean1 = sum1 / 63.0f;
    float var1 = 0; for (int i = 0; i < 63; i++) { float d = diff1[i] - mean1; var1 += d * d; }
    feat[4] = mean1; feat[5] = sqrtf(var1 / 63.0f); feat[6] = max_abs1;

    // second differences (62)
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];
    float sum2 = 0, max_abs2 = 0;
    for (int i = 0; i < 62; i++) { sum2 += diff2[i]; float a = fabsf(diff2[i]); if (a > max_abs2) max_abs2 = a; }
    float mean2 = sum2 / 62.0f;
    float var2 = 0; for (int i = 0; i < 62; i++) { float d = diff2[i] - mean2; var2 += d * d; }
    feat[7] = mean2; feat[8] = sqrtf(var2 / 62.0f); feat[9] = max_abs2;

    // autocorrelation lags 1,2,3
    for (int lag = 1; lag <= 3; lag++) {
        float num = 0;
        for (int i = 0; i < 64 - lag; i++) num += (X[i] - mean) * (X[i+lag] - mean);
        num /= (64 - lag);
        float den = std * std;
        feat[9 + lag] = (den > 1e-6f) ? num / den : 0.0f;
    }

    // spike count (|x - mean| > 4*std)
    int spikes = 0;
    float thresh = 4.0f * std;
    for (int i = 0; i < 64; i++) if (fabsf(X[i] - mean) > thresh) spikes++;
    feat[13] = (float)spikes;

    // max absolute deviation from local median (window 5)
    float max_dev = 0;
    for (int i = 0; i < 64; i++) {
        int lo = i - 2; if (lo < 0) lo = 0;
        int hi = i + 3; if (hi > 64) hi = 64;
        int len = hi - lo;
        // copy window
        float window[5];
        for (int j = 0; j < len; j++) window[j] = X[lo + j];
        // median of up to 5 elements (simple sort)
        for (int a = 1; a < len; a++) {
            float key = window[a];
            int b = a - 1;
            while (b >= 0 && window[b] > key) { window[b+1] = window[b]; b--; }
            window[b+1] = key;
        }
        float med = window[len/2];
        float dev = fabsf(X[i] - med);
        if (dev > max_dev) max_dev = dev;
    }
    feat[14] = max_dev;

    // FFT energies (real FFT, 33 bins). Use naive DFT for 64 points (only need magnitudes squared).
    // Since 64 is small, compute DFT directly for bins 1..32.
    float mag2[33] = {0};
    for (int k = 0; k < 33; k++) {
        float re = 0, im = 0;
        for (int n = 0; n < 64; n++) {
            float angle = -2.0f * M_PI * k * n / 64.0f;
            re += X[n] * cosf(angle);
            im += X[n] * sinf(angle);
        }
        mag2[k] = re * re + im * im;
    }
    feat[15] = mag2[1] + mag2[2] + mag2[3] + mag2[4] + mag2[5];   // bins 1-5
    feat[16] = mag2[6] + mag2[7] + mag2[8] + mag2[9] + mag2[10]; // bins 6-10
    float high = 0; for (int k = 11; k < 33; k++) high += mag2[k];
    feat[17] = high;

    // Quantiles (0.1, 0.25, 0.5, 0.75, 0.9) - sort copy of X
    float sorted[64];
    memcpy(sorted, X, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    feat[18] = sorted[6];   // 0.1 * 64 = 6.4 -> index 6
    feat[19] = sorted[16];  // 0.25 * 64 = 16
    feat[20] = sorted[32];  // 0.5 * 64 = 32
    feat[21] = sorted[48];  // 0.75 * 64 = 48
    feat[22] = sorted[57];  // 0.9 * 64 = 57.6 -> index 57
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x46454C46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hd[1];
    if (version != 1) { fprintf(stderr, "unsupported version\n"); return 3; }
    int F = hd[2], C = hd[3];
    if (F != 23 || C != 2) { fprintf(stderr, "unexpected feature/class count\n"); return 3; }
    long expected = 16L + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 4);
    float *std  = mean + F;
    float *W    = std + F;     // row-major F x C
    float *b    = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[23], z[23], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) z[j] = (feat[j] - mean[j]) / std[j];
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < F; j++) {
            logits[0] += z[j] * W[j * C + 0];
            logits[1] += z[j] * W[j * C + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```