```hypothesis
Family: label-temporal. The anomaly task consists of 64-sample quantized sinusoids where anomalies (spikes, level shifts, frequency changes) are temporal patterns invisible to per-byte linear models. This family extracts 211 hand-crafted temporal/spectral features (raw values, differences, statistics, autocorrelation, Goertzel DFT) and trains a small 1-hidden-layer MLP (32 units). It should beat label-linear by capturing waveform shape. Failure mode: if quantization destroys differential information or features are redundant, dev accuracy won't exceed label-linear by >1%.
```
```python
"""label-temporal: temporal/spectral features + 1-hidden-layer MLP for quantized time-series anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
HIDDEN = 32
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000
TUNING_FRAC = 0.2
VAL_PATIENCE = 10

MAGIC = 0x54454D50  # "TEMP"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    """Inverse quantization: (byte/255)*8 - 4  -> approx original x in [-4,4]"""
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(x_bytes):
    """x_bytes: (N, 64) uint8 -> features: (N, 211) float32"""
    N = x_bytes.shape[0]
    f = bytes_to_float(x_bytes)  # (N, 64)
    feats = []

    # 1. Raw values (64)
    feats.append(f)

    # 2. First differences (63)
    d1 = f[:, 1:] - f[:, :-1]
    feats.append(d1)

    # 3. Second differences (62)
    d2 = f[:, 2:] - 2*f[:, 1:-1] + f[:, :-2]
    feats.append(d2)

    # 4. Global stats (4): mean, var, min, max
    mean = f.mean(axis=1, keepdims=True)
    var = f.var(axis=1, keepdims=True)
    feats.append(mean)
    feats.append(var)
    feats.append(f.min(axis=1, keepdims=True))
    feats.append(f.max(axis=1, keepdims=True))

    # 5. Quarter stats (8): 4 quarters x (mean, var)
    for q in range(4):
        seg = f[:, q*16:(q+1)*16]
        feats.append(seg.mean(axis=1, keepdims=True))
        feats.append(seg.var(axis=1, keepdims=True))

    # 6. Peak counts (2): > mean+2std, < mean-2std
    std = np.sqrt(var + 1e-8)
    hi_thresh = mean + 2*std
    lo_thresh = mean - 2*std
    feats.append((f > hi_thresh).sum(axis=1, keepdims=True).astype(np.float32))
    feats.append((f < lo_thresh).sum(axis=1, keepdims=True).astype(np.float32))

    # 7. Zero crossings of d1 (1)
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    feats.append(zc)

    # 8. Autocorrelation at lags 1-4 (4)
    f_norm = f - mean
    f_var = var + 1e-8
    for lag in range(1, 5):
        acf = (f_norm[:, :-lag] * f_norm[:, lag:]).mean(axis=1, keepdims=True) / f_var
        feats.append(acf)

    # 9. Goertzel DFT magnitudes at 3 frequencies (3): k=4, 8, 16 cycles/window
    N_samples = 64
    for k in (4, 8, 16):
        omega = 2 * np.pi * k / N_samples
        coeff = 2 * np.cos(omega)
        s1 = np.zeros(N, np.float32)
        s2 = np.zeros(N, np.float32)
        for n in range(N_samples):
            s0 = f[:, n] + coeff * s1 - s2
            s2 = s1
            s1 = s0
        real = s1 - s2 * np.cos(omega)
        imag = s2 * np.sin(omega)
        mag = real*real + imag*imag
        feats.append(mag[:, None])

    X = np.concatenate(feats, axis=1).astype(np.float32)
    assert X.shape[1] == 211, f"Expected 211 features, got {X.shape[1]}"
    return X

def standardize_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)

def standardize_apply(X, mu, sd):
    return (X - mu) / sd

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns dL/dlogits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def train_mlp(X, y, X_val, y_val, rng, hidden=HIDDEN, lr=LR, l2=L2, batch=BATCH, max_epochs=MAX_EPOCHS):
    n, d = X.shape
    C = 2
    # He init
    W1 = (rng.uniform(-1, 1, (d, hidden)) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.uniform(-1, 1, (hidden, C)) * np.sqrt(2.0 / hidden)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    best_val_acc = -1.0
    best_params = None
    patience = 0

    epochs = min(max_epochs, max(1, int(math.ceil(SAMPLES_PER_EPOCH / n))))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # Forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Backward
            g_logits = softmax_cross_entropy_grad(logits, yb)
            g_W2 = h_relu.T @ g_logits + l2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0
            g_W1 = xb.T @ g_h + l2 * W1
            g_b1 = g_h.sum(axis=0)
            grads = [g_W1, g_b1, g_W2, g_b2]
            # Adam step
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        h_val = X_val @ W1 + b1
        h_val = np.maximum(h_val, 0)
        logits_val = h_val @ W2 + b2
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= VAL_PATIENCE:
                break

    return best_params if best_params is not None else params

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split tuning (last 20%)
    n_tune = int(n * TUNING_FRAC)
    n_train = n - n_tune
    X_train_bytes, X_tune_bytes = X_bytes[:n_train], X_bytes[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    # Extract features
    X_train = extract_features(X_train_bytes)
    X_tune = extract_features(X_tune_bytes)

    # Standardize on train
    mu, sd = standardize_fit(X_train)
    X_train = standardize_apply(X_train, mu, sd)
    X_tune = standardize_apply(X_tune, mu, sd)

    # Train
    rng = np.random.default_rng(SEED)
    W1, b1, W2, b2 = train_mlp(X_train, y_train, X_tune, y_tune, rng)

    # Retrain on all data with best hyperparameters (same epochs as best run)
    # For simplicity, just train on all data from scratch with same config
    X_all = extract_features(X_bytes)
    X_all = standardize_apply(X_all, mu, sd)
    W1, b1, W2, b2 = train_mlp(X_all, y, X_all, y, rng)  # no early stopping on full data

    # Export weights
    # Format: magic, n_feat, hidden, C, W1, b1, W2, b2, mu, sd (all float32 little-endian)
    n_feat = X_all.shape[1]
    C = 2
    out = struct.pack("<5i", MAGIC, n_feat, HIDDEN, C, 0)  # last 0 reserved
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()

    with open(weights_out, "wb") as f:
        f.write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoids).
 * Features: 211 temporal/spectral features computed on-device.
 * Model: 1-hidden-layer MLP (211 -> 32 ReLU -> 2). */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Compute 211 features from 64 uint8 bytes into float* feat (preallocated 211) */
static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (x[i] / 255.0f) * 8.0f - 4.0f;

    int idx = 0;
    // 1. Raw (64)
    for (int i = 0; i < 64; i++) feat[idx++] = f[i];
    // 2. First diff (63)
    for (int i = 0; i < 63; i++) feat[idx++] = f[i+1] - f[i];
    // 3. Second diff (62)
    for (int i = 0; i < 62; i++) feat[idx++] = f[i+2] - 2*f[i+1] + f[i];

    // 4. Global stats (4)
    float mean = 0, var = 0, mn = f[0], mx = f[0];
    for (int i = 0; i < 64; i++) { mean += f[i]; if (f[i] < mn) mn = f[i]; if (f[i] > mx) mx = f[i]; }
    mean /= 64.0f;
    for (int i = 0; i < 64; i++) { float d = f[i] - mean; var += d*d; }
    var /= 64.0f;
    feat[idx++] = mean;
    feat[idx++] = var;
    feat[idx++] = mn;
    feat[idx++] = mx;

    // 5. Quarter stats (8)
    for (int q = 0; q < 4; q++) {
        float qmean = 0, qvar = 0;
        for (int i = 0; i < 16; i++) qmean += f[q*16 + i];
        qmean /= 16.0f;
        for (int i = 0; i < 16; i++) { float d = f[q*16+i] - qmean; qvar += d*d; }
        qvar /= 16.0f;
        feat[idx++] = qmean;
        feat[idx++] = qvar;
    }

    // 6. Peak counts (2)
    float std = sqrtf(var + 1e-8f);
    float hi = mean + 2*std, lo = mean - 2*std;
    int cnt_hi = 0, cnt_lo = 0;
    for (int i = 0; i < 64; i++) { if (f[i] > hi) cnt_hi++; if (f[i] < lo) cnt_lo++; }
    feat[idx++] = (float)cnt_hi;
    feat[idx++] = (float)cnt_lo;

    // 7. Zero crossings of d1 (1)
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        float d1a = f[i+1] - f[i];
        float d1b = f[i+2] - f[i+1];
        if (d1a * d1b < 0) zc++;
    }
    feat[idx++] = (float)zc;

    // 8. Autocorrelation lags 1-4 (4)
    for (int lag = 1; lag <= 4; lag++) {
        float num = 0;
        for (int i = 0; i < 64 - lag; i++) num += (f[i] - mean) * (f[i+lag] - mean);
        feat[idx++] = num / (64.0f * (var + 1e-8f));
    }

    // 9. Goertzel at k=4,8,16 (3)
    for (int ki = 0; ki < 3; ki++) {
        int k = (ki == 0) ? 4 : (ki == 1 ? 8 : 16);
        float omega = 2 * 3.14159265358979323846f * k / 64.0f;
        float coeff = 2 * cosf(omega);
        float s1 = 0, s2 = 0;
        for (int n = 0; n < 64; n++) {
            float s0 = f[n] + coeff * s1 - s2;
            s2 = s1; s1 = s0;
        }
        float real = s1 - s2 * cosf(omega);
        float imag = s2 * sinf(omega);
        feat[idx++] = real*real + imag*imag;
    }
    // idx should be 211
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 211 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const float *p = (const float *)(hd + 5); // skip magic, n_feat, H, C, reserved
    const float *W1 = p; p += (long)n_feat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p; p += C;
    const float *mu = p; p += n_feat;
    const float *sd = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        // Standardize
        for (int j = 0; j < n_feat; j++) feat[j] = (feat[j] - mu[j]) / sd[j];
        // Hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < n_feat; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```