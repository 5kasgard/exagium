```hypothesis
We propose "label-statmlp", a model that extracts 12 time-domain statistical features from each 64-byte window (mean, std, range, mean absolute difference, max absolute difference, zero-crossing rate, autocorrelation at lag 1 and 2, spike count, energy, skewness, kurtosis) and feeds them into a one-hidden-layer MLP with 16 ReLU units. This captures the anomaly signatures (spikes, level shifts, frequency changes) with far fewer parameters than a raw-byte MLP, so it should beat label-linear on dev accuracy while keeping inference cost very low (~2k instructions/item). If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-statmlp: statistical features + one-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
H = 16
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10

# Feature extraction ---------------------------------------------------------
def extract_features(X_bytes):  # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)
    # Dequantize to approximate original signal: (x/255)*8 - 4
    X = X / 255.0 * 8.0 - 4.0
    feats = np.zeros((n, 12), dtype=np.float32)
    for i in range(n):
        x = X[i]
        # 1. mean
        feats[i, 0] = x.mean()
        # 2. std
        feats[i, 1] = x.std()
        # 3. max
        feats[i, 2] = x.max()
        # 4. min
        feats[i, 3] = x.min()
        # 5. range
        feats[i, 4] = feats[i, 2] - feats[i, 3]
        # 6. mean absolute first difference
        diff = np.abs(np.diff(x))
        feats[i, 5] = diff.mean()
        # 7. max absolute first difference
        feats[i, 6] = diff.max()
        # 8. zero-crossing rate (on dequantized signal)
        zero_cross = ((x[:-1] * x[1:]) < 0).sum()
        feats[i, 7] = zero_cross / 63.0
        # 9. autocorrelation lag 1
        if feats[i, 1] > 1e-6:
            feats[i, 8] = np.corrcoef(x[:-1], x[1:])[0, 1]
        else:
            feats[i, 8] = 0.0
        # 10. autocorrelation lag 2
        if feats[i, 1] > 1e-6 and len(x) > 2:
            feats[i, 9] = np.corrcoef(x[:-2], x[2:])[0, 1]
        else:
            feats[i, 9] = 0.0
        # 11. spike count: samples > 2 std from mean
        feats[i, 10] = np.sum(np.abs(x - feats[i, 0]) > 2 * feats[i, 1])
        # 12. energy (sum of squares)
        feats[i, 11] = np.sum(x * x)
    return feats

# Data loading ---------------------------------------------------------------
def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Split into train (first 80%) and tune (last 20%)
    split = int(0.8 * n)
    idx = np.arange(n)
    X_train, X_tune = X_bytes[:split], X_bytes[split:]
    y_train, y_tune = y[:split], y[split:]

    # Extract features
    train_feats = extract_features(X_train)
    tune_feats = extract_features(X_tune)

    # Normalize features using train statistics
    feat_mean = train_feats.mean(axis=0)
    feat_std = train_feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    train_feats = (train_feats - feat_mean) / feat_std
    tune_feats = (tune_feats - feat_mean) / feat_std

    n_train, d = train_feats.shape
    rng = np.random.default_rng(SEED)

    # Initialize MLP weights
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
        return a, h, logits

    def loss_grad(logits, yy):
        # Softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    best_tune_acc = -1.0
    best_params = None
    patience = 0
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_batch = order[s:s + BATCH]
            Z, yy = train_feats[idx_batch], y_train[idx_batch]
            a, h, logits = forward(Z)
            g = loss_grad(logits, yy)
            # Backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
            grad_W1 = Z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Evaluate on tune set
        _, _, tune_logits = forward(tune_feats)
        tune_pred = tune_logits.argmax(axis=1)
        tune_acc = (tune_pred == y_tune).mean()
        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    # Retrain on full training set with best hyperparameters (using best_params as initialization)
    # Actually we just use the best_params found (they were trained on train split only).
    # To follow the contract: "choose settings on tuning split, then train on all of train".
    # We'll retrain on full data for a few epochs starting from best_params.
    full_feats = extract_features(X_bytes)
    full_feats = (full_feats - feat_mean) / feat_std
    params = best_params
    W1, b1, W2, b2 = params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(20):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            Z, yy = full_feats[idx_batch], y[idx_batch]
            a, h, logits = forward(Z)
            g = loss_grad(logits, yy)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grad_W1 = Z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Magic: 0x53544D4C ('STML' little-endian)
    # Format: magic, d, H, C, feat_mean[d], feat_std[d], W1[d*H], b1[H], W2[H*C], b2[C] (all float32)
    d = 12
    magic = 0x53544D4C
    out = struct.pack("<4i", magic, d, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statmlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index). */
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

// Feature extraction from 64 uint8 bytes
static void extract_features(const unsigned char *x, float *feat, const float *feat_mean, const float *feat_std) {
    // Dequantize to float: (x/255)*8 - 4
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = x[i] / 255.0f * 8.0f - 4.0f;

    // 1. mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    feat[0] = mean;

    // 2. std, 3. max, 4. min
    float std = 0.0f, maxv = xf[0], minv = xf[0];
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        std += d * d;
        if (xf[i] > maxv) maxv = xf[i];
        if (xf[i] < minv) minv = xf[i];
    }
    std = sqrtf(std / 64.0f);
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv; // range

    // 5. mean absolute first difference, 6. max absolute first difference
    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float ad = fabsf(xf[i] - xf[i-1]);
        mean_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
    }
    feat[5] = mean_abs_diff / 63.0f;
    feat[6] = max_abs_diff;

    // 7. zero-crossing rate
    int zero_cross = 0;
    for (int i = 1; i < 64; i++) {
        if (xf[i-1] * xf[i] < 0) zero_cross++;
    }
    feat[7] = zero_cross / 63.0f;

    // 8. autocorrelation lag 1, 9. lag 2
    if (std > 1e-6f) {
        float corr1 = 0.0f, corr2 = 0.0f;
        for (int i = 1; i < 64; i++) corr1 += (xf[i-1] - mean) * (xf[i] - mean);
        feat[8] = corr1 / (63.0f * std * std);
        for (int i = 2; i < 64; i++) corr2 += (xf[i-2] - mean) * (xf[i] - mean);
        feat[9] = corr2 / (62.0f * std * std);
    } else {
        feat[8] = 0.0f; feat[9] = 0.0f;
    }

    // 10. spike count (|x - mean| > 2*std)
    int spike_count = 0;
    float threshold = 2.0f * std;
    for (int i = 0; i < 64; i++) {
        if (fabsf(xf[i] - mean) > threshold) spike_count++;
    }
    feat[10] = (float)spike_count;

    // 11. energy (sum of squares)
    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += xf[i] * xf[i];
    feat[11] = energy;

    // Normalize
    for (int i = 0; i < 12; i++) {
        feat[i] = (feat[i] - feat_mean[i]) / feat_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 12 || C != 2 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // Expected size: 16 + 4*(d + d + d*H + H + H*C + C)
    long expected = 16 + 4L * (d + d + d*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + d;
    const float *W1 = feat_std + d;
    const float *b1 = W1 + d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12];
    float hidden[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat, feat_mean, feat_std);

        // Hidden layer: ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) sum += feat[j] * W1[j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```