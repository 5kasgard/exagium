```hypothesis
Family: statsmlp (statistical features + tiny MLP). Normal windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Hand-crafted statistics (mean, std, range, max 1st/2nd diff, half-window mean diff, autocorrelations at lags 1,2,4,8,16, zero-crossing rate, high-frequency energy) capture these distortions in 14 features. A 14→16→2 MLP (ReLU) on normalized features adds minimal inference cost (~300 FLOPs) while modeling non-linear interactions. Beats linear (which ignores temporal structure) and heavy CNNs. Failure: if features miss the anomaly signature or MLP overfits the 10% anomaly rate, dev accuracy ≤ 0.97.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori, not tuned on test)
HIDDEN = 16
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
VAL_FRACTION = 0.2  # last 20% for validation per card

MAGIC = 0x4D535453  # "STM S" little-endian: statsmlp

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255  ->  x = (byte/255)*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(x):  # x: (64,) float32 dequantized
    n = x.shape[0]
    mu = x.mean()
    xc = x - mu
    var = (xc * xc).mean()
    std = math.sqrt(var + 1e-8)
    feats = np.empty(14, dtype=np.float32)
    feats[0] = mu
    feats[1] = std
    feats[2] = x.max() - x.min()
    d1 = np.diff(x)
    feats[3] = np.abs(d1).max()
    d2 = np.diff(d1)
    feats[4] = np.abs(d2).max()
    half = n // 2
    feats[5] = x[:half].mean() - x[half:].mean()
    # autocorrelations
    denom = (xc * xc).sum()
    for idx, lag in enumerate([1, 2, 4, 8, 16]):
        if lag < n:
            num = (xc[:-lag] * xc[lag:]).sum()
            feats[6 + idx] = num / (denom + 1e-8)
        else:
            feats[6 + idx] = 0.0
    # zero-crossing rate of centered signal
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    feats[11] = zc / (n - 1)
    # high-frequency energy ratio: sum(d1^2) / sum(x^2)
    feats[12] = (d1 * d1).sum() / (x * x).sum() if (x * x).sum() > 0 else 0.0
    # curvature energy: sum(d2^2)
    feats[13] = (d2 * d2).sum()
    return feats

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs.astype(np.float32) / len(y)

def mlp_forward(feats, W1, b1, W2, b2):
    # feats: (B, 14)
    h = feats @ W1 + b1
    h = np.maximum(h, 0.0, dtype=np.float32)
    logits = h @ W2 + b2
    return logits, h

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Dequantize all
    X = np.stack([dequantize(X_bytes[i]) for i in range(n)])
    # Extract features
    F = np.stack([extract_features(X[i]) for i in range(n)]).astype(np.float32)

    # Split: last 20% for validation
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    idx = np.arange(n)
    F_train, F_val = F[idx[:train_size]], F[idx[train_size:]]
    y_train, y_val = y[idx[:train_size]], y[idx[train_size:]]

    # Normalize features on training set
    f_mean = F_train.mean(axis=0).astype(np.float32)
    f_std = F_train.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    F_train_n = (F_train - f_mean) / f_std
    F_val_n = (F_val - f_mean) / f_std

    # Initialize MLP
    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / 14), (14, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, 2))).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    params = [W1, b1, W2, b2]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    best_val_loss = float('inf')
    best_params = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx_batch = order[s:s + BATCH]
            feats_b = F_train_n[idx_batch]
            y_b = y_train[idx_batch]

            logits, h = mlp_forward(feats_b, W1, b1, W2, b2)
            g = softmax_cross_entropy_grad(logits, y_b)

            # Backprop
            # Output layer
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            # Hidden layer
            gh = g @ W2.T
            gh[h == 0] = 0.0  # ReLU mask
            grad_W1 = feats_b.T @ gh + L2 * W1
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

        # Validation loss
        logits_val, _ = mlp_forward(F_val_n, W1, b1, W2, b2)
        max_l = logits_val.max(axis=1, keepdims=True)
        exp_l = np.exp(logits_val - max_l)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        val_loss = -np.log(probs[np.arange(val_size), y_val] + 1e-12).mean()

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full dataset for best_epoch + 1 epochs
    F_full_n = (F - f_mean) / f_std
    W1, b1, W2, b2 = [p.copy() for p in best_params]
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            feats_b = F_full_n[idx_batch]
            y_b = y[idx_batch]
            logits, h = mlp_forward(feats_b, W1, b1, W2, b2)
            g = softmax_cross_entropy_grad(logits, y_b)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h == 0] = 0.0
            grad_W1 = feats_b.T @ gh + L2 * W1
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

    # Pack weights.bin
    # Layout: magic, n_features, n_hidden, n_classes,
    # f_mean[14], f_std[14], W1[14*16], b1[16], W2[16*2], b2[2] (all float32)
    out = struct.pack("<4i", MAGIC, 14, HIDDEN, 2)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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

// Dequantize: byte -> (byte/255)*8 - 4
static inline float dequant(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

// Compute 14 features from 64-byte window (already dequantized to float x[64])
static void compute_features(const float *x, float *feats) {
    const int n = 64;
    float mu = 0.0f;
    for (int i = 0; i < n; i++) mu += x[i];
    mu /= n;

    float var = 0.0f, xmin = x[0], xmax = x[0];
    for (int i = 0; i < n; i++) {
        float xc = x[i] - mu;
        var += xc * xc;
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    var /= n;
    float std = sqrtf(var + 1e-8f);

    feats[0] = mu;
    feats[1] = std;
    feats[2] = xmax - xmin;

    // first and second differences
    float d1[63], d2[62];
    float max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i+1] - x[i];
        float ad = fabsf(d1[i]);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    feats[3] = max_abs_d1;

    float max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        float ad = fabsf(d2[i]);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    feats[4] = max_abs_d2;

    // half-window mean diff
    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += x[i];
    for (int i = 32; i < 64; i++) sum_second += x[i];
    feats[5] = (sum_first - sum_second) / 32.0f;

    // autocorrelations at lags 1,2,4,8,16
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mu;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    denom += 1e-8f;

    int lags[5] = {1, 2, 4, 8, 16};
    for (int li = 0; li < 5; li++) {
        int lag = lags[li];
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += xc[i] * xc[i + lag];
        feats[6 + li] = num / denom;
    }

    // zero-crossing rate of centered signal
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0.0f) zc++;
    feats[11] = zc / 63.0f;

    // high-frequency energy ratio: sum(d1^2) / sum(x^2)
    float sum_d1_sq = 0.0f, sum_x_sq = 0.0f;
    for (int i = 0; i < 63; i++) sum_d1_sq += d1[i] * d1[i];
    for (int i = 0; i < 64; i++) sum_x_sq += x[i] * x[i];
    feats[12] = (sum_x_sq > 0.0f) ? (sum_d1_sq / sum_x_sq) : 0.0f;

    // curvature energy: sum(d2^2)
    float sum_d2_sq = 0.0f;
    for (int i = 0; i < 62; i++) sum_d2_sq += d2[i] * d2[i];
    feats[13] = sum_d2_sq;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4D535453) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 14 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: 16 + 4*(14+14+14*16+16+16*2+2) = 16 + 4*(28+224+16+32+2) = 16 + 4*302 = 1224
    if (nw != 1224) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + 14;
    const float *W1 = f_std + 14;
    const float *b1 = W1 + 14 * 16;
    const float *W2 = b1 + 16;
    const float *b2 = W2 + 16 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], feat_n[14], hidden[16], logits[2];
    float xf[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) xf[j] = dequant(xi[j]);
        compute_features(xf, feat);
        for (int j = 0; j < 14; j++) feat_n[j] = (feat[j] - f_mean[j]) / f_std[j];

        // Hidden layer: ReLU(feat_n @ W1 + b1)
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 14; j++) sum += feat_n[j] * W1[j * 16 + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden[h] * W2[h * 2 + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```