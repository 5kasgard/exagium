```hypothesis
Family: label-tcn (Temporal Convolutional Network). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-step sequences. A 1D CNN with shared filters across time captures these better than per-position linear weights. Global max-pooling gives translation invariance. Expect >5% accuracy gain over label-linear; if dev accuracy <= label-linear, the hypothesis fails.
```
```python
"""label-tcn: 1D CNN with global max-pooling for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D (F filters, kernel K, ReLU) -> global max pool -> linear (2 classes).
Hyperparameters chosen on last 20% of train.in (validation), then retrained on all train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
MAX_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000

# Hyperparameter grid for validation
GRID = [
    {"F": 8, "K": 3},
    {"F": 16, "K": 3},
    {"F": 16, "K": 5},
    {"F": 32, "K": 3},
    {"F": 32, "K": 5},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize_per_position(X, means=None, stds=None):
    """X: (n, d) uint8 -> (n, d) float32 normalized. Returns (Z, means, stds)."""
    n, d = X.shape
    if means is None:
        means = X.mean(axis=0).astype(np.float32)
        stds = X.std(axis=0).astype(np.float32)
        stds[stds == 0] = 1.0
    Z = (X.astype(np.float32) - means) / stds
    return Z, means, stds

def conv1d_forward(Z, W, b):
    """Z: (n, d), W: (F, K), b: (F,) -> (n, d, F) with same padding (pad K//2)."""
    n, d = Z.shape
    F, K = W.shape
    pad = K // 2
    Zp = np.pad(Z, ((0,0), (pad, pad)), mode='constant')
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += Zp[:, k:k+d] * W[f, k]
        out[:, :, f] += b[f]
    return np.maximum(out, 0)  # ReLU

def max_pool_forward(H):
    """H: (n, d, F) -> (n, F) global max over d."""
    return H.max(axis=1)

def linear_forward(X, W, b):
    return X @ W + b

def softmax_crossentropy_grad(logits, y):
    """logits: (n, C), y: (n,) int. Returns grad (n, C)."""
    n, C = logits.shape
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def train_model(Z_train, y_train, Z_val, y_val, F, K, C, epochs, rng):
    d = Z_train.shape[1]
    # Init
    W1 = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z_train.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = epochs * steps_per_epoch
    best_val_acc = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_train[idx], y_train[idx]
            # Forward
            H = conv1d_forward(z, W1, b1)  # (b, d, F)
            P = max_pool_forward(H)         # (b, F)
            logits = linear_forward(P, W2, b2)  # (b, C)
            # Loss grad
            g = softmax_crossentropy_grad(logits, yy)  # (b, C)
            # Backprop linear
            grad_W2 = P.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gP = g @ W2.T  # (b, F)
            # Backprop max pool: route gradient to max positions
            # We need to know which positions were max. Recompute forward with indices.
            # For simplicity, we'll compute max indices during forward.
            # Let's redo forward with indices.
            # Actually, we can compute max indices here:
            H_val = H
            max_idx = H_val.argmax(axis=1)  # (b, F)
            gH = np.zeros_like(H_val)
            for i in range(len(idx)):
                for f in range(F):
                    gH[i, max_idx[i, f], f] = gP[i, f]
            # Backprop ReLU
            gH = gH * (H_val > 0)
            # Backprop conv1d
            # gH: (b, d, F), z: (b, d)
            grad_W1 = np.zeros_like(W1)
            grad_b1 = np.zeros_like(b1)
            pad = K // 2
            Zp = np.pad(z, ((0,0), (pad, pad)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_W1[f, k] = (gH[:, :, f] * Zp[:, k:k+d]).sum() + L2 * W1[f, k]
                grad_b1[f] = gH[:, :, f].sum()
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # Validation accuracy
        H_val = conv1d_forward(Z_val, W1, b1)
        P_val = max_pool_forward(H_val)
        logits_val = linear_forward(P_val, W2, b2)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    # Split: last 20% for validation
    n_val = n // 5
    n_train = n - n_val
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]
    # Normalize per position using training set stats
    Z_train, means, stds = normalize_per_position(X_train)
    Z_val, _, _ = normalize_per_position(X_val, means, stds)
    rng = np.random.default_rng(SEED)
    best_config = None
    best_val_acc = -1
    best_params = None
    for cfg in GRID:
        F, K = cfg["F"], cfg["K"]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n_train))
        params, val_acc = train_model(Z_train, y_train, Z_val, y_val, F, K, C, epochs, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_config = cfg
            best_params = params
    # Retrain on full train set with best config
    F, K = best_config["F"], best_config["K"]
    Z_full, means_full, stds_full = normalize_per_position(X)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    rng = np.random.default_rng(SEED)
    params, _ = train_model(Z_full, y, Z_full, y, F, K, C, epochs, rng)
    W1, b1, W2, b2 = params
    # Export weights
    # Magic: 0x54434E31 ('TCN1')
    # Int32: d, F, K, C
    # Float32: means[d], stds[d]
    # Float32: W1[F][K], b1[F]
    # Float32: W2[F][C], b2[C]
    out = struct.pack("<5i", 0x54434E31, d, F, K, C)
    out += means_full.astype("<f4").tobytes()
    out += stds_full.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> Conv1D (F filters, kernel K, ReLU) -> global max pool -> linear (2 classes).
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *means = (const float *)(hd + 5);
    const float *stds = means + d;
    const float *W1 = stds + d;
    const float *b1 = W1 + (long)F * K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            znorm[j] = (xi[j] - means[j]) / stds[j];
        }
        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W1 + (long)f * K;
            float bias = b1[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) sum += znorm[idx] * w[kk];
                }
                conv_out[(long)j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[(long)j * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W2[(long)f * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```