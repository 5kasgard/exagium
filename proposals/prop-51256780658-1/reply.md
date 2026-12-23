```hypothesis
Family: label-conv1d (tiny 1D CNN with global average pooling).
Why: Anomalies are local temporal patterns (spike, level-shift edge, frequency change) that a per-position linear model cannot capture jointly. A 1-layer conv with kernel 5 and 8 filters gives a 5-sample receptive field, enough to detect spikes and edges; global average pooling aggregates over the 64-step window for frequency shifts. Parameter count ~1k, inference ~3k FLOPs/record.
Failure signal: If dev accuracy ≤ label-linear, the anomalies are either too subtle for this receptive field or already linearly separable per position.
```
```python
"""label-conv1d: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization (lookup table) -> conv1d (F filters, kernel K, padding='same') -> ReLU -> global average pooling -> linear (C=2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Deterministic: seed=1, single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"F": 4, "K": 3, "lr": 3e-3, "epochs": 15},
    {"F": 4, "K": 5, "lr": 3e-3, "epochs": 15},
    {"F": 8, "K": 3, "lr": 3e-3, "epochs": 15},
    {"F": 8, "K": 5, "lr": 3e-3, "epochs": 15},
    {"F": 16, "K": 3, "lr": 1e-3, "epochs": 10},
    {"F": 16, "K": 5, "lr": 1e-3, "epochs": 10},
]
SEED = 1
L2 = 1e-4
BATCH = 64
PAD_MODE = "same"  # padding with zeros (normalized mean=0)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize_table(X):
    """X: (n, d) uint8. Returns table (d, 256) float32 of (x - mean)/std per position."""
    d = X.shape[1]
    table = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        if sd == 0:
            sd = 1.0
        table[j] = ((np.arange(256) - mu) / sd).astype(np.float32)
    return table

def apply_table(X, table):
    """X: (n, d) uint8 -> (n, d) float32 normalized."""
    n, d = X.shape
    out = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        out[:, j] = table[j, X[:, j]]
    return out

def conv1d_forward(x, W, b, K):
    """x: (n, d) float32, W: (F, K), b: (F). Returns (n, d, F) with same padding (zero)."""
    n, d = x.shape
    F = W.shape[0]
    pad = K // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for i in range(d):
            out[:, i, f] = (x_pad[:, i:i+K] @ W[f]) + b[f]
    return out

def conv1d_backward(x, grad_out, W, K):
    """grad_out: (n, d, F). Returns grad_x (n, d), grad_W (F, K), grad_b (F)."""
    n, d = x.shape
    F = W.shape[0]
    pad = K // 2
    x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')
    grad_x = np.zeros_like(x)
    grad_W = np.zeros_like(W)
    grad_b = np.zeros(F, dtype=np.float32)
    for f in range(F):
        grad_b[f] = grad_out[:, :, f].sum()
        for i in range(d):
            window = x_pad[:, i:i+K]
            grad_W[f] += (grad_out[:, i, f][:, None] * window).sum(axis=0)
            grad_x[:, i] += grad_out[:, i, f] @ W[f]
    return grad_x, grad_W, grad_b

def train_one(X_tr, y_tr, X_val, y_val, cfg, rng):
    n, d = X_tr.shape
    F, K, lr, epochs = cfg["F"], cfg["K"], cfg["lr"], cfg["epochs"]
    # Initialize
    W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(F, dtype=np.float32)
    W2 = (rng.uniform(-1, 1, (F, 2)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(2, dtype=np.float32)
    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_tr[idx]  # (b, d)
            y = y_tr[idx]
            # Forward
            h = conv1d_forward(x, W, b, K)          # (b, d, F)
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=1)                # (b, F)
            logits = pool @ W2 + b2                   # (b, 2)
            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(y)), y] -= 1.0
            grad_logits = (probs / len(y)).astype(np.float32)
            # Backward linear
            grad_pool = grad_logits @ W2.T            # (b, F)
            grad_W2 = pool.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            # Backward pooling
            grad_h_relu = grad_pool[:, None, :] / d   # (b, d, F)
            # Backward ReLU
            grad_h = grad_h_relu * (h > 0)
            # Backward conv
            grad_x, grad_W, grad_b = conv1d_backward(x, grad_h, W, K)
            grad_W += L2 * W
            # Adam update
            grads = [grad_W, grad_b, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        h = conv1d_forward(X_val, W, b, K)
        h_relu = np.maximum(h, 0)
        pool = h_relu.mean(axis=1)
        logits = pool @ W2 + b2
        pred = logits.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Normalization table on full training set (will be recomputed on full data after tuning)
    table_tr = normalize_table(X_tr)
    X_tr_n = apply_table(X_tr, table_tr)
    X_val_n = apply_table(X_val, table_tr)

    # Grid search
    best_cfg = None
    best_acc = -1
    best_params = None
    for cfg in GRID:
        params, acc = train_one(X_tr_n, y_tr, X_val_n, y_val, cfg, rng)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
    print(f"Best cfg: {best_cfg}, val_acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best_cfg
    table_full = normalize_table(X)
    X_full_n = apply_table(X, table_full)
    # Train for a few more epochs on full data (using same epochs as best_cfg)
    final_params, _ = train_one(X_full_n, y, X_full_n, y, best_cfg, rng)  # validation on same data just to get final params

    W, b, W2, b2 = final_params
    F, K = best_cfg["F"], best_cfg["K"]

    # Export weights.bin
    # Header: magic, d, F, K, C
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, F, K, C)
    # Normalization table: d * 256 float32
    norm_bytes = table_full.astype("<f4").tobytes()
    # Conv weights: F * K, conv bias: F
    conv_w_bytes = W.astype("<f4").tobytes()
    conv_b_bytes = b.astype("<f4").tobytes()
    # Linear weights: F * C, linear bias: C
    fc_w_bytes = W2.astype("<f4").tobytes()
    fc_b_bytes = b2.astype("<f4").tobytes()

    out = header + norm_bytes + conv_w_bytes + conv_b_bytes + fc_w_bytes + fc_b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434F4E56, d=64, F, K, C=2
 *   float32 norm_table[d][256]
 *   float32 conv_w[F][K]
 *   float32 conv_b[F]
 *   float32 fc_w[F][C]
 *   float32 fc_b[C]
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 256 * 4
        + (size_t)F * K * 4
        + (size_t)F * 4
        + (size_t)F * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *norm = (const float *)(hd + 5);
    const float *conv_w = norm + (size_t)d * 256;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            inorm[j] = norm[j * 256 + xi[j]];
        }
        // Conv1d with same padding (zero)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float bias = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) sum += inorm[idx] * w[kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```