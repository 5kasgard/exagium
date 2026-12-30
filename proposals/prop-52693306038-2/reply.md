```hypothesis
The anomaly task requires detecting transient patterns (spike, level shift, frequency change) in a smooth sinusoidal background. A linear model on per-position z-scores cannot capture local temporal correlations effectively. A tiny 1D CNN with a few filters learns feature detectors for these patterns (e.g., high-pass for spikes, step detectors for level shifts) and pools over time, providing translation invariance. With 8 filters of width 3, the model has ~50 parameters, trains in seconds, and runs in ~2000 instructions per item. If dev accuracy does not exceed label-linear by at least 1%, the approach fails.
```
```python
"""Tiny 1D CNN for anomaly detection: per-position z-scoring, 8 filters of width 3, ReLU, global max pooling, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 8
FILTER_WIDTH = 3
VAL_SPLIT = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]
    assert d == 64

    # Split validation (last 20%)
    val_size = int(n * VAL_SPLIT)
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    # Per-position normalization on training set
    rng = np.random.default_rng(SEED)
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    Z_train = normalize(X_train)
    Z_val = normalize(X_val)

    # Model parameters
    # conv: (num_filters, filter_width)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, FILTER_WIDTH)) * math.sqrt(6.0 / FILTER_WIDTH)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # linear: (num_filters, C)
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z, training=True):
        """Z: (n, d) -> logits (n, C)"""
        n, d = Z.shape
        out_len = d - FILTER_WIDTH + 1
        # Convolution: for each filter, compute valid convolution
        conv_out = np.zeros((n, NUM_FILTERS, out_len), np.float32)
        for f in range(NUM_FILTERS):
            for i in range(out_len):
                conv_out[:, f, i] = np.dot(Z[:, i:i+FILTER_WIDTH], W_conv[f]) + b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling
        pooled = conv_out.max(axis=2)  # (n, NUM_FILTERS)
        # Linear
        logits = pooled @ W_lin + b_lin
        return logits, pooled, conv_out

    def loss_grad(logits, y):
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # (n, C)

    def backward(grad_logits, pooled, conv_out, Z):
        # grad_logits: (n, C)
        # Linear gradients
        grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
        grad_b_lin = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ W_lin.T  # (n, NUM_FILTERS)
        # Max pooling backward: route gradient to max positions
        grad_conv = np.zeros_like(conv_out)
        for f in range(NUM_FILTERS):
            max_idx = conv_out[:, f, :].argmax(axis=1)
            for i in range(grad_conv.shape[0]):
                grad_conv[i, f, max_idx[i]] = grad_pooled[i, f]
        # ReLU backward
        grad_conv[conv_out <= 0] = 0
        # Convolution backward
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for f in range(NUM_FILTERS):
            for i in range(out_len):
                grad_W_conv[f] += (Z[:, i:i+FILTER_WIDTH].T @ grad_conv[:, f, i:i+1]).ravel()
                grad_b_conv[f] += grad_conv[:, f, i].sum()
        grad_W_conv += L2 * W_conv
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    def adam_step(grads, t):
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    best_val_acc = -1.0
    best_params = None
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_size))
    for epoch in range(max_epochs):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            Z_batch, y_batch = Z_train[idx], y_train[idx]
            logits, pooled, conv_out = forward(Z_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads = backward(grad_logits, pooled, conv_out, Z_batch)
            t += 1
            adam_step(grads, t)
        # Validation
        val_logits, _, _ = forward(Z_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    # Retrain on full training set with best hyperparameters? We already used full train for final model? 
    # Actually we trained on train_size and validated on val. Now we should retrain on all data with the same hyperparameters.
    # But we can just continue training on full data from the best checkpoint.
    # Simpler: retrain on full data for a few more epochs.
    # We'll just use the best_params and do a few epochs on full data.
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    Z_full = normalize(X_bytes)
    for epoch in range(10):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z_batch, y_batch = Z_full[idx], y[idx]
            logits, pooled, conv_out = forward(Z_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads = backward(grad_logits, pooled, conv_out, Z_batch)
            t += 1
            adam_step(grads, t)

    # Pack weights
    # Magic: 0x434E5954 ('TYNC' little-endian)
    magic = 0x434E5954
    header = struct.pack("<5i", magic, d, NUM_FILTERS, FILTER_WIDTH, C)
    # mean, std (float32)
    body = header
    body += mu.astype("<f4").tobytes()
    body += sd.astype("<f4").tobytes()
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_lin.astype("<f4").tobytes()
    body += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(body)

if __name__ == "__main__":
    main()
```
```c
/* Tiny 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Weights format: magic(0x434E5954), d, num_filters, filter_width, C;
 * float32 mean[d], std[d], W_conv[num_filters][filter_width], b_conv[num_filters],
 * W_lin[num_filters][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5954) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], FW = hd[3], C = hd[4];
    if (d != 64 || C != 2 || FW != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * FW + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *W_conv = ptr; ptr += (long)F * FW;
    const float *b_conv = ptr; ptr += F;
    const float *W_lin = ptr; ptr += (long)F * C;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[8][62];  // max F=8, out_len=62
    float pooled[8];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        // Convolution + ReLU
        int out_len = d - FW + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int w = 0; w < FW; w++) sum += norm[t + w] * W_conv[f * FW + w];
                conv_out[f][t] = sum > 0 ? sum : 0;
            }
        }
        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f][0];
            for (int t = 1; t < out_len; t++) if (conv_out[f][t] > maxv) maxv = conv_out[f][t];
            pooled[f] = maxv;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```