```hypothesis
Family: label-conv1d. A tiny 1D CNN (4 filters, kernel 5, ReLU, global average pooling, linear) on normalized bytes.
Why: Anomalies are local (spikes) or spectral (frequency change, level shift). A small convolutional layer can detect these patterns with far fewer parameters than a full linear layer on 64 positions, and global pooling gives translation invariance. The model has only 34 float32 weights, so inference is extremely fast.
Failure signal: If dev accuracy is not above label-linear (≈0.95) or inference cost exceeds label-linear, the family does not justify its complexity.
```

```python
"""label-conv1d: tiny 1D CNN for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input (64) -> normalize to [-1,1] -> Conv1D(4 filters, kernel=5, stride=1, no padding) -> ReLU
-> GlobalAvgPool (4) -> Linear(2) -> logits.
Weights format (little-endian):
  magic(0x434E5631), d=64, C=2, F=4, K=5 (5 int32)
  conv_w[F,K] (20 float32), conv_b[F] (4 float32), fc_w[F,C] (8 float32), fc_b[C] (2 float32)
Training: Adam lr=0.01, batch=64, epochs=100 on first 80% of train.in; pick best epoch on last 20% (tuning split);
retrain on all 4000 samples for that many epochs.
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
BATCH = 64
MAX_EPOCHS = 100
VAL_FRACTION = 0.2  # last 20% for tuning split

# Architecture constants
D = 64
C = 2
F = 4
K = 5
POOL_LEN = D - K + 1  # 60

MAGIC = 0x434E5631  # 'CNV1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(x_uint8):
    """Convert uint8 [0,255] to float32 [-1,1]."""
    return (x_uint8.astype(np.float32) - 127.5) / 127.5


def forward_conv1d(x, w, b):
    """x: (N, D), w: (F, K), b: (F) -> (N, F, POOL_LEN) after ReLU."""
    N = x.shape[0]
    out = np.zeros((N, F, POOL_LEN), dtype=np.float32)
    for f in range(F):
        for p in range(POOL_LEN):
            out[:, f, p] = np.dot(x[:, p:p+K], w[f]) + b[f]
    return np.maximum(out, 0.0)


def forward_pool(h):
    """h: (N, F, POOL_LEN) -> (N, F) global average."""
    return h.mean(axis=2)


def forward_fc(h, w, b):
    """h: (N, F), w: (F, C), b: (C) -> (N, C) logits."""
    return h @ w + b


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of loss w.r.t logits, shape (N, C)."""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_loop(X, y, rng, epochs, val_split=None):
    """Train from scratch for given epochs. Returns params and optionally val acc history."""
    # Initialize params
    w_conv = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    b_conv = np.zeros(F, dtype=np.float32)
    w_fc = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    b_fc = np.zeros(C, dtype=np.float32)
    params = [w_conv, b_conv, w_fc, b_fc]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    N = X.shape[0]
    val_acc_history = []

    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]

            # Forward
            h = forward_conv1d(x, w_conv, b_conv)
            h_pool = forward_pool(h)
            logits = forward_fc(h_pool, w_fc, b_fc)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yy)  # (B, C)

            # Backprop through fc
            g_w_fc = h_pool.T @ g_logits
            g_b_fc = g_logits.sum(axis=0)
            g_h_pool = g_logits @ w_fc.T  # (B, F)

            # Backprop through pool (average)
            g_h = np.repeat(g_h_pool[:, :, np.newaxis], POOL_LEN, axis=2) / POOL_LEN  # (B, F, POOL_LEN)

            # Backprop through ReLU
            g_h[h <= 0] = 0.0

            # Backprop through conv
            g_w_conv = np.zeros_like(w_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for p in range(POOL_LEN):
                    g_w_conv[f] += np.dot(g_h[:, f, p], x[:, p:p+K])
                    g_b_conv[f] += g_h[:, f, p].sum()

            # Adam update
            grads = [g_w_conv, g_b_conv, g_w_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy if split provided
        if val_split is not None:
            val_X, val_y = val_split
            val_h = forward_conv1d(val_X, w_conv, b_conv)
            val_h_pool = forward_pool(val_h)
            val_logits = forward_fc(val_h_pool, w_fc, b_fc)
            val_acc_history.append(accuracy(val_logits, val_y))

    return params, val_acc_history


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Normalize once
    X = normalize(X_bytes)

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(n * (1 - VAL_FRACTION))
    train_X, train_y = X[:split], y[:split]
    val_X, val_y = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Phase 1: train on train split, validate on val split to pick best epoch
    print("Phase 1: tuning split training...", file=sys.stderr)
    params, val_acc = train_loop(train_X, train_y, rng, MAX_EPOCHS, val_split=(val_X, val_y))
    best_epoch = int(np.argmax(val_acc)) + 1  # 1-indexed
    print(f"Best epoch: {best_epoch}, val acc: {val_acc[best_epoch-1]:.4f}", file=sys.stderr)

    # Phase 2: retrain on all data for best_epoch epochs
    print("Phase 2: full training...", file=sys.stderr)
    rng = np.random.default_rng(SEED)  # reset seed for identical initialization
    final_params, _ = train_loop(X, y, rng, best_epoch, val_split=None)
    w_conv, b_conv, w_fc, b_fc = final_params

    # Write weights.bin
    out = struct.pack("<5i", MAGIC, D, C, F, K)
    out += w_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += w_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   magic(0x434E5631), d=64, C=2, F=4, K=5 (5 int32)
 *   conv_w[F,K] (20 float32), conv_b[F] (4 float32), fc_w[F,C] (8 float32), fc_b[C] (2 float32)
 * Compilation: gcc -O2 -std=c11 -ffp-contract=off -o infer infer.c -lm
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 4 || K != 5) { fprintf(stderr, "unexpected architecture constants\n"); return 3; }
    int pool_len = d - K + 1;  // 60
    size_t expected = 20 + (size_t)F*K + F + F*C + C;
    if (nw != 20 + (long)expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float h_pool[F];
    float logits[C];
    float conv_out[F];  // temporary for one position
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and compute conv1d + ReLU + global avg pool
        for (int f = 0; f < F; f++) h_pool[f] = 0.0f;

        for (int p_idx = 0; p_idx < pool_len; p_idx++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    float val = (xi[p_idx + kk] - 127.5f) / 127.5f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[f] = sum > 0.0f ? sum : 0.0f;
                h_pool[f] += conv_out[f];
            }
        }
        for (int f = 0; f < F; f++) h_pool[f] /= pool_len;

        // FC layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += h_pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```