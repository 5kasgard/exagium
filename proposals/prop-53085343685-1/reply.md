```hypothesis
The anomaly types (spike, level shift, frequency change) exhibit local and global temporal patterns that a linear per-position model cannot fully capture. A tiny 1D convolutional network with byte embeddings (8-dim), kernel size 3, 16 filters, ReLU, global max pooling, and a linear head introduces shift-invariant non-linear feature extraction with only ~2.5K parameters. It should beat label-linear on dev accuracy while keeping inference cost low (~50K ops/item). Failure would be if dev accuracy ≤ label-linear or instructions/item > 2x label-linear.
```

```python
"""label-conv1d: tiny 1D conv net for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (256x8) -> conv1d (16 filters, kernel 3, padding 1) -> ReLU -> global max pool -> linear (2 classes).
Deterministic (seed 1), single thread, Adam, L2, early-stop on last 20% tuning split, then retrain on all data."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen via tuning split offline)
SEED = 1
E = 8          # embedding dim
K = 3          # kernel size
F = 16         # number of filters
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng):
    # embedding: 256 x E
    embed = rng.uniform(-math.sqrt(3.0/E), math.sqrt(3.0/E), (256, E)).astype(np.float32)
    # conv_weight: F x E x K
    fan_in, fan_out = E * K, F
    lim = math.sqrt(6.0 / (fan_in + fan_out))
    conv_w = rng.uniform(-lim, lim, (F, E, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # fc_weight: F x 2, fc_bias: 2
    lim2 = math.sqrt(6.0 / (F + 2))
    fc_w = rng.uniform(-lim2, lim2, (F, 2)).astype(np.float32)
    fc_b = np.zeros(2, np.float32)
    return [embed, conv_w, conv_b, fc_w, fc_b]


def forward(params, X_bytes, training=True):
    embed, conv_w, conv_b, fc_w, fc_b = params
    N = X_bytes.shape[0]
    # Embedding lookup: (N, 64, E)
    X_emb = embed[X_bytes]  # (N, 64, E)
    # Pad for conv1d padding=1 (zeros on both sides)
    X_pad = np.pad(X_emb, ((0,0),(1,1),(0,0)), mode='constant')  # (N, 66, E)
    # Conv1d: output (N, 64, F)
    conv_out = np.zeros((N, 64, F), np.float32)
    for f in range(F):
        conv_out[:, :, f] = conv_b[f]
        for k in range(K):
            # slice at offset k: (N, 64, E)
            sl = X_pad[:, k:k+64, :]
            conv_out[:, :, f] += np.sum(sl * conv_w[f, :, k], axis=2)
    # ReLU
    relu_out = np.maximum(conv_out, 0.0)
    # Global max pool over time (axis=1) -> (N, F)
    pool_out = np.max(relu_out, axis=1)
    # Linear
    logits = pool_out @ fc_w + fc_b  # (N, 2)
    return logits, (X_emb, X_pad, conv_out, relu_out, pool_out)


def loss_and_grad(params, cache, X_bytes, y):
    embed, conv_w, conv_b, fc_w, fc_b = params
    X_emb, X_pad, conv_out, relu_out, pool_out = cache
    N = X_bytes.shape[0]
    # Softmax cross-entropy gradient
    logits = pool_out @ fc_w + fc_b
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N  # (N, 2)
    # Gradients
    grad_fc_w = pool_out.T @ probs  # (F, 2)
    grad_fc_b = np.sum(probs, axis=0)  # (2,)
    # Backprop to pool_out
    grad_pool = probs @ fc_w.T  # (N, F)
    # Backprop through max pool: route gradient to max positions
    grad_relu = np.zeros_like(relu_out)
    for f in range(F):
        max_idx = np.argmax(relu_out[:, :, f], axis=1)  # (N,)
        grad_relu[np.arange(N), max_idx, f] = grad_pool[:, f]
    # Backprop through ReLU
    grad_conv = grad_relu * (conv_out > 0)
    # Backprop through conv
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = np.zeros_like(conv_b)
    grad_X_pad = np.zeros_like(X_pad)
    for f in range(F):
        grad_conv_b[f] = np.sum(grad_conv[:, :, f])
        for k in range(K):
            sl = X_pad[:, k:k+64, :]  # (N, 64, E)
            grad_conv_w[f, :, k] = np.sum(grad_conv[:, :, f, np.newaxis] * sl, axis=(0,1))
            grad_X_pad[:, k:k+64, :] += grad_conv[:, :, f, np.newaxis] * conv_w[f, :, k]
    # Remove padding
    grad_X_emb = grad_X_pad[:, 1:65, :]  # (N, 64, E)
    # Backprop through embedding (accumulate per byte value)
    grad_embed = np.zeros_like(embed)
    for b in range(256):
        mask = (X_bytes == b)  # (N, 64)
        if np.any(mask):
            grad_embed[b] = np.sum(grad_X_emb[mask], axis=0)
    # L2 regularization
    for p, gp in zip(params, [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]):
        gp += L2 * p
    return [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]


def accuracy(params, X_bytes, y):
    logits, _ = forward(params, X_bytes, training=False)
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)


def train_loop(params, X_tr, y_tr, X_val, y_val, rng):
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    n_tr = X_tr.shape[0]
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(params, Xb)
            grads = loss_and_grad(params, cache, Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        if X_val is not None:
            val_acc = accuracy(params, X_val, y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_params = [p.copy() for p in params]
    if best_params is not None:
        return best_params, best_epoch
    return params, MAX_EPOCHS - 1


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    # First training on 80% to pick best epoch
    params = init_params(rng)
    best_params, best_epoch = train_loop(params, X_tr, y_tr, X_val, y_val, rng)
    # Retrain on all data for best_epoch+1 epochs
    rng = np.random.default_rng(SEED)  # reset for identical initialization
    params = init_params(rng)
    # Train on full data for best_epoch+1 epochs (no validation)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(params, Xb)
            grads = loss_and_grad(params, cache, Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Export weights
    embed, conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<6i", magic, d, E, K, F, C)
    out = header
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || E != 8 || K != 3 || F != 16 || C != 2) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    long expected = 24L + 4L * (256L * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = embed + xi[t] * E;
            memcpy(emb + t * E, e, E * sizeof(float));
        }

        // Conv1d with padding=1 (zero pad)
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int t = 0; t < 64; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - 1;  // -1, 0, 1
                    if (src >= 0 && src < 64) {
                        for (int e = 0; e < E; e++) {
                            sum += emb[src * E + e] * conv_w[((long)f * E + e) * K + kk];
                        }
                    }
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU fused
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];  // t=0
            for (int t = 1; t < 64; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pool_out[f] = m;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) {
                s += pool_out[f] * fc_w[f * C + c];
            }
            logits[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```