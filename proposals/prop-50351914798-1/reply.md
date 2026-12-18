```hypothesis
Family: label-conv1d – a 1D convolutional network with shared byte embeddings, positional embeddings, a single convolutional layer (kernel 3, 16 filters, ReLU), global max pooling, and a linear classifier.
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small 1D convolution can detect them better than a purely position-wise linear model. Shared embeddings reduce parameters and capture similar quantized values across positions, while positional embeddings retain phase information of the sinusoid.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute) or inference cost per item exceeds 2× label-linear, the family is not justified.
```

```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Architecture: byte embedding (256 x E) + positional embedding (64 x E) -> Conv1d (K, F, ReLU) -> GlobalMaxPool -> Linear (2).
Hyperparameters (E, K, F, lr, epochs) chosen on last 20% of train.in (validation), then retrained on all train.in.
Weights file format (little-endian):
  magic: 0x434F4E56 ('CONV')
  int32: d (64), E, K, F, C (2)
  float32: byte_emb[256*E], pos_emb[64*E], conv_w[F*E*K], conv_b[F], fc_w[C*F], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
VAL_FRACTION = 0.2
# Hyperparameter grid for validation
GRID = [
    {"E": 8, "K": 3, "F": 16, "lr": 3e-3, "epochs": 30},
    {"E": 16, "K": 3, "F": 16, "lr": 3e-3, "epochs": 30},
    {"E": 16, "K": 5, "F": 16, "lr": 3e-3, "epochs": 30},
    {"E": 16, "K": 3, "F": 32, "lr": 3e-3, "epochs": 30},
]
BATCH = 64
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def forward(X, params, training=True):
    # X: (B, d) uint8
    byte_emb, pos_emb, conv_w, conv_b, fc_w, fc_b = params
    B, d = X.shape
    E = byte_emb.shape[1]
    # Embedding + positional
    seq = byte_emb[X] + pos_emb[None, :, :]  # (B, d, E)
    # Conv1d with padding='same' (zero pad)
    K = conv_w.shape[2]
    pad = K // 2
    seq_pad = np.pad(seq, ((0,0),(pad,pad),(0,0)), mode='constant')
    # im2col
    cols = np.lib.stride_tricks.sliding_window_view(seq_pad, (K, E), axis=(1,2))  # (B, d, K, E)
    cols = cols.reshape(B, d, K*E)
    # (B, d, K*E) @ (K*E, F) -> (B, d, F)
    conv_out = cols @ conv_w.reshape(K*E, -1) + conv_b
    # ReLU
    conv_out = np.maximum(conv_out, 0)
    # Global max pool over d
    pooled = conv_out.max(axis=1)  # (B, F)
    # Linear
    logits = pooled @ fc_w.T + fc_b  # (B, C)
    return logits, (seq, cols, conv_out, pooled)

def backward(grad_logits, cache, params, X):
    byte_emb, pos_emb, conv_w, conv_b, fc_w, fc_b = params
    seq, cols, conv_out, pooled = cache
    B, d = X.shape
    E = byte_emb.shape[1]
    K = conv_w.shape[2]
    F = conv_w.shape[0]
    C = fc_w.shape[0]
    # Linear grad
    grad_fc_w = grad_logits.T @ pooled  # (C, F)
    grad_fc_b = grad_logits.sum(axis=0)  # (C,)
    grad_pooled = grad_logits @ fc_w  # (B, F)
    # Max pool grad: route gradient to max positions
    max_mask = (conv_out == pooled[:, None, :])  # (B, d, F)
    # If multiple max, split gradient? We'll give full gradient to all max positions (approx).
    grad_conv_out = np.zeros_like(conv_out)
    for b in range(B):
        for f in range(F):
            idx = np.where(max_mask[b, :, f])[0]
            if len(idx) > 0:
                grad_conv_out[b, idx, f] = grad_pooled[b, f] / len(idx)
    # ReLU grad
    grad_conv_out *= (conv_out > 0)
    # Conv grad
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = grad_conv_out.sum(axis=(0,1))  # (F,)
    # cols grad: (B, d, K*E)
    grad_cols = grad_conv_out @ conv_w.reshape(F, K*E).T  # (B, d, K*E)
    # Accumulate to conv_w
    for b in range(B):
        for i in range(d):
            grad_conv_w += np.outer(grad_conv_out[b, i], cols[b, i]).reshape(F, E, K)
    # Embedding grad
    grad_seq = np.zeros_like(seq)
    # cols is view of seq_pad, so we need to scatter grad_cols back to seq_pad
    seq_pad_shape = (B, d + 2*(K//2), E)
    grad_seq_pad = np.zeros(seq_pad_shape, dtype=np.float32)
    grad_cols_reshaped = grad_cols.reshape(B, d, K, E)
    for b in range(B):
        for i in range(d):
            grad_seq_pad[b, i:i+K] += grad_cols_reshaped[b, i]
    # Remove padding
    pad = K // 2
    grad_seq = grad_seq_pad[:, pad:pad+d]
    # byte_emb and pos_emb grad
    grad_byte_emb = np.zeros_like(byte_emb)
    grad_pos_emb = np.zeros_like(pos_emb)
    for b in range(B):
        for i in range(d):
            v = X[b, i]
            grad_byte_emb[v] += grad_seq[b, i]
            grad_pos_emb[i] += grad_seq[b, i]
    return [grad_byte_emb, grad_pos_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

def train_model(X, y, val_X, val_y, hp, rng):
    d = X.shape[1]
    C = 2
    E, K, F, lr, epochs = hp["E"], hp["K"], hp["F"], hp["lr"], hp["epochs"]
    # Init
    byte_emb = rng.normal(0, 0.1, (256, E)).astype(np.float32)
    pos_emb = rng.normal(0, 0.1, (d, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0/(E*K)), (F, E, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0/F), (C, F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [byte_emb, pos_emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    best_val_acc = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb, params)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = backward(grad_logits, cache, params, xb)
            # L2 regularization on all params except biases? We'll add to all.
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        val_logits, _ = forward(val_X, params, training=False)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    assert d == 64
    # Split validation (last 20%)
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]
    rng = np.random.default_rng(SEED)
    best_hp = None
    best_val_acc = -1
    best_params = None
    for hp in GRID:
        params, val_acc = train_model(train_X, train_y, val_X, val_y, hp, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_hp = hp
            best_params = params
    # Retrain on all data with best_hp
    final_params, _ = train_model(X, y, val_X, val_y, best_hp, rng)  # val not used, but function expects it
    byte_emb, pos_emb, conv_w, conv_b, fc_w, fc_b = final_params
    E, K, F = best_hp["E"], best_hp["K"], best_hp["F"]
    C = 2
    # Pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, E, K, F, C)
    out = header
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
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
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (d != 64 || C != 2 || E <= 0 || K <= 0 || F <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 24
        + 4L * (256L * E + 64L * E + (long)F * E * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *byte_emb = (const float *)(hd + 6);
    const float *pos_emb = byte_emb + 256L * E;
    const float *conv_w = pos_emb + 64L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *seq = malloc(sizeof(float) * 64 * E);
    float *conv_out = malloc(sizeof(float) * 64 * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding + positional
        for (int t = 0; t < 64; t++) {
            const float *be = byte_emb + (long)xi[t] * E;
            const float *pe = pos_emb + (long)t * E;
            float *st = seq + (long)t * E;
            for (int e = 0; e < E; e++) st[e] = be[e] + pe[e];
        }
        // Conv1d with zero padding
        for (int f = 0; f < F; f++) {
            const float *fw = conv_w + (long)f * E * K;
            float fb = conv_b[f];
            for (int t = 0; t < 64; t++) {
                float sum = fb;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < 64) {
                        const float *st = seq + (long)idx * E;
                        for (int e = 0; e < E; e++) sum += st[e] * fw[(long)kk * E + e];
                    }
                }
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < 64; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[(long)c * F + f];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```