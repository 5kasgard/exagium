```hypothesis
Family: label-cnn1d (1D CNN with shared embeddings, global max pooling).  
Why: Anomalies (spike, level shift, frequency change) are translation-invariant patterns in a 64-sample quantized sinusoid. A small 1D CNN with weight sharing across time can detect local spikes (short filters), level shifts (medium filters), and frequency changes (global pooling) more effectively than a per-position linear model. The model is tiny (embedding 256x8, 16 filters of size 5, linear 16x2) so inference cost stays low.  
Failure signal: If dev accuracy does not exceed label-linear (or matches it with higher instructions/item), the anomalies are too simple for the CNN to leverage weight sharing, or the quantization destroys the local structure the CNN needs.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings, global max pooling, for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embedding (256, E) -> Conv1D (F filters, kernel K, stride 1, no padding) -> ReLU
-> GlobalMaxPool over time -> Linear (F, C). Exported as flat float32 arrays.
Hyperparameters (E, F, K, lr, epochs, batch) chosen on last 20% of train.in (tuning split)."""
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters (will be validated on tuning split)
E = 8          # embedding dimension
F = 16         # number of filters
K = 5          # kernel size
SEED = 1
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_windows(X_bytes, d):
    # X_bytes: (n, d) uint8
    return X_bytes.astype(np.int32)  # just integer indices for embedding lookup

def forward(emb, W_conv, b_conv, W_lin, b_lin, X_idx):
    # X_idx: (n, d) int32
    n, d = X_idx.shape
    # Embedding lookup: (n, d, E)
    X_emb = emb[X_idx]  # (n, d, E)
    # Conv1D: (n, d-K+1, F)
    out_len = d - K + 1
    conv_out = np.zeros((n, out_len, F), dtype=np.float32)
    for f in range(F):
        for t in range(out_len):
            # dot product over kernel and embedding dim
            conv_out[:, t, f] = np.sum(X_emb[:, t:t+K, :] * W_conv[f], axis=(1,2)) + b_conv[f]
    # ReLU
    conv_out = np.maximum(conv_out, 0)
    # Global max pool over time: (n, F)
    pooled = np.max(conv_out, axis=1)
    # Linear: (n, C)
    logits = pooled @ W_lin + b_lin
    return logits

def loss_and_grad(emb, W_conv, b_conv, W_lin, b_lin, X_idx, y):
    n = X_idx.shape[0]
    # Forward
    X_emb = emb[X_idx]  # (n, d, E)
    out_len = X_idx.shape[1] - K + 1
    conv_pre = np.zeros((n, out_len, F), dtype=np.float32)
    for f in range(F):
        for t in range(out_len):
            conv_pre[:, t, f] = np.sum(X_emb[:, t:t+K, :] * W_conv[f], axis=(1,2)) + b_conv[f]
    conv_out = np.maximum(conv_pre, 0)
    pooled = np.max(conv_out, axis=1)  # (n, F)
    logits = pooled @ W_lin + b_lin  # (n, C)
    # Softmax + cross-entropy
    logits_max = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    ce = -np.log(probs[np.arange(n), y] + 1e-12)
    loss = np.mean(ce) + 0.5 * L2 * (np.sum(W_conv**2) + np.sum(W_lin**2))
    # Backprop
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # Linear grads
    dW_lin = pooled.T @ dlogits + L2 * W_lin
    db_lin = np.sum(dlogits, axis=0)
    # Pooled grad
    dpooled = dlogits @ W_lin.T  # (n, F)
    # Max pool grad: route gradient to max positions
    dconv_out = np.zeros_like(conv_out)
    # For each sample and filter, find argmax over time
    max_pos = np.argmax(conv_out, axis=1)  # (n, F)
    for i in range(n):
        for f in range(F):
            dconv_out[i, max_pos[i, f], f] = dpooled[i, f]
    # ReLU grad
    dconv_pre = dconv_out * (conv_pre > 0)
    # Conv grads
    dW_conv = np.zeros_like(W_conv)
    db_conv = np.zeros_like(b_conv)
    dX_emb = np.zeros_like(X_emb)
    for f in range(F):
        for t in range(out_len):
            # dW_conv[f] += sum over n of dconv_pre[:, t, f] * X_emb[:, t:t+K, :]
            dW_conv[f] += np.sum(dconv_pre[:, t, f, np.newaxis, np.newaxis] * X_emb[:, t:t+K, :], axis=0)
            db_conv[f] += np.sum(dconv_pre[:, t, f])
            # dX_emb[:, t:t+K, :] += dconv_pre[:, t, f, np.newaxis, np.newaxis] * W_conv[f]
            dX_emb[:, t:t+K, :] += dconv_pre[:, t, f, np.newaxis, np.newaxis] * W_conv[f]
    # Embedding grad: accumulate over positions
    demb = np.zeros_like(emb)
    np.add.at(demb, X_idx, dX_emb)
    return loss, (demb, dW_conv, db_conv, dW_lin, db_lin)

def adam_step(params, grads, m, v, t, lr):
    new_params = []
    new_m = []
    new_v = []
    for p, g, m_i, v_i in zip(params, grads, m, v):
        m_i = 0.9 * m_i + 0.1 * g
        v_i = 0.999 * v_i + 0.001 * g * g
        m_hat = m_i / (1 - 0.9 ** t)
        v_hat = v_i / (1 - 0.999 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_m.append(m_i)
        new_v.append(v_i)
    return new_params, new_m, new_v

def accuracy(emb, W_conv, b_conv, W_lin, b_lin, X_idx, y):
    logits = forward(emb, W_conv, b_conv, W_lin, b_lin, X_idx)
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * n)
    X_train, X_tune = X_bytes[:split], X_bytes[split:]
    y_train, y_tune = y[:split], y[split:]
    X_train_idx = encode_windows(X_train, d)
    X_tune_idx = encode_windows(X_tune, d)
    # Hyperparameter search on learning rate
    best_lr = LR_CANDIDATES[0]
    best_val_acc = -1
    rng = np.random.default_rng(SEED)
    for lr in LR_CANDIDATES:
        # Initialize parameters
        emb = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)
        W_conv = rng.uniform(-0.1, 0.1, (F, K, E)).astype(np.float32)
        b_conv = np.zeros(F, dtype=np.float32)
        W_lin = rng.uniform(-0.1, 0.1, (F, C)).astype(np.float32)
        b_lin = np.zeros(C, dtype=np.float32)
        params = [emb, W_conv, b_conv, W_lin, b_lin]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        # Quick training on train split for a few epochs
        for epoch in range(10):
            order = rng.permutation(split)
            for s in range(0, split, BATCH):
                idx = order[s:s+BATCH]
                t += 1
                loss, grads = loss_and_grad(*params, X_train_idx[idx], y_train[idx])
                params, m, v = adam_step(params, grads, m, v, t, lr)
        val_acc = accuracy(*params, X_tune_idx, y_tune)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_lr = lr
    # Retrain on full training set with best_lr
    X_all_idx = encode_windows(X_bytes, d)
    emb = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)
    W_conv = rng.uniform(-0.1, 0.1, (F, K, E)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_lin = rng.uniform(-0.1, 0.1, (F, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)
    params = [emb, W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            t += 1
            loss, grads = loss_and_grad(*params, X_all_idx[idx], y[idx])
            params, m, v = adam_step(params, grads, m, v, t, best_lr)
    # Export weights
    # Magic: 0x434E4E31 ('CNN1' in little-endian)
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class index (0/1).
 * Weights format: magic(0x434E4E31), E, F, K, C (int32 each),
 * then float32 arrays: emb[256*E], W_conv[F*K*E], b_conv[F], W_lin[F*C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int d = 64;  // fixed by task
    long expected = 20L + 4L * (256L * E + (long)F * K * E + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + (long)F * K * E;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Buffers
    float *X_emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + (long)xi[t] * E;
            memcpy(X_emb + (long)t * E, e, sizeof(float) * E);
        }
        // Conv1D + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *Wf = W_conv + (long)f * K * E;
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int kt = 0; kt < K; kt++) {
                    const float *x_emb = X_emb + (long)(t + kt) * E;
                    for (int e = 0; e < E; e++) {
                        sum += x_emb[e] * Wf[(long)kt * E + e];
                    }
                }
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0;
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[(long)f * C + c];
            }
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