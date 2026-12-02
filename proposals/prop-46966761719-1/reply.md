```hypothesis
Family: label-conv1d (1D convolutional neural network with shared byte embeddings).
Why: CNNs capture local n-gram patterns with weight sharing across positions, generalizing better than fixed n-grams and allowing longer-range dependencies through stacking. Shared embeddings reduce parameters and transfer knowledge across positions. This should beat Kneser-Ney on character-level prediction.
Failure: If dev accuracy <= 0.5157 or CPU cost per item exceeds label-kn by >2x.
```

```python
"""label-conv1d: 1D CNN with shared byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embed(256->E), conv1d(E->F, kernel=3, pad=1), ReLU, global avg pool, linear(F->C).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Exported weights: magic 0x434F4E56, d, E, F, K, C; float32 arrays in order:
  emb[256][E], conv_w[F][E][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (could be tuned on the tuning split)
SEED = 1
E = 32          # embedding dimension
F = 64          # number of filters
K = 3           # kernel size (odd, padding = K//2)
LR = 1e-3
BATCH = 128
EPOCHS = 20
VAL_FRAC = 0.2  # last 20% for validation
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    assert n == y.shape[0]

    # Split: last 20% for validation (tuning split)
    val_size = int(n * VAL_FRAC)
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X, training=True):
        """X: (B, d) uint8 indices. Returns logits (B, C) and cache for backward."""
        B = X.shape[0]
        # Embedding lookup
        x_emb = emb[X]                     # (B, d, E)
        # Pad for convolution (pad=1 on both sides)
        pad = K // 2
        x_pad = np.pad(x_emb, ((0,0), (pad,pad), (0,0)), mode='constant')  # (B, d+2, E)
        # Im2col: (B, d, E*K)
        col = np.lib.stride_tricks.sliding_window_view(x_pad, (K, E), axis=(1,2))
        col = col.reshape(B, d, E * K)     # (B, d, E*K)
        # Convolution: (B, d, F)
        conv_out = col @ conv_w.reshape(F, E*K).T + conv_b  # (B, d, F)
        # ReLU
        hid = np.maximum(conv_out, 0)
        # Global average pooling over d positions
        pooled = hid.mean(axis=1)          # (B, F)
        # Linear
        logits = pooled @ lin_w + lin_b    # (B, C)
        cache = (X, x_emb, x_pad, col, conv_out, hid, pooled)
        return logits, cache

    def loss_and_grad(logits, y):
        """Cross-entropy loss and gradient wrt logits."""
        B = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
        dlogits = probs
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        return loss, dlogits

    def backward(dlogits, cache):
        X, x_emb, x_pad, col, conv_out, hid, pooled = cache
        B, d, _ = x_emb.shape
        # Linear gradients
        dlin_w = pooled.T @ dlogits                     # (F, C)
        dlin_b = dlogits.sum(axis=0)                    # (C,)
        dpooled = dlogits @ lin_w.T                     # (B, F)
        # Pooling gradient (average over d)
        dhid = dpooled[:, None, :] / d                  # (B, 1, F)
        dhid = np.broadcast_to(dhid, (B, d, F))         # (B, d, F)
        # ReLU gradient
        dconv_out = dhid * (conv_out > 0)               # (B, d, F)
        # Convolution gradients
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)
        dcol = np.zeros_like(col)
        # We can compute dconv_w by iterating over positions (d=16 small)
        # dconv_w[f, e, k] += sum_{b,i} dconv_out[b,i,f] * col[b,i, e*K+k]
        # Efficiently: reshape dconv_out to (B*d, F), col to (B*d, E*K)
        dconv_out_flat = dconv_out.reshape(-1, F)       # (B*d, F)
        col_flat = col.reshape(-1, E*K)                 # (B*d, E*K)
        dconv_w_flat = dconv_out_flat.T @ col_flat      # (F, E*K)
        dconv_w += dconv_w_flat.reshape(F, E, K)
        dconv_b += dconv_out.sum(axis=(0,1))
        # Gradient wrt col
        dcol_flat = dconv_out_flat @ conv_w.reshape(F, E*K)  # (B*d, E*K)
        dcol = dcol_flat.reshape(B, d, E*K)
        # Gradient wrt padded embeddings (via im2col)
        dx_pad = np.zeros_like(x_pad)
        # For each position in the window, accumulate
        for k_offset in range(K):
            dx_pad[:, k_offset:k_offset+d, :] += dcol[:, :, k_offset*E:(k_offset+1)*E]
        # Remove padding
        dx_emb = dx_pad[:, pad:pad+d, :]
        # Embedding gradient: scatter add
        demb = np.zeros_like(emb)
        np.add.at(demb, X, dx_emb)
        return [demb, dconv_w, dconv_b, dlin_w, dlin_b]

    def evaluate(X, y):
        logits, _ = forward(X, training=False)
        preds = logits.argmax(axis=1)
        return (preds == y).mean()

    # Training loop with validation for early stopping
    best_val_acc = 0.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        # Shuffle training data
        perm = rng.permutation(train_size)
        X_shuf = X_train[perm]
        y_shuf = y_train[perm]
        epoch_loss = 0.0
        for i in range(0, train_size, BATCH):
            X_batch = X_shuf[i:i+BATCH]
            y_batch = y_shuf[i:i+BATCH]
            logits, cache = forward(X_batch)
            loss, dlogits = loss_and_grad(logits, y_batch)
            epoch_loss += loss * len(X_batch)
            grads = backward(dlogits, cache)
            # Adam update with L2 on weights (not biases)
            t += 1
            for idx, (p, g) in enumerate(zip(params, grads)):
                if idx in (0, 1, 3):  # emb, conv_w, lin_w get L2
                    g = g + L2 * p
                m[idx] = beta1 * m[idx] + (1 - beta1) * g
                v[idx] = beta2 * v[idx] + (1 - beta2) * (g * g)
                m_hat = m[idx] / (1 - beta1 ** t)
                v_hat = v[idx] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        epoch_loss /= train_size
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on all data for best_epoch epochs (or just use best_params? Spec says choose settings then train on all)
    # We'll retrain on full dataset for best_epoch epochs with same hyperparameters.
    params = [np.zeros_like(p) for p in best_params]  # reinitialize
    emb, conv_w, conv_b, lin_w, lin_b = params
    # Reinitialize with same seed for reproducibility
    rng = np.random.default_rng(SEED)
    emb[:] = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    conv_w[:] = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K)).astype(np.float32)
    lin_w[:] = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(n)
        X_shuf = X_bytes[perm]
        y_shuf = y[perm]
        for i in range(0, n, BATCH):
            X_batch = X_shuf[i:i+BATCH]
            y_batch = y_shuf[i:i+BATCH]
            logits, cache = forward(X_batch)
            _, dlogits = loss_and_grad(logits, y_batch)
            grads = backward(dlogits, cache)
            t += 1
            for idx, (p, g) in enumerate(zip(params, grads)):
                if idx in (0, 1, 3):
                    g = g + L2 * p
                m[idx] = beta1 * m[idx] + (1 - beta1) * g
                v[idx] = beta2 * v[idx] + (1 - beta2) * (g * g)
                m_hat = m[idx] / (1 - beta1 ** t)
                v_hat = v[idx] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # magic, d, E, F, K, C
    header = struct.pack("<6i", 0x434F4E56, d, E, F, K, C)
    # All arrays as little-endian float32
    body = b""
    body += emb.astype("<f4").tobytes()
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += lin_w.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x434F4E56, d, E, F, K, C; then float32 arrays:
 *   emb[256][E], conv_w[F][E][K], conv_b[F], lin_w[F][C], lin_b[C] */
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
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65 || E <= 0 || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 24
        + 256L * E
        + (long)F * E * K
        + F
        + (long)F * C
        + C;
    expected *= sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *conv_w = p; p += F * E * K;
    const float *conv_b = p; p += F;
    const float *lin_w = p; p += F * C;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *padded = malloc((d + 2) * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + xi[j] * E;
            float *dst = x_emb + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Pad with zeros (pad=1 on each side)
        memset(padded, 0, (d + 2) * E * sizeof(float));
        memcpy(padded + E, x_emb, d * E * sizeof(float));

        // Convolution: for each position j=0..d-1, each filter f
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *win = padded + (j + kk) * E;
                    const float *w = conv_w + (f * E * K) + kk * E;
                    for (int e = 0; e < E; e++) {
                        sum += win[e] * w[e];
                    }
                }
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x); free(x_emb); free(padded); free(conv_out); free(pooled); free(logits);
    return 0;
}
```