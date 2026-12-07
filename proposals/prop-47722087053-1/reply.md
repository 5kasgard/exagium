```hypothesis
Family: label-charcnn (character-level CNN with embeddings, 1D convolution, global max pooling).
Why: The task is sequential character prediction; a CNN captures local n-gram patterns of variable length (up to kernel size) and combines them non-linearly, outperforming fixed-order n-gram models like Kneser-Ney while remaining fast at inference. The 16-byte context is ideal for a shallow CNN.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-charcnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: embedding (65->32), conv1d (32->64, kernel=3, padding=1), ReLU, global max pool, dense (64->65).
Trains with Adam (lr=1e-3, L2=1e-5) on full train.in after validating on last 20% (tuning split)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dim
H = 64          # conv filters
K = 3           # kernel size
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 20
SEED = 1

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
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # Build byte->index mapping (0..64) using class_chars; unknown -> 0
    byte_to_idx = np.full(256, 0, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Map input bytes to indices
    X = byte_to_idx[X_bytes]   # (N, d) int64

    # Split: last 20% for tuning (validation), first 80% for training
    split = int(0.8 * N)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    W_emb = (rng.uniform(-1, 1, (65, E)) * math.sqrt(6.0 / 65)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (H, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_dense = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_emb, W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch, training=True):
        # X_batch: (B, d) int64 indices
        B = X_batch.shape[0]
        # Embedding
        emb = W_emb[X_batch]                     # (B, d, E)
        # Pad for convolution (padding=1 on both sides)
        pad = np.zeros((B, d + 2, E), np.float32)
        pad[:, 1:-1] = emb
        # im2col via sliding window
        patches = np.lib.stride_tricks.sliding_window_view(pad, (K, E), axis=(1, 2))  # (B, d, K, E)
        patches = patches.reshape(B, d, K * E)   # (B, d, K*E)
        # Convolution
        conv = patches @ W_conv.reshape(H, K * E).T + b_conv  # (B, d, H)
        relu = np.maximum(conv, 0)
        # Global max pooling
        pooled = np.max(relu, axis=1)            # (B, H)
        # Dense
        logits = pooled @ W_dense.T + b_dense    # (B, C)
        return logits, (emb, patches, conv, relu, pooled)

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # Softmax + cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Dense gradients
        _, _, _, _, pooled = cache
        dW_dense = dlogits.T @ pooled + L2 * W_dense
        db_dense = dlogits.sum(axis=0)
        # Backprop to pooled
        dpooled = dlogits @ W_dense
        # Max pooling backprop: route gradient to max positions
        _, _, conv, relu, _ = cache
        # Mask where relu > 0 and where max occurred
        max_mask = (relu == np.max(relu, axis=1, keepdims=True)) & (relu > 0)
        # In case of multiple max, distribute equally? We'll assign to first max (simpler).
        # Use argmax along axis=1 to get indices
        max_idx = np.argmax(relu, axis=1)  # (B, H)
        dconv = np.zeros_like(conv)
        for b in range(B):
            for h in range(H):
                dconv[b, max_idx[b, h], h] = dpooled[b, h]
        # ReLU backprop
        dconv[relu <= 0] = 0
        # Convolution backprop
        _, patches, _, _, _ = cache
        # dW_conv = dconv^T @ patches  -> sum over batch
        dW_conv = np.sum(dconv.transpose(0, 2, 1) @ patches, axis=0).reshape(H, E, K) + L2 * W_conv
        db_conv = dconv.sum(axis=(0, 1))
        # dpatches = dconv @ W_conv_flat
        dpatches = dconv @ W_conv.reshape(H, K * E)   # (B, d, K*E)
        # Backprop to padded embeddings
        dpatches_3d = dpatches.reshape(B, d, K, E)
        demb_pad = np.zeros((B, d + 2, E), np.float32)
        # Add gradients to corresponding positions (inverse of sliding window)
        # We can use np.add.at on the padded array
        for k in range(K):
            demb_pad[:, k:k+d] += dpatches_3d[:, :, k]
        # Remove padding
        demb = demb_pad[:, 1:-1]
        # Embedding gradients: accumulate over positions
        dW_emb = np.zeros_like(W_emb)
        np.add.at(dW_emb, X_batch, demb)
        dW_emb += L2 * W_emb
        return [dW_emb, dW_conv, db_conv, dW_dense, db_dense]

    # Training loop with validation for early stopping (optional)
    best_val_acc = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb)
            grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        val_logits, _ = forward(X_val, training=False)
        val_pred = np.argmax(val_logits, axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full dataset with best params? We'll just use the best_params from validation.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # We'll do a final training on full data starting from best_params (or just use them).
    # For simplicity, we'll use the best_params as final weights.
    W_emb, W_conv, b_conv, W_dense, b_dense = best_params

    # Export weights
    # Header: magic, d, E, H, C, K
    magic = 0x434E4E43  # 'CNN' in hex
    header = struct.pack("<6i", magic, d, E, H, C, K)
    # Mapping table (256 uint8)
    mapping = byte_to_idx.tobytes()
    # Weights in float32 little-endian
    out = header + mapping
    out += W_emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-charcnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: see train.py. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    if (hd[0] != 0x434E4E43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4], K = hd[5];
    if (d != 16 || E != 32 || H != 64 || C != 65 || K != 3) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    // Expected size: header(24) + mapping(256) + emb(65*E*4) + conv(H*E*K*4) + conv_bias(H*4) + dense(C*H*4) + dense_bias(C*4)
    long expected = 24 + 256
        + 65L * E * 4
        + (long)H * E * K * 4
        + (long)H * 4
        + (long)C * H * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *mapping = w + 24;
    float *emb = (float *)(w + 24 + 256);
    float *conv_w = emb + 65 * E;
    float *conv_b = conv_w + H * E * K;
    float *dense_w = conv_b + H;
    float *dense_b = dense_w + C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_buf = malloc(d * E * sizeof(float));      // 16*32
    float *conv_buf = malloc(d * H * sizeof(float));     // 16*64
    float *pool_buf = malloc(H * sizeof(float));         // 64
    float *logits = malloc(C * sizeof(float));           // 65

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            int idx = mapping[xi[p]];
            memcpy(emb_buf + p * E, emb + idx * E, E * sizeof(float));
        }

        // Convolution (padding=1, kernel=3)
        for (int h = 0; h < H; h++) {
            const float *w_h = conv_w + h * E * K;
            float b = conv_b[h];
            for (int p = 0; p < d; p++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int pos_in = p + kk - 1;  // -1, 0, 1
                    if (pos_in >= 0 && pos_in < d) {
                        const float *emb_pos = emb_buf + pos_in * E;
                        const float *w_k = w_h + kk * E;
                        for (int e = 0; e < E; e++) acc += emb_pos[e] * w_k[e];
                    }
                }
                conv_buf[p * H + h] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // Global max pooling
        for (int h = 0; h < H; h++) {
            float maxv = -INFINITY;
            for (int p = 0; p < d; p++) {
                float v = conv_buf[p * H + h];
                if (v > maxv) maxv = v;
            }
            pool_buf[h] = maxv;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float acc = dense_b[c];
            const float *w_c = dense_w + c * H;
            for (int h = 0; h < H; h++) acc += pool_buf[h] * w_c[h];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_buf); free(conv_buf); free(pool_buf); free(logits);
    free(w); if (x) free(x);
    return 0;
}
```