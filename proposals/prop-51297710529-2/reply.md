```hypothesis
Family: label-conv1d (1D convolutional network with shared byte embeddings).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions can detect with weight sharing across the 64 positions. Shared byte embeddings reduce parameters while capturing similar quantized values across positions. Global max‑pooling aggregates the most anomalous response, giving a strong signal for the rare positive class.
Failure: If dev accuracy does not exceed label‑linear, or if inference cost (instructions/item) is significantly higher.
```

```python
"""label-conv1d: 1D convolutional anomaly detector with shared byte embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embedding (256×D) → Conv1D (K filters, kernel L, same padding) → ReLU
→ GlobalMaxPool → Linear (C=2). Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
D = 4          # embedding dimension
K = 8          # number of filters
L = 3          # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
VAL_FRAC = 0.2  # last 20% for validation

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
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 64 and C == 2

    # Split: last 20% for validation (tuning)
    val_size = int(n * VAL_FRAC)
    train_size = n - val_size
    idx = np.arange(n)
    # No shuffling for deterministic split; the data is already shuffled by the task generator.
    tr_idx, val_idx = idx[:train_size], idx[train_size:]
    X_tr, y_tr = X_bytes[tr_idx], y[tr_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (L * D)), (K, L, D))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        """X_batch: (B, d) uint8 -> returns logits (B, C), and cache for backward."""
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, D)
        X_emb = emb[X_batch]  # (B, d, D)
        # Conv1D with same padding (pad = L//2 on both sides)
        pad = L // 2
        X_pad = np.pad(X_emb, ((0,0),(pad,pad),(0,0)), mode='constant')  # (B, d+2*pad, D)
        # im2col: (B, d, L, D) -> (B, d, L*D)
        col = np.lib.stride_tricks.sliding_window_view(X_pad, (L, D), axis=(1,2))  # (B, d, 1, L, D)
        col = col.reshape(B, d, L * D)  # (B, d, L*D)
        # Convolution: (B, d, L*D) @ (L*D, K) -> (B, d, K)
        conv_out = col @ W_conv.reshape(L * D, K) + b_conv  # (B, d, K)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time (axis=1)
        pooled = relu_out.max(axis=1)  # (B, K)
        # Linear
        logits = pooled @ W_lin + b_lin  # (B, C)
        cache = (X_batch, col, conv_out, relu_out, pooled)
        return logits, cache

    def loss_and_grad(logits, y_batch, cache):
        B = y_batch.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        X_batch, col, conv_out, relu_out, pooled = cache
        # Linear gradients
        dW_lin = pooled.T @ dlogits  # (K, C)
        db_lin = dlogits.sum(axis=0)  # (C,)
        dpooled = dlogits @ W_lin.T  # (B, K)

        # Max pooling gradient: route gradient to the max positions
        # relu_out shape (B, d, K), pooled (B, K)
        # For each batch and filter, find argmax over time
        max_idx = relu_out.argmax(axis=1)  # (B, K)
        drelu = np.zeros_like(relu_out)
        for b in range(B):
            for k in range(K):
                drelu[b, max_idx[b, k], k] = dpooled[b, k]

        # ReLU gradient
        dconv = drelu * (conv_out > 0)

        # Convolution gradients
        # dconv: (B, d, K), col: (B, d, L*D)
        dW_conv = col.transpose(0, 2, 1) @ dconv  # (B, L*D, K) summed over B -> (L*D, K)
        dW_conv = dW_conv.sum(axis=0).reshape(L, D, K).transpose(2, 0, 1)  # (K, L, D)
        db_conv = dconv.sum(axis=(0,1))  # (K,)
        # dcol = dconv @ W_conv_flat.T  (B, d, L*D)
        dcol = dconv @ W_conv.reshape(L * D, K).T  # (B, d, L*D)

        # Embedding gradients: scatter-add from dcol to emb
        # dcol corresponds to padded windows. We need to accumulate gradients for each byte position.
        # Since we used same padding, the mapping from (b, pos, window_offset) to embedding index.
        # Instead of complex scatter, we can compute demb by iterating over positions (d=64, small).
        demb = np.zeros_like(emb)
        # For each position p in 0..d-1, the window in padded input is p : p+L
        # The gradient for that window is dcol[b, p, :] (size L*D). We add to emb[X_batch[b, p+offset]] for each offset.
        # Vectorized: for each offset o in 0..L-1, we have indices X_batch[:, p] for position p? Wait: the window at output position p uses input positions p+o (with padding). But we padded with zeros, so for positions where p+o < pad or >= d+pad, the input is zero (no embedding). So we only accumulate for valid indices.
        # Simpler: loop over batch and positions (B*d = 4000*64 = 256k, times L=3 = 768k iterations, fine).
        # We'll do a vectorized scatter using np.add.at.
        # Reshape dcol to (B, d, L, D)
        dcol_reshaped = dcol.reshape(B, d, L, D)
        # For each offset o, the input position is p + o - pad. But we only have gradients for positions where the input was not padding (i.e., 0 <= p+o-pad < d). Since pad=1, L=3, p from 0..63, o from 0..2 -> input pos = p+o-1 ranges -1..64. We'll handle boundaries.
        # We'll just loop over o.
        for o in range(L):
            inp_pos = np.arange(d) + o - pad  # (d,)
            valid = (inp_pos >= 0) & (inp_pos < d)
            if not valid.any():
                continue
            # For each batch, the indices are X_batch[:, inp_pos[valid]]
            idx = X_batch[:, inp_pos[valid]]  # (B, valid_d)
            grad = dcol_reshaped[:, valid, o, :]  # (B, valid_d, D)
            # Use np.add.at for each batch? We can flatten batch and valid_d.
            # Since B is up to 4000, we can loop over batch for simplicity.
            for b in range(B):
                np.add.at(demb, idx[b], grad[b])

        grads = [demb, dW_conv, db_conv, dW_lin, db_lin]
        # L2 regularization
        for i, p in enumerate(params):
            grads[i] += L2 * p
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        return loss, grads

    # Training loop
    best_val_acc = 0
    best_params = None
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_size)
        epoch_loss = 0
        for s in range(0, train_size, BATCH):
            idx_batch = order[s:s+BATCH]
            X_batch = X_tr[idx_batch]
            y_batch = y_tr[idx_batch]
            logits, cache = forward(X_batch)
            loss, grads = loss_and_grad(logits, y_batch, cache)
            epoch_loss += loss * len(idx_batch)
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        val_logits, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full training set with best early-stopping epoch? We'll just use best_params from validation.
    # But we should train on all data. We'll do a few more epochs on full data starting from best_params.
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(5):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            X_batch = X_bytes[idx_batch]
            y_batch = y[idx_batch]
            logits, cache = forward(X_batch)
            loss, grads = loss_and_grad(logits, y_batch, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Final parameters
    emb, W_conv, b_conv, W_lin, b_lin = params

    # Write weights.bin
    # Magic: 'CONV' little-endian = 0x564E4F43
    magic = 0x564E4F43
    # Order: magic, d, D, K, L, C
    header = struct.pack("<6i", magic, d, D, K, L, C)
    # Flatten all arrays in order: emb (256*D), W_conv (K*L*D), b_conv (K), W_lin (K*C), b_lin (C)
    body = (emb.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 24 || hd[0] != 0x564E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], L = hd[4], C = hd[5];
    if (d != 64 || C != 2 || D <= 0 || K <= 0 || L != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * (256L * D + (long)K * L * D + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * D;
    const float *b_conv = W_conv + (long)K * L * D;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_buf = malloc(d * D * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * D;
            memcpy(emb_buf + p * D, e, D * sizeof(float));
        }

        // Conv1D with same padding (pad=1 for L=3)
        int pad = L / 2;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int l = 0; l < L; l++) {
                    int inp = p + l - pad;
                    if (inp >= 0 && inp < d) {
                        const float *w = W_conv + ((long)f * L + l) * D;
                        const float *e = emb_buf + inp * D;
                        for (int dd = 0; dd < D; dd++) sum += e[dd] * w[dd];
                    }
                }
                conv_out[p * K + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pooling over time
        for (int f = 0; f < K; f++) {
            float mx = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[p * K + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_buf); free(conv_out); free(pooled); free(logits);
    return 0;
}
```