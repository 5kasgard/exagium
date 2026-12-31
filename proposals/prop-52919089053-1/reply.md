```hypothesis
Family: label-conv1d — a tiny 1D convolutional network (embedding → conv1d + ReLU → global max-pool → linear).
Why: The anomalies (spike, level shift, frequency change) are local temporal patterns in a 64-sample sequence.
A small CNN with translation-invariant filters and global max-pooling can detect these motifs anywhere in the window,
while using far fewer parameters (≈2.5k vs 32k) and less compute than the per-position linear baseline.
Failure signal: dev accuracy not above label-linear, or inference latency per item higher due to convolution overhead.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (256×E) → conv1d (F filters, kernel K, same padding) → ReLU → global max-pool → linear (C).
Train: Adam, lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 8        # embedding dim
F = 16       # number of conv filters
K = 3        # kernel size (odd)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation (tuning), first 80% for training
    split = int(0.8 * n)
    X_tr, y_tr = X_bytes[:split], y[:split]
    X_val, y_val = X_bytes[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    pad = K // 2

    def forward(X_idx, train=True):
        """X_idx: (batch, d) uint8. Returns logits (batch, C) and cache for backward."""
        batch = X_idx.shape[0]
        # Embedding lookup
        x_emb = emb[X_idx]                     # (batch, d, E)
        # Conv1d with same padding
        conv_out = np.zeros((batch, d, F), np.float32)
        for t in range(d):
            t_start = max(0, t - pad)
            t_end = min(d, t + pad + 1)
            k_start = t_start - (t - pad)
            k_end = k_start + (t_end - t_start)
            # x_emb[:, t_start:t_end, :]  (batch, k_len, E)
            # W_conv[:, :, k_start:k_end] (F, E, k_len)
            # einsum: batch, k_len, E  ×  F, E, k_len  -> batch, F
            patch = x_emb[:, t_start:t_end, :]          # (batch, k_len, E)
            w_slice = W_conv[:, :, k_start:k_end]       # (F, E, k_len)
            # (batch, k_len, E) @ (E, k_len, F) -> (batch, F) but we need sum over k_len and E
            # Use tensordot: (batch, k_len, E) dot (F, E, k_len) -> (batch, F)
            conv_out[:, t, :] = np.tensordot(patch, w_slice, axes=([1,2],[2,1])) + b_conv
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global max pool over time
        pooled = h.max(axis=1)                 # (batch, F)
        # Linear
        logits = pooled @ W_lin.T + b_lin       # (batch, C)
        if not train:
            return logits, None
        cache = (X_idx, x_emb, h, pooled)
        return logits, cache

    def loss_grad(logits, y_batch):
        """Softmax cross-entropy gradient wrt logits."""
        batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y_batch] -= 1.0
        return probs / batch  # (batch, C)

    def backward(cache, grad_logits):
        """Compute gradients for all parameters."""
        X_idx, x_emb, h, pooled = cache
        batch = X_idx.shape[0]
        # Linear gradients
        grad_W_lin = grad_logits.T @ pooled + L2 * W_lin      # (C, F)
        grad_b_lin = grad_logits.sum(axis=0)                  # (C)
        # Backprop through pooling: max pool gradient routes to max positions
        grad_pooled = grad_logits @ W_lin                      # (batch, F)
        grad_h = np.zeros_like(h)                             # (batch, d, F)
        # For each filter, find max positions (first max wins)
        for f in range(F):
            max_pos = h[:, :, f].argmax(axis=1)               # (batch,)
            grad_h[np.arange(batch), max_pos, f] = grad_pooled[:, f]
        # ReLU gradient
        grad_h[h <= 0] = 0
        # Conv gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        grad_emb = np.zeros_like(emb)
        # For each time step, accumulate gradients
        for t in range(d):
            t_start = max(0, t - pad)
            t_end = min(d, t + pad + 1)
            k_start = t_start - (t - pad)
            k_end = k_start + (t_end - t_start)
            patch = x_emb[:, t_start:t_end, :]                # (batch, k_len, E)
            grad_out_t = grad_h[:, t, :]                      # (batch, F)
            # grad_W_conv[f, e, k] += sum_batch grad_out_t[b, f] * patch[b, k_idx, e]
            # Using tensordot: (batch, F) and (batch, k_len, E) -> (F, E, k_len)
            # We need sum over batch: grad_out_t[:, f] * patch[:, k, e]
            # Equivalent to: for each f, outer product of grad_out_t[:, f] and patch[:, :, :] summed over batch
            # Do it with einsum: 'bf,bke->fke'
            grad_W_conv[:, :, k_start:k_end] += np.einsum('bf,bke->fke', grad_out_t, patch)
            grad_b_conv += grad_out_t.sum(axis=0)
            # Gradient wrt patch (input to conv)
            # grad_patch[b, k, e] = sum_f grad_out_t[b, f] * W_conv[f, e, k_idx]
            # einsum: 'bf,fek->bke'
            grad_patch = np.einsum('bf,fek->bke', grad_out_t, W_conv[:, :, k_start:k_end])
            # Scatter into grad_emb via X_idx
            for k_rel, k_abs in enumerate(range(t_start, t_end)):
                idx = X_idx[:, k_abs]                         # (batch,)
                for e in range(E):
                    np.add.at(grad_emb[:, e], idx, grad_patch[:, k_rel, e])
        return [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    def evaluate(X_idx, y_idx):
        logits, _ = forward(X_idx, train=False)
        preds = logits.argmax(axis=1)
        return (preds == y_idx).mean()

    # Training loop
    t = 0
    best_val = 0.0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / split))):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_tr[idx]
            y_batch = y_tr[idx]
            logits, cache = forward(X_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads = backward(cache, grad_logits)
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy (for monitoring, not for early stopping to keep determinism)
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc

    # Retrain on all data (using same number of epochs as last full pass? We'll just run one more pass over all data)
    # Simpler: continue training on full dataset for the same number of epochs as the last epoch count.
    # But to keep it simple and deterministic, we'll just train on full data for the same total epochs.
    # However, the contract says "choose settings on tuning split, then train on all of train".
    # We already chose hyperparameters; now we train on all 4000 samples.
    # We'll re-initialize and train on full data with the same number of epochs as the validation run used.
    # But we don't know how many epochs that was. Instead, we'll train on full data for the same total steps.
    # Since we must be deterministic, we'll just train on full data for the same number of epochs as MAX_EPOCHS (or until SAMPLES).
    # We'll re-initialize with the same seed and train on full data.
    # This is simpler and matches "train on all of train".
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            logits, cache = forward(X_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads = backward(cache, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic, d, E, F, K, C, then arrays in order:
    # emb (256*E), W_conv (F*E*K), b_conv (F), W_lin (C*F), b_lin (C) — all float32 little-endian.
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<6i", magic, d, E, F, K, C)
    # Flatten arrays in C-contiguous order (row-major)
    emb_bytes = emb.astype("<f4").tobytes()
    W_conv_bytes = W_conv.astype("<f4").tobytes()
    b_conv_bytes = b_conv.astype("<f4").tobytes()
    W_lin_bytes = W_lin.astype("<f4").tobytes()
    b_lin_bytes = b_lin.astype("<f4").tobytes()
    expected_size = 24 + len(emb_bytes) + len(W_conv_bytes) + len(b_conv_bytes) + len(W_lin_bytes) + len(b_lin_bytes)
    out = header + emb_bytes + W_conv_bytes + b_conv_bytes + W_lin_bytes + b_lin_bytes
    assert len(out) == expected_size
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = K / 2;
    long expected = 24L
        + 256L * E * 4
        + (long)F * E * K * 4
        + (long)F * 4
        + (long)C * F * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + (long)F * E * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + (size_t)xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }

        // Conv1d with same padding
        for (int t = 0; t < d; t++) {
            int t_start = t - pad; if (t_start < 0) t_start = 0;
            int t_end = t + pad + 1; if (t_end > d) t_end = d;
            int k_start = t_start - (t - pad);
            int k_end = k_start + (t_end - t_start);
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = k_start; kk < k_end; kk++) {
                    int tt = t_start + (kk - k_start);
                    for (int e = 0; e < E; e++) {
                        float w = W_conv[((size_t)f * E + e) * K + kk];
                        sum += x_emb[tt * E + e] * w;
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[c * F + f];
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