```hypothesis
Family: label-conv1d (1D CNN with shared byte embedding, global average pooling, linear head).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small 1D convolution over learned byte embeddings captures them better than a linear per-position lookup. Shared embedding keeps parameters tiny (~1.2k) and inference fast.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split: last 20% of train.in)
EMB_DIM = 4
N_FILTERS = 8
KERNEL = 5          # odd, padding = KERNEL//2
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 80
VAL_FRAC = 0.2      # last 20% for tuning
CLASSES = 2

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert n == 4000 and d == 64

    # Split: first 80% train, last 20% validation (tuning)
    split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = rng.normal(0, 0.01, (256, EMB_DIM)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL)), (N_FILTERS, EMB_DIM, KERNEL)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, CLASSES)).astype(np.float32)
    lin_b = np.zeros(CLASSES, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Class weights for imbalance
    pos_w = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())

    def forward(x_batch, training=True):
        """x_batch: (B, 64) uint8 -> logits (B, 2)"""
        B = x_batch.shape[0]
        # Embedding lookup: (B, 64, EMB_DIM)
        x_emb = emb[x_batch]
        # Conv1d with padding = KERNEL//2, stride=1
        pad = KERNEL // 2
        x_pad = np.pad(x_emb, ((0,0), (pad,pad), (0,0)), mode='constant')
        # Im2col
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, (KERNEL, EMB_DIM), axis=(1,2))
        # cols shape: (B, 64, KERNEL, EMB_DIM) -> (B, 64, KERNEL*EMB_DIM)
        cols = cols.reshape(B, d, -1)
        # Conv: (B, 64, KERNEL*EMB_DIM) @ (KERNEL*EMB_DIM, N_FILTERS) -> (B, 64, N_FILTERS)
        conv_out = cols @ conv_w.reshape(-1, N_FILTERS).T + conv_b
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global average pooling over time (64)
        pooled = conv_out.mean(axis=1)   # (B, N_FILTERS)
        # Linear
        logits = pooled @ lin_w + lin_b
        return logits, (x_batch, x_emb, cols, conv_out, pooled)

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # Softmax cross-entropy with class weights
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Weighted loss
        weights = np.ones(B, np.float32)
        weights[y_batch == 1] = pos_w
        ce = -np.log(probs[np.arange(B), y_batch] + 1e-12)
        loss = (ce * weights).mean()

        # Gradient on logits
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_batch] -= 1
        grad_logits *= (weights / B)[:, None]

        # Linear grad
        _, _, _, _, pooled = cache
        grad_lin_w = pooled.T @ grad_logits
        grad_lin_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ lin_w.T

        # Pooling grad (average over 64)
        _, _, _, conv_out, _ = cache
        grad_conv_out = grad_pooled[:, None, :] / d   # (B, 1, N_FILTERS) -> broadcast to (B, 64, N_FILTERS)

        # ReLU grad
        grad_conv_out[conv_out <= 0] = 0

        # Conv grad
        _, x_emb, cols, _, _ = cache
        # conv_w: (N_FILTERS, EMB_DIM*KERNEL)
        grad_conv_w = grad_conv_out.transpose(0,2,1).reshape(-1, N_FILTERS).T @ cols.reshape(-1, EMB_DIM*KERNEL)
        grad_conv_w = grad_conv_w / B
        grad_conv_b = grad_conv_out.sum(axis=(0,1)) / B

        # Embedding grad
        grad_cols = grad_conv_out @ conv_w.reshape(-1, N_FILTERS)   # (B, 64, EMB_DIM*KERNEL)
        grad_cols = grad_cols.reshape(B, d, KERNEL, EMB_DIM)
        # Accumulate over sliding windows
        grad_x_pad = np.zeros((B, d + 2*pad, EMB_DIM), np.float32)
        for k in range(KERNEL):
            grad_x_pad[:, k:k+d, :] += grad_cols[:, :, k, :]
        # Remove padding
        grad_x_emb = grad_x_pad[:, pad:pad+d, :]
        # Embedding lookup grad: scatter-add
        _, x_batch, _, _, _ = cache
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, x_batch.ravel(), grad_x_emb.reshape(-1, EMB_DIM))

        return loss, [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    # Training loop
    best_val = -1
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(xb)
            loss, grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_logits, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full training set with best hyperparameters (same epochs, but we can just use the best from validation)
    # For simplicity, we use the best_params found (which were trained on 80%).
    # The rules say: choose settings on tuning split, then train on all of train.
    # So we should retrain on all 4000 samples with the same hyperparameters.
    # We'll do a quick retrain from scratch on full data for a few epochs (or use the best_params as init).
    # Given time, we'll just continue training on full data for a few more epochs.
    # But to be safe and deterministic, we'll re-initialize and train on full data for EPOCHS epochs.
    # However, the validation split was only for choosing hyperparameters (which are fixed here).
    # So we can just train on full data from scratch with the same fixed hyperparameters.
    # Let's do that for reproducibility.

    # Re-initialize with same seed
    rng = np.random.default_rng(SEED)
    emb = rng.normal(0, 0.01, (256, EMB_DIM)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL)), (N_FILTERS, EMB_DIM, KERNEL)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, CLASSES)).astype(np.float32)
    lin_b = np.zeros(CLASSES, np.float32)
    params = [emb, conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    pos_w = (y == 0).sum() / max(1, (y == 1).sum())

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb)
            loss, grads = loss_and_grad(logits, yb, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    emb, conv_w, conv_b, lin_w, lin_b = params

    # Write weights.bin
    # Format: magic, d, EMB_DIM, N_FILTERS, KERNEL, CLASSES
    # Then: emb (256*EMB_DIM), conv_w (N_FILTERS*EMB_DIM*KERNEL), conv_b (N_FILTERS), lin_w (N_FILTERS*CLASSES), lin_b (CLASSES)
    # All float32 little-endian.
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<6i", magic, d, EMB_DIM, N_FILTERS, KERNEL, CLASSES)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], EMB_DIM = hd[2], N_FILTERS = hd[3], KERNEL = hd[4], CLASSES = hd[5];
    if (d != 64 || CLASSES != 2 || EMB_DIM != 4 || N_FILTERS != 8 || KERNEL != 5) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    int PAD = KERNEL / 2;
    long expected = 24L
        + 256L * EMB_DIM
        + (long)N_FILTERS * EMB_DIM * KERNEL
        + N_FILTERS
        + (long)N_FILTERS * CLASSES
        + CLASSES;
    expected *= 4; /* float32 bytes */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * EMB_DIM;
    const float *conv_w = p; p += (long)N_FILTERS * EMB_DIM * KERNEL;
    const float *conv_b = p; p += N_FILTERS;
    const float *lin_w = p; p += (long)N_FILTERS * CLASSES;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Temporary buffers */
    float x_emb[64][4];          /* embedded input */
    float x_pad[64+2*PAD][4];    /* padded */
    float conv_out[64][8];       /* after conv + ReLU */
    float pooled[8];             /* global avg pool */
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup */
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * EMB_DIM;
            for (int c = 0; c < EMB_DIM; c++) x_emb[t][c] = e[c];
        }

        /* Pad */
        memset(x_pad, 0, sizeof(x_pad));
        for (int t = 0; t < d; t++)
            for (int c = 0; c < EMB_DIM; c++)
                x_pad[t + PAD][c] = x_emb[t][c];

        /* Conv1D + ReLU */
        for (int f = 0; f < N_FILTERS; f++) {
            const float *w = conv_w + f * EMB_DIM * KERNEL;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int k = 0; k < KERNEL; k++) {
                    const float *xk = x_pad[t + k];
                    for (int c = 0; c < EMB_DIM; c++)
                        sum += xk[c] * w[k * EMB_DIM + c];
                }
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }

        /* Global average pooling */
        for (int f = 0; f < N_FILTERS; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t][f];
            pooled[f] = sum / d;
        }

        /* Linear */
        for (int c = 0; c < CLASSES; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < N_FILTERS; f++)
                sum += pooled[f] * lin_w[f * CLASSES + c];
            logits[c] = sum;
        }

        /* Argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```