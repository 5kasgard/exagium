```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5) on per-position z-scored bytes, followed by global max-pooling and a linear layer. It should capture local temporal anomalies (spikes, level shifts, frequency changes) better than a linear model while adding only ~2k FLOPs/item. If it fails to beat label-linear, the anomalies are either not local or the model capacity is insufficient.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(8 filters, kernel=5, stride=1, valid) -> ReLU
-> GlobalMaxPool -> Linear(2) -> logits.
Exported weights: magic, d, nf, ks; float32 mean[d], std[d], conv_w[nf*ks], conv_b[nf], lin_w[nf*2], lin_b[2]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
NF = 8          # number of filters
KS = 5          # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 200
VALID_FRAC = 0.2  # last 20% for validation monitoring (not used for early stop)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization statistics (float64 for accuracy)
    X_f64 = X.astype(np.float64)
    mean = X_f64.mean(axis=0)
    std = X_f64.std(axis=0)
    std[std == 0] = 1.0

    # Normalize
    X_norm = (X_f64 - mean) / std  # (n, d) float64

    # Convert to float32 for training
    X_norm = X_norm.astype(np.float32)
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)

    # Split validation (last 20%) for monitoring only
    val_split = int(n * (1 - VALID_FRAC))
    X_train, X_val = X_norm[:val_split], X_norm[val_split:]
    y_train, y_val = y[:val_split], y[val_split:]
    n_train = X_train.shape[0]

    # Initialize parameters
    # Conv: (NF, KS)
    conv_w = (rng.uniform(-1, 1, (NF, KS)) * math.sqrt(6.0 / KS)).astype(np.float32)
    conv_b = np.zeros(NF, dtype=np.float32)
    # Linear: (NF, C)
    lin_w = (rng.uniform(-1, 1, (NF, C)) * math.sqrt(6.0 / NF)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward_batch(xb):
        # xb: (B, d)
        B = xb.shape[0]
        # Conv1d valid: output length L = d - KS + 1
        L = d - KS + 1
        # im2col: (B, L, KS)
        x_col = np.lib.stride_tricks.sliding_window_view(xb, KS, axis=1)  # (B, L, KS)
        # Conv: (B, L, NF) = x_col (B, L, KS) @ conv_w.T (KS, NF)
        conv_out = np.einsum('blk, nk -> bln', x_col, conv_w) + conv_b  # (B, L, NF)
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over L
        pooled = relu_out.max(axis=1)  # (B, NF)
        # Linear
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, pooled, relu_out, x_col

    def loss_grad(logits, yb):
        # Cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    def backward_batch(xb, yb, logits, pooled, relu_out, x_col, grad_logits):
        B = xb.shape[0]
        L = d - KS + 1
        # Linear grad
        grad_lin_w = pooled.T @ grad_logits  # (NF, C)
        grad_lin_b = grad_logits.sum(axis=0)  # (C,)
        grad_pooled = grad_logits @ lin_w.T  # (B, NF)

        # Max pool grad: route gradient to max positions
        grad_relu = np.zeros_like(relu_out)  # (B, L, NF)
        max_idx = relu_out.argmax(axis=1)  # (B, NF)
        for b in range(B):
            for nf in range(NF):
                grad_relu[b, max_idx[b, nf], nf] = grad_pooled[b, nf]

        # ReLU grad
        grad_conv = grad_relu * (relu_out > 0)

        # Conv grad
        # grad_conv_w = sum over B, L of x_col[b,l,:].T @ grad_conv[b,l,:]
        grad_conv_w = np.einsum('blk, bln -> nk', x_col, grad_conv)  # (NF, KS)
        grad_conv_b = grad_conv.sum(axis=(0,1))  # (NF,)

        # L2 regularization
        grad_conv_w += L2 * conv_w
        grad_lin_w += L2 * lin_w

        return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

    print(f"Training on {n_train} samples, validating on {n_val} samples", file=sys.stderr)
    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, pooled, relu_out, x_col = forward_batch(xb)
            grad_logits = loss_grad(logits, yb)
            g_conv_w, g_conv_b, g_lin_w, g_lin_b = backward_batch(xb, yb, logits, pooled, relu_out, x_col, grad_logits)
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy (monitoring)
        if (epoch + 1) % 20 == 0:
            val_logits, _, _, _ = forward_batch(X_val)
            val_pred = val_logits.argmax(axis=1)
            val_acc = (val_pred == y_val).mean()
            train_logits, _, _, _ = forward_batch(X_train[:1000])
            train_pred = train_logits.argmax(axis=1)
            train_acc = (train_pred == y_train[:1000]).mean()
            print(f"Epoch {epoch+1}: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}", file=sys.stderr)

    # Final training on all data (optional, but we already trained on all? We used only train split.
    # Contract says train on all of train after choosing settings. We'll retrain on full dataset.
    print("Retraining on full dataset...", file=sys.stderr)
    # Re-initialize with same seed? Better to continue training on full data for a few epochs.
    # We'll just do a few more epochs on full data.
    X_full, y_full = X_norm, y
    n_full = n
    for epoch in range(20):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_full[idx], y_full[idx]
            logits, pooled, relu_out, x_col = forward_batch(xb)
            grad_logits = loss_grad(logits, yb)
            g_conv_w, g_conv_b, g_lin_w, g_lin_b = backward_batch(xb, yb, logits, pooled, relu_out, x_col, grad_logits)
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1')
    magic = 0x434E4E31
    header = struct.pack("<4i", magic, d, NF, KS)
    # Mean, std (d each)
    body = mean32.tobytes() + std32.tobytes()
    # Conv weights (NF, KS) row-major
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    # Linear weights (NF, C) row-major
    body += lin_w.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(4), d(4), nf(4), ks(4); float32 mean[d], std[d], conv_w[nf*ks], conv_b[nf], lin_w[nf*2], lin_b[2]. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], NF = hd[2], KS = hd[3];
    if (d != 64 || NF != 8 || KS != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int C = 2;
    int L = d - KS + 1; // 60

    // Expected weight size: header(16) + mean[d]*4 + std[d]*4 + conv_w[NF*KS]*4 + conv_b[NF]*4 + lin_w[NF*C]*4 + lin_b[C]*4
    long expected = 16 + 4L * (2*d + NF*KS + NF + NF*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + NF * KS;
    const float *lin_w = conv_b + NF;
    const float *lin_b = lin_w + NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(L * NF * sizeof(float));
    float *pooled = malloc(NF * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d valid + ReLU
        for (int nf = 0; nf < NF; nf++) {
            const float *w = conv_w + nf * KS;
            float b = conv_b[nf];
            float max_val = -1e30f;
            for (int l = 0; l < L; l++) {
                float sum = b;
                for (int kk = 0; kk < KS; kk++) {
                    sum += x_norm[l + kk] * w[kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[l * NF + nf] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[nf] = max_val;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int nf = 0; nf < NF; nf++) {
                sum += pooled[nf] * lin_w[nf * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(x_norm);
    free(conv_out);
    free(pooled);
    free(logits);
    if (x) free(x);
    return 0;
}
```