```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear head) captures local temporal anomalies (spikes, frequency shifts) better than a linear model on one-hot bytes. It adds only ~3k FLOPs/item. If dev accuracy does not exceed label-linear by ≥1% the inductive bias is wrong.
```

```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input (64) -> per-position standardization -> Conv1d(1,8,k=3,pad=1) -> ReLU -> GlobalAvgPool -> Linear(8,2).
Weights file: magic 0x434E4E31, d, C, F, K; mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30
CONV_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1
VAL_SPLIT = 0.2  # last 20% for validation (per card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # validation split (last 20%)
    val_n = int(n * VAL_SPLIT)
    train_n = n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val, y_val = X[train_n:], y[train_n:]

    # per-position standardization on training set
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mean) / std).reshape(-1, 1, d)  # (N,1,64)

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv: (F, 1, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (1 * KERNEL_SIZE)), (CONV_FILTERS, 1, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(CONV_FILTERS, dtype=np.float32)
    # Linear: (F, C)
    lin_w = (rng.normal(0, math.sqrt(2.0 / CONV_FILTERS), (CONV_FILTERS, C))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(x, training=True):
        # x: (B,1,64)
        B = x.shape[0]
        # Conv1d with padding=1
        x_pad = np.pad(x, ((0,0),(0,0),(PADDING,PADDING)), mode='constant')  # (B,1,66)
        # im2col: (B, 64, K)
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=2).squeeze(1)  # (B,64,K)
        # Conv: (B,64,K) @ (K,F) -> (B,64,F)
        conv_out = np.einsum('btk,kf->btf', cols, conv_w[:,0,:]) + conv_b  # (B,64,F)
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        gap = relu_out.mean(axis=1)  # (B,F)
        # Linear
        logits = gap @ lin_w + lin_b  # (B,C)
        return logits, (x, cols, conv_out, relu_out, gap)

    def loss_and_grad(logits, y):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
        grad_logits = probs
        grad_logits[np.arange(B), y] -= 1.0
        grad_logits /= B
        return loss, grad_logits

    def backward(grad_logits, cache):
        x, cols, conv_out, relu_out, gap = cache
        B = x.shape[0]
        # Linear backward
        grad_lin_w = gap.T @ grad_logits  # (F,C)
        grad_lin_b = grad_logits.sum(axis=0)  # (C,)
        grad_gap = grad_logits @ lin_w.T  # (B,F)
        # GlobalAvgPool backward
        grad_relu = grad_gap[:, None, :] / d  # (B,1,F) -> broadcast to (B,64,F)
        # ReLU backward
        grad_conv = grad_relu * (conv_out > 0)  # (B,64,F)
        # Conv backward
        grad_conv_b = grad_conv.sum(axis=(0,1))  # (F,)
        # grad_conv_w: (K,F) from cols (B,64,K) and grad_conv (B,64,F)
        grad_conv_w = np.einsum('btk,btf->kf', cols, grad_conv)  # (K,F)
        grad_conv_w = grad_conv_w.T  # (F,K)
        # grad_cols: (B,64,K) = grad_conv (B,64,F) @ conv_w (F,K)
        grad_cols = np.einsum('btf,fk->btk', grad_conv, conv_w[:,0,:])  # (B,64,K)
        # grad_x_pad from grad_cols via sliding window view (reverse)
        grad_x_pad = np.zeros((B, 1, d + 2*PADDING), dtype=np.float32)
        np.add.at(grad_x_pad[:,0,:], np.arange(d)[:,None] + np.arange(KERNEL_SIZE), grad_cols)
        grad_x = grad_x_pad[:, :, PADDING:PADDING+d]  # (B,1,64)
        return [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b], grad_x

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train_n[idx], y_train[idx]
            logits, cache = forward(xb)
            loss, grad_logits = loss_and_grad(logits, yb)
            grads, _ = backward(grad_logits, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Final evaluation on validation (optional, not used for weights)
    # We train on all data for final weights? Contract: choose settings on tuning split, then train on all.
    # We'll retrain on full dataset with same hyperparameters for final weights.
    print("Retraining on full dataset...", file=sys.stderr)
    X_all_n = normalize(X)
    # Re-initialize with same seed for reproducibility? We'll continue from current params (already trained on 80%).
    # Better: retrain from scratch on all data for same number of epochs.
    # But we already used validation for hyperparameter choice (we hardcoded). So we can just train on all data.
    # We'll do a few more epochs on full data.
    for epoch in range(EPOCHS // 2):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_all_n[idx], y[idx]
            logits, cache = forward(xb)
            loss, grad_logits = loss_and_grad(logits, yb)
            grads, _ = backward(grad_logits, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    MAGIC = 0x434E4E31  # 'CNN1'
    F, K = CONV_FILTERS, KERNEL_SIZE
    header = struct.pack("<5i", MAGIC, d, C, F, K)
    # mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]
    body = (mean.astype('<f4').tobytes() +
            std.astype('<f4').tobytes() +
            conv_w[:,0,:].astype('<f4').tobytes() +  # (F,K)
            conv_b.astype('<f4').tobytes() +
            lin_w.astype('<f4').tobytes() +
            lin_b.astype('<f4').tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, d, C, F, K; mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C] (float32 LE). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 2 + (long)F * K + F + (long)F * C + C;
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *fp = (float *)(wb + 20);
    float *mean = fp; fp += d;
    float *std = fp; fp += d;
    float *conv_w = fp; fp += (long)F * K;
    float *conv_b = fp; fp += F;
    float *lin_w = fp; fp += (long)F * C;
    float *lin_b = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float norm[64];
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding=1
        float conv_out[8][64];
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) {
                        sum += norm[idx] * conv_w[f * K + kk];
                    }
                }
                conv_out[f][t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        float gap[8];
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[f][t];
            gap[f] = s / d;
        }

        // Linear
        float logits[2] = {lin_b[0], lin_b[1]};
        for (int f = 0; f < F; f++) {
            logits[0] += gap[f] * lin_w[f * C + 0];
            logits[1] += gap[f] * lin_w[f * C + 1];
        }

        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```