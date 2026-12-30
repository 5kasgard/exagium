```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: The data are 64-sample temporal windows; anomalies are local temporal disruptions (spike, level shift, frequency change). A small 1D CNN with kernel size 5 can detect these patterns better than per-sample linear features, while staying extremely fast and tiny (≈1 KB weights). The global average pooling collapses the time dimension, giving translation invariance to anomaly position.
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-conv1d: 1D CNN with 8 filters, kernel 5, global average pooling, linear head.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
NUM_FILTERS = 8
KERNEL_SIZE = 5
PADDING = 2  # (KERNEL_SIZE-1)//2 to keep length 64
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10  # early stopping on tuning split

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
    d = X.shape[1]  # 64
    n = X.shape[0]  # 4000

    # Split: last 20% for tuning (validation)
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    val_X, val_y = X[-tune_size:], y[-tune_size:]

    # Per-position z-score on training set only
    mu = train_X.mean(axis=0).astype(np.float32)
    sd = train_X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_arr):
        return ((X_arr.astype(np.float32) - mu) / sd).astype(np.float32)

    train_Z = normalize(train_X)  # (n_train, d)
    val_Z = normalize(val_X)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_weight: (num_filters, kernel_size)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (KERNEL_SIZE)), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # linear: (num_filters, C)
    lin_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Z_batch):
        # Z_batch: (B, d)
        B = Z_batch.shape[0]
        # Convolution with padding
        # Implicit padding: for each position, gather kernel_size elements
        # We'll use a simple loop (B*d*F*K is small: 64*8*5=2560 per sample)
        # But vectorized for speed:
        # Create padded version: (B, d + 2*pad)
        pad = PADDING
        Z_pad = np.pad(Z_batch, ((0,0),(pad,pad)), mode='constant')
        # Strided view for convolution: (B, d, KERNEL_SIZE)
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(Z_pad, KERNEL_SIZE, axis=1)  # (B, d, KERNEL_SIZE)
        # conv: (B, d, F) = windows (B,d,K) @ conv_w.T (K,F)
        conv_out = np.einsum('bdk,kf->bdf', windows, conv_w) + conv_b  # (B, d, F)
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling over time (axis=1)
        pooled = relu_out.mean(axis=1)  # (B, F)
        # Linear
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, pooled, relu_out, windows

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y_batch)), y_batch] -= 1.0
        grad /= len(y_batch)
        return loss, grad

    best_val_acc = -1
    best_params = None
    patience_counter = 0
    n_train = train_Z.shape[0]

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Z_batch, y_batch = train_Z[idx], train_y[idx]
            logits, pooled, relu_out, windows = forward(Z_batch)
            loss, dlogits = softmax_cross_entropy(logits, y_batch)

            # Backprop
            # dlogits: (B, C)
            dlin_w = pooled.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpooled = dlogits @ lin_w.T  # (B, F)
            drelu = dpooled[:, None, :] / d  # (B, 1, F) broadcast over time
            drelu[relu_out <= 0] = 0
            dconv_w = np.einsum('bdk,bdf->kf', windows, drelu) + L2 * conv_w
            dconv_b = drelu.sum(axis=(0,1))

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_logits, _, _, _ = forward(val_Z)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full dataset with best epoch count? We'll just use the best params and do a few more epochs on full data.
    # Simpler: use best_params and fine-tune on full data for a few epochs (or just keep best_params).
    # We'll do a few epochs on full data starting from best_params.
    params = best_params
    conv_w, conv_b, lin_w, lin_b = params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    full_Z = normalize(X)
    for epoch in range(20):  # fixed small number
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z_batch, y_batch = full_Z[idx], y[idx]
            logits, pooled, relu_out, windows = forward(Z_batch)
            loss, dlogits = softmax_cross_entropy(logits, y_batch)
            dlin_w = pooled.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpooled = dlogits @ lin_w.T
            drelu = dpooled[:, None, :] / d
            drelu[relu_out <= 0] = 0
            dconv_w = np.einsum('bdk,bdf->kf', windows, drelu) + L2 * conv_w
            dconv_b = drelu.sum(axis=(0,1))
            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x31564E43 ('CNV1' little-endian)
    magic = 0x31564E43
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x31564E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int pad = (K - 1) / 2;  // 2
    long expected = 20 + 4L * (d * 2 + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            inp[j] = (xi[j] - mu[j]) / sd[j];
        }
        // Convolution with zero padding
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - pad;
                    if (idx >= 0 && idx < d) {
                        sum += inp[idx] * conv_w[f * K + kk];
                    }
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < d; p++) sum += conv_out[p * F + f];
            pooled[f] = sum / d;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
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