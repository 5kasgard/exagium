```hypothesis
Family: label-cnn1d. A tiny 1D CNN with per-position normalization, 8 filters of kernel size 3, ReLU, global max pooling, and a linear classifier. It captures local temporal patterns (spikes, frequency changes) that per-position linear models miss, while staying extremely lightweight (≈200 float parameters, ~2k FLOPs/item). If dev accuracy does not exceed label-linear by at least 1%, the added complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, stride=1, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Exported as float32 little-endian: magic, d, kernel, filters, classes; mean[d], std[d], W_conv[filters][kernel], b_conv[filters], W_dense[filters][classes], b_dense[classes]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 200
PATIENCE = 15
VAL_SPLIT = 0.2  # last 20% for validation (tuning)
KERNEL = 3
FILTERS = 8
CLASSES = 2

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def he_normal(shape, fan_in):
    return (rng.normal(0, math.sqrt(2.0 / fan_in), shape)).astype(np.float32)


def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns gradient wrt logits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for validation
    val_n = int(n * VAL_SPLIT)
    train_n = n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val, y_val = X[train_n:], y[train_n:]

    # Per-position normalization on training set
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd)

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # Model parameters
    W_conv = he_normal((FILTERS, KERNEL), KERNEL)
    b_conv = np.zeros(FILTERS, np.float32)
    W_dense = he_normal((FILTERS, CLASSES), FILTERS)
    b_dense = np.zeros(CLASSES, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_loss = float('inf')
    best_params = None
    patience = 0

    def forward(X_batch):
        # X_batch: (B, d)
        B = X_batch.shape[0]
        # Conv: (B, d - KERNEL + 1, FILTERS)
        conv_out = np.zeros((B, d - KERNEL + 1, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += X_batch[:, k:k + d - KERNEL + 1] * W_conv[f, k]
            conv_out[:, :, f] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over time
        pooled = conv_out.max(axis=1)  # (B, FILTERS)
        # Dense
        logits = pooled @ W_dense + b_dense  # (B, CLASSES)
        return logits, pooled, conv_out

    def backward(X_batch, y_batch, logits, pooled, conv_out):
        B = X_batch.shape[0]
        # grad logits
        g_logits = softmax_cross_entropy_grad(logits, y_batch)  # (B, C)
        # Dense grads
        g_W_dense = pooled.T @ g_logits + L2 * W_dense
        g_b_dense = g_logits.sum(axis=0)
        # Pool grad: (B, FILTERS)
        g_pooled = g_logits @ W_dense.T
        # Max pool backprop: need indices of max in conv_out
        # conv_out shape (B, T, F)
        # We'll compute gradient wrt conv_out by scattering g_pooled to max positions
        g_conv = np.zeros_like(conv_out)
        for b in range(B):
            for f in range(FILTERS):
                t_max = np.argmax(conv_out[b, :, f])
                g_conv[b, t_max, f] = g_pooled[b, f]
        # ReLU backprop
        g_conv[conv_out == 0] = 0
        # Conv grads
        g_W_conv = np.zeros_like(W_conv)
        g_b_conv = np.zeros_like(b_conv)
        for f in range(FILTERS):
            for k in range(KERNEL):
                # X_batch[:, k:k+T] * g_conv[:, :, f] summed over batch and time
                g_W_conv[f, k] = np.sum(X_batch[:, k:k + d - KERNEL + 1] * g_conv[:, :, f]) + L2 * W_conv[f, k]
            g_b_conv[f] = np.sum(g_conv[:, :, f])
        return [g_W_conv, g_b_conv, g_W_dense, g_b_dense]

    for epoch in range(EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_train_n[idx]
            yb = y_train[idx]
            logits, pooled, conv_out = forward(xb)
            grads = backward(xb, yb, logits, pooled, conv_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        logits_val, _, _ = forward(X_val_n)
        val_loss = -np.log(np.exp(logits_val - logits_val.max(axis=1, keepdims=True)).sum(axis=1) / np.exp(logits_val).sum(axis=1))[np.arange(val_n), y_val].mean()
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    # Retrain on full dataset with best params? Actually we can just use the best_params from validation.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # So we should retrain on full training set with the same hyperparameters, but we can initialize from best_params and continue a few epochs? Simpler: just use best_params as final weights.
    # However, to strictly follow "train on all of train", we could do a few more epochs on full data. But the validation set is part of train.in (last 20%). The contract says: "choose them on the card's tuning split only (last 20% of train.in, file order), then train on all of train." So we must retrain on all 4000 samples.
    # We'll do a short retraining on full data starting from best_params.
    if best_params is not None:
        params = best_params
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        X_full_n = normalize(X)
        for epoch in range(20):  # few epochs
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                xb = X_full_n[idx]
                yb = y[idx]
                logits, pooled, conv_out = forward(xb)
                grads = backward(xb, yb, logits, pooled, conv_out)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * gr
                    v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                    m_hat = m[i] / (1 - beta1 ** t)
                    v_hat = v[i] / (1 - beta2 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    W_conv, b_conv, W_dense, b_dense = params

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    # Sizes
    total_floats = d * 2 + FILTERS * KERNEL + FILTERS + FILTERS * CLASSES + CLASSES
    expected_bytes = 4 * 5 + 4 * total_floats  # magic, d, kernel, filters, classes + floats
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    assert len(out) == expected_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int d = hd[1], kernel = hd[2], filters = hd[3], classes = hd[4];
    if (d != 64 || kernel != 3 || filters != 8 || classes != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long total_floats = 2L * d + (long)filters * kernel + filters + (long)filters * classes + classes;
    if (nw != 20 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W_conv = p; p += (long)filters * kernel;
    const float *b_conv = p; p += filters;
    const float *W_dense = p; p += (long)filters * classes;
    const float *b_dense = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d - kernel + 1) * filters * sizeof(float));
    float *pooled = malloc(filters * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xnorm[64];
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mu[j]) / sd[j];

        // Conv + ReLU
        int T = d - kernel + 1;
        for (int f = 0; f < filters; f++) {
            for (int t = 0; t < T; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel; kk++) {
                    sum += xnorm[t + kk] * W_conv[f * kernel + kk];
                }
                conv_out[t * filters + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < filters; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[t * filters + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Dense
        for (int c = 0; c < classes; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < filters; f++) {
                sum += pooled[f] * W_dense[f * classes + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```