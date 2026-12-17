```hypothesis
Family: label-tcn1 (1-layer temporal CNN with global average pooling).
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns; a small 1D convolution (16 filters, kernel 3) captures them better than per-position linear models while staying tiny and fast.
Failure: If dev accuracy ≤ label-linear or inference cost (instructions/item) exceeds label-linear by >20%.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
FILTERS = 16
KERNEL = 3
VAL_SPLIT = 0.2  # last 20% for validation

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

    # Split: first 80% train, last 20% validation (file order)
    n_train = int(n * (1 - VAL_SPLIT))
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    # Per-position normalization from training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mu) / sd).astype(np.float32)

    Z_tr = normalize(X_tr)
    Z_val = normalize(X_val)

    rng = np.random.default_rng(SEED)

    # Model parameters
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        # Z: (n, d)
        n_batch = Z.shape[0]
        # Convolution with padding=1 (zero), kernel=3
        conv_out = np.zeros((n_batch, FILTERS, d), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                idx = k - 1  # -1, 0, 1
                if idx == -1:
                    conv_out[:, f, 1:] += Z[:, :-1, None].squeeze(-1) * conv_w[f, k]
                elif idx == 0:
                    conv_out[:, f, :] += Z * conv_w[f, k]
                else:  # idx == 1
                    conv_out[:, f, :-1] += Z[:, 1:] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling
        pooled = conv_out.mean(axis=2)  # (n_batch, FILTERS)
        # Linear
        logits = pooled @ lin_w.T + lin_b
        return logits, pooled, conv_out

    def loss_grad(logits, y_batch):
        n_batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(n_batch), y_batch] -= 1.0
        grad_logits = probs / n_batch
        return grad_logits.astype(np.float32)

    def accuracy(logits, y_batch):
        preds = logits.argmax(axis=1)
        return (preds == y_batch).mean()

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            Z_batch, y_batch = Z_tr[idx], y_tr[idx]
            logits, _, _ = forward(Z_batch)
            g_logits = loss_grad(logits, y_batch)

            # Backprop
            # Linear grads
            pooled = (forward(Z_batch)[1])  # recompute pooled (could cache)
            grad_lin_w = pooled.T @ g_logits + L2 * lin_w
            grad_lin_b = g_logits.sum(axis=0)

            # Pooling grads
            grad_pooled = g_logits @ lin_w  # (batch, FILTERS)
            # ReLU grads
            _, _, conv_out = forward(Z_batch)
            grad_conv_out = grad_pooled[:, :, None] / d  # (batch, FILTERS, d)
            grad_conv_out[conv_out <= 0] = 0.0

            # Conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    idx_k = k - 1
                    if idx_k == -1:
                        grad_conv_w[f, k] = (grad_conv_out[:, f, 1:] * Z_batch[:, :-1]).sum() + L2 * conv_w[f, k]
                    elif idx_k == 0:
                        grad_conv_w[f, k] = (grad_conv_out[:, f, :] * Z_batch).sum() + L2 * conv_w[f, k]
                    else:
                        grad_conv_w[f, k] = (grad_conv_out[:, f, :-1] * Z_batch[:, 1:]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_conv_out[:, f, :].sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        val_logits = forward(Z_val)[0]
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Retrain on full dataset for best_epoch epochs
    Z_full = normalize(X)
    # Reinitialize
    conv_w = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z_batch, y_batch = Z_full[idx], y[idx]
            logits, _, _ = forward(Z_batch)
            g_logits = loss_grad(logits, y_batch)

            pooled = forward(Z_batch)[1]
            _, _, conv_out = forward(Z_batch)

            grad_lin_w = pooled.T @ g_logits + L2 * lin_w
            grad_lin_b = g_logits.sum(axis=0)
            grad_pooled = g_logits @ lin_w
            grad_conv_out = grad_pooled[:, :, None] / d
            grad_conv_out[conv_out <= 0] = 0.0

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    idx_k = k - 1
                    if idx_k == -1:
                        grad_conv_w[f, k] = (grad_conv_out[:, f, 1:] * Z_batch[:, :-1]).sum() + L2 * conv_w[f, k]
                    elif idx_k == 0:
                        grad_conv_w[f, k] = (grad_conv_out[:, f, :] * Z_batch).sum() + L2 * conv_w[f, k]
                    else:
                        grad_conv_w[f, k] = (grad_conv_out[:, f, :-1] * Z_batch[:, 1:]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_conv_out[:, f, :].sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float pool[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Convolution + ReLU + accumulate pool sums
        for (int f = 0; f < F; f++) pool[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                // kernel indices: -1, 0, 1
                if (j > 0) sum += norm[j-1] * conv_w[f * K + 0];
                sum += norm[j] * conv_w[f * K + 1];
                if (j + 1 < d) sum += norm[j+1] * conv_w[f * K + 2];
                if (sum > 0.0f) pool[f] += sum;
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) pool[f] /= d;

        // Linear layer
        float score0 = lin_b[0], score1 = lin_b[1];
        for (int f = 0; f < F; f++) {
            score0 += pool[f] * lin_w[0 * F + f];
            score1 += pool[f] * lin_w[1 * F + f];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```