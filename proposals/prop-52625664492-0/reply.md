```hypothesis
Family: label-tinyconv (tiny 1D CNN with global average pooling).  
Why: Anomalies are local (spike, level shift, frequency change) in 64-sample quantized sinusoids. A small convolutional layer (8 filters, kernel 3) captures local patterns efficiently; global average pooling gives translation invariance and a fixed-size representation for a linear classifier. This should beat label-linear (logistic regression) on accuracy while keeping inference cost very low (≈2000 ops/item).  
Failure sign: If dev accuracy ≤ label-linear (≈0.92) or instructions/item > 5000, the family is not competitive.
```

```python
"""label-tinyconv: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> Conv1D (8 filters, kernel 3, padding 1, ReLU)
-> Global average pooling -> Linear (2 classes). Trained with Adam, L2, deterministic seed.
Exports: magic, d, n_filters, kernel_size, classes, mean[d], std[d], conv_w[n_filters][k],
conv_b[n_filters], lin_w[classes][n_filters], lin_b[classes] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    "n_filters": [8, 16],
    "kernel_size": [3, 5],
    "lr": [1e-3, 3e-3],
    "l2": [1e-4, 1e-5],
}
SEED = 1
BATCH = 64
MAX_EPOCHS = 30
PATIENCE = 5
TUNING_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(x, w, b, kernel_size):
    # x: (B, d), w: (F, k), b: (F) -> (B, d, F)
    B, d = x.shape
    F = w.shape[0]
    k = kernel_size
    pad = k // 2
    out = np.zeros((B, d, F), dtype=np.float32)
    for f in range(F):
        for i in range(d):
            acc = b[f]
            for j in range(k):
                idx = i - pad + j
                if 0 <= idx < d:
                    acc += x[:, idx] * w[f, j]
            out[:, i, f] = acc
    return out

def conv1d_backward(grad_out, x, w, kernel_size):
    # grad_out: (B, d, F), x: (B, d) -> grad_w (F,k), grad_b (F), grad_x (B,d)
    B, d, F = grad_out.shape
    k = kernel_size
    pad = k // 2
    grad_w = np.zeros((F, k), dtype=np.float32)
    grad_b = np.zeros(F, dtype=np.float32)
    grad_x = np.zeros((B, d), dtype=np.float32)
    for f in range(F):
        grad_b[f] = grad_out[:, :, f].sum()
        for j in range(k):
            idx_shift = j - pad
            if idx_shift < 0:
                grad_w[f, j] = (grad_out[:idx_shift, :, f] * x[-idx_shift:, :]).sum() if idx_shift != 0 else 0
            elif idx_shift > 0:
                grad_w[f, j] = (grad_out[idx_shift:, :, f] * x[:-idx_shift, :]).sum()
            else:
                grad_w[f, j] = (grad_out[:, :, f] * x).sum()
        for i in range(d):
            for j in range(k):
                idx = i - pad + j
                if 0 <= idx < d:
                    grad_x[:, i] += grad_out[:, idx, f] * w[f, j]
    return grad_w, grad_b, grad_x

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def evaluate(model, X, y):
    logits = model.forward(X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

class TinyConv:
    def __init__(self, d, n_filters, kernel_size, classes, mean, std, rng):
        self.d = d
        self.F = n_filters
        self.k = kernel_size
        self.C = classes
        self.mean = mean
        self.std = std
        # He init for ReLU
        self.conv_w = (rng.normal(0, math.sqrt(2.0 / kernel_size), (n_filters, kernel_size))).astype(np.float32)
        self.conv_b = np.zeros(n_filters, dtype=np.float32)
        self.lin_w = (rng.normal(0, math.sqrt(2.0 / n_filters), (classes, n_filters))).astype(np.float32)
        self.lin_b = np.zeros(classes, dtype=np.float32)
        # Adam state
        self.m = [np.zeros_like(p) for p in [self.conv_w, self.conv_b, self.lin_w, self.lin_b]]
        self.v = [np.zeros_like(p) for p in [self.conv_w, self.conv_b, self.lin_w, self.lin_b]]
        self.t = 0

    def forward(self, X):
        # X: (B, d) uint8 -> normalized -> conv -> ReLU -> GAP -> linear
        B = X.shape[0]
        Xn = (X.astype(np.float32) - self.mean) / self.std
        conv_out = conv1d_forward(Xn, self.conv_w, self.conv_b, self.k)
        relu_out = np.maximum(conv_out, 0)
        gap = relu_out.mean(axis=1)  # (B, F)
        logits = gap @ self.lin_w.T + self.lin_b
        return logits, Xn, conv_out, relu_out, gap

    def backward(self, grad_logits, Xn, conv_out, relu_out, gap):
        B = grad_logits.shape[0]
        # Linear backward
        grad_lin_w = grad_logits.T @ gap
        grad_lin_b = grad_logits.sum(axis=0)
        grad_gap = grad_logits @ self.lin_w
        # GAP backward
        grad_relu = grad_gap[:, None, :] / self.d  # (B, 1, F) -> broadcast to (B, d, F)
        # ReLU backward
        grad_conv = grad_relu * (conv_out > 0)
        # Conv backward
        grad_conv_w, grad_conv_b, grad_Xn = conv1d_backward(grad_conv, Xn, self.conv_w, self.k)
        return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b, grad_Xn

    def update(self, grads, lr, l2):
        self.t += 1
        params = [self.conv_w, self.conv_b, self.lin_w, self.lin_b]
        for i, (p, g) in enumerate(zip(params, grads)):
            if p is self.conv_w or p is self.lin_w:
                g = g + l2 * p
            m, v = self.m[i], self.v[i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** self.t)
            v_hat = v / (1 - 0.999 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_model(X_tr, y_tr, X_val, y_val, d, n_filters, kernel_size, classes, mean, std, lr, l2, rng):
    model = TinyConv(d, n_filters, kernel_size, classes, mean, std, rng)
    n = X_tr.shape[0]
    best_val = -1
    best_params = None
    patience = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, Xn, conv_out, relu_out, gap = model.forward(Xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grads = model.backward(grad_logits, Xn, conv_out, relu_out, gap)
            model.update(grads, lr, l2)
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in [model.conv_w, model.conv_b, model.lin_w, model.lin_b]]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    # Restore best
    if best_params:
        model.conv_w, model.conv_b, model.lin_w, model.lin_b = best_params
    return model

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Per-position mean/std on full training set (for final training)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Split for tuning
    split = int(n * (1 - TUNING_FRACTION))
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_model = None
    best_val_acc = -1
    best_cfg = None

    # Grid search
    for n_filters in GRID["n_filters"]:
        for kernel_size in GRID["kernel_size"]:
            for lr in GRID["lr"]:
                for l2 in GRID["l2"]:
                    model = train_model(X_tr, y_tr, X_val, y_val, d, n_filters, kernel_size, C, mean, std, lr, l2, rng)
                    val_acc = evaluate(model, X_val, y_val)
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_model = model
                        best_cfg = (n_filters, kernel_size, lr, l2)

    # Retrain on full data with best config
    n_filters, kernel_size, lr, l2 = best_cfg
    rng = np.random.default_rng(SEED)
    final_model = train_model(X, y, X, y, d, n_filters, kernel_size, C, mean, std, lr, l2, rng)

    # Export weights
    # Magic: 0x54434E31 ('TCN1')
    magic = 0x54434E31
    header = struct.pack("<5i", magic, d, n_filters, kernel_size, C)
    body = bytearray()
    body += mean.astype("<f4").tobytes()
    body += std.astype("<f4").tobytes()
    body += final_model.conv_w.astype("<f4").tobytes()
    body += final_model.conv_b.astype("<f4").tobytes()
    body += final_model.lin_w.astype("<f4").tobytes()
    body += final_model.lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinyconv inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output: one byte class (0 or 1).
 * Weights format: magic(0x54434E31), d, F, k, C (int32 each),
 * mean[d], std[d], conv_w[F][k], conv_b[F], lin_w[C][F], lin_b[C] (all float32 LE). */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], k = hd[3], C = hd[4];
    if (C != 2 || F <= 0 || k <= 0 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = k / 2;
    long expected = 20L + 4L * (2L * d + (long)F * k + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std = p; p += d;
    const float *conv_w = p; p += (long)F * k;
    const float *conv_b = p; p += F;
    const float *lin_w = p; p += (long)C * F;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * k;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float acc = b;
                for (int kk = 0; kk < k; kk++) {
                    int idx = j - pad + kk;
                    if (idx >= 0 && idx < d) {
                        acc += xn[idx] * wf[kk];
                    }
                }
                conv_out[j * F + f] = acc > 0 ? acc : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            gap[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            const float *wc = lin_w + c * F;
            for (int f = 0; f < F; f++) acc += gap[f] * wc[f];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(gap); free(logits);
    if (x) free(x);
    return 0;
}
```