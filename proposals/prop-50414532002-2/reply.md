```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a linear model on per-time-step features cannot capture well. A small 1D convolutional network with global max pooling can detect these local patterns efficiently. It adds minimal parameters and computation (conv1d with 16 filters of size 3 on 64 steps) while improving accuracy. If it fails to beat the linear model on dev accuracy, or if its inference cost per item is significantly higher, the hypothesis is invalid.
```

```python
"""label-conv1d: 1D convolution + global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x434F4E56, int32 d, K, F, C; float32 mean[d], std[d], conv_w[F,K], conv_b[F], out_w[F,C], out_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid to search on tuning split (last 20% of train.in)
GRID = [
    {"F": 8, "K": 3, "lr": 0.01, "epochs": 30, "batch": 64},
    {"F": 16, "K": 3, "lr": 0.01, "epochs": 30, "batch": 64},
    {"F": 16, "K": 5, "lr": 0.01, "epochs": 30, "batch": 64},
]
FINAL_EPOCHS = 50  # epochs for final training on all data


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X, mean, std):
    return (X - mean) / std


def conv1d_forward(x, w, b):  # x: (n, d), w: (F, K), b: (F) -> (n, F, d-K+1)
    n, d = x.shape
    F, K = w.shape
    out_len = d - K + 1
    out = np.zeros((n, F, out_len), dtype=np.float32)
    for f in range(F):
        for p in range(out_len):
            out[:, f, p] = np.dot(x[:, p:p+K], w[f]) + b[f]
    return out


def relu(x):
    return np.maximum(x, 0)


def global_max_pool(x):  # x: (n, F, L) -> (n, F)
    return x.max(axis=2)


def linear_forward(x, w, b):  # x: (n, F), w: (F, C), b: (C) -> (n, C)
    return x @ w + b


def softmax_cross_entropy_grad(logits, y):  # logits: (n, C), y: (n,)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_model(X_train, y_train, X_tune, y_tune, hp, rng):
    n, d = X_train.shape
    F, K, lr, epochs, batch = hp["F"], hp["K"], hp["lr"], hp["epochs"], hp["batch"]
    C = 2
    # Initialize parameters
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    scale2 = math.sqrt(6.0 / F)
    out_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    out_b = np.zeros(C, dtype=np.float32)
    params = [conv_w, conv_b, out_w, out_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            x = X_train[idx]
            y = y_train[idx]
            # Forward
            conv_out = conv1d_forward(x, conv_w, conv_b)
            conv_out = relu(conv_out)
            pooled = global_max_pool(conv_out)
            logits = linear_forward(pooled, out_w, out_b)
            # Backward
            grad_logits = softmax_cross_entropy_grad(logits, y)
            # out_w, out_b
            grad_out_w = pooled.T @ grad_logits
            grad_out_b = grad_logits.sum(axis=0)
            # pooled
            grad_pooled = grad_logits @ out_w.T
            # conv_out (before relu)
            grad_conv_out = np.zeros_like(conv_out)
            # max pool gradient: route to max positions
            for i in range(batch):
                for f in range(F):
                    max_pos = np.argmax(conv_out[i, f])
                    grad_conv_out[i, f, max_pos] = grad_pooled[i, f]
            # relu gradient
            grad_conv_out[conv_out <= 0] = 0.0
            # conv_w, conv_b
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for p in range(K):
                    grad_conv_w[f, p] = np.dot(x[:, p:p+conv_out.shape[2]].reshape(batch, -1)[:, p::K]? 
                    # Actually simpler: loop over positions
                    pass
            # We'll do a simpler but slower backward for clarity (batch size small)
            for i in range(batch):
                xi = x[i]
                for f in range(F):
                    for p in range(conv_out.shape[2]):
                        g = grad_conv_out[i, f, p]
                        if g != 0:
                            grad_conv_w[f] += g * xi[p:p+K]
                            grad_conv_b[f] += g
            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_out_w, grad_out_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Evaluate on tune
        conv_out = conv1d_forward(X_tune, conv_w, conv_b)
        conv_out = relu(conv_out)
        pooled = global_max_pool(conv_out)
        logits = linear_forward(pooled, out_w, out_b)
        acc = accuracy(logits, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
    return best_params, best_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]
    # Compute mean/std on train_idx only
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_s = standardize(X_train.astype(np.float32), mean, std)
    X_tune_s = standardize(X_tune.astype(np.float32), mean, std)
    rng = np.random.default_rng(SEED)
    # Grid search
    best_hp = None
    best_acc = -1.0
    best_params = None
    for hp in GRID:
        params, acc = train_model(X_train_s, y_train, X_tune_s, y_tune, hp, rng)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_params = params
    print(f"Best hp: {best_hp}, tune acc: {best_acc:.4f}", file=sys.stderr)
    # Retrain on all data with best hp
    X_all_s = standardize(X.astype(np.float32), mean, std)
    # Use same training function but on all data, no tune evaluation, just run for FINAL_EPOCHS
    hp_final = best_hp.copy()
    hp_final["epochs"] = FINAL_EPOCHS
    # We'll just run the training loop on all data without early stopping
    n_all = X_all_s.shape[0]
    F, K, lr, epochs, batch = hp_final["F"], hp_final["K"], hp_final["lr"], hp_final["epochs"], hp_final["batch"]
    # Re-initialize with same seed for determinism
    rng = np.random.default_rng(SEED)
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    scale2 = math.sqrt(6.0 / F)
    out_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    out_b = np.zeros(C, dtype=np.float32)
    params = [conv_w, conv_b, out_w, out_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, batch):
            idx = order[s:s+batch]
            x = X_all_s[idx]
            y = y[idx]
            # Forward
            conv_out = conv1d_forward(x, conv_w, conv_b)
            conv_out = relu(conv_out)
            pooled = global_max_pool(conv_out)
            logits = linear_forward(pooled, out_w, out_b)
            # Backward
            grad_logits = softmax_cross_entropy_grad(logits, y)
            grad_out_w = pooled.T @ grad_logits
            grad_out_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ out_w.T
            grad_conv_out = np.zeros_like(conv_out)
            for i in range(len(idx)):
                for f in range(F):
                    max_pos = np.argmax(conv_out[i, f])
                    grad_conv_out[i, f, max_pos] = grad_pooled[i, f]
            grad_conv_out[conv_out <= 0] = 0.0
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for i in range(len(idx)):
                xi = x[i]
                for f in range(F):
                    for p in range(conv_out.shape[2]):
                        g = grad_conv_out[i, f, p]
                        if g != 0:
                            grad_conv_w[f] += g * xi[p:p+K]
                            grad_conv_b[f] += g
            grads = [grad_conv_w, grad_conv_b, grad_out_w, grad_out_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    conv_w, conv_b, out_w, out_b = params
    # Save weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<Iiiii", magic, d, K, F, C)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += out_w.astype("<f4").tobytes()
    out += out_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0 or 1).
 * Weights format: magic 0x434F4E56, int32 d, K, F, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], out_w[F][C], out_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K < 1 || K > d || F < 1 || F > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected weight size: header(20) + mean(d) + std(d) + conv_w(F*K) + conv_b(F) + out_w(F*C) + out_b(C) all float32
    long expected = 20 + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *out_w = conv_b + F;
    const float *out_b = out_w + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    int out_len = d - K + 1;
    float *conv_out = malloc(F * out_len * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Standardize
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - mean[j]) / std[j];
        }
        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in_f[p + kk] * conv_w[(long)f * K + kk];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                conv_out[(long)f * out_len + p] = val;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }
        // Linear output
        for (int c = 0; c < C; c++) {
            float sum = out_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * out_w[(long)f * C + c];
            }
            scores[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```