```hypothesis
The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture well. A tiny 1D CNN with a few filters learns local temporal features (edges, frequency shifts) and should achieve higher accuracy than label-linear with only ~200 parameters, keeping inference cost very low.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-scoring -> 1D conv (kernel 3/5, 4-16 filters, ReLU)
-> global max pooling -> linear (2 classes). Hyperparameters chosen on last 20% of train.in,
then retrained on all train.in. Weights format: magic 0x434E4E31, d, C, F, K,
mean[d], std[d], conv_w[K*F], conv_b[F], fc_w[F*C], fc_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 30
LR = 3e-3
L2 = 1e-4
# Hyperparameter grid for tuning split
GRID = [
    {"filters": 4, "kernel": 3, "lr": 1e-3},
    {"filters": 8, "kernel": 3, "lr": 3e-3},
    {"filters": 16, "kernel": 3, "lr": 3e-3},
    {"filters": 8, "kernel": 5, "lr": 1e-3},
    {"filters": 16, "kernel": 5, "lr": 3e-3},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def init_params(k, F, C, rng):
    # conv_w: [K, F], conv_b: [F], fc_w: [F, C], fc_b: [C]
    conv_w = (rng.uniform(-1, 1, (k, F)) * math.sqrt(6.0 / k)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return [conv_w, conv_b, fc_w, fc_b]

def forward(X, params, K, F, C):
    # X: [N, d] normalized float32
    N, d = X.shape
    conv_w, conv_b, fc_w, fc_b = params
    pad = K // 2
    # Convolution + ReLU
    conv_out = np.zeros((N, d, F), np.float32)
    for f in range(F):
        for t in range(d):
            s = conv_b[f]
            for k in range(K):
                idx = t - pad + k
                if 0 <= idx < d:
                    s += X[:, idx] * conv_w[k, f]
            conv_out[:, t, f] = np.maximum(s, 0.0)
    # Global max pooling
    pooled = conv_out.max(axis=1)  # [N, F]
    # Linear
    logits = pooled @ fc_w + fc_b  # [N, C]
    return logits, conv_out, pooled

def loss_grad(logits, y, C):
    # Softmax cross-entropy gradient
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def backward(X, y, params, K, F, C, conv_out, pooled, grad_logits):
    N, d = X.shape
    conv_w, conv_b, fc_w, fc_b = params
    # Gradient for fc
    grad_fc_w = pooled.T @ grad_logits  # [F, C]
    grad_fc_b = grad_logits.sum(axis=0)  # [C]
    # Gradient for pooled
    grad_pooled = grad_logits @ fc_w.T  # [N, F]
    # Gradient for conv_out (max pooling)
    grad_conv_out = np.zeros_like(conv_out)
    # For each sample, each filter, find max positions
    for n in range(N):
        for f in range(F):
            max_val = conv_out[n, :, f].max()
            # There could be multiple max positions; distribute gradient equally
            mask = (conv_out[n, :, f] == max_val)
            count = mask.sum()
            if count > 0:
                grad_conv_out[n, mask, f] = grad_pooled[n, f] / count
    # Gradient for conv_w and conv_b
    grad_conv_w = np.zeros((K, F), np.float32)
    grad_conv_b = np.zeros(F, np.float32)
    pad = K // 2
    for f in range(F):
        grad_conv_b[f] = grad_conv_out[:, :, f].sum()
        for k in range(K):
            idx = np.arange(d) - pad + k
            valid = (idx >= 0) & (idx < d)
            if valid.any():
                grad_conv_w[k, f] = np.sum(X[:, idx[valid]] * grad_conv_out[:, valid, f])
    return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

def train_epoch(X, y, params, K, F, C, rng, state, t):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, conv_out, pooled = forward(xb, params, K, F, C)
        g = loss_grad(logits, yb, C)
        grads = backward(xb, yb, params, K, F, C, conv_out, pooled, g)
        # L2 regularization
        for i, p in enumerate(params):
            if i in (0, 2):  # weights only
                grads[i] += L2 * p
        # Adam update
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t

def evaluate(X, y, params, K, F, C):
    logits, _, _ = forward(X, params, K, F, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    tune_size = N // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    val_X, val_y = X[-tune_size:], y[-tune_size:]

    # Compute normalization on training portion
    mean = train_X.mean(axis=0).astype(np.float32)
    std = train_X.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    train_X_n = normalize(train_X.astype(np.float32), mean, std)
    val_X_n = normalize(val_X.astype(np.float32), mean, std)

    best_acc = -1.0
    best_cfg = None
    best_params = None
    base_rng = np.random.default_rng(SEED)

    for cfg in GRID:
        F = cfg["filters"]
        K = cfg["kernel"]
        lr = cfg["lr"]
        # Use a deterministic seed per config
        cfg_seed = int(base_rng.integers(2**31))
        rng = np.random.default_rng(cfg_seed)
        params = init_params(K, F, C, rng)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for epoch in range(MAX_EPOCHS):
            t = train_epoch(train_X_n, train_y, params, K, F, C, rng, state, t)
        acc = evaluate(val_X_n, val_y, params, K, F, C)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = [p.copy() for p in params]
            best_K, best_F = K, F

    print(f"Best config: {best_cfg}, val acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    F = best_cfg["filters"]
    K = best_cfg["kernel"]
    full_mean = X.mean(axis=0).astype(np.float32)
    full_std = X.std(axis=0).astype(np.float32)
    full_std[full_std < 1e-6] = 1.0
    full_X_n = normalize(X.astype(np.float32), full_mean, full_std)
    rng = np.random.default_rng(SEED + 12345)
    params = init_params(K, F, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        t = train_epoch(full_X_n, y, params, K, F, C, rng, state, t)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    conv_w, conv_b, fc_w, fc_b = params
    out = struct.pack("<5i", magic, d, C, best_F, K)
    out += full_mean.astype("<f4").tobytes()
    out += full_std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1).
 * Weights format: magic 0x434E4E31, d, C, F, K (int32 LE),
 * mean[d], std[d], conv_w[K*F], conv_b[F], fc_w[F*C], fc_b[C] (float32 LE). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F <= 0 || F > 32 || K != 3 && K != 5) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    long expected_floats = 2L * d + (long)K * F + F + (long)F * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * F;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) {
                        sum += in_buf[idx] * conv_w[kk * F + f];
                    }
                }
                float val = sum > 0.0f ? sum : 0.0f;
                conv_out[t * F + f] = val;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) {
                s += pooled[f] * fc_w[f * C + c];
            }
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```