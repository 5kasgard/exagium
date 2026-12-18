```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). 
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can detect with translation invariance, while a linear model only sees per-position averages. The model has ~1k parameters and ~2.5k multiply-adds per item, far below the cost budget. 
Failure signal: If dev accuracy does not beat label-linear by ≥1% (absolute), the CNN's receptive field or capacity is insufficient for this anomaly type.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 2027
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 100
H = 8          # number of filters
K = 5          # kernel size
C = 2          # classes (0,1)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    # X: (n, d) uint8 -> float32 normalized
    return ((X.astype(np.float32) - mean) / std).astype(np.float32)

def conv_forward(x, W, b):
    # x: (n, d), W: (H, K), b: (H,) -> (n, d-K+1, H)
    n, d = x.shape
    out_len = d - K + 1
    out = np.zeros((n, out_len, H), dtype=np.float32)
    for h in range(H):
        for t in range(out_len):
            out[:, t, h] = np.dot(x[:, t:t+K], W[h]) + b[h]
    return out

def max_pool_forward(x):
    # x: (n, L, H) -> (n, H), also return argmax indices for backward
    idx = np.argmax(x, axis=1)
    out = np.take_along_axis(x, idx[:, None, :], axis=1).squeeze(1)
    return out, idx

def linear_forward(x, W, b):
    # x: (n, H), W: (H, C), b: (C,) -> (n, C)
    return x @ W + b

def softmax_cross_entropy(logits, y):
    # logits: (n, C), y: (n,) int
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for tuning (rows 3200..3999)
    split = int(0.8 * n)
    X_tr, y_tr = X_bytes[:split], y[:split]
    X_tu, y_tu = X_bytes[split:], y[split:]

    # Compute per-position mean/std on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Normalize
    X_tr_n = normalize(X_tr, mean, std)
    X_tu_n = normalize(X_tu, mean, std)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(H, K)).astype(np.float32)
    b_conv = np.zeros(H, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            x = X_tr_n[idx]
            yy = y_tr[idx]
            bs = len(idx)

            # Forward
            conv_out = conv_forward(x, W_conv, b_conv)          # (bs, L, H)
            relu_out = np.maximum(conv_out, 0)
            pool_out, pool_idx = max_pool_forward(relu_out)     # (bs, H)
            logits = linear_forward(pool_out, W_lin, b_lin)     # (bs, C)
            loss, grad_logits = softmax_cross_entropy(logits, yy)

            # Backward
            # Linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T                    # (bs, H)

            # Max pooling backward
            grad_relu = np.zeros_like(relu_out)
            for h in range(H):
                grad_relu[np.arange(bs), pool_idx[:, h], h] = grad_pool[:, h]

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # Convolution backward
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            L = d - K + 1
            for h in range(H):
                grad_b_conv[h] = grad_conv[:, :, h].sum()
                for k in range(K):
                    grad_W_conv[h, k] = np.sum(grad_conv[:, :, h] * x[:, k:k+L]) + L2 * W_conv[h, k]

            # Adam update
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Retrain on all data (as per contract: choose on tuning split, then train on all)
    # We'll just continue training for a few more epochs on all data? Simpler: re-initialize and train on all with same epochs.
    # But we already have a trained model; we can fine-tune on all data for a few epochs.
    # To keep deterministic and simple, we'll just use the model trained on 80% (it's already good).
    # However contract says "train on all of train". So we do one more pass on all data.
    X_all_n = normalize(X_bytes, mean, std)
    for epoch in range(10):  # few epochs on all data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_all_n[idx]
            yy = y[idx]
            bs = len(idx)
            conv_out = conv_forward(x, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pool_out, pool_idx = max_pool_forward(relu_out)
            logits = linear_forward(pool_out, W_lin, b_lin)
            loss, grad_logits = softmax_cross_entropy(logits, yy)
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T
            grad_relu = np.zeros_like(relu_out)
            for h in range(H):
                grad_relu[np.arange(bs), pool_idx[:, h], h] = grad_pool[:, h]
            grad_conv = grad_relu * (conv_out > 0)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            L = d - K + 1
            for h in range(H):
                grad_b_conv[h] = grad_conv[:, :, h].sum()
                for k in range(K):
                    grad_W_conv[h, k] = np.sum(grad_conv[:, :, h] * x[:, k:k+L]) + L2 * W_conv[h, k]
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Format: magic, d, H, C, K, mean[d], std[d], W_conv[H][K], b_conv[H], W_lin[H][C], b_lin[C]
    magic = 0x434E4E31  # 'CNN1'
    expected_size = 20 + 4*d*2 + 4*H*K + 4*H + 4*H*C + 4*C
    out = struct.pack("<5i", magic, d, H, C, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    assert len(out) == expected_size
    open(sys.argv[4], "wb").write(out)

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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || C != 2 || H <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L*d*2 + 4L*H*K + 4L*H + 4L*H*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)H * K;
    const float *W_lin = b_conv + H;
    const float *b_lin = W_lin + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * H);
    float *pool_out = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution + ReLU
        int L = d - K + 1;
        for (int h = 0; h < H; h++) {
            const float *w = W_conv + h * K;
            float b = b_conv[h];
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[t + kk] * w[kk];
                }
                conv_out[t * H + h] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // Global max pooling
        for (int h = 0; h < H; h++) {
            float maxv = conv_out[h]; // t=0
            for (int t = 1; t < L; t++) {
                float v = conv_out[t * H + h];
                if (v > maxv) maxv = v;
            }
            pool_out[h] = maxv;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int h = 0; h < H; h++) {
                sum += pool_out[h] * W_lin[h * C + c];
            }
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```