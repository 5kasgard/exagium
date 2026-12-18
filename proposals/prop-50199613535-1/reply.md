```hypothesis
A tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head) captures local temporal patterns (spikes, frequency shifts) that a linear model misses. With ~2.5k multiply-adds per window it stays ultra-light. If dev accuracy does not exceed label-linear by ≥1 %, the CNN’s inductive bias is insufficient for this anomaly type.
```

```python
"""label-cnn1d: 1D CNN (8×5) + GAP + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
N_FILTERS = 8
KERNEL = 5
IN_LEN = 64
CLASSES = 2
PAD = KERNEL // 2  # 2 → output length stays 64

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params():
    # conv: (n_filters, kernel)
    scale = math.sqrt(6.0 / KERNEL)
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, KERNEL)) * scale).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # linear: (classes, n_filters)
    scale2 = math.sqrt(6.0 / N_FILTERS)
    lin_w = (rng.uniform(-1, 1, (CLASSES, N_FILTERS)) * scale2).astype(np.float32)
    lin_b = np.zeros(CLASSES, np.float32)
    return [conv_w, conv_b, lin_w, lin_b]

def forward(x, params, training=False):
    """x: (B, 64) float32 in [-1,1]"""
    conv_w, conv_b, lin_w, lin_b = params
    B = x.shape[0]
    # conv1d with padding=2, stride=1 → (B, 8, 64)
    x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, 68)
    conv_out = np.zeros((B, N_FILTERS, IN_LEN), np.float32)
    for f in range(N_FILTERS):
        for t in range(IN_LEN):
            conv_out[:, f, t] = (x_pad[:, t:t+KERNEL] * conv_w[f]).sum(axis=1) + conv_b[f]
    relu_out = np.maximum(conv_out, 0)
    # global average pooling → (B, 8)
    gap = relu_out.mean(axis=2)
    # linear → (B, 2)
    logits = gap @ lin_w.T + lin_b
    return logits, (x, conv_out, relu_out, gap) if training else None

def loss_grad(logits, y):
    """Cross-entropy gradient w.r.t logits"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def backward(grad_logits, cache, params):
    x, conv_out, relu_out, gap = cache
    conv_w, conv_b, lin_w, lin_b = params
    B = x.shape[0]
    # linear grads
    grad_lin_w = grad_logits.T @ gap + L2 * lin_w
    grad_lin_b = grad_logits.sum(axis=0)
    grad_gap = grad_logits @ lin_w  # (B, 8)
    # GAP grad → (B, 8, 64)
    grad_relu = grad_gap[:, :, None] / IN_LEN
    # ReLU grad
    grad_conv = grad_relu * (conv_out > 0)
    # conv grads
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = grad_conv.sum(axis=(0,2))
    x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, 68)
    for f in range(N_FILTERS):
        for t in range(IN_LEN):
            grad_conv_w[f] += (grad_conv[:, f, t:t+1] * x_pad[:, t:t+KERNEL]).sum(axis=0)
    grad_conv_w += L2 * conv_w
    # input grad not needed
    return [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 128.0) / 128.0
    n = X.shape[0]

    params = init_params()
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb, params, training=True)
            g_logits = loss_grad(logits, yb)
            grads = backward(g_logits, cache, params)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # save weights
    conv_w, conv_b, lin_w, lin_b = params
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, IN_LEN, N_FILTERS, KERNEL, CLASSES)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN (8 filters, kernel 5, padding 2) → ReLU → global average pool → linear (2 classes).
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int in_len = hd[1], n_filters = hd[2], kernel = hd[3], classes = hd[4];
    if (in_len != 64 || n_filters != 8 || kernel != 5 || classes != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    int pad = kernel / 2;
    long expected = 20L + 4L * (n_filters * kernel + n_filters + classes * n_filters + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += n_filters * kernel;
    const float *conv_b = p; p += n_filters;
    const float *lin_w = p; p += classes * n_filters;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((in_len + 2 * pad) * sizeof(float));
    float *conv_out = malloc(n_filters * in_len * sizeof(float));
    float *gap = malloc(n_filters * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != in_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, in_len); return 3; }
        /* normalize to [-1,1] and pad */
        for (int t = 0; t < pad; t++) xpad[t] = 0.0f;
        for (int t = 0; t < in_len; t++) xpad[t + pad] = (xi[t] - 128.0f) / 128.0f;
        for (int t = 0; t < pad; t++) xpad[in_len + pad + t] = 0.0f;

        /* convolution + ReLU */
        for (int f = 0; f < n_filters; f++) {
            const float *w = conv_w + f * kernel;
            float b = conv_b[f];
            for (int t = 0; t < in_len; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel; kk++) sum += xpad[t + kk] * w[kk];
                conv_out[f * in_len + t] = sum > 0.0f ? sum : 0.0f;
            }
        }
        /* global average pooling */
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < in_len; t++) sum += conv_out[f * in_len + t];
            gap[f] = sum / in_len;
        }
        /* linear */
        for (int c = 0; c < classes; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < n_filters; f++) sum += gap[f] * lin_w[c * n_filters + f];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```