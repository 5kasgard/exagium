```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a convolutional layer can detect with translation invariance and non-linearity. The model has only ~200 parameters (including per-position normalization) and inference cost ~3k FLOPs, comparable to label-linear.
Failure sign: Dev accuracy not above label-linear (unknown here) or inference latency >2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, padding=same) -> ReLU
-> GlobalAveragePooling -> Dense(2) -> softmax.
Exported weights: magic 0x434E4E31, mean[64], std[64], conv_w[8*5], conv_b[8], dense_w[8*2], dense_b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KERNEL, FILTERS, CLASSES = 5, 8, 2
PAD = KERNEL // 2  # 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng):
    # He init for conv, Xavier for dense
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, CLASSES)).astype(np.float32)
    dense_b = np.zeros(CLASSES, np.float32)
    return [conv_w, conv_b, dense_w, dense_b]


def forward(params, x, training=True):
    """x: (N, 64) float32. Returns logits (N,2) and cache for backward."""
    conv_w, conv_b, dense_w, dense_b = params
    N = x.shape[0]
    # pad: (N, 64+4) -> (N, 68)
    x_pad = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')
    # im2col: (N, 64, 5)
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)  # (N, 64, 5)
    # conv: (N, 64, FILTERS)
    conv_out = np.einsum('nij,fj->nif', windows, conv_w) + conv_b  # (N,64,F)
    relu_out = np.maximum(conv_out, 0)
    # global average pooling: (N, FILTERS)
    pool_out = relu_out.mean(axis=1)
    # dense: (N, CLASSES)
    logits = pool_out @ dense_w + dense_b
    cache = (x, windows, conv_out, relu_out, pool_out)
    return logits, cache


def backward(params, cache, y, grad_logits):
    """grad_logits: (N,2) dL/dlogits. Returns grads for params."""
    conv_w, conv_b, dense_w, dense_b = params
    x, windows, conv_out, relu_out, pool_out = cache
    N = x.shape[0]
    # dense grads
    grad_dense_w = pool_out.T @ grad_logits / N + L2 * dense_w
    grad_dense_b = grad_logits.sum(axis=0) / N
    # pool grad: (N, FILTERS)
    grad_pool = grad_logits @ dense_w.T  # (N, FILTERS)
    # average pooling grad: divide by 64, broadcast to (N,64,FILTERS)
    grad_relu = grad_pool[:, None, :] / 64.0  # (N,1,F) -> broadcast
    # ReLU grad
    grad_conv = grad_relu * (conv_out > 0)  # (N,64,F)
    # conv grads
    grad_conv_b = grad_conv.sum(axis=(0, 1)) / N  # (F,)
    # grad_conv_w: (F,5) = sum over n,i of grad_conv[n,i,f] * windows[n,i,:]
    grad_conv_w = np.einsum('nif,nij->fj', grad_conv, windows) / N + L2 * conv_w
    # input grad not needed
    return [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]


def loss_and_grad(params, x, y):
    logits, cache = forward(params, x)
    # softmax cross-entropy
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    N = x.shape[0]
    loss = -np.log(probs[np.arange(N), y]).mean()
    # L2 regularization
    for p in params:
        loss += 0.5 * L2 * (p * p).sum()
    # gradient of loss w.r.t logits
    grad_logits = probs.copy()
    grad_logits[np.arange(N), y] -= 1.0
    grad_logits /= N
    grads = backward(params, cache, y, grad_logits)
    return loss, grads


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2

    # per-position normalization
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    params = init_params(rng)
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            loss, grads = loss_and_grad(params, xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    conv_w, conv_b, dense_w, dense_b = params
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<I", magic)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wbuf[0] | wbuf[1] << 8 | wbuf[2] << 16 | wbuf[3] << 24;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    const float *fp = (const float *)(wbuf + 4);
    const float *mean = fp; fp += 64;
    const float *std = fp; fp += 64;
    const float *conv_w = fp; fp += 8 * 5;
    const float *conv_b = fp; fp += 8;
    const float *dense_w = fp; fp += 8 * 2;
    const float *dense_b = fp; fp += 2;
    long expected = 4 + (64+64+40+8+16+2) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64];
    float padded[68];
    float conv_out[64][8];
    float pool_sum[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // normalize
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - mean[j]) / std[j];
            xnorm[j] = v;
        }
        // pad
        memset(padded, 0, 68 * sizeof(float));
        memcpy(padded + 2, xnorm, 64 * sizeof(float));
        // conv + ReLU
        for (int f = 0; f < 8; f++) pool_sum[f] = 0.0f;
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < 8; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < 5; kk++) {
                    sum += padded[t + kk] * conv_w[f * 5 + kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[t][f] = relu;
                pool_sum[f] += relu;
            }
        }
        // global average pooling
        for (int f = 0; f < 8; f++) pool_sum[f] /= 64.0f;
        // dense
        for (int c = 0; c < 2; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < 8; f++) sum += pool_sum[f] * dense_w[f * 2 + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```