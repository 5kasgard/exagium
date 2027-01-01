```hypothesis
Family: label-cnn1d — a tiny 1D CNN (one conv layer, kernel=5, 8 filters, ReLU, global average pooling, then a 2-class linear layer).
Why it should work: The anomalies (spike, level shift, frequency change) are local temporal patterns in a 64-sample quantized sinusoid. A small 1D CNN can learn matched filters for these patterns with far fewer parameters than a full linear layer on one-hot bytes, and global pooling gives translation invariance. The model is extremely lightweight (≈150 params) so inference should be fast.
Failure signal: If dev accuracy does not exceed label-linear, or if CPU cycles per item are more than 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score normalization -> Conv1D(k=5, C=8, same padding, ReLU)
-> GlobalAvgPool -> Dense(2). Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=100).
Weights format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1')
  int32  d=64, k=5, F=8, C=2
  float32 mean[d], std[d]
  float32 W_conv[k*F], b_conv[F]
  float32 W_dense[F*C], b_dense[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
KERNEL, FILTERS = 5, 8  # kernel size, number of filters
PAD = KERNEL // 2       # same padding


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k, pad):
    """x: (n, d) -> (n*d, k) with zero padding."""
    n, d = x.shape
    col = np.zeros((n * d, k), dtype=np.float32)
    for i in range(n):
        xi = x[i]
        for t in range(d):
            for o in range(k):
                idx = t + o - pad
                if 0 <= idx < d:
                    col[i * d + t, o] = xi[idx]
    return col


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64 and card["classes"] == 2
    C = 2

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)

    # parameters
    W_conv = (rng.uniform(-1, 1, (KERNEL, FILTERS)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_dense = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute im2col for all training data (once)
    col_all = im2col(X_norm, KERNEL, PAD)  # (n*d, k)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_n = len(idx)
            # gather batch columns
            col_idx = np.repeat(idx, d) * d + np.tile(np.arange(d), batch_n)
            col = col_all[col_idx]  # (batch_n*d, k)

            # forward
            conv_out = col @ W_conv + b_conv          # (batch_n*d, F)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.reshape(batch_n, d, FILTERS).mean(axis=1)  # (batch_n, F)
            logits = pooled @ W_dense + b_dense       # (batch_n, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(batch_n), y[idx]] -= 1.0
            grad_logits = probs / batch_n               # (batch_n, C)

            # dense gradients
            grad_W_dense = pooled.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)

            # backprop through pooling and ReLU
            grad_pooled = grad_logits @ W_dense.T       # (batch_n, F)
            grad_relu = np.repeat(grad_pooled / d, d, axis=0) * (conv_out > 0)  # (batch_n*d, F)

            # conv gradients
            grad_W_conv = col.T @ grad_relu + L2 * W_conv
            grad_b_conv = grad_relu.sum(axis=0)

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + K * F + F + F * C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)K * F;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc((size_t)d * K * sizeof(float));
    float *conv_out = malloc((size_t)d * F * sizeof(float));
    float *pooled = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and build im2col on the fly
        for (int t = 0; t < d; t++) {
            float val = (xi[t] - mean[t]) / std[t];
            for (int o = 0; o < K; o++) {
                int idx = t + o - K/2;
                col[t * K + o] = (0 <= idx && idx < d) ? (xi[idx] - mean[idx]) / std[idx] : 0.0f;
            }
        }

        // conv + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int o = 0; o < K; o++) sum += col[t * K + o] * W_conv[o * F + f];
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```