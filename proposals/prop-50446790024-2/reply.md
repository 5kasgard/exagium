```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). The 64-sample quantized sinusoids have local anomaly patterns (spikes, frequency changes) that a small convolutional layer can detect better than per-position linear models. If dev accuracy does not exceed label-linear by >0.5%, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Architecture: per-position z-score normalization,
conv1d (8 filters, kernel 3, padding=1, ReLU), global max pooling, linear (2 classes).
Trained with Adam (lr=1e-3, L2=1e-4) for 100 epochs, batch 64.
Weights format: magic 0x434E4E31, d, C, K, F; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
KERNEL_SIZE = 3
NUM_FILTERS = 8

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # model parameters
    F = NUM_FILTERS
    K = KERNEL_SIZE
    # conv weights: (F, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear weights: (F, C)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X_norm.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # forward
            # conv1d with padding=1: output (b, d, F)
            # we implement as matrix multiplication for simplicity
            # create unfolded x: (b, d, K)
            x_pad = np.pad(x, ((0,0),(1,1),(0,0)), mode='constant')  # (b, d+2, 1)
            x_unfold = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (b, d, K)
            # conv: (b, d, F) = x_unfold (b,d,K) @ conv_w.T (K,F)
            conv_out = np.matmul(x_unfold, conv_w.T) + conv_b  # (b, d, F)
            relu_out = np.maximum(conv_out, 0)
            # global max pooling over time: (b, F)
            pooled = relu_out.max(axis=1)
            # linear
            logits = pooled @ lin_w + lin_b  # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # backward
            # linear
            grad_lin_w = pooled.T @ grad_logits  # (F, C)
            grad_lin_b = grad_logits.sum(axis=0)  # (C,)
            grad_pooled = grad_logits @ lin_w.T  # (b, F)

            # max pooling: gradient only to max positions
            max_mask = (relu_out == pooled[:, None, :])  # (b, d, F)
            # if multiple max, distribute equally? We'll just pass gradient to all max positions.
            grad_relu = np.zeros_like(relu_out)
            for i in range(b):
                for f in range(F):
                    mask = max_mask[i, :, f]
                    if mask.any():
                        grad_relu[i, mask, f] = grad_pooled[i, f] / mask.sum()
            # ReLU
            grad_conv = grad_relu * (conv_out > 0)
            # conv
            grad_conv_w = np.matmul(grad_conv.transpose(0,2,1), x_unfold).sum(axis=0)  # (F, K)
            grad_conv_b = grad_conv.sum(axis=(0,1))  # (F,)

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * p)

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, K, F)
    out += mu.tobytes() + sd.tobytes()
    out += conv_w.tobytes() + conv_b.tobytes()
    out += lin_w.tobytes() + lin_b.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1).
 * Weights format: magic 0x434E4E31, d, C, K, F; float32 mean[d], std[d],
 * conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]. All little-endian. */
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
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (C != 2 || K != 3 || F != 8 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // expected size: 20 + 4*(d + d + F*K + F + F*C + C)
    long expected = 20 + 4L * (d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // padding=1
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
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