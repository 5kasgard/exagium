```hypothesis
Propose label-conv1d: a 1D convolutional network with 8 filters (kernel 3), global average pooling, and a linear head. Convolutions capture local temporal anomalies (spikes, shifts, frequency changes) better than per-position linear models. Inference cost ~1.6k FLOPs/item (64*8*3 mul-adds + pooling + 8*2). If dev accuracy does not exceed label-linear by ≥0.5%, the added complexity is not justified.
```

```python
"""label-conv1d: 1D conv (8 filters, kernel 3) + global avg pool + linear for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 3
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 60
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization on full training set
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std < 1e-8] = 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    # Parameters
    # conv_w: (F, K), conv_b: (F,)
    # fc_w: (F, C), fc_b: (C,)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32))
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute im2col indices for convolution with padding=1
    # input length 64, kernel 3, padding 1 -> output length 64
    # We'll use sliding_window_view (numpy>=1.20)
    from numpy.lib.stride_tricks import sliding_window_view
    # Pad Xn with zeros on both sides
    Xn_pad = np.pad(Xn, ((0,0),(1,1)), mode='constant')  # (n, 66)
    # Windows: (n, 64, 3)
    windows = sliding_window_view(Xn_pad, window_shape=KERNEL_SIZE, axis=1)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_win = windows[idx]          # (b, 64, 3)
            yy = y[idx]                   # (b,)

            # Forward
            # conv: (b, 64, 3) @ (F, 3)^T -> (b, 64, F)
            conv_out = np.einsum('bik,fk->bif', x_win, conv_w) + conv_b  # (b, 64, F)
            relu_out = np.maximum(conv_out, 0)
            # global average pooling over time
            pooled = relu_out.mean(axis=1)  # (b, F)
            logits = pooled @ fc_w + fc_b   # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)   # (b, C)

            # Backprop
            # fc_w grad: pooled^T @ grad_logits
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            # pooled grad
            grad_pooled = grad_logits @ fc_w.T  # (b, F)
            # relu grad
            grad_relu = grad_pooled[:, None, :] / 64.0  # (b, 1, F) -> broadcast to (b, 64, F)
            grad_relu = grad_relu * (conv_out > 0)
            # conv_w grad: sum over batch and time of grad_relu * x_win
            # grad_relu: (b, 64, F), x_win: (b, 64, 3) -> (F, 3)
            grad_conv_w = np.einsum('bif,bik->fk', grad_relu, x_win) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Magic "CONV" = 0x434F4E56, version=1
    header = struct.pack("<5i", 0x434F4E56, 1, d, NUM_FILTERS, KERNEL_SIZE)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format: magic(0x434F4E56), version, d, F, K; then mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C] (all float32 LE). */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hdr[1];
    int d = hdr[2], F = hdr[3], K = hdr[4];
    if (version != 1 || d != 64 || F != 8 || K != 3) { fprintf(stderr, "bad weights header\n"); return 3; }
    int C = 2;
    long expected = 20 + (long)d*4*2 + (long)F*K*4 + (long)F*4 + (long)F*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            xn[j] = (v - mean[j]) / std[j];
        }

        // Convolution with padding=1 (zero pad)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // padding 1
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```