```hypothesis
Family: label-cnn1d (1D convolutional net with global max pooling). The 64-sample windows are time series; anomalies (spikes, level shifts, frequency changes) create local or global pattern changes that a small CNN can detect better than a linear model. A 16-filter, kernel-5 CNN with ReLU and max pooling has ~130 parameters, trains fast, and inference is a few thousand FLOPs. If dev accuracy does not exceed label-linear by >0.5%, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> conv1d(16 filters, kernel 5, valid) -> ReLU -> global max pool -> linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: int32 magic(0x434E4E31), d, C, F, K; float32 mean[d], std[d], conv_W[F*K], conv_b[F], linear_W[F*C], linear_b[C]."""
import json, math, struct, sys

import numpy as np

F, K = 16, 5          # filters, kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and F == 16 and K == 5

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X - mean) / std                      # (n, d) float32

    # parameters
    # conv_W: (K, F) for broadcasting convenience
    conv_W = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    linear_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def softmax_cross_entropy_grad(logits, y_idx):
        # logits (B, C), y_idx (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                    # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # forward
            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for k in range(K):
                conv_out += x[:, k:k + conv_out.shape[1], None] * conv_W[k, None, :]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            max_idx = np.argmax(relu_out, axis=1)                 # (B, F)
            pool_out = relu_out[np.arange(B)[:, None], max_idx, np.arange(F)]  # (B, F)
            logits = pool_out @ linear_W + linear_b                # (B, C)

            # loss gradient
            d_logits = softmax_cross_entropy_grad(logits, yy)      # (B, C)

            # linear gradients
            d_linear_W = pool_out.T @ d_logits                     # (F, C)
            d_linear_b = d_logits.sum(axis=0)                      # (C,)
            d_pool_out = d_logits @ linear_W.T                     # (B, F)

            # max pooling gradient (straight-through to first max)
            d_relu_out = np.zeros_like(relu_out)
            d_relu_out[np.arange(B)[:, None], max_idx, np.arange(F)] = d_pool_out

            # ReLU gradient
            d_conv_out = d_relu_out * (conv_out > 0)

            # conv gradients
            d_conv_W = np.zeros_like(conv_W)
            d_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                # x[:, k:k+T, :] shape (B, T, 1) * d_conv_out (B, T, F) -> sum over B,T
                d_conv_W[k] = (x[:, k:k + conv_out.shape[1], None] * d_conv_out).sum(axis=(0, 1))
            d_conv_b = d_conv_out.sum(axis=(0, 1))

            # L2 regularization
            d_conv_W += L2 * conv_W
            d_linear_W += L2 * linear_W

            grads = [d_conv_W, d_conv_b, d_linear_W, d_linear_b]

            # Adam update
            t = 0  # we'll use a global step counter
            # but we need a global step; we'll manage outside
            # We'll keep a global step variable
            # For simplicity, we'll use a closure variable
            pass  # we'll restructure

    # The above loop is incomplete; we need to manage global step.
    # Let's rewrite the training loop with a global step.

    # Re-initialize params and state for clarity
    conv_W = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    linear_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, linear_W, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    step = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]
            yy = y[idx]
            B = x.shape[0]

            # forward
            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for k in range(K):
                conv_out += x[:, k:k + conv_out.shape[1], None] * conv_W[k, None, :]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            max_idx = np.argmax(relu_out, axis=1)
            pool_out = relu_out[np.arange(B)[:, None], max_idx, np.arange(F)]
            logits = pool_out @ linear_W + linear_b

            # loss gradient
            d_logits = softmax_cross_entropy_grad(logits, yy)

            # linear gradients
            d_linear_W = pool_out.T @ d_logits
            d_linear_b = d_logits.sum(axis=0)
            d_pool_out = d_logits @ linear_W.T

            # max pooling gradient
            d_relu_out = np.zeros_like(relu_out)
            d_relu_out[np.arange(B)[:, None], max_idx, np.arange(F)] = d_pool_out

            # ReLU gradient
            d_conv_out = d_relu_out * (conv_out > 0)

            # conv gradients
            d_conv_W = np.zeros_like(conv_W)
            d_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                d_conv_W[k] = (x[:, k:k + conv_out.shape[1], None] * d_conv_out).sum(axis=(0, 1))
            d_conv_b = d_conv_out.sum(axis=(0, 1))

            # L2
            d_conv_W += L2 * conv_W
            d_linear_W += L2 * linear_W

            grads = [d_conv_W, d_conv_b, d_linear_W, d_linear_b]

            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** step)
                v_hat = v / (1 - beta2 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    magic = 0x434E4E31  # "CNN1" little-endian
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_W.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: int32 magic(0x434E4E31), d, C, F, K; float32 mean[d], std[d],
 *   conv_W[F*K] (row-major: filter-major, kernel index minor? train.py writes conv_W as (K,F) flattened,
 *   so in memory it's K*F with k varying fastest? Actually numpy flatten of (K,F) is row-major: k=0 all F, k=1 all F...
 *   We'll read as conv_W[k*F + f] for k in 0..K-1, f in 0..F-1.
 *   conv_b[F], linear_W[F*C] (row-major: filter then class), linear_b[C]. */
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
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;                    // size F*K, layout: k*F + f
    const float *conv_b = conv_W + (long)F * K;
    const float *linear_W = conv_b + F;               // size F*C, layout: f*C + c
    const float *linear_b = linear_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xf[64];
    float max_vals[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xf[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU + global max pooling
        int T = d - K + 1; // 60
        for (int f = 0; f < F; f++) {
            float maxv = 0.0f; // ReLU outputs are >=0
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xf[t + kk] * conv_W[kk * F + f];
                }
                if (sum > 0.0f && sum > maxv) maxv = sum;
            }
            max_vals[f] = maxv;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float s = linear_b[c];
            for (int f = 0; f < F; f++) {
                s += max_vals[f] * linear_W[f * C + c];
            }
            scores[c] = s;
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```