```hypothesis
Family: label-conv1d. A tiny 1D convolution (8 filters, kernel 3) with global max-pooling and a linear head.
Why: Anomalies are local (spike, level shift, frequency change) in a 64-sample sinusoid; convolution detects local
deviations while max-pooling gives translation invariance. The model has ~200 parameters, so it trains fast and
infers in ~2k FLOPs. If dev accuracy does not exceed label-linear by >0.5%, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D convolution + max-pool + linear for 64-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 3
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50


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
    C = card["classes"]
    d = X.shape[1]          # 64
    n = X.shape[0]          # 4000

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score) with lookup tables for 0..255
    mean = np.zeros(d, np.float32)
    std = np.zeros(d, np.float32)
    norm_table = np.zeros((d, 256), np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        if sd == 0:
            sd = 1.0
        mean[j] = mu
        std[j] = sd
        norm_table[j] = ((np.arange(256) - mu) / sd).astype(np.float32)

    # Normalized training data (float32, n x d)
    Z = norm_table[np.arange(d), X.T].T  # shape (n, d)

    # Initialize weights
    # Convolution: (num_filters, kernel_size)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) *
              math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Linear: (num_filters, C)
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) *
             math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - KERNEL_SIZE + 1  # 62

    def forward(Z_batch):
        """Z_batch: (b, d) -> scores (b, C)"""
        b = Z_batch.shape[0]
        # Convolution + ReLU
        conv_out = np.zeros((b, NUM_FILTERS, out_len), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += Z_batch[:, k:k+out_len] * W_conv[f, k]
            conv_out[:, f, :] += b_conv[f]
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # Global max pooling
        pooled = conv_out.max(axis=2)          # (b, NUM_FILTERS)
        # Linear
        scores = pooled @ W_lin + b_lin        # (b, C)
        return scores, conv_out, pooled

    def softmax_grad(scores, y_batch):
        """scores (b, C), y_batch (b,) -> gradient of loss wrt scores (b, C)"""
        b = scores.shape[0]
        scores = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return probs / b

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z_batch = Z[idx]
            y_batch = y[idx]
            scores, conv_out, pooled = forward(Z_batch)
            g_scores = softmax_grad(scores, y_batch)          # (b, C)

            # Gradients
            g_W_lin = pooled.T @ g_scores + L2 * W_lin        # (F, C)
            g_b_lin = g_scores.sum(axis=0)                    # (C,)

            g_pooled = g_scores @ W_lin.T                     # (b, F)

            # Backprop through max-pooling: only the max position gets gradient
            g_conv_out = np.zeros_like(conv_out)
            for f in range(NUM_FILTERS):
                max_pos = conv_out[:, f, :].argmax(axis=1)    # (b,)
                g_conv_out[np.arange(b), f, max_pos] = g_pooled[:, f]

            # Backprop through ReLU
            g_conv_out[conv_out <= 0] = 0.0

            # Backprop through convolution
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    g_W_conv[f, k] = np.sum(Z_batch[:, k:k+out_len] * g_conv_out[:, f, :]) + L2 * W_conv[f, k]
                g_b_conv[f] = g_conv_out[:, f, :].sum()

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434E5631 ("CNV1")
    # int32: d, num_filters, kernel_size, C
    # float32: norm_table[d][256] (row-major)
    # float32: W_conv[num_filters][kernel_size]
    # float32: b_conv[num_filters]
    # float32: W_lin[num_filters][C]
    # float32: b_lin[C]
    header = struct.pack("<5i", 0x434E5631, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (norm_table.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int out_len = d - K + 1;  // 62

    /* expected weight size:
       header: 20 bytes
       norm_table: d * 256 * 4
       W_conv: F * K * 4
       b_conv: F * 4
       W_lin: F * C * 4
       b_lin: C * 4
    */
    long expected = 20L + 4L * (d * 256 + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *norm_table = (const float *)(hd + 5);
    const float *W_conv = norm_table + d * 256;
    const float *b_conv = W_conv + F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[8][62];
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize via lookup table */
        for (int j = 0; j < d; j++) {
            norm[j] = norm_table[j * 256 + xi[j]];
        }

        /* Convolution + ReLU */
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int p = 0; p < out_len; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[p + kk] * w[kk];
                }
                conv_out[f][p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        /* Global max pooling */
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int p = 0; p < out_len; p++) {
                if (conv_out[f][p] > mx) mx = conv_out[f][p];
            }
            pooled[f] = mx;
        }

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[f * C + c];
            }
            scores[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```