```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids. A small CNN with shared filters can detect these translation-invariant patterns better than a linear model on independent positions.  
Failure: If dev accuracy does not exceed label-linear by at least 1%, or if inference cost exceeds 2x label-linear.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> conv1d (kernel=5, filters=8, ReLU) -> global max pooling -> linear (2 classes).
Deterministic (seed 1), single thread, Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

KERNEL = 5
FILTERS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # "CNN1"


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
    d = X.shape[1]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    # weights
    # conv: (FILTERS, KERNEL)
    W1 = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32))
    b1 = np.zeros(FILTERS, np.float32)
    # linear: (FILTERS, C)
    W2 = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32))
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    # im2col indices for valid convolution
    col_idx = np.lib.stride_tricks.sliding_window_view(np.arange(d), KERNEL)  # (60, 5)
    out_len = d - KERNEL + 1  # 60

    for epoch in range(total_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (B, 64)
            yy = y[idx]
            B = x.shape[0]

            # forward
            # im2col: (B, 60, 5)
            x_col = x[:, col_idx]  # (B, 60, 5)
            # conv: (B, 60, FILTERS)
            conv = np.einsum('bij,fj->bif', x_col, W1) + b1  # (B, 60, FILTERS)
            h = np.maximum(conv, 0)  # ReLU
            # global max pooling over time
            pool_vals = h.max(axis=1)  # (B, FILTERS)
            pool_argmax = h.argmax(axis=1)  # (B, FILTERS)
            # linear
            scores = pool_vals @ W2 + b2  # (B, C)

            # softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B  # (B, C)

            # backward linear
            grad_W2 = pool_vals.T @ grad_scores + L2 * W2  # (FILTERS, C)
            grad_b2 = grad_scores.sum(axis=0)  # (C,)
            grad_pool = grad_scores @ W2.T  # (B, FILTERS)

            # backward max pooling
            grad_h = np.zeros_like(h)
            for b in range(B):
                for f in range(FILTERS):
                    grad_h[b, pool_argmax[b, f], f] = grad_pool[b, f]

            # backward ReLU
            grad_conv = grad_h * (conv > 0)

            # backward convolution
            # grad_W1: (FILTERS, KERNEL)
            # grad_conv: (B, 60, FILTERS), x_col: (B, 60, 5)
            grad_W1 = np.einsum('bif,bij->fj', grad_conv, x_col) + L2 * W1
            grad_b1 = grad_conv.sum(axis=(0, 1))  # (FILTERS,)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    # header: magic, d, KERNEL, FILTERS, C
    header = struct.pack("<5i", MAGIC, d, KERNEL, FILTERS, C)
    # floats: mu[d], sd[d], W1[FILTERS*KERNEL], b1[FILTERS], W2[FILTERS*C], b2[C]
    float_data = (
        mu.tobytes() +
        sd.tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + float_data)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0/1).
 * Weights format: magic(0x434E4E31), d, kernel, filters, classes; then float32 arrays:
 * mu[d], sd[d], W1[filters*kernel], b1[filters], W2[filters*classes], b2[classes]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], kernel = hd[2], filters = hd[3], classes = hd[4];
    if (d != 64 || kernel != 5 || filters != 8 || classes != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    int out_len = d - kernel + 1;  // 60
    long expected_floats = (long)d * 2 + (long)filters * kernel + filters + (long)filters * classes + classes;
    long expected_bytes = 20 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected_bytes); return 3; }

    const float *fptr = (const float *)(hd + 5);
    const float *mu = fptr; fptr += d;
    const float *sd = fptr; fptr += d;
    const float *W1 = fptr; fptr += (long)filters * kernel;
    const float *b1 = fptr; fptr += filters;
    const float *W2 = fptr; fptr += (long)filters * classes;
    const float *b2 = fptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv = malloc(sizeof(float) * out_len * filters);
    float *pool = malloc(sizeof(float) * filters);
    float *scores = malloc(sizeof(float) * classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // convolution + ReLU
        for (int f = 0; f < filters; f++) {
            const float *w = W1 + (long)f * kernel;
            float bias = b1[f];
            for (int t = 0; t < out_len; t++) {
                float sum = bias;
                for (int kk = 0; kk < kernel; kk++) {
                    sum += norm[t + kk] * w[kk];
                }
                conv[t * filters + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < filters; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv[t * filters + f];
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        // linear layer
        for (int c = 0; c < classes; c++) {
            float sum = b2[c];
            for (int f = 0; f < filters; f++) {
                sum += pool[f] * W2[(long)f * classes + c];
            }
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```