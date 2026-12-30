```hypothesis
Family: label-conv1d. A per-position z-scored 1D convolution (kernel 5, 8 filters) with ReLU, global max pooling, and a linear head. The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a small convolution can detect better than per-position linear features. The model adds only ~200 float32 weights and ~500 FLOPs per item. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-conv1d: per-position z-score + 1D conv (kernel 5, 8 filters) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Hyperparameters
KERNEL_SIZE = 5
NUM_FILTERS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E5631  # 'CNV1' little-endian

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    # Model parameters
    rng = np.random.default_rng(SEED)
    k, F = KERNEL_SIZE, NUM_FILTERS
    L = d - k + 1
    # He initialization for conv (input channels=1)
    W_conv = (rng.normal(0, math.sqrt(2.0 / k), size=(k, F))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    # Linear layer
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), size=(F, C))).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # Forward
            windows = sliding_window_view(x, window_shape=k, axis=1)  # (B, L, k)
            z = windows @ W_conv + b_conv                            # (B, L, F)
            h = np.maximum(z, 0)
            pool_idx = h.argmax(axis=1)                              # (B, F)
            p = h[np.arange(B)[:, None], pool_idx, np.arange(F)]     # (B, F)
            scores = p @ W_lin + b_lin                               # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = (probs / B).astype(np.float32)             # (B, C)

            # Backprop linear
            grad_W_lin = p.T @ grad_scores + L2 * W_lin
            grad_b_lin = grad_scores.sum(axis=0)
            grad_p = grad_scores @ W_lin.T                           # (B, F)

            # Backprop max pool
            grad_h = np.zeros_like(h)
            grad_h[np.arange(B)[:, None], pool_idx, np.arange(F)] = grad_p

            # Backprop ReLU
            grad_z = grad_h * (z > 0)

            # Backprop conv
            grad_W_conv = np.einsum('blk,blf->kf', windows, grad_z) + L2 * W_conv
            grad_b_conv = grad_z.sum(axis=(0, 1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, kernel_size, num_filters, C
    header = struct.pack("<5i", MAGIC, d, KERNEL_SIZE, NUM_FILTERS, C)
    # floats: mean[d], std[d], W_conv[k*F], b_conv[F], W_lin[F*C], b_lin[C]
    float_arrays = [
        mean, std,
        W_conv.ravel(), b_conv,
        W_lin.ravel(), b_lin
    ]
    float_bytes = b"".join(arr.astype("<f4").tobytes() for arr in float_arrays)
    open(sys.argv[4], "wb").write(header + float_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class per record. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    int L = d - K + 1;  // 60
    size_t expected_floats = 2*d + K*F + F + F*C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *fp = (const float *)(wb + 20);
    const float *mean = fp; fp += d;
    const float *std  = fp; fp += d;
    const float *W_conv = fp; fp += K * F;
    const float *b_conv = fp; fp += F;
    const float *W_lin = fp; fp += F * C;
    const float *b_lin = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int l = 0; l < L; l++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[l + kk] * W_conv[kk * F + f];
                }
                conv_out[l * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int l = 1; l < L; l++) {
                float v = conv_out[l * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * W_lin[f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```