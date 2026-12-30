```hypothesis
Family: label-tcn1 (Tiny 1D CNN with one conv layer, global max pooling, and linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions
capture better than per-byte linear models. A single conv layer with 8 filters of kernel 5 adds only ~60
parameters and ~2500 multiply-adds per window, keeping inference extremely fast.
Failure signal: If dev accuracy does not exceed label-linear by >0.5 pp, the extra complexity is not justified.
```
```python
"""label-tcn1: Tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input (d,1) -> Conv1d(8 filters, kernel=5, padding=2) -> ReLU -> GlobalMaxPool -> Linear(2)
Exported weights: magic 0x54434E31, d, C, n_filters=8, kernel=5;
float32 W_conv[n_filters][kernel], b_conv[n_filters], W_fc[n_filters][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

N_FILTERS = 8
KERNEL = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(X, kernel, padding):
    """X: (n, d) -> (n, d, kernel) with padding"""
    n, d = X.shape
    p = padding
    X_pad = np.pad(X, ((0, 0), (p, p)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(X_pad, kernel, axis=1)  # (n, d, kernel)
    return cols.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]

    # Normalize input to [-1, 1] range roughly
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = KERNEL
    W_conv = (rng.normal(0, math.sqrt(2.0 / fan_in), (N_FILTERS, KERNEL))).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Xavier for FC
    W_fc = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / (N_FILTERS + C))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    padding = KERNEL // 2

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]  # (b, d)
            y_batch = y[idx]
            b = x_batch.shape[0]

            # im2col
            x_col = im2col(x_batch, KERNEL, padding)  # (b, d, KERNEL)

            # Forward
            # conv: (b, d, KERNEL) @ (KERNEL, n_filters) -> (b, d, n_filters)
            conv_out = np.einsum('bdk, fk -> bdf', x_col, W_conv) + b_conv  # (b, d, n_filters)
            relu_out = np.maximum(conv_out, 0)
            # global max pool over d
            pooled = relu_out.max(axis=1)  # (b, n_filters)
            logits = pooled @ W_fc + b_fc  # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), y_batch] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backprop
            grad_pooled = grad_logits @ W_fc.T  # (b, n_filters)
            # Gradient through max pooling: route to max positions
            max_mask = (relu_out == pooled[:, None, :])  # (b, d, n_filters)
            # If multiple max, distribute equally (or first)
            max_mask = max_mask / max_mask.sum(axis=1, keepdims=True)
            grad_relu = grad_pooled[:, None, :] * max_mask  # (b, d, n_filters)
            grad_conv = grad_relu * (conv_out > 0)  # (b, d, n_filters)

            # Gradients for W_conv, b_conv
            # grad_W_conv[f, k] = sum_b sum_d grad_conv[b, d, f] * x_col[b, d, k]
            grad_W_conv = np.einsum('bdf, bdk -> fk', grad_conv, x_col)  # (n_filters, KERNEL)
            grad_b_conv = grad_conv.sum(axis=(0, 1))  # (n_filters,)

            grad_W_fc = pooled.T @ grad_logits  # (n_filters, C)
            grad_b_fc = grad_logits.sum(axis=0)  # (C,)

            # L2 regularization
            grad_W_conv += L2 * W_conv
            grad_W_fc += L2 * W_fc

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x54434E31  # 'TCN1'
    out = struct.pack("<4i", magic, d, C, N_FILTERS)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Architecture: Conv1d(8 filters, kernel=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(2) */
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
    if (nw < 16 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_filters = hd[3];
    const int KERNEL = 5;
    const int PAD = 2;

    /* Expected weight size: 4*4 + n_filters*KERNEL + n_filters + n_filters*C + C */
    long expected = 16L + n_filters * KERNEL + n_filters + (long)n_filters * C + C;
    expected *= 4; /* float32 */
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *W_conv = (const float *)(hd + 4);
    const float *b_conv = W_conv + (long)n_filters * KERNEL;
    const float *W_fc = b_conv + n_filters;
    const float *b_fc = W_fc + (long)n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Buffers */
    float *conv_out = malloc(sizeof(float) * d * n_filters);
    float *pooled = malloc(sizeof(float) * n_filters);
    float *logits = malloc(sizeof(float) * C);
    float *x_norm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize to [-1, 1] */
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - 127.5f) / 127.5f;
        }

        /* Conv1d with padding=2 */
        for (int f = 0; f < n_filters; f++) {
            float max_val = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = j + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[f * KERNEL + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                conv_out[j * n_filters + f] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        /* FC layer */
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pooled[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits); free(x_norm);
    if (x) free(x);
    return 0;
}
```