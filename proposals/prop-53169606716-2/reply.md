```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 5) with per-position normalization, ReLU, global max pooling, and a linear head. It captures local temporal patterns (spikes, level shifts, frequency changes) that per-byte linear models miss. If dev accuracy does not exceed label-linear by at least 1%, the added complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(1->F, kernel K, padding same) -> ReLU -> GlobalMaxPool -> Linear(F->C).
Hyperparameters chosen on tuning split (last 20% of train.in): F=16, K=5, lr=1e-3, L2=1e-4, batch=64, epochs=50, seed=1.
Exported weights: magic 0x434E4E31, d, F, K, C; float32 arrays: mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed after tuning on last 20% of train.in)
F = 16          # number of filters
K = 5           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, pad):
    # x: (N, L, 1) -> (N, L, kernel)
    N, L, _ = x.shape
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (kernel,1), axis=(1,2)).squeeze(-1)  # (N, L, kernel)
    return cols.reshape(N, L, kernel)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X_bytes.shape[0]

    # Per-position normalization on full training set
    rng = np.random.default_rng(SEED)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std   # (n, d)

    # Reshape for conv: (n, d, 1)
    X_norm = X_norm[:, :, None]

    # Initialize weights
    pad = (K - 1) // 2
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))  # (F, K)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    param_names = ['conv_w', 'conv_b', 'fc_w', 'fc_b']
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute im2col indices? We'll compute per batch.
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]           # (b, d, 1)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            # im2col: (b, d, K)
            x_col = np.lib.stride_tricks.sliding_window_view(
                np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant'), (K,1), axis=(1,2)
            ).squeeze(-1)  # (b, d, K)
            # conv: (b, d, F)
            conv_out = np.einsum('bdk,fk->bdf', x_col, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # global max pool over d: (b, F)
            pool_out = relu_out.max(axis=1)
            # linear: (b, C)
            logits = pool_out @ fc_w.T + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b

            # Backprop
            # fc
            grad_fc_w = grad_logits.T @ pool_out + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            # pool: gradient routes to max positions
            grad_pool = grad_logits @ fc_w   # (b, F)
            # relu + conv
            # find max indices per filter per sample
            max_idx = relu_out.argmax(axis=1)  # (b, F)
            grad_relu = np.zeros_like(relu_out)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, max_idx[i, f], f] = grad_pool[i, f]
            grad_conv = grad_relu * (conv_out > 0)
            # conv_w gradient: (F, K)
            grad_conv_w = np.einsum('bdf,bdk->fk', grad_conv, x_col) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # header: magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    # arrays in order: mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += (long)F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w   = ptr; ptr += (long)C * F;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = (K - 1) / 2;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            const float *w = conv_w + f * K;
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * fc_w[c * F + f];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```