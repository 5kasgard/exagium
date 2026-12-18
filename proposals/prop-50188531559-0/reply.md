```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 7) with global max pooling on per-position z-scored bytes.
Why: anomalies are local temporal patterns (spikes, edges, frequency changes) that a linear model misses; a small shared-weight conv layer detects them anywhere in the 64-sample window with minimal parameters and CPU cost.
Failure signal: dev accuracy ≤ label-linear (≈baseline) or inference > 2× label-linear cycles/item.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
Architecture: per-position z-score → Conv1D(8 filters, kernel=7, stride=1, valid) → ReLU → GlobalMaxPool → Dense(2) → argmax.
Exported weights: magic 0x434E4E31, d, K, F, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
FILTERS = 8
KERNEL = 7
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # per-position z-score normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    # Conv1D parameters
    # He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32))
    conv_b = np.zeros(FILTERS, np.float32)
    # Dense parameters
    dense_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32))
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    out_len = d - KERNEL + 1  # 58
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d)
            yy = y[idx]              # (b,)

            # Forward: Conv1D
            b = x.shape[0]
            # im2col: (b, out_len, KERNEL)
            x_col = np.lib.stride_tricks.sliding_window_view(x, KERNEL, axis=1)  # (b, out_len, KERNEL)
            # Conv: (b, out_len, FILTERS)
            conv_out = np.einsum('bij,fj->bif', x_col, conv_w) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # Global max pool: (b, FILTERS)
            pool_out = relu_out.max(axis=1)
            # Dense: (b, C)
            logits = pool_out @ dense_w + dense_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Dense gradients
            grad_dense_w = pool_out.T @ grad_logits + L2 * dense_w  # (F, C)
            grad_dense_b = grad_logits.sum(axis=0)                  # (C,)

            # Pool gradient: (b, FILTERS)
            grad_pool = grad_logits @ dense_w.T

            # ReLU gradient: pass through where relu_out > 0
            grad_relu = np.zeros_like(conv_out)
            # For each sample and filter, find max position(s) and route gradient
            # Since max pool gradient routes to argmax position(s)
            max_mask = (relu_out == pool_out[:, None, :])  # (b, out_len, F)
            # If multiple equal max, split gradient equally
            max_count = max_mask.sum(axis=1, keepdims=True)  # (b, 1, F)
            grad_relu[max_mask] = (grad_pool[:, None, :] / max_count)[max_mask]

            # Conv gradients
            # grad_conv_w[f, k] = sum_b sum_i grad_relu[b, i, f] * x_col[b, i, k]
            grad_conv_w = np.einsum('bif,bik->fk', grad_relu, x_col) + L2 * conv_w  # (F, K)
            grad_conv_b = grad_relu.sum(axis=(0, 1))  # (F,)

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic, d, KERNEL, FILTERS, C
    header = struct.pack("<5i", 0x434E4E31, d, KERNEL, FILTERS, C)
    blob = header
    blob += mean.astype("<f4").tobytes()
    blob += std.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += dense_w.astype("<f4").tobytes()
    blob += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> Conv1D(F=8, K=7, valid) -> ReLU -> GlobalMaxPool -> Dense(C=2) -> argmax.
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, K, F, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C] */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 7 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int out_len = d - K + 1;  // 58

    long expected = 20L + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_norm[64];
    float conv_out[8][58];  // [F][out_len]
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int p = 0; p < out_len; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[p + kk] * w[kk];
                }
                conv_out[f][p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f][0];
            for (int p = 1; p < out_len; p++) {
                if (conv_out[f][p] > m) m = conv_out[f][p];
            }
            pool_out[f] = m;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * dense_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```