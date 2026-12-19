```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) captures local temporal patterns (spikes, level shifts, frequency changes) in the 64-sample sinusoids. With only 66 parameters it should beat label-linear on accuracy while adding minimal CPU cost. If dev accuracy does not exceed label-linear by ≥0.5%, the extra complexity is not justified.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning on dev split)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
K = 5          # kernel size
F = 8          # number of filters
PAD = K // 2   # padding to keep length 64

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    # Per-position z-scoring
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std

    # Im2col with constant padding (zeros)
    X_pad = np.pad(X_norm, ((0, 0), (PAD, PAD)), mode='constant')
    patches = np.lib.stride_tricks.sliding_window_view(X_pad, K, axis=1)  # (n, d, K)

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = patches[idx]          # (B, d, K)
            yb = y[idx]                # (B,)

            # Forward
            conv_out = np.einsum('bdk,kf->bdf', xb, conv_w.T) + conv_b   # (B, d, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)                              # (B, F)
            logits = pool_out @ fc_w + fc_b                               # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Backward
            grad_logits = probs
            grad_logits[np.arange(len(yb)), yb] -= 1.0
            grad_logits /= len(yb)

            grad_fc_w = pool_out.T @ grad_logits
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T                              # (B, F)

            grad_relu = grad_pool[:, None, :] / d                         # (B, 1, F)
            grad_conv = grad_relu * (conv_out > 0)                        # (B, d, F)

            grad_conv_w = np.einsum('bdk,bdf->kf', xb, grad_conv).T       # (F, K)
            grad_conv_b = grad_conv.sum(axis=(0, 1))

            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_fc_w += L2 * fc_w

            # Adam update
            t += 1
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights: magic, version, d, C, K, F, mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]
    magic = 0x434F4E56  # 'CONV'
    version = 1
    out = struct.pack("<IIIIII", magic, version, d, C, K, F)
    out += mean.tobytes()
    out += std.tobytes()
    out += conv_w.tobytes()
    out += conv_b.tobytes()
    out += fc_w.tobytes()
    out += fc_b.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434F4E56 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[2], C = hd[3], K = hd[4], F = hd[5];
    if (C != 2 || d != 64 || K != 5 || F != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int PAD = K / 2;

    long expected = 24
        + 4L * (2 * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_norm[64];
    float conv_out[64][8];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) {
                        sum += in_norm[idx] * conv_w[f * K + kk];
                    }
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int t = 0; t < d; t++) s += conv_out[t][f];
            pool_out[f] = s / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) {
                s += pool_out[f] * fc_w[f * C + c];
            }
            logits[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```