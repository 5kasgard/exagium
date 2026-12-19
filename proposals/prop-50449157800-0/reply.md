```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear) with per-position input normalization. Weight sharing across time exploits translation invariance of spikes and frequency changes, while pooling gives shift invariance. The model has ~180 parameters, captures local temporal patterns that a per-position linear model misses, and runs in ~2k FLOPs/item. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
F = 8          # number of filters
K = 3          # kernel size
PAD = K // 2   # padding to keep length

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
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (compute on full training set)
    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # Initialize parameters
    # conv_weight: (F, K), conv_bias: (F)
    # fc_weight: (F, C), fc_bias: (C)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            bsz = len(yy)

            # Forward
            # Conv1d with padding
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')  # (b, d+2)
            conv_out = np.zeros((bsz, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)                 # (bsz, F)
            logits = pool @ fc_w + fc_b                  # (bsz, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)   # (bsz, C)

            # Backprop
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w     # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)              # (C)
            grad_pool = grad_logits @ fc_w.T                 # (bsz, F)
            grad_relu = grad_pool[:, None, :] * (conv_out > 0)  # (bsz, d, F)
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_relu[:, :, f].sum(axis=0).sum()
                for k in range(K):
                    grad_conv_w[f, k] = (grad_relu[:, :, f] * x_pad[:, k:k+d]).sum(axis=0).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<5i", magic, d, C, F, K)
    # All arrays as little-endian float32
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
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte (class 0/1). */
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
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;

    long expected = 20L
        + (long)d * 4 * 2          // mean, std
        + (long)F * K * 4          // conv_w
        + (long)F * 4              // conv_b
        + (long)F * C * 4          // fc_w
        + (long)C * 4;             // fc_b
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1d + ReLU
        float conv_out[64][8]; // [d][F]
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xn[idx] * conv_w[f * K + kk];
                }
                conv_out[j][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        float pool[8] = {0};
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int j = 0; j < d; j++) s += conv_out[j][f];
            pool[f] = s / d;
        }

        // Linear
        float logits[2] = {fc_b[0], fc_b[1]};
        for (int f = 0; f < F; f++) {
            logits[0] += pool[f] * fc_w[f * C + 0];
            logits[1] += pool[f] * fc_w[f * C + 1];
        }

        best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```