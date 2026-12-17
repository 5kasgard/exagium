```hypothesis
Family: label-conv1d — tiny 1D CNN (8 filters, kernel 5, ReLU, global avg pool, linear head).
Why: Anomalies are local temporal patterns (spike, step, frequency change) that a linear model on independent bytes cannot capture. A few learned convolutional filters detect these motifs; global pooling gives translation invariance; the whole model is ~2k parameters and ~3k MACs/item.
Failure signal: Dev accuracy ≤ label-linear (≈0.85) or inference >50k cycles/item.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (d=64) → z-score per position → Conv1D(8 filters, k=5, pad=2) → ReLU → GlobalAvgPool → Linear(2).
Exported as: magic(0x434E5631), d, C, K, F; float32 W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C].
All per-position z-score stats (mean, std) stored as float32[d][2]."""
import json, math, struct, sys

import numpy as np

FILTERS = 8
KERNEL = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # He init for conv
    W_conv = (rng.normal(0, math.sqrt(2.0 / (KERNEL)), (FILTERS, KERNEL)).astype(np.float32))
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    pad = KERNEL // 2
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # Forward: conv1d with padding='same'
            # x_padded: (b, d + 2*pad)
            x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
            # conv output: (b, d, F)
            conv_out = np.zeros((b, d, FILTERS), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, :, f] += x_pad[:, k:k + d] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]
            relu_out = np.maximum(conv_out, 0)

            # Global average pool over time: (b, F)
            gap = relu_out.mean(axis=1)

            # FC: (b, C)
            logits = gap @ W_fc + b_fc

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backprop
            grad_W_fc = gap.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            grad_gap = grad_logits @ W_fc.T  # (b, F)
            grad_relu = grad_gap[:, None, :] / d  # (b, 1, F) broadcast over time
            grad_relu = grad_relu * (relu_out > 0)  # (b, d, F)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_W_conv[f, k] = (x_pad[:, k:k + d].T @ grad_relu[:, :, f]).sum() / b + L2 * W_conv[f, k]
                grad_b_conv[f] = grad_relu[:, :, f].sum() / b

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # magic, d, C, K, F
    header = struct.pack("<5i", 0x434E5631, d, C, KERNEL, FILTERS)
    # per-position stats: mean[d], std[d]
    stats = np.stack([mean, std], axis=1).astype(np.float32)  # (d, 2)
    # W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]
    out = header + stats.tobytes() + W_conv.tobytes() + b_conv.tobytes() + W_fc.tobytes() + b_fc.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: magic(0x434E5631), d, C, K, F; float32 mean[d], std[d]; W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C].
 * Conv1D with padding='same' (K//2), ReLU, global avg pool, linear. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    int pad = K / 2;
    if (C < 1 || C > 256 || K != 5 || F != 8) { fprintf(stderr, "bad weights config\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 2 * 4          // mean, std
        + (size_t)F * K * 4          // W_conv
        + (size_t)F * 4              // b_conv
        + (size_t)F * C * 4          // W_fc
        + (size_t)C * 4;             // b_fc
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 20);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += F * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *gap = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding='same'
        // For each position j, compute sum_{k=0}^{K-1} xn[j + k - pad] * W_conv[f, k] + b_conv[f]
        memset(conv_out, 0, sizeof(float) * d * F);
        for (int f = 0; f < F; f++) {
            for (int kk = 0; kk < K; kk++) {
                int src_off = kk - pad;
                float w = W_conv[f * K + kk];
                for (int j = 0; j < d; j++) {
                    int src = j + src_off;
                    float val = (src >= 0 && src < d) ? xn[src] : 0.0f;
                    conv_out[j * F + f] += val * w;
                }
            }
            for (int j = 0; j < d; j++) {
                conv_out[j * F + f] += b_conv[f];
            }
        }

        // ReLU + accumulate for global avg pool
        memset(gap, 0, sizeof(float) * F);
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float v = conv_out[j * F + f];
                if (v > 0) gap[f] += v;
            }
        }
        for (int f = 0; f < F; f++) gap[f] /= d;

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += gap[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```