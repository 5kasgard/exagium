```hypothesis
Family: label-conv1d (1D convolution + global pooling + linear).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model on independent time steps cannot capture. A small 1D CNN with a few filters learns translation-invariant feature detectors for such patterns, then global average pooling aggregates them into a fixed-size representation for classification.
Failure signal: If dev accuracy does not exceed label-linear by at least 1% (absolute), the added complexity is not justified.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(F filters, kernel K, padding same, ReLU) -> GlobalAvgPool -> Linear(C).
Training: Adam, cross-entropy, L2, deterministic seed 1.
Exported weights: magic, d, F, K, C; mean[d], std[d]; conv_w[F][K], conv_b[F]; lin_w[C][F], lin_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen after tuning on last 20% of train.in)
F = 8          # number of filters
K = 5          # kernel size (odd)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100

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

    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # Initialize weights
    # Conv: (F, K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear: (C, F)
    lin_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Xn.shape[0]

    # Precompute padded input for convolution (padding same: (K-1)//2 on each side)
    pad = K // 2
    Xp = np.pad(Xn, ((0,0), (pad, pad)), mode='constant')   # (n, d+2*pad)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xp[idx]          # (b, d+2*pad)
            yy = y[idx]
            b = x.shape[0]

            # Forward conv
            # x: (b, d+2*pad) -> for each filter, slide kernel
            # We'll implement as matrix multiplication for simplicity (small K)
            # Reshape x to (b, d, K) by striding
            # Using as_strided for speed and memory
            from numpy.lib.stride_tricks import as_strided
            x_strided = as_strided(x, shape=(b, d, K), strides=(x.strides[0], x.strides[1], x.strides[1]))
            # conv_out: (b, d, F)
            conv_out = np.einsum('bdk,fk->bdf', x_strided, conv_w) + conv_b  # (b, d, F)
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global average pooling over time (d)
            pooled = h.mean(axis=1)   # (b, F)
            # Linear
            logits = pooled @ lin_w.T + lin_b   # (b, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b   # (b, C)

            # Backprop linear
            grad_lin_w = grad_logits.T @ pooled + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w   # (b, F)

            # Backprop pooling (average)
            grad_h = grad_pooled[:, None, :] / d   # (b, 1, F) -> broadcast to (b, d, F)

            # Backprop ReLU
            grad_conv_out = grad_h * (conv_out > 0)

            # Backprop conv
            # grad_conv_w: (F, K) = sum over b,d of grad_conv_out[b,d,f] * x_strided[b,d,k]
            grad_conv_w = np.einsum('bdf,bdk->fk', grad_conv_out, x_strided) + L2 * conv_w
            grad_conv_b = grad_conv_out.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E5631 ("CNV1" little-endian)
    magic = 0x434E5631
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic (0x434E5631), d, F, K, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 lin_w[C][F], lin_b[C]
 * Convolution: padding same (zeros), ReLU, global average pool, linear, argmax. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d <= 0 || F <= 0 || K <= 0 || K % 2 == 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = K / 2;
    long expected = 20 + 4L * (2L*d + (long)F*K + F + (long)C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *xp = malloc(sizeof(float) * (d + 2*pad));
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Pad (zeros)
        memset(xp, 0, sizeof(float) * (d + 2*pad));
        memcpy(xp + pad, xn, sizeof(float) * d);

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += xp[t + kk] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[(long)c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wbuf); free(x); free(xn); free(xp); free(conv_out); free(pooled); free(logits);
    return 0;
}
```