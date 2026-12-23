```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear).  
Why: Anomalies are local (spikes) or spectral (frequency change); a small 1D CNN with kernel size 3 captures local transients and frequency shifts, global max pooling gives translation invariance, and the linear head is tiny.  
Failure: If dev accuracy ≤ label-linear (≈95%) or inference cost > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN (kernel=3, F filters) + global max pool + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F = 16            # number of filters
KERNEL = 3        # kernel size (odd, padding=1 to keep length)
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Normalize to [-1, 1] float32
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5   # (n, 64)

    # Validation split (last 20%) for early stopping? We'll just train on all data for fixed epochs.
    # But to be safe, we can use a fixed permutation for shuffling each epoch.
    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_weight: (F, KERNEL)
    scale = math.sqrt(6.0 / KERNEL)
    conv_w = rng.uniform(-scale, scale, (F, KERNEL)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # fc_weight: (F, C)
    scale2 = math.sqrt(6.0 / F)
    fc_w = rng.uniform(-scale2, scale2, (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute padded input for convolution? We'll do it per batch.
    pad = KERNEL // 2

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                     # (b, 64)
            yy = y[idx]                    # (b,)

            # Pad input: (b, 64+2*pad)
            x_pad = np.pad(x, ((0,0), (pad, pad)), mode='constant')

            # Convolution: (b, 64, F)
            conv_out = np.zeros((len(idx), d, F), np.float32)
            for f in range(F):
                w = conv_w[f]   # (KERNEL,)
                # vectorized over batch and time
                for k in range(KERNEL):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * w[k]
            conv_out += conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling over time: (b, F)
            pool_out = relu_out.max(axis=1)

            # Linear: (b, C)
            logits = pool_out @ fc_w + fc_b

            # Softmax cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)   # (b, C)

            # Backprop
            # fc_w grad: (F, C) = pool_out.T @ grad_logits
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # pool_out grad: (b, F) = grad_logits @ fc_w.T
            grad_pool = grad_logits @ fc_w.T

            # ReLU grad: (b, 64, F)
            grad_relu = grad_pool[:, None, :] * (relu_out > 0)

            # conv_w grad: (F, KERNEL)
            grad_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for k in range(KERNEL):
                    grad_conv_w[f, k] = np.sum(grad_relu[:, :, f] * x_pad[:, k:k+d])
            grad_conv_w += L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, F, KERNEL, C)
    # Flatten in order: conv_w (F*KERNEL), conv_b (F), fc_w (F*C), fc_b (C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format: magic(0x434E4E31), d, F, K, C (int32 each),
 *   conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C] (all float32). */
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
    if (d != 64 || K != 3 || C != 2 || F <= 0 || F > 128) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += (long)F * K;
    const float *conv_b = p; p += F;
    const float *fc_w   = p; p += (long)F * C;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(d * sizeof(float));
    float *conv_out = malloc((long)d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        for (int j = 0; j < d; j++) x_f[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + bias + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_f[idx] : 0.0f;
                    sum += val * conv_w[(long)f * K + kk];
                }
                conv_out[(long)t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[(long)f * C + c];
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