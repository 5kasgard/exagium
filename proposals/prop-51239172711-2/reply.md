```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a per‑position linear model cannot capture. A small 1D convolution (kernel 5, 16 filters) with ReLU and global max pooling learns shift‑invariant detectors for these patterns, while staying tiny (≈200 params) and fast at inference.  
Failure signal: If dev accuracy does not exceed label‑linear (or matches it but with higher CPU cost), the convolution adds no value for this task.
```

```python
"""label-conv1d: 1D convolution (kernel 5, 16 filters) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 5          # kernel size
F = 16         # number of filters
C = 2          # classes
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
PAD = K // 2   # same padding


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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # Model parameters
    # conv_W: (F, K), conv_b: (F,)
    # fc_W: (F, C), fc_b: (C,)
    scale = math.sqrt(2.0 / K)  # He init for ReLU
    conv_W = (rng.normal(0, scale, (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_W = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-pad once for all epochs (saves time)
    Xn_pad = np.pad(Xn, ((0, 0), (PAD, PAD)), mode='constant').astype(np.float32)  # (n, d+2*pad)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn_pad[idx]          # (b, d+2*pad)
            yy = y[idx]
            b = x.shape[0]

            # Forward
            # conv_out: (b, d, F)
            conv_out = np.zeros((b, d, F), np.float32)
            for f in range(F):
                w = conv_W[f]
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+d] * w[k]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)  # (b, d, F)
            # global max pool over time -> (b, F)
            pooled = relu_out.max(axis=1)
            # linear
            scores = pooled @ fc_W + fc_b  # (b, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_scores = probs / b  # (b, C)

            # Backprop
            # fc
            grad_fc_W = pooled.T @ grad_scores + L2 * fc_W
            grad_fc_b = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ fc_W.T  # (b, F)

            # ReLU
            grad_relu = grad_pooled[:, None, :] * (relu_out > 0)  # (b, d, F)

            # conv
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                gf = grad_relu[:, :, f]  # (b, d)
                grad_conv_b[f] = gf.sum()
                for k in range(K):
                    grad_conv_W[f, k] = (gf * x[:, k:k+d]).sum() + L2 * conv_W[f, k]

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434F4E31 ('CON1' little-endian)
    magic = 0x434F4E31
    # Compute expected size for validation
    expected = 16 + 4*d + 4*d + 4*F*K + 4*F + 4*F*C + 4*C
    out = struct.pack("<5i", magic, d, K, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K != 5 || F != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L*d + 4L*d + 4L*F*K + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *conv_W = ptr; ptr += F * K;
    float *conv_b = ptr; ptr += F;
    float *fc_W   = ptr; ptr += F * C;
    float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with same padding (zero)
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pooling over time
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_W[f * C + c];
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