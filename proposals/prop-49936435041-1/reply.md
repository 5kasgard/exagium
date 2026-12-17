```hypothesis
Family: label-conv1d – a tiny 1D convolution (8 filters, kernel 5) + global max-pool + linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small CNN captures them better than per-position linear weights while adding only ~66 parameters. With 4000 training samples it should not overfit and inference stays under ~3k FLOPs/item.
Failure: If dev accuracy does not exceed label-linear (or matches it but with >2× the CPU cost), the family is not justified.
```

```python
"""label-conv1d: 1D convolution + global max-pool + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  int32 magic=0x434F4E56, d=64, F=8, K=5, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning split search)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 8          # number of filters
K = 5          # kernel size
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
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # Initialize parameters
    # conv_w: (F, K), conv_b: (F,)
    # fc_w:   (F, C), fc_b:   (C,)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute padded input for convolution (n, d+2*pad)
    pad_width = ((0, 0), (PAD, PAD))
    Xnpad = np.pad(Xn, pad_width, mode='constant')

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xnpad[idx]          # (b, d+2P)
            yb = y[idx]
            b = len(yb)

            # Forward
            # Convolution: (b, d, F)
            conv_out = np.zeros((b, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += xb[:, k:k+d].astype(np.float32) * conv_w[f, k]
            conv_out += conv_b
            relu = np.maximum(conv_out, 0.0)
            # Global max pool over time -> (b, F)
            pooled = relu.max(axis=1)
            logits = pooled @ fc_w + fc_b   # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_logits = probs / b   # (b, C)

            # Backprop
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w   # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)              # (C,)
            grad_pooled = grad_logits @ fc_w.T               # (b, F)

            grad_relu = grad_pooled[:, None, :] * (relu > 0)  # (b, d, F)
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_relu.sum(axis=(0, 1))         # (F,)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (xb[:, k:k+d].T @ grad_relu[:, :, f]).sum() + L2 * conv_w[f, k]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, F, K, C
    header = struct.pack("<5i", 0x434F4E56, d, F, K, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], F = hdr[2], K = hdr[3], C = hdr[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 5);
    const float *std  = mean + d;
    const float *conv_w = (const float *)(std + d);
    const float *conv_b = conv_w + (size_t)F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((d + 2 * PAD) * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < d; j++) {
            float v = (xi[j] - mean[j]) / std[j];
            xpad[PAD + j] = v;
        }
        for (int p = 0; p < PAD; p++) xpad[p] = 0.0f;
        for (int p = 0; p < PAD; p++) xpad[PAD + d + p] = 0.0f;

        // Convolution + bias
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xpad[t + kk] * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f]; // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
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