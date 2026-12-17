```hypothesis
Family: label-cnn1d (1D convolutional net with global max-pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample windows. A small 1D CNN (8 filters, kernel 5) can learn translation-invariant detectors for these patterns, while a linear model on raw bytes cannot. The model adds only ~66 parameters and ~2.5k FLOPs/item, keeping CPU cost low.
Failure signal: If dev accuracy does not exceed label-linear by ≥1 % the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with global max-pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 8            # number of filters
K = 5            # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 12345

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

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1] float32
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # conv_weight: (F, K)
    conv_weight = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_bias = np.zeros(F, np.float32)
    # fc_weight: (F, C)
    fc_weight = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_bias = np.zeros(C, np.float32)

    params = [conv_weight, conv_bias, fc_weight, fc_bias]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    pad = K // 2
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                 # (b, 64)
            yy = y[idx]                # (b,)
            bsz = x.shape[0]

            # --- Forward ---
            # Pad input
            x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')   # (b, 64+2*pad)
            # Convolution + bias
            conv_out = np.zeros((bsz, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x_pad[:, k:k+d] * conv_weight[f, k]
            conv_out += conv_bias[None, :, None]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling + record argmax
            pool_out = np.max(relu_out, axis=2)          # (bsz, F)
            argmax_idx = np.argmax(relu_out, axis=2)     # (bsz, F)

            # Fully connected
            logits = pool_out @ fc_weight + fc_bias       # (bsz, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            dlogits = probs
            dlogits[np.arange(bsz), yy] -= 1.0
            dlogits /= bsz

            # --- Backward ---
            # FC
            dfc_weight = pool_out.T @ dlogits             # (F, C)
            dfc_bias = dlogits.sum(axis=0)                # (C,)
            dpool = dlogits @ fc_weight.T                 # (bsz, F)

            # Max pooling backward
            drelu = np.zeros_like(relu_out)
            for i in range(bsz):
                for f in range(F):
                    drelu[i, f, argmax_idx[i, f]] = dpool[i, f]

            # ReLU backward
            dconv = drelu * (conv_out > 0)

            # Convolution backward
            dconv_bias = dconv.sum(axis=(0,2))            # (F,)
            dconv_weight = np.zeros_like(conv_weight)
            for f in range(F):
                for k in range(K):
                    # x_pad[:, k:k+d] shape (bsz, d)
                    dconv_weight[f, k] = np.sum(x_pad[:, k:k+d] * dconv[:, f, :])

            # L2 regularization gradients
            dconv_weight += L2 * conv_weight
            dfc_weight += L2 * fc_weight

            grads = [dconv_weight, dconv_bias, dfc_weight, dfc_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # --- Export weights ---
    # Magic: 0x434E4E31 ("CNN1" little-endian)
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, F, K, C)
    # Order: conv_weight (F*K), conv_bias (F), fc_weight (F*C), fc_bias (C)
    body = (conv_weight.astype("<f4").tobytes() +
            conv_bias.astype("<f4").tobytes() +
            fc_weight.astype("<f4").tobytes() +
            fc_bias.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K % 2 == 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = K / 2;
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_weight = (const float *)(hd + 5);
    const float *conv_bias = conv_weight + (long)F * K;
    const float *fc_weight = conv_bias + F;
    const float *fc_bias = fc_weight + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = (float *)malloc((d + 2*pad) * sizeof(float));
    float *pool = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1] and pad
        for (int j = 0; j < pad; j++) xpad[j] = 0.0f;
        for (int j = 0; j < d; j++) xpad[pad + j] = (xi[j] - 127.5f) / 127.5f;
        for (int j = 0; j < pad; j++) xpad[d + pad + j] = 0.0f;

        // Convolution + ReLU + global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < d; t++) {
                float sum = conv_bias[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xpad[t + kk] * conv_weight[(long)f * K + kk];
                }
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            pool[f] = (maxv == -INFINITY) ? 0.0f : maxv;
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_bias[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_weight[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```