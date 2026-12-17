```hypothesis
Family: label-conv1d (1D convolution + global average pooling + linear).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions detect well; global pooling gives translation invariance. The model has ~100 parameters, so inference is fast.
Failure: If dev accuracy ≤ label-linear, the anomalies are not locally detectable or the model is too small.
```

```python
"""label-conv1d: 1D convolution on standardized bytes, global average pooling, linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
K = 8          # number of filters
L = 5          # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

MAGIC = 0x434F4E31  # 'CON1' little-endian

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
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position standardization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_std = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # Initialize parameters
    # Conv: He normal for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / L), size=(K, L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # FC: He normal (input dim K)
    W_fc = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = L // 2

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_std[idx]          # (batch, d)
            yy = y[idx]
            batch = len(yy)

            # Forward
            x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')  # (batch, d+2*pad)
            conv_out = np.zeros((batch, d, K), np.float32)
            for k in range(K):
                w = W_conv[k]
                for i in range(d):
                    conv_out[:, i, k] = np.dot(x_pad[:, i:i+L], w) + b_conv[k]
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)                 # (batch, K)
            logits = pooled @ W_fc + b_fc                  # (batch, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(batch), yy] -= 1.0
            dlogits /= batch

            # Gradients
            dW_fc = pooled.T @ dlogits + L2 * W_fc
            db_fc = dlogits.sum(axis=0)
            dpooled = dlogits @ W_fc.T                     # (batch, K)

            drelu = dpooled[:, None, :] / d                # (batch, 1, K)
            drelu = drelu * (conv_out > 0)                 # (batch, d, K)

            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for k in range(K):
                for i in range(d):
                    dW_conv[k] += (drelu[:, i, k][:, None] * x_pad[:, i:i+L]).sum(axis=0)
                    db_conv[k] += drelu[:, i, k].sum()
            dW_conv += L2 * W_conv

            grads = [dW_conv, db_conv, dW_fc, db_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Layout: magic, d, K, L, C, mu[d], sd[d], W_conv[K][L], b_conv[K], W_fc[K][C], b_fc[C]
    header = struct.pack("<5i", MAGIC, d, K, L, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (K filters, kernel L, zero padding), ReLU, global average pooling, linear.
 * Input record: d bytes (standardized per position). Output: 1 byte class (argmax). */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = L / 2;

    // Expected size: 20 + 4*d*2 + 4*K*L + 4*K + 4*K*C + 4*C
    long expected = 20L + 4L*d*2 + 4L*K*L + 4L*K + 4L*K*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(d * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize
        for (int j = 0; j < d; j++) {
            x_std[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Conv + ReLU + global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float val = b_conv[f];
                for (int l = 0; l < L; l++) {
                    int idx = t - pad + l;
                    if (idx >= 0 && idx < d) {
                        val += x_std[idx] * W_conv[(long)f * L + l];
                    }
                }
                if (val > 0.0f) sum += val;
            }
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float val = b_fc[c];
            for (int f = 0; f < K; f++) {
                val += pooled[f] * W_fc[(long)f * C + c];
            }
            logits[c] = val;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(x_std); free(pooled); free(logits);
    return 0;
}
```