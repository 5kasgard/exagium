```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). Anomalies are local (spike, level shift, frequency change) so a small kernel (size 3) with a few filters (8) can learn discriminative local patterns. Global max pooling makes the model translation-invariant to anomaly position within the 64-sample window. Expected to beat label-linear by >0.5% accuracy at ~2k FLOPs/item. If dev accuracy gain <0.5% or inference cost exceeds 2x label-linear, the family is not justified.
```

```python
"""label-conv1d: 1D conv (kernel 3, 8 filters) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x434F4E56, d, F, K, C; float32 mean[d], std[d], W[F][K], b[F], W2[F][C], b2[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 3          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    d = X_bytes.shape[1]  # 64

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    # Add channel dimension: (N, d, 1)
    X = X[:, :, None]

    # Initialize weights
    # Conv: (F, K, 1)
    W_conv = (rng.uniform(-1, 1, (F, K, 1)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    # Linear: (F, C)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, d, 1)
            y_batch = y[idx]

            # Forward conv: (B, d, F)
            B = x_batch.shape[0]
            conv_out = np.zeros((B, d, F), dtype=np.float32)
            for f in range(F):
                w = W_conv[f, :, 0]  # (K,)
                b = b_conv[f]
                # valid convolution with padding=1 (so output length d)
                # We'll do it manually for simplicity and speed
                # Pad x_batch with zeros on both sides
                x_padded = np.pad(x_batch[:, :, 0], ((0, 0), (1, 1)), mode='constant')  # (B, d+2)
                # Convolve
                conv_out[:, :, f] = (x_padded[:, :d] * w[0] +
                                     x_padded[:, 1:d+1] * w[1] +
                                     x_padded[:, 2:d+2] * w[2]) + b

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling over time (axis=1) -> (B, F)
            pooled = relu_out.max(axis=1)

            # Linear
            logits = pooled @ W_lin + b_lin  # (B, C)

            # Backward
            g = softmax_grad(logits, y_batch)  # (B, C)

            # Linear gradients
            grad_W_lin = pooled.T @ g + L2 * W_lin
            grad_b_lin = g.sum(axis=0)

            # Pooled gradients
            g_pooled = g @ W_lin.T  # (B, F)

            # ReLU gradient
            g_relu = g_pooled[:, None, :] * (relu_out > 0)  # (B, d, F)

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            x_padded = np.pad(x_batch[:, :, 0], ((0, 0), (1, 1)), mode='constant')  # (B, d+2)
            for f in range(F):
                grad_b_conv[f] = g_relu[:, :, f].sum()
                for k in range(K):
                    grad_W_conv[f, k, 0] = (g_relu[:, :, f] * x_padded[:, k:k+d]).sum() + L2 * W_conv[f, k, 0]

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic, d, F, K, C
    out = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format: magic 0x434F4E56, int32 d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W_conv = ptr; ptr += F * K;
    float *b_conv = ptr; ptr += F;
    float *W_lin = ptr; ptr += F * C;
    float *b_lin = ptr; ptr += C;

    long expected = 20 + 4L * (2L * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and store in a temporary float array (d)
        float x_norm[64];
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with padding=1 (output length d)
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float b = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                if (j - 1 >= 0) sum += x_norm[j - 1] * w[0];
                sum += x_norm[j] * w[1];
                if (j + 1 < d) sum += x_norm[j + 1] * w[2];
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global max pooling over time
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pooled);
    free(logits);
    return 0;
}
```