```hypothesis
Family: label-conv1d — a 1D convolutional network with one conv layer (K=8 filters, kernel=5), ReLU, global average pooling, and a linear head. Convolutions capture local anomalies (spikes, edges) and global frequency shifts better than a linear model, while staying tiny (~1k params) for low CPU cost. If dev accuracy does not beat label-linear, the anomalies are either linearly separable or lack local signatures.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
K = 8          # number of filters
L = 5          # kernel size (odd)
LR = 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    n = X.shape[0]

    # Per-position normalization (ordinal features)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std   # (n, d)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # conv weights: (K, L), bias: (K,)
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # linear weights: (K, C), bias: (C,)
    W_lin = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    pad = L // 2
    # Precompute sliding window indices for convolution
    # For each output position p in 0..d-1, the input indices are p - pad .. p + pad (clipped)
    # We'll implement convolution via loops for clarity and determinism.

    def forward_batch(xb):
        """xb: (B, d) normalized float32. Returns scores (B, C), and intermediates for backprop."""
        B = xb.shape[0]
        # Convolution with padding
        conv_out = np.zeros((B, K, d), np.float32)
        for k in range(K):
            w = W_conv[k]
            for p in range(d):
                # compute dot product of w with xb[:, p-pad:p+pad+1] with zero padding
                s = 0.0
                for q in range(L):
                    idx = p - pad + q
                    if 0 <= idx < d:
                        s += xb[:, idx] * w[q]
                conv_out[:, k, p] = s
        conv_out += b_conv.reshape(1, K, 1)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        pooled = relu_out.mean(axis=2)   # (B, K)
        # Linear
        scores = pooled @ W_lin + b_lin   # (B, C)
        return scores, pooled, relu_out, conv_out

    def loss_and_grad(xb, yb):
        B = xb.shape[0]
        scores, pooled, relu_out, conv_out = forward_batch(xb)
        # Softmax + cross-entropy
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        # Gradient of loss w.r.t scores
        grad_scores = probs.copy()
        grad_scores[np.arange(B), yb] -= 1.0
        grad_scores /= B
        # Linear gradients
        grad_W_lin = pooled.T @ grad_scores
        grad_b_lin = grad_scores.sum(axis=0)
        grad_pooled = grad_scores @ W_lin.T   # (B, K)
        # Unpool: average pooling gradient distributes equally
        grad_relu = grad_pooled[:, :, None] / d   # (B, K, d)
        # ReLU gradient
        grad_conv = grad_relu * (conv_out > 0)
        # Convolution gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = grad_conv.sum(axis=(0, 2))   # (K,)
        # For each filter k, each kernel position q
        for k in range(K):
            for q in range(L):
                # input index offset
                offset = q - pad
                # For each output position p, input index is p + offset
                # We'll accumulate over p and batch
                g = 0.0
                for p in range(d):
                    idx = p + offset
                    if 0 <= idx < d:
                        g += np.sum(grad_conv[:, k, p] * xb[:, idx])
                grad_W_conv[k, q] = g
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            grads = loss_and_grad(xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    # Magic: 0x434E5631 ("CNV1")
    # int32: d, K, L, C
    # float32: mean[d], std[d]
    # float32: W_conv[K][L], b_conv[K]
    # float32: W_lin[K][C], b_lin[C]
    header = struct.pack("<5i", 0x434E5631, d, K, L, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int pad = L / 2;
    long expected = 20 + (long)d * 4 * 2 + (long)K * L * 4 + (long)K * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin  = b_conv + K;
    const float *b_lin  = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((size_t)K * d * sizeof(float));
    float *pooled   = malloc((size_t)K * sizeof(float));
    float *scores   = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU
        for (int f = 0; f < K; f++) {
            const float *w = W_conv + (long)f * L;
            float bias = b_conv[f];
            for (int p = 0; p < d; p++) {
                float sum = bias;
                for (int q = 0; q < L; q++) {
                    int idx = p - pad + q;
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[q];
                }
                conv_out[(long)f * d + p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < K; f++) {
            float s = 0.0f;
            for (int p = 0; p < d; p++) s += conv_out[(long)f * d + p];
            pooled[f] = s / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = b_lin[c];
            for (int f = 0; f < K; f++) s += pooled[f] * W_lin[(long)f * C + c];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```