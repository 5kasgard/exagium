```hypothesis
Family: anocnn (1D CNN with 8 filters, kernel 3, global average pooling, linear head).
Why: The data are 64-sample quantized sinusoids; anomalies are local (spike, level shift, frequency change). A tiny CNN captures local temporal patterns better than per-position linear features, while staying extremely cheap (≈2k ops/item). The 8-filter design targets the dominant sinusoidal frequency and its perturbations.
Fail signal: dev accuracy ≤ 0.9695 (linear baseline) or instructions/item > 20000.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (same schedule as label-linear)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Model hyperparameters
F = 8          # number of filters
K = 3          # kernel size
C = 2          # classes (fixed by card)
D = 64         # input length (fixed by card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, K):  # x: (B, D) -> (B, D, K) with zero padding
    B, D = x.shape
    col = np.zeros((B, D, K), dtype=np.float32)
    half = K // 2
    for b in range(B):
        for d in range(D):
            for k in range(K):
                idx = d - half + k
                if 0 <= idx < D:
                    col[b, d, k] = x[b, idx]
    return col  # (B, D, K)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score normalization (same as label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)  # (n, D)

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # conv: (K, F)
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # fc: (F, C)
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return (probs / B).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, D)
            yy = y[idx]          # (B,)

            # Forward
            col = im2col(x, K)   # (B, D, K)
            # conv: (B, D, K) @ (K, F) -> (B, D, F)
            conv_out = np.einsum('bdk,kf->bdf', col, W_conv) + b_conv  # (B, D, F)
            relu_out = np.maximum(conv_out, 0)
            # global average pooling over D
            pooled = relu_out.mean(axis=1)  # (B, F)
            logits = pooled @ W_fc + b_fc   # (B, C)

            # Backward
            g_logits = softmax_grad(logits, yy)                 # (B, C)
            g_pooled = g_logits @ W_fc.T                        # (B, F)
            g_W_fc = pooled.T @ g_logits + L2 * W_fc            # (F, C)
            g_b_fc = g_logits.sum(axis=0)                       # (C,)

            g_relu = g_pooled[:, None, :] / D                   # (B, 1, F) broadcast to (B, D, F)
            g_relu[relu_out == 0] = 0                           # ReLU mask
            g_W_conv = np.einsum('bdk,bdf->kf', col, g_relu) + L2 * W_conv  # (K, F)
            g_b_conv = g_relu.sum(axis=(0, 1))                  # (F,)

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x414E4F43 ('ANOC')
    # Layout: int32 magic, D, F, K, C; float32 mu[D], sd[D], W_conv[K*F], b_conv[F], W_fc[F*C], b_fc[C]
    hdr = struct.pack("<5i", 0x414E4F43, D, F, K, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(hdr + body)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || C != 2 || K != 3 || F != 8) { fprintf(stderr, "bad model dims\n"); return 3; }
    long expected = 20L + 4L * (2L * D + (long)K * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + D;
    const float *W_conv = sd + D;
    const float *b_conv = W_conv + (long)K * F;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *col = malloc((size_t)D * K * sizeof(float));
    float *conv_out = malloc((size_t)D * F * sizeof(float));
    float *pooled = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Normalize
        for (int d = 0; d < D; d++) {
            col[d * K + 0] = 0.0f; // left pad (k=-1)
            col[d * K + 1] = (xi[d] - mu[d]) / sd[d];
            col[d * K + 2] = 0.0f; // right pad (k=+1) will be overwritten for d<D-1
        }
        for (int d = 0; d < D - 1; d++) {
            col[d * K + 2] = (xi[d + 1] - mu[d + 1]) / sd[d + 1];
        }
        // For d = D-1, right pad stays 0.

        // Convolution + ReLU
        for (int d = 0; d < D; d++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += col[d * K + kk] * W_conv[kk * F + f];
                }
                conv_out[d * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int d = 0; d < D; d++) sum += conv_out[d * F + f];
            pooled[f] = sum / D;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(col); free(conv_out); free(pooled); free(logits);
    return 0;
}
```