```hypothesis
Family: label-tconv1d (tiny 1D temporal convolution).  
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a 1D conv with kernel=3 captures edges and spikes better than per-position linear weights. Global max-pooling over time gives translation invariance for the anomaly position.  
Failure signal: If dev accuracy ≤ label-linear (≈90%), the conv filters are not learning useful local features or the model is too small.
```

```python
"""label-tconv1d: 1D temporal conv (8 filters, kernel=3) + ReLU + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: magic 0x54434E31, d, F, K, C; float32 mu[d], std[d], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

F, K = 8, 3          # 8 filters, kernel size 3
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
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Per-position normalization on ALL training data (hyperparameters chosen offline on tuning split)
    mu = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (X.astype(np.float32) - mu) / std

    rng = np.random.default_rng(SEED)
    # He init for conv (ReLU)
    W_conv = rng.normal(0, np.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Linear layer init
    W_lin = rng.normal(0, np.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            B = len(yy)

            # Forward: conv -> ReLU -> global max-pool -> linear
            conv_out = np.zeros((B, F, d - K + 1), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += z[:, k:k + d - K + 1] * W_conv[f, k]
                conv_out[:, f, :] += b_conv[f]
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=2)               # (B, F)
            argmax_pos = relu_out.argmax(axis=2)        # (B, F)

            scores = pooled @ W_lin + b_lin             # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B                     # (B, C)

            # Backward linear
            grad_W_lin = pooled.T @ grad_scores
            grad_b_lin = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ W_lin.T         # (B, F)

            # Backward max-pool (subgradient through argmax)
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    pos = argmax_pos[b, f]
                    if relu_out[b, f, pos] > 0:
                        grad_relu[b, f, pos] = grad_pooled[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_z = np.zeros_like(z)
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = np.sum(z[:, k:k + d - K + 1] * grad_conv[:, f, :])
                grad_b_conv[f] = np.sum(grad_conv[:, f, :])
                for k in range(K):
                    grad_z[:, k:k + d - K + 1] += grad_conv[:, f, :] * W_conv[f, k]

            # L2 regularization
            grad_W_conv += L2 * W_conv
            grad_W_lin += L2 * W_lin

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x54434E31  # 'TCN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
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
/* label-tconv1d inference: ./infer weights.bin in.rec N
 * 1D conv (F filters, kernel K) + ReLU + global max-pool + linear.
 * Weights: magic, d, F, K, C; float32 mu[d], std[d], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *std = mu + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * (d - K + 1));
    float *pooled = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / std[j];

        // Conv + ReLU + global max-pool
        int P = d - K + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < P; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += norm[p + kk] * W_conv[(long)f * K + kk];
                float v = sum > 0 ? sum : 0;
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) scores[c] = b_lin[c];
        for (int f = 0; f < F; f++) {
            float pf = pooled[f];
            for (int c = 0; c < C; c++) scores[c] += pf * W_lin[(long)f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```