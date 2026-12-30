```hypothesis
Family: label-conv1d (1D CNN with shared byte embedding).  
Why: Anomalies (spike, level shift, frequency change) are local or global patterns in a 64‑sample quantized sinusoid. A convolutional layer with shared embedding detects these patterns with translation invariance, while global average pooling aggregates evidence. This should beat the position‑wise linear model (label-linear) at similar parameter count (~11 KB) and inference cost.  
Failure sign: Dev accuracy ≤ label-linear baseline (≈0.90) or inference instructions per item > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN with shared byte embedding, ReLU, global average pooling, linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1')
  int32  d=64, E=8, K=5, F=16, C=2
  float32 embedding[256*E]
  float32 conv_w[F*K*E]   (filter, kernel, embedding)
  float32 conv_b[F]
  float32 lin_w[F*C]
  float32 lin_b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 8          # embedding dimension
K = 5          # kernel size (odd)
F = 16         # number of filters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x434E4E31  # 'CNN1'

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

    # Parameters
    emb = (rng.normal(0, 1, (256, E)) / math.sqrt(E)).astype(np.float32)
    conv_w = (rng.normal(0, 1, (F, K, E)) * math.sqrt(2.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.normal(0, 1, (F, C)) * math.sqrt(2.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    pad = K // 2
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[x]      # (B, d, E)
            # Pad
            x_pad = np.pad(x_emb, ((0,0),(pad,pad),(0,0)), mode='constant')
            # Convolution
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for kk in range(K):
                    conv_out[:, :, f] += x_pad[:, kk:kk+d, :] @ conv_w[f, kk, :]
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling
            pool = relu_out.mean(axis=1)      # (B, F)
            # Linear
            logits = pool @ lin_w + lin_b     # (B, C)

            # Softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            # Backward
            # Linear
            grad_lin_w = pool.T @ probs + L2 * lin_w
            grad_lin_b = probs.sum(axis=0)
            grad_pool = probs @ lin_w.T       # (B, F)

            # Pooling (average)
            grad_relu = grad_pool[:, None, :] / d   # (B, 1, F) -> broadcast to (B, d, F)

            # ReLU
            grad_relu[relu_out == 0] = 0

            # Convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_x_pad = np.zeros_like(x_pad)
            for f in range(F):
                for kk in range(K):
                    # grad_conv_w[f, kk] = sum_{b,t} x_pad[b, t+kk] * grad_relu[b, t, f]
                    grad_conv_w[f, kk] = x_pad[:, kk:kk+d, :].transpose(0,2,1) @ grad_relu[:, :, f]
                    # grad_x_pad[:, kk:kk+d] += grad_relu[:, :, f][:, :, None] * conv_w[f, kk]
                    grad_x_pad[:, kk:kk+d, :] += grad_relu[:, :, f][:, :, None] * conv_w[f, kk]
                grad_conv_b[f] = grad_relu[:, :, f].sum()
            grad_conv_w += L2 * conv_w

            # Embedding gradient (remove padding)
            grad_emb = np.zeros_like(emb)
            # x_pad[:, pad:pad+d] corresponds to original positions
            # We need to accumulate gradients for each byte value
            # x is (B, d) uint8, grad_x_pad[:, pad:pad+d] is (B, d, E)
            # For each batch and position, add grad to embedding[x[b, pos]]
            # Vectorized: use np.add.at
            np.add.at(grad_emb, x.ravel(), grad_x_pad[:, pad:pad+d].reshape(-1, E))

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", MAGIC, d, E, K, F, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || K <= 0 || F <= 0 || K % 2 == 0) {
        fprintf(stderr, "bad weight dims\n"); return 3;
    }
    int pad = K / 2;
    long expected = 20
        + 4L * (256L * E
        + (long)F * K * E
        + F
        + (long)F * C
        + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_emb = malloc((size_t)d * E * sizeof(float));
    float *conv_out = malloc((size_t)d * F * sizeof(float));
    float *pool = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *src = emb + (size_t)xi[t] * E;
            float *dst = x_emb + t * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *bias = conv_b + f;
            float *out_f = conv_out + f;  // stride F
            for (int t = 0; t < d; t++) {
                float sum = *bias;
                for (int kk = 0; kk < K; kk++) {
                    int src_t = t + kk - pad;
                    if (src_t >= 0 && src_t < d) {
                        const float *w = conv_w + ((size_t)f * K + kk) * E;
                        const float *in = x_emb + src_t * E;
                        for (int e = 0; e < E; e++) sum += in[e] * w[e];
                    }
                }
                out_f[t * F] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```