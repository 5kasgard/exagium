```hypothesis
Family: label-conv1d. A tiny 1D CNN with 8 filters of kernel size 5, ReLU, global max pooling, and a linear classifier. Captures local temporal patterns (spikes, frequency changes) better than per-byte linear model. If dev accuracy does not exceed label-linear by >0.5%, the architecture is too simple for this task.
```
```python
"""label-conv1d: tiny 1D CNN for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 8 filters, kernel 5, valid conv -> global max pool -> linear(2).
Exported weights: magic 0x434F4E56, int32 d=64, F=8, K=5, C=2; float32 conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 200
F, K, C = 8, 5, 2  # filters, kernel size, classes
D = 64             # input length (from card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(x_uint8):
    # card: (x+4)/8*255 rounded and clipped to 0..255
    # inverse: x = (uint8/255)*8 - 4
    return (x_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize once
    X = dequantize(X_bytes)  # (n, D) float32 in [-4,4]

    rng = np.random.default_rng(SEED)

    # He init for ReLU conv
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear init
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute convolution indices for speed? Not needed for small sizes.
    # Valid convolution output length:
    L = D - K + 1  # 60

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, D)
            yy = y[idx]         # (b,)

            # Forward
            # conv: for each filter, slide over x
            # We'll implement as matrix multiplication for batch: reshape x to (b, L, K) then dot with conv_w (F, K)
            # But simple loops are fine for b=64, D=64, F=8, K=5.
            b = x.shape[0]
            conv_out = np.zeros((b, F, L), np.float32)
            for f in range(F):
                for i in range(L):
                    conv_out[:, f, i] = x[:, i:i+K] @ conv_w[f] + conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=2)  # (b, F)
            logits = pool_out @ lin_w.T + lin_b  # (b, C)

            # Softmax + cross-entropy gradient
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backprop
            grad_lin_w = grad_logits.T @ pool_out + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w  # (b, F)

            # ReLU grad
            grad_relu = grad_pool[:, :, None] * (relu_out > 0)  # (b, F, L)

            # Conv grad
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for i in range(L):
                    grad_conv_w[f] += x[:, i:i+K].T @ grad_relu[:, f, i]
                    grad_conv_b[f] += grad_relu[:, f, i].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434F4E56, D, F, K, C)
    body = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output: 1 byte class (0/1).
 * Weights format: magic 0x434F4E56, int32 d=64, F=8, K=5, C=2;
 * float32 conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    const int L = d - K + 1; // 60

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize on the fly: (byte/255)*8 - 4
        // We'll keep a small buffer of floats for the window? Since K=5, we can just compute dot products directly.
        // For each filter, compute max over valid positions.
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < L; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    float xf = (xi[p + kk] / 255.0f) * 8.0f - 4.0f;
                    sum += xf * conv_w[f * K + kk];
                }
                if (sum > max_val) max_val = sum;
            }
            pool[f] = max_val > 0.0f ? max_val : 0.0f; // ReLU
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[c * F + f];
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