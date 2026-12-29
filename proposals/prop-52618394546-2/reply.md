```hypothesis
Family: label-conv1d (1D convolutional network on dequantized bytes).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can capture better than a bag-of-positions linear model. The model uses a single conv layer (16 filters, kernel 5) with ReLU and global average pooling, then a linear classifier. It adds only ~2k parameters over the linear baseline but exploits locality.
Failure signal: If dev accuracy does not exceed label-linear by >0.5% or if inference cost per item exceeds 2x label-linear, the family is not justified.
```
```python
"""label-conv1d: 1D CNN on dequantized bytes for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 64 floats (dequantized), conv1d (F=16, K=5, padding=same), ReLU,
global average pooling, linear to 2 classes. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E5631, int32 d,F,K,C; float32 W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 5  # filters, kernel size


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
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2
    C = card["classes"]

    # Dequantize: (byte - 127.5) / 127.5 -> roughly [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    pad = K // 2
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 64)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')  # (B, 64+2*pad)
            conv_out = np.zeros((B, d, F), dtype=np.float32)
            for i in range(d):
                window = x_pad[:, i:i + K]                 # (B, K)
                conv_out[:, i, :] = window @ W_conv.T + b_conv
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)                 # (B, F)
            logits = pooled @ W_lin.T + b_lin              # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # Backward
            grad_W_lin = grad_logits.T @ pooled + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin              # (B, F)

            grad_relu = grad_pooled[:, None, :] / d        # (B, 1, F)
            grad_conv = grad_relu * (conv_out > 0)         # (B, d, F)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for i in range(d):
                window = x_pad[:, i:i + K]                 # (B, K)
                g = grad_conv[:, i, :]                     # (B, F)
                grad_W_conv += g.T @ window
                grad_b_conv += g.sum(axis=0)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, d, F, K, C)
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
 * Input record: 64 bytes (quantized). Output record: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected_floats = (long)F * K + F + (long)C * F + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin  = b_conv + F;
    const float *b_lin  = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(F, sizeof(float));
    float *scores = malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize on the fly
        float input[64];
        for (int j = 0; j < d; j++) input[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU + accumulate for average pooling
        memset(acc, 0, F * sizeof(float));
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += input[idx] * W_conv[f * K + kk];
                }
                if (sum < 0) sum = 0;  // ReLU
                acc[f] += sum;
            }
        }
        for (int f = 0; f < F; f++) acc[f] /= d;  // global average pooling

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += acc[f] * W_lin[c * F + f];
            scores[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```