```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a linear model on independent time steps cannot capture well. A small 1D CNN with 16 filters of kernel size 3 can learn local temporal features and achieve higher accuracy with minimal additional compute cost (only ~1k multiply-adds per item). If dev accuracy does not exceed label-linear by at least 0.5%, the model is not justified.
```
```python
"""1D CNN family for anomaly detection on fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1D(16 filters, kernel=3, pad=1) -> ReLU ->
GlobalAvgPool -> Dense(2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x434E4E31, d, C, K, L, pad; float32 mean[d], std[d], conv_w[K][L], conv_b[K],
dense_w[K][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

K, L, PAD = 16, 3, 1
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mean) / std).astype(np.float32)  # (n, d)

    # initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / L), (K, L)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # forward
            # pad
            x_pad = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')  # (B, d+2)
            # conv
            conv_out = np.zeros((B, d, K), np.float32)
            for k in range(K):
                for l in range(L):
                    conv_out[:, :, k] += x_pad[:, l:l + d] * conv_w[k, l]
            conv_out += conv_b
            # relu
            relu_out = np.maximum(conv_out, 0)
            # global average pooling
            pool_out = relu_out.mean(axis=1)  # (B, K)
            # dense
            logits = pool_out @ dense_w + dense_b  # (B, C)
            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # backward
            # dense
            grad_dense_w = pool_out.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ dense_w.T  # (B, K)

            # pooling
            grad_relu = grad_pool[:, None, :] / d  # (B, 1, K) broadcast to (B, d, K)

            # relu
            grad_conv = grad_relu * (conv_out > 0)

            # conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            for k in range(K):
                for l in range(L):
                    grad_conv_w[k, l] = (grad_conv[:, :, k] * x_pad[:, l:l + d]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x434E4E31
    out = struct.pack("<6i", magic, d, C, K, L, PAD)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* 1D CNN inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], L = hd[4], PAD = hd[5];
    if (C < 1 || C > 256 || K < 1 || L < 1 || PAD < 0 || d != 64) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 24 + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * L;
    const float *dense_w = conv_b + K;
    const float *dense_b = dense_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pool_out = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv with padding
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float acc = conv_b[f];
                for (int l = 0; l < L; l++) {
                    int idx = t + l - PAD;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    acc += val * conv_w[f * L + l];
                }
                conv_out[t * K + f] = acc > 0 ? acc : 0.0f; // ReLU fused
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * K + f];
            pool_out[f] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float acc = dense_b[c];
            for (int f = 0; f < K; f++) acc += pool_out[f] * dense_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```