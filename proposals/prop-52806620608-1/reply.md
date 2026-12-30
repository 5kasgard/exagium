```hypothesis
Anomaly types (spike, level shift, frequency change) are local temporal patterns. A 1D convolution with global pooling captures translation-invariant features better than per-position linear models, adding minimal parameters (≈2k) and CPU cost. If dev accuracy does not exceed label-linear by >1%, the family is not justified.
```
```python
"""label-conv1d: 1D convolution + global average pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

KERNEL_SIZE = 5
NUM_FILTERS = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 50
MAGIC = 0x434F4E56  # "CONV"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(X, W, b):
    # X: (B, L), W: (F, K), b: (F,) -> (B, L_out, F)
    B, L = X.shape
    F, K = W.shape
    L_out = L - K + 1
    out = np.zeros((B, L_out, F), dtype=np.float32)
    for f in range(F):
        for t in range(L_out):
            out[:, t, f] = X[:, t:t+K] @ W[f] + b[f]
    return out


def conv1d_backward(X, grad_out, W):
    # X: (B, L), grad_out: (B, L_out, F), W: (F, K)
    B, L = X.shape
    F, K = W.shape
    L_out = L - K + 1
    grad_W = np.zeros_like(W)
    grad_b = np.zeros(F, dtype=np.float32)
    for f in range(F):
        for t in range(L_out):
            g = grad_out[:, t, f]  # (B,)
            grad_W[f] += (X[:, t:t+K].T @ g).astype(np.float32)
            grad_b[f] += g.sum()
    return grad_W, grad_b


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X - mean) / std

    # init parameters
    K = KERNEL_SIZE
    F = NUM_FILTERS
    L_out = d - K + 1
    scale = math.sqrt(2.0 / (1 * K))
    W_conv = (rng.normal(0, scale, (F, K))).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    scale2 = math.sqrt(2.0 / (F + C))
    W_lin = (rng.normal(0, scale2, (F, C))).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # forward
            conv_out = conv1d_forward(xb, W_conv, b_conv)          # (B, L_out, F)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)                         # (B, F)
            logits = pooled @ W_lin + b_lin                        # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                                # (B, C)

            # backward linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T                    # (B, F)

            # backward pool (average)
            grad_relu = grad_pooled[:, None, :] / L_out            # (B, 1, F) -> broadcast to (B, L_out, F)

            # backward relu
            grad_relu *= (conv_out > 0).astype(np.float32)

            # backward conv
            grad_W_conv, grad_b_conv = conv1d_backward(xb, grad_relu, W_conv)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, K, F, C)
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
 * Input: d bytes per record. Output: one byte class (0..C-1). */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d <= 0 || K <= 0 || F <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int L_out = d - K + 1;
    if (L_out <= 0) { fprintf(stderr, "kernel larger than input\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 4 * 2           // mean, std
        + (size_t)F * K * 4           // W_conv
        + (size_t)F * 4               // b_conv
        + (size_t)F * C * 4           // W_lin
        + (size_t)C * 4;              // b_lin
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * L_out * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d valid + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < L_out; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += norm[t + kk] * wf[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < L_out; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / L_out;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```