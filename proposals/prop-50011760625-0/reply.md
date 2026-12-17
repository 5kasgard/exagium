```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear head).
Why: The anomaly signal is a localized perturbation (spike, level shift, frequency change) in a 64-sample sinusoid. A small 1D CNN with a few filters can detect such local patterns better than a per-byte linear model, while staying extremely fast and parameter-light.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute) or inference cost per item exceeds label-linear by more than 20%.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> normalize to [-1,1] -> Conv1D(16 filters, kernel=5, pad=2, ReLU) -> GlobalMaxPool -> Dense(2).
Training: Adam, lr=1e-3, batch=64, epochs=50, L2=1e-5, deterministic seed=1.
Exported weights.bin format (little-endian):
  magic (uint32): 0x434E4E31 ('CNN1')
  d (uint32): 64 (input length)
  k (uint32): 5 (kernel size)
  F (uint32): 16 (num filters)
  C (uint32): 2 (num classes)
  conv_w [F][k] (float32)
  conv_b [F] (float32)
  dense_w [F][C] (float32)
  dense_b [C] (float32)
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-5, 64, 50
F, K, C = 16, 5, 2  # filters, kernel size, classes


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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1] as float32
    Xf = (X.astype(np.float32) - 127.5) / 127.5  # (n, 64)

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(xb):
        # xb: (B, 64)
        B = xb.shape[0]
        # Conv1D with padding=2 (valid on padded input)
        # We'll implement as im2col for simplicity in numpy
        xb_pad = np.pad(xb, ((0, 0), (2, 2)), mode='constant')  # (B, 68)
        # im2col: (B, 64, 5)
        col = np.lib.stride_tricks.sliding_window_view(xb_pad, K, axis=1)  # (B, 64, 5)
        # conv: (B, 64, F)
        conv_out = np.einsum('bij,fj->bif', col, conv_w) + conv_b  # (B, 64, F)
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time (axis=1) -> (B, F)
        pooled = relu_out.max(axis=1)
        # Dense
        logits = pooled @ dense_w + dense_b  # (B, C)
        return logits, pooled, relu_out, col

    def softmax_cross_entropy_grad(logits, yb):
        # logits: (B, C), yb: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            B = xb.shape[0]

            logits, pooled, relu_out, col = forward_batch(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Dense gradients
            g_dense_w = pooled.T @ g_logits + L2 * dense_w  # (F, C)
            g_dense_b = g_logits.sum(axis=0)  # (C,)
            g_pooled = g_logits @ dense_w.T  # (B, F)

            # Pooling gradient: max pool -> gradient only at max positions
            g_relu = np.zeros_like(relu_out)  # (B, 64, F)
            max_pos = relu_out.argmax(axis=1)  # (B, F)
            for b in range(B):
                for f in range(F):
                    g_relu[b, max_pos[b, f], f] = g_pooled[b, f]

            # ReLU gradient
            g_conv = g_relu * (relu_out > 0)  # (B, 64, F)

            # Conv gradients
            # conv_w: (F, K), col: (B, 64, K)
            g_conv_w = np.einsum('bif,bik->fk', g_conv, col) + L2 * conv_w  # (F, K)
            g_conv_b = g_conv.sum(axis=(0, 1))  # (F,)

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5I", magic, d, K, F, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x434E4E31), d, K, F, C, conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C] (all float32 LE).
 */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)F * K * 4 + F * 4 + (size_t)F * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *dense_w = p; p += F * C;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(K * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }

        // Normalize to [-1,1] and pad with zeros (constant padding)
        // We'll compute convolution manually with padding=2
        for (int f = 0; f < F; f++) pooled[f] = -INFINITY;

        for (int t = 0; t < (int)d; t++) {
            // Build column for position t (with padding)
            for (int kk = 0; kk < (int)K; kk++) {
                int idx = t + kk - 2;  // padding=2
                if (idx >= 0 && idx < (int)d) {
                    col[kk] = (xi[idx] - 127.5f) / 127.5f;
                } else {
                    col[kk] = 0.0f;
                }
            }
            // Compute conv for all filters at this position
            for (int f = 0; f < (int)F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < (int)K; kk++) {
                    sum += col[kk] * conv_w[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > pooled[f]) pooled[f] = relu;
            }
        }

        // Dense layer
        for (int c = 0; c < (int)C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < (int)F; f++) {
                sum += pooled[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < (int)C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```