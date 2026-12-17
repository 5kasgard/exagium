```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) that a linear model cannot capture well. A tiny 1D CNN with a few filters can learn local motifs and pool them globally, achieving higher accuracy with minimal parameters. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""Tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-scored dequantized input -> conv1d (F filters, kernel K, ReLU)
-> global max pooling -> linear (C classes). Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F*K], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 3          # kernel size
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # per-position normalization
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, d)

    # initialize parameters
    rng = np.random.default_rng(SEED)
    # conv weights: He initialization for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # fc weights: Xavier uniform
    fc_w = (rng.uniform(-math.sqrt(6.0 / (F + C)), math.sqrt(6.0 / (F + C)), size=(F, C))).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)

            # forward
            B = x.shape[0]
            # conv1d: (B, d-K+1, F)
            conv_out = np.zeros((B, d - K + 1, F), dtype=np.float32)
            for f in range(F):
                for i in range(d - K + 1):
                    conv_out[:, i, f] = np.dot(x[:, i:i+K], conv_w[f]) + conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # global max pooling over time
            pooled = relu_out.max(axis=1)  # (B, F)
            # linear
            logits = pooled @ fc_w + fc_b  # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # backprop
            # fc gradients
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            # pooled gradient
            grad_pooled = grad_logits @ fc_w.T  # (B, F)

            # max pooling gradient: route to max positions
            grad_relu = np.zeros_like(relu_out)
            for f in range(F):
                max_pos = relu_out[:, :, f].argmax(axis=1)
                for b in range(B):
                    grad_relu[b, max_pos[b], f] = grad_pooled[b, f]

            # ReLU gradient
            grad_conv = grad_relu * (conv_out > 0)

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for i in range(d - K + 1):
                    grad_conv_w[f] += (x[:, i:i+K].T @ grad_conv[:, i, f]).astype(np.float32)
                grad_conv_b[f] = grad_conv[:, :, f].sum()

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one-byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * (d + d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    // precompute normalized lookup table: norm[pos][byte]
    float *norm = malloc(sizeof(float) * d * 256);
    for (int pos = 0; pos < d; pos++) {
        float m = mean[pos], s = std[pos];
        for (int b = 0; b < 256; b++) {
            float x = (b / 255.0f) * 8.0f - 4.0f;
            norm[pos * 256 + b] = (x - m) / s;
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int byte_val = xi[t + kk];
                    sum += norm[(t + kk) * 256 + byte_val] * conv_w[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(norm);
    free(conv_buf);
    free(pooled);
    free(logits);
    free(wb);
    if (x) free(x);
    return 0;
}
```