```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). The anomaly signals (spike, level shift, frequency change) are local temporal patterns; weight-sharing convolutions detect them regardless of position with far fewer parameters than a full linear layer. A tiny CNN (8 filters, kernel 5) adds ~2500 multiply-adds per item, still well below label-linear's 64*2=128 but with far better feature extraction. If dev accuracy does not exceed label-linear by at least 1%, the family is not justified.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports simple binary weights."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
F = 8          # number of filters
K = 5          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [0,1] (no per-feature stats needed for weight sharing)
    X = X_bytes.astype(np.float32) / 255.0   # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for ReLU conv
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Xavier init for linear
    linear_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(xb):  # xb: (b, d)
        b = xb.shape[0]
        # Convolution: for each filter, slide over d-K+1 positions
        conv_out = np.zeros((b, F, d - K + 1), np.float32)
        for f in range(F):
            for pos in range(d - K + 1):
                conv_out[:, f, pos] = (xb[:, pos:pos+K] * conv_W[f]).sum(axis=1) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over time
        pooled = conv_out.max(axis=2)          # (b, F)
        # Linear
        logits = pooled @ linear_W + linear_b   # (b, C)
        return logits, pooled

    def softmax_grad(logits, yy):
        # logits: (b, C), yy: (b,)
        b = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(b), yy] -= 1.0
        return probs / b   # (b, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled = forward_batch(xb)
            g_logits = softmax_grad(logits, yb)          # (b, C)

            # Gradients
            g_linear_W = pooled.T @ g_logits + L2 * linear_W   # (F, C)
            g_linear_b = g_logits.sum(axis=0)                  # (C,)
            g_pooled = g_logits @ linear_W.T                   # (b, F)

            # Backprop through max pooling: only the max position gets gradient
            # We need to know which position was max for each filter and sample
            conv_out = np.zeros((len(idx), F, d - K + 1), np.float32)
            for f in range(F):
                for pos in range(d - K + 1):
                    conv_out[:, f, pos] = (xb[:, pos:pos+K] * conv_W[f]).sum(axis=1) + conv_b[f]
            np.maximum(conv_out, 0, out=conv_out)
            # Argmax over time
            max_pos = conv_out.argmax(axis=2)   # (b, F)
            # Scatter gradient
            g_conv = np.zeros_like(conv_out)
            for i in range(len(idx)):
                for f in range(F):
                    g_conv[i, f, max_pos[i, f]] = g_pooled[i, f]
            # ReLU backprop
            g_conv[conv_out <= 0] = 0

            # Convolution weight gradients
            g_conv_W = np.zeros_like(conv_W)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for pos in range(d - K + 1):
                    g_conv_W[f] += (xb[:, pos:pos+K].T @ g_conv[:, f, pos]).astype(np.float32)
                g_conv_b[f] = g_conv[:, f, :].sum()

            grads = [g_conv_W, g_conv_b, g_linear_W, g_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, F, K, C; then conv_W, conv_b, linear_W, linear_b (all float32 LE)
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_W.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_W = (const float *)(hd + 5);
    const float *conv_b = conv_W + F * K;
    const float *linear_W = conv_b + F;
    const float *linear_b = linear_W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to float [0,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = xi[j] / 255.0f;

        // Convolution + ReLU + max pooling
        float pooled[8];  // F <= 8 (max we use)
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int pos = 0; pos <= d - K; pos++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in[pos + kk] * conv_W[f * K + kk];
                }
                if (sum > max_val) max_val = sum;
            }
            pooled[f] = max_val > 0.0f ? max_val : 0.0f;  // ReLU
        }

        // Linear layer
        float scores[2] = {linear_b[0], linear_b[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += pooled[f] * linear_W[f * C + 0];
            scores[1] += pooled[f] * linear_W[f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```