```hypothesis
Family: label-conv1d. A 1D convolution (kernel=3, 8 filters) on per-position normalized bytes, followed by global average pooling and a linear layer. This captures local anomalies (spikes, level shifts, frequency changes) better than a linear model while adding only ~200 parameters. Training uses Adam with L2. If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2x, the family is not justified.
```

```python
"""label-conv1d: 1D conv on normalized bytes -> ReLU -> global avg pool -> linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 200000
MAX_EPOCHS = 100
F = 8          # number of filters
K = 3          # kernel size
EPS = 1e-6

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and card["task"] == "anomaly"

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32) + EPS
    X_norm = ((X - mean) / std).astype(np.float32)   # (n, d)

    L = d - K + 1  # 62

    # Initialize parameters
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    param_names = ["conv_w", "conv_b", "lin_w", "lin_b"]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # Convolution
        conv_out = np.zeros((B, F, L), np.float32)
        for f in range(F):
            for i in range(L):
                conv_out[:, f, i] = conv_b[f] + np.dot(Xb[:, i:i+K], conv_w[f])
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pooling
        pool_out = relu_out.mean(axis=2)   # (B, F)
        # Linear
        scores = pool_out @ lin_w + lin_b   # (B, C)
        return conv_out, relu_out, pool_out, scores

    def loss_grad(scores, yb):
        # scores (B, C), yb (B,)
        B = scores.shape[0]
        # Softmax
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs  # d_scores

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_norm[idx]
            yb = y[idx]
            B = len(yb)

            # Forward
            conv_out, relu_out, pool_out, scores = forward(Xb)

            # Loss gradient
            d_scores = loss_grad(scores, yb)

            # Backward
            # Linear
            d_lin_b = d_scores.sum(axis=0)
            d_lin_w = pool_out.T @ d_scores
            d_pool = d_scores @ lin_w.T   # (B, F)

            # Pooling (average)
            d_relu = d_pool[:, :, None] / L   # (B, F, L)

            # ReLU
            d_conv = d_relu * (conv_out > 0)

            # Convolution
            d_conv_b = d_conv.sum(axis=(0, 2))
            d_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for k in range(K):
                    # Xb[:, i+k] for all i, sum over i and batch
                    d_conv_w[f, k] = np.sum(Xb[:, k:k+L].T * d_conv[:, f, :])  # (L, B) * (B, L) -> sum
            # Input gradient (not needed for param update)

            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]

            # Adam update with L2
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if p.ndim > 1 or p is conv_b:  # apply L2 to weights only (not biases? usually biases no L2)
                    gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434F4E31 ('CON1')
    magic = 0x434F4E31
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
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
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int L = d - K + 1;  // 62
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float xnorm[64];
    float conv_out[8][62];
    float pool_out[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < L; p++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += xnorm[p + kk] * conv_w[f * K + kk];
                }
                conv_out[f][p] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < L; p++) sum += conv_out[f][p];
            pool_out[f] = sum / L;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) {
                acc += pool_out[f] * lin_w[f * C + c];
            }
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```