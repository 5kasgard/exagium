```hypothesis
Propose label-cnn1d: a 1D CNN with kernel size 3, 8 filters, global max pooling, and a linear head.
The anomalies (spikes, level shifts, frequency changes) are local or translation-invariant patterns that a linear per-position model cannot capture. A small CNN learns shared local detectors, and max pooling gives position invariance. Per-position z-scoring handles the sinusoidal baseline. If dev accuracy does not exceed label-linear by ≥0.5%, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> conv1d(K=8, F=3, padding=same, ReLU) -> global max pool -> linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights layout (little-endian): magic(0x434E4E31), d, F, K, C; float32 mean[d], std[d], conv_w[K*F], conv_b[K], fc_w[C*K], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 3, 8  # kernel size, number of filters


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
    assert d == 64 and C == 2 and F == 3 and K == 8

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)  # (n, d)

    # padding for same convolution: pad (F//2) on each side
    pad = F // 2
    Z_pad = np.pad(Z, ((0, 0), (pad, pad)), mode='constant')  # (n, d+2*pad)

    # initialize weights
    fan_in = F
    conv_w = rng.uniform(-math.sqrt(6.0 / fan_in), math.sqrt(6.0 / fan_in), (K, F)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fan_in_fc = K
    fc_w = rng.uniform(-math.sqrt(6.0 / fan_in_fc), math.sqrt(6.0 / fan_in_fc), (C, K)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Z_pad[idx]          # (B, d+2)
            yy = y[idx]
            B = x.shape[0]

            # forward
            # conv: (B, d, K)
            conv_out = np.zeros((B, d, K), np.float32)
            for k in range(K):
                w = conv_w[k]
                for i in range(d):
                    conv_out[:, i, k] = (x[:, i:i+F] @ w) + conv_b[k]
            relu_out = np.maximum(conv_out, 0)

            # global max pool over time -> (B, K)
            pool_out = relu_out.max(axis=1)
            pool_argmax = relu_out.argmax(axis=1)  # (B, K)

            # linear
            scores = pool_out @ fc_w.T + fc_b  # (B, C)

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B  # (B, C)

            # backprop linear
            grad_fc_w = grad_scores.T @ pool_out + L2 * fc_w
            grad_fc_b = grad_scores.sum(axis=0)
            grad_pool = grad_scores @ fc_w  # (B, K)

            # backprop max pool
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for k in range(K):
                    grad_relu[b, pool_argmax[b, k], k] = grad_pool[b, k]

            # backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backprop conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                g = grad_conv[:, :, k]  # (B, d)
                grad_conv_b[k] = g.sum()
                for i in range(d):
                    grad_conv_w[k] += (x[:, i:i+F].T @ g[:, i])

            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean.tobytes() +
        std.tobytes() +
        conv_w.tobytes() +
        conv_b.tobytes() +
        fc_w.tobytes() +
        fc_b.tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x434E4E31), d, F, K, C; float32 mean[d], std[d], conv_w[K*F], conv_b[K], fc_w[C*K], fc_b[C]. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 3 || K != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)K * F + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_w = p; p += (long)K * F;
    const float *conv_b = p; p += K;
    const float *fc_w = p; p += (long)C * K;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * (d + 2));  // padded
    float *conv_out = malloc(sizeof(float) * d * K);
    float *pool_out = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad
        norm[0] = 0.0f;  // left pad (zero after normalization)
        for (int j = 0; j < d; j++) {
            norm[j + 1] = (xi[j] - mean[j]) / std[j];
        }
        norm[d + 1] = 0.0f;  // right pad

        // convolution + ReLU
        for (int kk = 0; kk < K; kk++) {
            const float *w = conv_w + kk * F;
            float b = conv_b[kk];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int f = 0; f < F; f++) {
                    sum += norm[j + f] * w[f];
                }
                conv_out[j * K + kk] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int kk = 0; kk < K; kk++) {
            float mx = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * K + kk];
                if (v > mx) mx = v;
            }
            pool_out[kk] = mx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int kk = 0; kk < K; kk++) {
                sum += pool_out[kk] * fc_w[c * K + kk];
            }
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```