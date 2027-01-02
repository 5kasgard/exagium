```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). Anomalies are local temporal patterns (spike, level shift, frequency change) that a small convolutional layer can detect better than per-position linear weights. Global max pooling makes the decision invariant to anomaly position. Expected to beat label-linear by >0.5% accuracy on dev with similar inference cost (~5k FLOPs/item). If dev accuracy does not improve over label-linear, the model is not justified.
```

```python
"""1D CNN for anomaly detection: one conv layer (kernel=5, 16 filters), ReLU, global max pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as:
magic 0x434E4E31, d, K, F, C; float32 mean[d], std[d], conv_W[F][K], conv_b[F], linear_W[F][C], linear_b[C]."""
import json, math, struct, sys

import numpy as np

K = 5          # kernel size
F = 16         # number of filters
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
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std   # (n, d)
    Xn = Xn[:, :, None]                         # (n, d, 1)

    # parameters
    # conv_W: (F, K), conv_b: (F)
    # linear_W: (F, C), linear_b: (C)
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    linear_W = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, linear_W, linear_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d, 1)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # forward
            # sliding windows: (B, d-K+1, K)
            windows = np.lib.stride_tricks.sliding_window_view(x.squeeze(-1), window_shape=K, axis=1)
            # conv_out: (B, d-K+1, F)
            conv_out = np.einsum('bpk,fk->bpf', windows, conv_W) + conv_b
            relu_out = np.maximum(conv_out, 0)
            # global max pool over time: (B, F)
            pool_out = np.max(relu_out, axis=1)
            # logits: (B, C)
            logits = pool_out @ linear_W + linear_b

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B

            # backward
            dlinear_W = pool_out.T @ dlogits + L2 * linear_W
            dlinear_b = dlogits.sum(axis=0)
            dpool = dlogits @ linear_W.T                     # (B, F)
            # max pool gradient: only the max position gets gradient
            max_pos = np.argmax(relu_out, axis=1)            # (B, F)
            drelu = np.zeros_like(relu_out)
            drelu[np.arange(B)[:, None], max_pos, np.arange(F)] = dpool
            drelu *= (conv_out > 0)                          # ReLU gradient
            # conv gradient
            dconv_W = np.einsum('bpk,bpf->fk', windows, drelu) + L2 * conv_W
            dconv_b = drelu.sum(axis=(0, 1))
            grads = [dconv_W, dconv_b, dlinear_W, dlinear_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, K, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_W.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label-cnn1d: ./infer weights.bin in.rec N */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || K > d || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *linear_W = conv_b + F;
    const float *linear_b = linear_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[t + kk] * w[kk];
                }
                conv_out[(long)t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // linear layer
        float scores[2] = {linear_b[0], linear_b[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += pool_out[f] * linear_W[(long)f * C + 0];
            scores[1] += pool_out[f] * linear_W[(long)f * C + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```