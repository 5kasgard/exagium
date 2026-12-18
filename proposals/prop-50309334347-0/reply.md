```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). 
Why: Anomalies are local temporal patterns (spikes, frequency changes) that convolution can detect with few filters; global max pooling gives translation invariance. Beats linear by capturing local correlations at similar CPU cost (small kernel, few filters). 
Failure: If dev accuracy <= label-linear or inference cost > 2x label-linear.
```

```python
"""label-conv1d: 1D conv (F filters, kernel K) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weight format: magic 0x434F4E56, d, F, K, C; float32 means[d], stds[d],
conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
F = 8          # number of filters
K = 5          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score normalization
    means = X.mean(axis=0).astype(np.float32)
    stds = X.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    X_norm = (X.astype(np.float32) - means) / stds  # (n, d)

    # init conv weights: (F, K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # init linear weights: (F, C)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d)
            yy = y[idx]              # (b,)

            # forward
            b = x.shape[0]
            conv_out = np.zeros((b, d - K + 1, F), np.float32)
            for f in range(F):
                for i in range(K):
                    conv_out[:, :, f] += x[:, i:i + d - K + 1] * conv_w[f, i]
                conv_out[:, :, f] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)  # (b, F)
            logits = pool_out @ lin_w + lin_b  # (b, C)

            # loss gradient
            grad_logits = softmax_grad(logits, yy)  # (b, C)

            # backward
            grad_lin_w = pool_out.T @ grad_logits  # (F, C)
            grad_lin_b = grad_logits.sum(axis=0)   # (C,)
            grad_pool = grad_logits @ lin_w.T       # (b, F)

            # max pooling gradient: only the max position gets gradient
            max_pos = relu_out.argmax(axis=1)  # (b, F)
            grad_relu = np.zeros_like(relu_out)
            for f in range(F):
                grad_relu[np.arange(b), max_pos[:, f], f] = grad_pool[:, f]
            grad_conv = (grad_relu > 0) * grad_relu  # ReLU derivative

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for i in range(K):
                    grad_conv_w[f, i] = (x[:, i:i + d - K + 1] * grad_conv[:, :, f]).sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # write weights
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5i", magic, d, F, K, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *means = (const float *)(hd + 5);
    const float *stds = means + d;
    const float *conv_w = stds + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - means[j]) / stds[j];
        }
        // convolution + ReLU
        int conv_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < conv_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[t + kk] * w[kk];
                }
                conv_out[f * conv_len + t] = sum > 0 ? sum : 0;
            }
        }
        // global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * conv_len];
            for (int t = 1; t < conv_len; t++) {
                float v = conv_out[f * conv_len + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * lin_w[f * C + c];
            }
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