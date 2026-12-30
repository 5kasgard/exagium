```hypothesis
Family: label-tinycnn – a 1D CNN with 8 filters of width 5, ReLU, global max pooling, and a linear output.
Why: Anomalies are local temporal patterns (spikes, steps, frequency changes) that convolutions detect better than per-position linear weights; max pooling gives translation invariance.
Failure: If dev accuracy ≤ 0.9695 (label-linear) or inference cost > 10k instructions/item.
```

```python
import json, struct, sys, math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Hyperparameters
F = 8          # number of filters
K = 5          # filter size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std  # (n, d)

    # Initialize parameters
    conv_weight = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    conv_bias = np.zeros(F, np.float32)
    linear_weight = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    linear_bias = np.zeros(C, np.float32)

    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        B = X_batch.shape[0]
        windows = sliding_window_view(X_batch, K, axis=1)  # (B, d-K+1, K)
        conv_out = np.einsum('bpk,fk->bpf', windows, conv_weight) + conv_bias
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        max_indices = conv_out.argmax(axis=1)  # (B, F)
        pooled = conv_out[np.arange(B)[:, None], max_indices, np.arange(F)]  # (B, F)
        logits = pooled @ linear_weight + linear_bias  # (B, C)
        return logits, pooled, conv_out, max_indices, windows

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        grad_logits = probs.copy()
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        return loss, grad_logits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, pooled, conv_out, max_indices, windows = forward(X_batch)
            loss, grad_logits = loss_grad(logits, y_batch)

            # Backprop linear
            grad_linear_weight = pooled.T @ grad_logits + L2 * linear_weight
            grad_linear_bias = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ linear_weight.T  # (B, F)

            # Backprop max pooling
            B = X_batch.shape[0]
            grad_conv_out = np.zeros_like(conv_out)
            grad_conv_out[np.arange(B)[:, None], max_indices, np.arange(F)] = grad_pooled
            # Backprop ReLU
            grad_conv_out[conv_out <= 0] = 0
            # Backprop convolution
            grad_conv_weight = np.einsum('bpk,bpf->fk', windows, grad_conv_out) + L2 * conv_weight
            grad_conv_bias = grad_conv_out.sum(axis=(0,1))

            grads = [grad_conv_weight, grad_conv_bias, grad_linear_weight, grad_linear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5I", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_weight.astype("<f4").tobytes()
    out += conv_bias.astype("<f4").tobytes()
    out += linear_weight.astype("<f4").tobytes()
    out += linear_bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    uint32_t magic = hd[0];
    if (magic != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_weight = std + d;
    const float *conv_bias = conv_weight + (long)F * K;
    const float *linear_weight = conv_bias + F;
    const float *linear_bias = linear_weight + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_norm = malloc(d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float val = (float)xi[j];
            input_norm[j] = (val - mean[j]) / std[j];
        }
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p <= d - K; p++) {
                float sum = conv_bias[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += input_norm[p + kk] * conv_weight[(long)f * K + kk];
                }
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pooled[f] = max_val;
        }
        for (int c = 0; c < C; c++) {
            float sum = linear_bias[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * linear_weight[(long)f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```