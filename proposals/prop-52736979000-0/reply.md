```hypothesis
Family: label-cnn1d (1D convolution + global max-pool + linear).
Why: The input is a 64-sample time series where anomalies are local (spike, level shift, frequency change). A small 1D CNN with a few short filters can learn shift-invariant detectors for these patterns, while global max-pooling aggregates the strongest response. This captures temporal structure that a per-position linear model misses, yet stays tiny (≈200 parameters) and fast (≈64*K*F multiply-adds per item).
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% or if CPU cost per item exceeds 2× label-linear, the family is not worthwhile.
```

```python
"""label-cnn1d: 1D CNN with global max-pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> K filters of width F -> ReLU -> global max-pool -> linear -> 2 classes.
Hyperparameters (chosen on tuning split): K=8, F=5, LR=1e-3, L2=1e-4, BATCH=64, EPOCHS=30.
Weights format (little-endian):
  int32 magic=0x434E4E31 ('CNN1'), d=64, K=8, F=5, C=2
  float32 mean[d], std[d]
  float32 conv_w[K][F], conv_b[K]
  float32 lin_w[K][C], lin_b[C]
All floats are float32. Deterministic (seed 1), single-threaded, numpy only.
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed after tuning on last 20% of train.in)
K = 8          # number of filters
F = 5          # filter width
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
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
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization (z-score)
    rng = np.random.default_rng(SEED)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X - mean) / std   # (n, d)

    # Initialize parameters
    # conv_w: (K, F)
    conv_w = (rng.normal(0, math.sqrt(2.0 / F), size=(K, F)).astype(np.float32))
    conv_b = np.zeros(K, dtype=np.float32)
    # lin_w: (K, C), lin_b: (C)
    lin_w = (rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32))
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute indices for convolution: for each output position p (0..d-F), the slice [p:p+F]
    P = d - F + 1  # 60

    def forward_batch(x_batch):
        """x_batch: (b, d) -> returns logits (b, C), and cache for backward"""
        b = x_batch.shape[0]
        # Convolution: (b, P, K)
        conv_out = np.zeros((b, P, K), dtype=np.float32)
        for k in range(K):
            for p in range(P):
                conv_out[:, p, k] = np.dot(x_batch[:, p:p+F], conv_w[k]) + conv_b[k]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max-pool over P
        pool_out = relu_out.max(axis=1)   # (b, K)
        # Linear
        logits = pool_out @ lin_w + lin_b  # (b, C)
        return logits, (x_batch, conv_out, relu_out, pool_out)

    def loss_and_grad(logits, y_batch, cache):
        b = logits.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(b), y_batch] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(b), y_batch] -= 1.0
        dlogits /= b

        # Backprop through linear
        _, _, _, pool_out = cache
        dlin_w = pool_out.T @ dlogits + L2 * lin_w
        dlin_b = dlogits.sum(axis=0)
        dpool = dlogits @ lin_w.T   # (b, K)

        # Backprop through max-pool
        _, _, relu_out, _ = cache
        # max-pool gradient: only the max position gets the gradient
        drelu = np.zeros_like(relu_out)
        # For each batch and filter, find the position of max (first max wins)
        max_pos = relu_out.argmax(axis=1)  # (b, K)
        for i in range(b):
            for k in range(K):
                drelu[i, max_pos[i, k], k] = dpool[i, k]

        # Backprop through ReLU
        _, conv_out, _, _ = cache
        dconv = drelu * (conv_out > 0)

        # Backprop through convolution
        x_batch, _, _, _ = cache
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)
        for k in range(K):
            for p in range(P):
                # dconv[:, p, k] is (b,)
                dconv_b[k] += dconv[:, p, k].sum()
                # x_batch[:, p:p+F] is (b, F)
                dconv_w[k] += (dconv[:, p, k][:, None] * x_batch[:, p:p+F]).sum(axis=0)
        dconv_w += L2 * conv_w

        return loss, [dconv_w, dconv_b, dlin_w, dlin_b]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward_batch(x_batch)
            loss, grads = loss_and_grad(logits, y_batch, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # magic, d, K, F, C
    header = struct.pack("<5i", 0x434E4E31, d, K, F, C)
    # mean[d], std[d]
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv_w[K][F] (row-major), conv_b[K]
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    # lin_w[K][C], lin_b[C]
    body += lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, K=8, F=5, C=2
 *   float32 mean[d], std[d]
 *   float32 conv_w[K][F], conv_b[K]
 *   float32 lin_w[K][C], lin_b[C]
 * All floats are float32. No external deps except libc/libm.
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 8 || F != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected weight size: 5*4 + (d+d+K*F+K+K*C+C)*4
    long expected = 20L + (long)(d + d + K*F + K + K*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += K * F;
    const float *conv_b = ptr; ptr += K;
    const float *lin_w  = ptr; ptr += K * C;
    const float *lin_b  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Buffers
    float xnorm[64];
    float conv_out[60][8];   // P=60, K=8
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        int P = d - F + 1; // 60
        for (int p = 0; p < P; p++) {
            for (int kk = 0; kk < K; kk++) {
                float sum = conv_b[kk];
                for (int f = 0; f < F; f++) {
                    sum += xnorm[p + f] * conv_w[kk * F + f];
                }
                conv_out[p][kk] = sum > 0 ? sum : 0;
            }
        }

        // Global max-pool
        for (int kk = 0; kk < K; kk++) {
            float mx = conv_out[0][kk];
            for (int p = 1; p < P; p++) {
                if (conv_out[p][kk] > mx) mx = conv_out[p][kk];
            }
            pool_out[kk] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int kk = 0; kk < K; kk++) {
                sum += pool_out[kk] * lin_w[kk * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```