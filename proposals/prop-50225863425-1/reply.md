```hypothesis
Family: label-conv1d (1D convolutional net with byte embeddings, shared temporal filters, global average pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample quantized sinusoids.
A small 1D CNN with weight sharing across time captures translation-invariant features better than per-position
linear models, with far fewer parameters (≈2.7k vs 32k). Global pooling yields a fixed-size representation for
the final linear layer. Expected win: higher dev accuracy at lower CPU cost. Failure sign: dev accuracy ≤
label-linear (≈0.90) or inference >2× label-linear cycles.
```

```python
import json, math, struct, sys
from numpy.lib.stride_tricks import sliding_window_view

import numpy as np

# Hyperparameters
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 5          # kernel size (odd)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x434F4E56  # 'CONV'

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
    pad = K // 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * E)), (K, E, F))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_idx = X[idx]          # (B, 64)
            yy = y[idx]             # (B,)
            B = len(yy)

            # Forward
            emb_x = emb[x_idx]                      # (B, 64, E)
            emb_pad = np.pad(emb_x, ((0,0),(pad,pad),(0,0)), mode='constant')
            windows = sliding_window_view(emb_pad, (K, E), axis=(1,2))  # (B, 64, K, E)
            conv_out = np.einsum('bkle,kef->blf', windows, W_conv) + b_conv  # (B, 64, F)
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=1)                # (B, F)
            logits = pool @ W_lin + b_lin           # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = (probs / B).astype(np.float32)   # (B, C)

            # Backward
            dW_lin = pool.T @ dlogits                         # (F, C)
            db_lin = dlogits.sum(axis=0)                      # (C,)
            dpool = dlogits @ W_lin.T                         # (B, F)
            drelu = dpool[:, None, :] / 64.0                  # (B, 1, F)
            drelu = np.broadcast_to(drelu, (B, 64, F)).copy()
            drelu[conv_out <= 0] = 0.0

            # Conv gradients
            dW_conv = np.einsum('bkle,blf->kef', windows, drelu)  # (K, E, F)
            db_conv = drelu.sum(axis=(0,1))                       # (F,)

            # demb_pad via transpose convolution
            demb_pad = np.zeros_like(emb_pad)
            for k in range(K):
                for e in range(E):
                    w_kef = W_conv[k, e, :]   # (F,)
                    if np.any(w_kef != 0):
                        demb_pad[:, k:k+64, e] += drelu @ w_kef  # (B, 64)
            demb = demb_pad[:, pad:pad+64, :]   # (B, 64, E)

            # Embedding gradients (scatter add)
            demb_table = np.zeros((256, E), np.float32)
            np.add.at(demb_table, x_idx.reshape(-1), demb.reshape(-1, E))

            # L2 regularization
            dW_lin += L2 * W_lin
            dW_conv += L2 * W_conv
            demb_table += L2 * emb

            grads = [demb_table, dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, E, F, K, C (6 int32)
    header = struct.pack("<6i", MAGIC, d, E, F, K, C)
    body = (
        emb.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E != 8 || F != 16 || K != 5) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    size_t expected = 24 +
        4 * (256 * E + K * E * F + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *W_conv = p; p += K * E * F;
    const float *b_conv = p; p += F;
    const float *W_lin = p; p += F * C;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;
    const int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        float emb_local[64][8];
        for (int t = 0; t < 64; t++) {
            const float *src = emb + xi[t] * E;
            memcpy(emb_local[t], src, E * sizeof(float));
        }

        // Conv + ReLU + pool sum
        float pool_sum[16] = {0};
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos = t - pad + kk;
                    if (pos >= 0 && pos < 64) {
                        for (int e = 0; e < E; e++) {
                            float w = W_conv[((kk * E + e) * F) + f];
                            sum += emb_local[pos][e] * w;
                        }
                    }
                }
                if (sum > 0) pool_sum[f] += sum;
            }
        }
        for (int f = 0; f < F; f++) pool_sum[f] /= 64.0f;

        // Linear
        float scores[2] = {b_lin[0], b_lin[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += pool_sum[f] * W_lin[f * C + 0];
            scores[1] += pool_sum[f] * W_lin[f * C + 1];
        }
        best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```