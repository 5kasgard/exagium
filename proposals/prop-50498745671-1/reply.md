```hypothesis
Family: label-conv1d – a tiny 1D convolution (8 filters, kernel 5) with global max-pooling and a linear head.
Why: anomalies are local (spikes) or spectral (frequency changes); weight-sharing across time captures these with few parameters.
Failure signal: if dev accuracy does not beat label-linear by ≥1 % the convolutional inductive bias adds no value at this quantization.
```

```python
"""label-conv1d: 1D conv + global max-pool + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  int32 magic=0x434E5631, d=64, F=8, K=5, C=2
  float32 mean[64], inv_std[64]
  float32 conv_W[F*K], conv_b[F], lin_W[C*F], lin_b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F, K = 8, 5          # 8 filters, kernel 5
LR, L2 = 3e-3, 1e-4  # Adam lr, weight decay
BATCH, EPOCHS = 64, 50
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-scoring on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    X_norm = (X.astype(np.float32) - mu) * inv_sd   # (n, d)

    # --- Model parameters ---
    rng = np.random.default_rng(SEED)
    # Conv: (F, K) He init for ReLU
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear: (C, F) Xavier
    lin_W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / (F + C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute patches for all samples? Too large (n=4000, L=60, K=5) -> 4000*60*5=1.2M, fine.
    # But we'll compute per batch for memory and cache.
    L = d - K + 1  # 60

    def forward_batch(xb):  # xb: (batch, d)
        # im2col patches: (batch, L, K)
        patches = np.lib.stride_tricks.sliding_window_view(xb, K, axis=1)  # (batch, L, K)
        # Conv: (batch, L, F)
        conv_out = patches @ conv_W.T + conv_b
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over L -> (batch, F)
        pool_out = relu_out.max(axis=1)
        pool_argmax = relu_out.argmax(axis=1)  # (batch, F)
        # Linear logits: (batch, C)
        logits = pool_out @ lin_W.T + lin_b
        return patches, conv_out, relu_out, pool_out, pool_argmax, logits

    def loss_grad(logits, yb):
        # Softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)   # (batch, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]
            yb = y[idx]

            patches, conv_out, relu_out, pool_out, pool_argmax, logits = forward_batch(xb)
            g_logits = loss_grad(logits, yb)                     # (batch, C)

            # Linear gradients
            g_lin_W = g_logits.T @ pool_out + L2 * lin_W         # (C, F)
            g_lin_b = g_logits.sum(axis=0)                       # (C,)
            g_pool = g_logits @ lin_W                            # (batch, F)

            # Max-pool gradient: route to argmax positions
            g_relu = np.zeros_like(relu_out)                     # (batch, L, F)
            for b in range(len(yb)):
                for f in range(F):
                    g_relu[b, pool_argmax[b, f], f] = g_pool[b, f]

            # ReLU gradient
            g_conv = g_relu * (conv_out > 0)                     # (batch, L, F)

            # Conv gradients
            # g_conv_W = sum_{b,l} g_conv[b,l,f] * patches[b,l,k] -> (F, K)
            g_conv_W = np.einsum('blf,blk->fk', g_conv, patches) + L2 * conv_W
            g_conv_b = g_conv.sum(axis=(0,1))                    # (F,)

            # Update all params with Adam
            grads = [g_conv_W, g_conv_b, g_lin_W, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

            conv_W, conv_b, lin_W, lin_b = params

    # --- Save weights ---
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E5631, d, F, K, C)
    # mean, inv_std (float32)
    body = mu.astype("<f4").tobytes() + inv_sd.astype("<f4").tobytes()
    # conv_W (F*K), conv_b (F), lin_W (C*F), lin_b (C)
    body += conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += lin_W.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format (little-endian):
 *   int32 magic=0x434E5631, d=64, F=8, K=5, C=2
 *   float32 mean[64], inv_std[64]
 *   float32 conv_W[F*K], conv_b[F], lin_W[C*F], lin_b[C] */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)(d*2 + F*K + F + C*F + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_std = mean + d;
    const float *conv_W = inv_std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *lin_W = conv_b + F;
    const float *lin_b = lin_W + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_max = malloc(F * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++)
            in_f[j] = (xi[j] - mean[j]) * inv_std[j];

        // Conv + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++)
                    sum += in_f[t + kk] * w[kk];
                float relu = sum > 0.0f ? sum : 0.0f;
                conv_out[t * F + f] = relu;
                if (relu > max_val) max_val = relu;
            }
            pool_max[f] = max_val;
        }

        // Linear
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            const float *w = lin_W + c * F;
            float score = lin_b[c];
            for (int f = 0; f < F; f++)
                score += pool_max[f] * w[f];
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```