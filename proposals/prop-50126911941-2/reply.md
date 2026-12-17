```hypothesis
Family: label-tcn1 (tiny 1D temporal convolutional network). The anomaly task involves local temporal patterns (spikes, frequency shifts) that are translation-invariant; a small 1D CNN with weight sharing across time captures these efficiently. 8 filters of kernel 3, global max pooling, and a linear head give ~50 params. It should beat linear models on accuracy while staying extremely fast (few hundred FLOPs/item). If dev accuracy does not exceed label-linear by >0.5%, the hypothesis fails.
```

```python
"""label-tcn1: tiny 1D temporal convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-scoring -> 1D conv (8 filters, kernel 3, padding same) -> ReLU ->
global max pool -> linear (2 classes). Trained with Adam (lr=1e-3, L2=1e-4, batch=64, epochs=50).
Weights format: magic 0x54434E31, int32 d,F,K,C; float32 mean[d], std[d], conv_W[F*K], conv_b[F], fc_W[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 8          # number of filters
K = 3          # kernel size
C = 2          # classes (fixed by task)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, W, b):
    """x: (B, d), W: (F, K), b: (F,) -> (B, d, F) with padding same (zero)."""
    B, d = x.shape
    out = np.zeros((B, d, F), dtype=np.float32)
    half = K // 2
    for f in range(F):
        for t in range(d):
            s = b[f]
            for k in range(K):
                idx = t - half + k
                if 0 <= idx < d:
                    s += x[:, idx] * W[f, k]
            out[:, t, f] = s
    return out

def conv1d_backward(grad_out, x, W):
    """grad_out: (B, d, F), x: (B, d) -> grad_W (F,K), grad_b (F), grad_x (B,d)."""
    B, d = x.shape
    grad_W = np.zeros_like(W, dtype=np.float32)
    grad_b = np.zeros_like(b, dtype=np.float32)
    grad_x = np.zeros_like(x, dtype=np.float32)
    half = K // 2
    for f in range(F):
        grad_b[f] = grad_out[:, :, f].sum()
        for k in range(K):
            idx_shift = k - half
            if idx_shift < 0:
                # x indices 0..d+idx_shift-1 contribute to grad_out[:, -idx_shift:, f]
                src = x[:, :d + idx_shift]
                tgt = grad_out[:, -idx_shift:, f]
            elif idx_shift > 0:
                src = x[:, idx_shift:]
                tgt = grad_out[:, :d - idx_shift, f]
            else:
                src = x
                tgt = grad_out[:, :, f]
            grad_W[f, k] = (src * tgt).sum()
            # grad_x accumulation
            if idx_shift < 0:
                grad_x[:, :d + idx_shift] += tgt * W[f, k]
            elif idx_shift > 0:
                grad_x[:, idx_shift:] += tgt * W[f, k]
            else:
                grad_x += tgt[:, :, None] * W[f, k]  # but tgt is (B,d), need to add per feature? Actually grad_x is (B,d) and we add tgt * W[f,k] for each f.
    return grad_W, grad_b, grad_x

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    # initialize parameters
    # conv_W: (F, K), Xavier uniform
    scale = math.sqrt(6.0 / (K + F))
    conv_W = rng.uniform(-scale, scale, (F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # fc_W: (F, C), Xavier uniform
    scale2 = math.sqrt(6.0 / (F + C))
    fc_W = rng.uniform(-scale2, scale2, (F, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)

            # forward
            conv_out = conv1d_forward(x, conv_W, conv_b)          # (B, d, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)                       # (B, F)
            logits = pool_out @ fc_W + fc_b                       # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)                         # (B, C)

            # backward fc
            grad_fc_W = pool_out.T @ grad_logits + L2 * fc_W      # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)                   # (C,)
            grad_pool = grad_logits @ fc_W.T                      # (B, F)

            # backward pool (max)
            grad_relu = np.zeros_like(relu_out)
            for b in range(len(yy)):
                for f in range(F):
                    max_pos = np.argmax(relu_out[b, :, f])
                    grad_relu[b, max_pos, f] = grad_pool[b, f]

            # backward relu
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_conv_W, grad_conv_b, grad_x = conv1d_backward(grad_conv, x, conv_W)
            grad_conv_W += L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # final model uses params after last epoch (could add early stopping but fixed epochs for determinism)
    conv_W, conv_b, fc_W, fc_b = params

    # pack weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_W.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic 0x54434E31, int32 d,F,K,C; float32 mean[d], std[d], conv_W[F*K], conv_b[F], fc_W[F*C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *fc_W = conv_b + F;
    const float *fc_b = fc_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            inorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding same (zero)
        int half = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - half + kk;
                    if (idx >= 0 && idx < d) {
                        sum += inorm[idx] * conv_W[f * K + kk];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * fc_W[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(inorm); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```