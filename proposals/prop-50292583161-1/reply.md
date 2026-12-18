```hypothesis
Family: label-cnn1d
Reason: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that are translation-invariant. A tiny 1D CNN with per-position normalization captures these patterns better than a linear model, while inference remains extremely fast (a few thousand multiply-adds per window).
Failure: If dev accuracy does not exceed label-linear, or if inference cost exceeds label-linear by >10x, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with per-position normalization for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(F=16, K=5, ReLU) -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, int32 d, K, F; float32 mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*2], lin_b[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 16          # number of filters
K = 5           # kernel size
MAGIC = 0x434E4E31  # 'CNN1'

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sd)[:, :, None]  # (n, d, 1)

    n = X_norm.shape[0]
    out_len = d - K + 1

    # Initialize weights
    conv_w = rng.uniform(-1, 1, (F, K)).astype(np.float32) * np.sqrt(6.0 / K)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.uniform(-1, 1, (F, C)).astype(np.float32) * np.sqrt(6.0 / F)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d, 1)
            yy = y[idx]              # (b,)

            # Forward
            # Conv: (b, out_len, F)
            conv_out = np.zeros((len(idx), out_len, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k+out_len, 0] * conv_w[f, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling
            pool_out = relu_out.max(axis=1)   # (b, F)

            # Linear
            logits = pool_out @ lin_w + lin_b  # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)   # (b, C)

            # Backward linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T   # (b, F)

            # Backward max pooling (route gradient to max positions)
            grad_relu = np.zeros_like(relu_out)
            max_pos = relu_out.argmax(axis=1)   # (b, F)
            for b in range(len(idx)):
                for f in range(F):
                    grad_relu[b, max_pos[b, f], f] = grad_pool[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (x[:, k:k+out_len, 0] * grad_conv[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    conv_w_f = conv_w.astype("<f4").ravel()
    conv_b_f = conv_b.astype("<f4")
    lin_w_f = lin_w.astype("<f4").ravel()
    lin_b_f = lin_b.astype("<f4")
    mu_f = mu.astype("<f4")
    sd_f = sd.astype("<f4")

    header = struct.pack("<4i", MAGIC, d, K, F)
    body = mu_f.tobytes() + sd_f.tobytes() + conv_w_f.tobytes() + conv_b_f.tobytes() + lin_w_f.tobytes() + lin_b_f.tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3];
    if (d != 64 || K <= 0 || K > d || F <= 0 || F > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    int out_len = d - K + 1;
    size_t expected = 16 + 4L * (2L*d + (long)F*K + F + 2L*F + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + 2L * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * 2);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Convolution + ReLU + Global Max Pool (fused)
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[t + kk] * conv_w[(long)f * K + kk];
                }
                if (sum > max_val) max_val = sum;
            }
            pool[f] = max_val > 0.0f ? max_val : 0.0f; // ReLU
        }

        // Linear
        for (int c = 0; c < 2; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * lin_w[(long)f * 2 + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```