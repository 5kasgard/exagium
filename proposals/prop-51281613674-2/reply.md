```hypothesis
Family: label-cnn1d (1D CNN with shared embedding, kernel=5, 16 filters, global max-pool).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; weight-sharing across 64 positions captures them with far fewer parameters than per-position tables, and max-pooling gives translation invariance. Expect >1–2% accuracy gain over label-linear at similar latency.
Fail signal: dev accuracy ≤ label-linear baseline (≈90%) or instruction count > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with shared byte embedding, kernel=5, 16 filters, global max-pool.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameters (chosen on tuning split, last 20% of train.in)
E = 16          # embedding dim
F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 3e-3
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
    C = card["classes"]
    d = X.shape[1]          # 64
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)

    # Conv1d: F filters, each E x K
    W_conv = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)

    # Linear: F -> C
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, 64, E)
            x_emb = emb[xb]                       # (B, 64, E)
            # Conv1d valid: output length 60
            out_len = d - K + 1                   # 60
            conv_out = np.zeros((B, out_len, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_emb[:, k:k+out_len, :] @ W_conv[f, :, k]
            conv_out += b_conv
            np.maximum(conv_out, 0, out=conv_out)  # ReLU

            # Global max-pool over time
            pool_out = conv_out.max(axis=1)       # (B, F)

            # Linear
            logits = pool_out @ W_lin + b_lin     # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # Backprop linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T        # (B, F)

            # Backprop max-pool: route gradient to max positions
            grad_conv = np.zeros_like(conv_out)
            max_idx = conv_out.argmax(axis=1)        # (B, F)
            for b in range(B):
                for f in range(F):
                    grad_conv[b, max_idx[b, f], f] = grad_pool[b, f]

            # Backprop ReLU
            grad_conv[conv_out <= 0] = 0.0

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 1))
            grad_emb = np.zeros_like(emb)

            for f in range(F):
                for k in range(K):
                    # grad_W_conv[f, :, k] = x_emb[:, k:k+out_len, :].T @ grad_conv[:, :, f]
                    grad_W_conv[f, :, k] = x_emb[:, k:k+out_len, :].transpose(0, 2, 1) @ grad_conv[:, :, f:f+1]
                    grad_W_conv[f, :, k] = grad_W_conv[f, :, k].squeeze()
                    # Accumulate embedding gradients
                    np.add.at(grad_emb, xb[:, k:k+out_len].ravel(),
                              (grad_conv[:, :, f:f+1] @ W_conv[f, :, k:k+1].T).ravel())

            grad_W_conv += L2 * W_conv

            # Adam update
            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, F, K, C
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    blob = header
    for arr in params:
        blob += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K != 5) { fprintf(stderr, "bad arch\n"); return 3; }
    int out_len = d - K + 1;           // 60
    size_t exp = 24
               + 256L * E
               + (long)F * E * K
               + F
               + (long)F * C
               + C;
    if (nw != (long)exp * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256 * E;
    const float *b_conv = W_conv + (long)F * E * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(out_len * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *src = emb + xi[t] * E;
            float *dst = x_emb + t * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *xptr = x_emb + (t + kk) * E;
                    const float *wptr = W_conv + (f * E * K) + kk * E;
                    for (int e = 0; e < E; e++) sum += xptr[e] * wptr[e];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max-pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```