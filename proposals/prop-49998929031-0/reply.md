```hypothesis
Family: label-cnn1d (tiny 1D CNN with global average pooling).
Why: Anomalies (spike, level shift, frequency change) are local or global temporal patterns. A small convolutional layer (8 filters, kernel 5) can learn detectors for these patterns, while global pooling gives translation invariance. The model has ~70 parameters, so it trains fast and inferencess in ~2500 FLOPs/item — still very cheap.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5 percentage points, the extra complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64) -> conv1d (F=8, K=5, valid, ReLU) -> global avg pool -> linear (2) -> softmax.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Weights format: magic=0x434E4E31, int32 d,F,K,C; float32 W_conv[F,K], b_conv[F], W_fc[F,C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
F, K = 8, 5          # 8 filters, kernel size 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31   # 'CNN1'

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
    d = X.shape[1]
    assert d == 64 and C == 2

    # Normalize bytes to [-1, 1]
    X = (X.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    T = d - K + 1  # 60

    # Initialize parameters
    scale_conv = math.sqrt(2.0 / K)
    W_conv = rng.uniform(-scale_conv, scale_conv, (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    scale_fc = math.sqrt(6.0 / (F + C))
    W_fc = rng.uniform(-scale_fc, scale_fc, (F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, 64)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward
            # Conv: (B, T, F)
            conv = np.zeros((B, T, F), np.float32)
            for f in range(F):
                w = W_conv[f]
                for t in range(T):
                    conv[:, t, f] = np.dot(x[:, t:t+K], w) + b_conv[f]
            # ReLU
            h = np.maximum(conv, 0)
            # Global average pool
            pool = h.mean(axis=1)                 # (B, F)
            # Linear
            scores = pool @ W_fc + b_fc           # (B, C)
            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B               # (B, C)

            # Backward
            grad_W_fc = pool.T @ grad_scores + L2 * W_fc
            grad_b_fc = grad_scores.sum(axis=0)
            grad_pool = grad_scores @ W_fc.T      # (B, F)
            grad_h = grad_pool[:, None, :] / T    # (B, 1, F) broadcast to (B, T, F)
            grad_h[h == 0] = 0                    # ReLU gradient
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for t in range(T):
                    grad_W_conv[f] += np.dot(x[:, t:t+K].T, grad_h[:, t, f])
                grad_b_conv[f] = grad_h[:, :, f].sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t_step = 1  # we'll use a global step counter
            # But we need a global step; we'll manage outside
            # We'll keep a global step variable
            pass  # placeholder

    # We'll restructure with a global step counter

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int T = d - K + 1;  // 60
    size_t expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(T * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float b = b_conv[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xf[t + kk] * w[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < T; t++) sum += conv_out[t * F + f];
            pool[f] = sum / T;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```