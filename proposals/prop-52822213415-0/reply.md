```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The 64-sample windows are temporal; anomalies are local (spike), sustained (level shift), or spectral (frequency change). A small CNN (16 filters, kernel 3) can learn such patterns better than a linear per-sample model. Inference cost ~3k FLOPs/item, similar to label-linear. If dev accuracy does not beat label-linear by ≥0.5%, the hypothesis fails.
```
```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel=3, ReLU) -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50.
Weights format (little-endian):
  int32 magic=0x434E4E31, d=64, K=3, F=16, C=2
  float32 mean[d], std[d]
  float32 W_conv[F*K], b_conv[F]
  float32 W_fc[F*C], b_fc[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
K = 3          # kernel size
F = 16         # number of filters
C = 2          # classes (fixed by card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def he_init(fan_in, fan_out, rng):
    return (rng.standard_normal((fan_in, fan_out)) * math.sqrt(2.0 / fan_in)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Per-position normalization (ordinal features)
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, d)
    # Convert to float32 for training
    X_norm = X_norm.astype(np.float32)
    # One-hot labels
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    rng = np.random.default_rng(SEED)
    # Parameters
    W_conv = he_init(K, F, rng)          # (K, F)
    b_conv = np.zeros(F, np.float32)
    W_fc = he_init(F, C, rng)            # (F, C)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute convolution indices for speed
    # For each output position p (0..d-K), the input indices are p:p+K
    # We'll implement forward/backward with loops (small sizes)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]      # (B, d)
            yb = y_onehot[idx]   # (B, C)
            B = x.shape[0]
            # Forward
            # Conv: (B, d-K+1, F)
            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for f in range(F):
                for p in range(d - K + 1):
                    conv_out[:, p, f] = np.dot(x[:, p:p+K], W_conv[:, f]) + b_conv[f]
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling + argmax
            pool_out = np.max(relu_out, axis=1)          # (B, F)
            argmax_pos = np.argmax(relu_out, axis=1)     # (B, F)
            # Linear
            logits = pool_out @ W_fc + b_fc               # (B, C)
            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient
            dlogits = (probs - yb) / B                    # (B, C)
            # Backprop linear
            dW_fc = pool_out.T @ dlogits + L2 * W_fc
            db_fc = dlogits.sum(axis=0)
            dpool = dlogits @ W_fc.T                      # (B, F)
            # Backprop max pooling
            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    p = argmax_pos[b, f]
                    if relu_out[b, p, f] > 0:
                        drelu[b, p, f] = dpool[b, f]
            # Backprop ReLU (already handled by condition)
            # Backprop conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(F):
                db_conv[f] = drelu[:, :, f].sum()
                for k in range(K):
                    # dW_conv[k, f] = sum_{b,p} x[b, p+k] * drelu[b, p, f]
                    # vectorized over batch and positions
                    dW_conv[k, f] = np.sum(x[:, k:k+d-K+1] * drelu[:, :, f])
            dW_conv += L2 * W_conv
            grads = [dW_conv, db_conv, dW_fc, db_fc]
            # Adam update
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
    # W_conv[F*K] (row-major: filter 0: K weights, filter 1: K weights, ...)
    # Currently W_conv is (K, F), we need (F, K) flattened filter-major.
    W_conv_fm = W_conv.T.astype("<f4").tobytes()   # (F, K) row-major
    body += W_conv_fm
    body += b_conv.astype("<f4").tobytes()
    # W_fc[F*C] (row-major: filter 0: C weights, ...)
    body += W_fc.astype("<f4").tobytes()           # already (F, C)
    body += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected_floats = 2L*d + F*(K + 1 + C) + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;                     // size F*K (filter-major)
    const float *b_conv = W_conv + F*K;
    const float *W_fc = b_conv + F;                    // size F*C
    const float *b_fc = W_fc + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Conv1D + ReLU
        int P = d - K + 1; // 62
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < P; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[p + kk] * W_conv[f*K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_fc[f*C + c];
            }
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```