```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5, global avg pool, 2-class head) on per-position z-scored bytes.
Why: The data are 64-sample quantized sinusoids; anomalies (spikes, level shifts, frequency changes) are local or spectral patterns that a small translation-invariant convolution captures better than a per-position linear model. The model has ~100 params → fast inference, deterministic training.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or instructions/item ≥ 2× label-linear.
```
```python
"""label-cnn1d: tiny 1D CNN for anomaly detection on 64-sample quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64,1) → Conv1D(8 filters, kernel=5, pad=same) → ReLU → GlobalAvgPool → Dense(2) → Softmax.
Per-position z-scoring (mean/std from training). Adam, deterministic seed, single thread.
Exports: magic, d=64, H=8, C=2, K=5; float32 mean[64], std[64], W1[5,8], b1[8], W2[8,2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H, K, C = 8, 5, 2  # filters, kernel, classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, W, b):  # x: (N, 64, 1), W: (5, 1, 8), b: (8,)
    N, L, _ = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    out = np.zeros((N, L, H), dtype=np.float32)
    for f in range(H):
        for k in range(K):
            out[:, :, f] += xp[:, k:k+L, 0] * W[k, 0, f]
    out += b
    return out


def conv1d_backward(x, d_out, W):  # d_out: (N, 64, 8)
    N, L, _ = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    dW = np.zeros((K, 1, H), dtype=np.float32)
    db = d_out.sum(axis=(0, 1))
    dx = np.zeros_like(x)
    for f in range(H):
        for k in range(K):
            dW[k, 0, f] = (xp[:, k:k+L, 0] * d_out[:, :, f]).sum()
            dx[:, :, 0] += d_out[:, :, f] * W[k, 0, f]
    return dx, dW, db


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, d = X_bytes.shape
    assert d == 64 and C == card["classes"]

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd)[:, :, None]  # (N, 64, 1)

    # Init weights
    W1 = (rng.uniform(-1, 1, (K, 1, H)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            B = len(yy)

            # Forward
            conv = conv1d_forward(x, W1, b1)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)  # (B, H)
            logits = pool @ W2 + b2   # (B, C)

            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = (probs / B).astype(np.float32)

            # Backward
            dpool = dlogits @ W2.T           # (B, H)
            dW2 = pool.T @ dlogits + L2 * W2 # (H, C)
            db2 = dlogits.sum(axis=0)

            drelu = np.repeat(dpool[:, None, :], 64, axis=1) / 64.0  # (B, 64, H)
            drelu[conv <= 0] = 0.0

            dx, dW1, db1 = conv1d_backward(x, drelu, W1)
            dW1 += L2 * W1

            grads = [dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, H, C, K; then float32 arrays in order
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, H, C, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). C11 + libm only. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 2 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + (long)K*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W1 = sd + d;                 // [K, H] (input channel=1)
    const float *b1 = W1 + (long)K * H;
    const float *W2 = b1 + H;                 // [H, C]
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv = malloc(64 * H * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize + Conv1D (kernel 5, pad=2)
        for (int f = 0; f < H; f++) {
            for (int t = 0; t < 64; t++) {
                float sum = b1[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;  // K=5, pad=2
                    float xv = (idx >= 0 && idx < 64) ? (xi[idx] - mu[idx]) / sd[idx] : 0.0f;
                    sum += xv * W1[kk * H + f];
                }
                conv[t * H + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < H; f++) {
            float s = 0.0f;
            for (int t = 0; t < 64; t++) s += conv[t * H + f];
            pool[f] = s / 64.0f;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int f = 0; f < H; f++) s += pool[f] * W2[f * C + c];
            logits[c] = s;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv); free(pool); free(logits);
    return 0;
}
```