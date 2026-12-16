```hypothesis
Family: label-conv1d — a 1-layer 1D CNN (16 filters, kernel 5, global average pooling + linear head) on per-position z-scored bytes.
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns that convolutions detect better than per-position linear weights.
Failure signal: Dev accuracy ≤ label-linear baseline (majority ≈ 0.895; linear likely >0.95).
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→16, k=5, pad=2) → ReLU → GlobalAvgPool → Linear(16→2).
Deterministic (seed=1), single-thread, stdlib+numpy only. Exports compact weights for C inference."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 16          # number of filters
K = 5           # kernel size
PAD = K // 2    # padding to keep length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel, pad):   # x: (n, 1, L) -> (n*L, kernel)
    n, _, L = x.shape
    xp = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.as_strided(
        xp, shape=(n, L, kernel), strides=(xp.strides[0], xp.strides[2], xp.strides[2]),
        writeable=False
    )
    return cols.reshape(n * L, kernel)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 64
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position z-score (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, 64)
    Xn = Xn[:, None, :]                               # (n, 1, 64)

    # Initialize weights
    # Conv: (F, 1, K) -> we store as (F, K)
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # FC: (F, C)
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    # Precompute im2col indices for speed (same for all batches)
    # Actually we'll compute per batch since n is small

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                 # (b, 1, 64)
            yy = y[idx]
            b = x.shape[0]

            # ---- Forward ----
            # im2col: (b*64, K)
            x_col = im2col(x, K, PAD)   # (b*64, K)
            # Conv: (b*64, K) @ (K, F) -> (b*64, F) -> (b, 64, F) -> (b, F, 64)
            conv_out = (x_col @ W_conv.T + b_conv).reshape(b, 64, F).transpose(0, 2, 1)
            relu_out = np.maximum(conv_out, 0)
            # Global average pool: (b, F)
            pool_out = relu_out.mean(axis=2)
            # FC: (b, F) @ (F, C) -> (b, C)
            logits = pool_out @ W_fc + b_fc

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)   # (b, C)

            # ---- Backward ----
            # FC gradients
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc      # (F, C)
            grad_b_fc = grad_logits.sum(axis=0)                   # (C,)

            # Pool gradient: (b, F)
            grad_pool = grad_logits @ W_fc.T                      # (b, F)
            # ReLU gradient: (b, F, 64)
            grad_relu = (grad_pool[:, :, None] / 64.0) * (relu_out > 0)
            # Conv gradient: grad_relu (b, F, 64) -> (b*64, F)
            grad_relu_flat = grad_relu.transpose(0, 2, 1).reshape(b * 64, F)
            # x_col is (b*64, K)
            grad_W_conv = grad_relu_flat.T @ x_col + L2 * W_conv  # (F, K)
            grad_b_conv = grad_relu_flat.sum(axis=0)              # (F,)

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Export weights ----
    # Magic: 0x434F4E31 ("CON1")
    # Header: magic, d, C, F, K
    # Data: mu[d], sd[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C] (all float32 LE)
    header = struct.pack("<5i", 0x434F4E31, d, C, F, K)
    payload = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64 bytes per record. Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434F4E31, d=64, C=2, F=16, K=5
 *   float32 mu[d], sd[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C] */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));  // F x 64
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Per-position z-score
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Conv1d with padding=2, stride=1, kernel=5
        // Output: F x 64
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) sum += xn[idx] * wf[kk];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global average pool over time (64)
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            pool_out[f] = sum / d;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[f * C + c];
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