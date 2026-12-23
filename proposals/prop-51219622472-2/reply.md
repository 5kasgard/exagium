```hypothesis
Family: label-cnn1d – a tiny 1D CNN (16 filters, kernel 3, global average pooling, linear head).
Why: The anomalies (spike, level shift, frequency change) are temporal patterns; a CNN captures local
and global structure better than per-position linear weights while staying extremely fast.
Failure signal: dev accuracy ≤ label-linear or inference cost >2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1->16, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(16->2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CONV_OUT = 16
KERNEL = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring on training data
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std  # (n, 64)
    X = X[:, :, None]  # (n, 64, 1)

    # Initialize parameters
    # Conv: (CONV_OUT, 1, KERNEL) -> we store as (CONV_OUT, KERNEL)
    W_conv = (rng.uniform(-1, 1, (CONV_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(CONV_OUT, np.float32)
    # Linear: (CONV_OUT, C)
    W_lin = (rng.uniform(-1, 1, (CONV_OUT, C)) * math.sqrt(6.0 / CONV_OUT)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        # X_batch: (B, 64, 1)
        B = X_batch.shape[0]
        # Pad
        padded = np.pad(X_batch, ((0,0),(1,1),(0,0)), mode='constant')  # (B, 66, 1)
        # Sliding windows
        windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=KERNEL, axis=1)  # (B, 64, 1, KERNEL)
        windows = windows.squeeze(2)  # (B, 64, KERNEL)
        conv_out = windows @ W_conv.T + b_conv  # (B, 64, CONV_OUT)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.mean(axis=1)  # (B, CONV_OUT)
        logits = pool_out @ W_lin.T + b_lin  # (B, C)
        return conv_out, relu_out, pool_out, logits

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            B = len(yb)

            conv_out, relu_out, pool_out, logits = forward(Xb)
            dlogits = loss_grad(logits, yb)  # (B, C)

            # Linear gradients
            dW_lin = pool_out.T @ dlogits / B + L2 * W_lin
            db_lin = dlogits.sum(axis=0) / B
            dpool = dlogits @ W_lin  # (B, CONV_OUT)

            # ReLU + pooling gradients
            drelu = dpool[:, None, :] / 64  # (B, 1, CONV_OUT)
            drelu = np.broadcast_to(drelu, (B, 64, CONV_OUT))
            drelu[conv_out <= 0] = 0

            # Conv gradients
            # Reconstruct windows for this batch
            padded = np.pad(Xb, ((0,0),(1,1),(0,0)), mode='constant')
            windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=KERNEL, axis=1).squeeze(2)  # (B, 64, KERNEL)
            dW_conv = drelu.transpose(0,2,1) @ windows  # (B, CONV_OUT, 64) @ (B, 64, KERNEL) -> sum over batch
            dW_conv = dW_conv.sum(axis=0) / B + L2 * W_conv
            db_conv = drelu.sum(axis=(0,1)) / B

            # Input gradients (not needed for param update, but for completeness if we had more layers)
            # We don't need to backprop further.

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Magic: 0x434E4E31 ('CNN1' little-endian)
    # Order: d, C, CONV_OUT, KERNEL, mean[64], std[64], W_conv[CONV_OUT*KERNEL], b_conv[CONV_OUT], W_lin[CONV_OUT*C], b_lin[C]
    header = struct.pack("<5i", 0x434E4E31, d, C, CONV_OUT, KERNEL)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], CO = hd[3], K = hd[4];
    if (d != 64 || C != 2 || CO != 16 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + CO*K + CO + CO*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *Wc   = ptr; ptr += CO * K;
    const float *bc   = ptr; ptr += CO;
    const float *Wl   = ptr; ptr += CO * C;
    const float *bl   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64];
    float conv_out[64][16];
    float pool_out[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mean[j]) / std[j];

        // Conv1d with padding=1
        for (int oc = 0; oc < CO; oc++) {
            for (int t = 0; t < d; t++) {
                float sum = bc[oc];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 1 + kk;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * Wc[oc * K + kk];
                }
                conv_out[t][oc] = sum;
            }
        }

        // ReLU + Global Average Pooling
        for (int oc = 0; oc < CO; oc++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t][oc];
                sum += (v > 0.0f ? v : 0.0f);
            }
            pool_out[oc] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int oc = 0; oc < CO; oc++) sum += pool_out[oc] * Wl[oc * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```